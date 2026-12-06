"""Paid Agent image submissions use the image service and a durable receipt."""
from contextlib import ExitStack, closing, contextmanager
import hashlib
import json
import logging
import os
from pathlib import Path
import re
import sqlite3
import stat
import time
import uuid

from . import assets, errors, schema
from .jobs import JobError, iso
from ..image_gen import cloud, xai_image
from ..image_gen.failure import MESSAGES
from ..locking import runtime_lock


LIVE = ('queued', 'running')
IDENTITY = re.compile(r'ci[0-9a-f]{24}\Z')
SOURCE_EXTENSIONS = {'.png': '.png', '.jpeg': '.jpg', '.jpg': '.jpg', '.webp': '.webp'}
FIELDS = frozenset(('backend', 'prompt', 'aspect', 'resolution', 'images', 'ref'))


class CloudImageJobs:
    def __init__(self, port):
        self.port = port
        directory = self.port.output_root / 'FreeVideo' / '.agent'
        self.path = directory / 'cloud-images.sqlite3'
        self.lease = directory / 'cloud-images.lock'

    def catalog(self):
        try:
            models = self.port.image.cloud.models()
        except JobError as error:
            if error.code != 'image_unavailable':
                raise
            models = []
        rows = {item['id']: item for item in models}
        catalog = []
        for backend, (name, count, resolutions) in cloud.PROVIDERS.items():
            row = rows.get(backend, {})
            enabled, auth_ready = row.get('agent_enabled') is True, row.get('ready') is True
            catalog.append(dict(id=backend, name=name, max_images=count, aspects=list(cloud.ASPECTS),
                                resolutions=list(resolutions or ('1k',)), enabled=enabled, auth_ready=auth_ready,
                                ready=enabled and auth_ready))
        return catalog

    @contextmanager
    def _database(self):
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with closing(sqlite3.connect(self.path)) as connection, connection:
                connection.row_factory = sqlite3.Row
                connection.execute('''CREATE TABLE IF NOT EXISTS requests (
                    id TEXT PRIMARY KEY, owner TEXT NOT NULL, ref TEXT NOT NULL, digest TEXT NOT NULL,
                    backend TEXT NOT NULL, status TEXT NOT NULL, created_at REAL NOT NULL,
                    finished_at REAL, result TEXT, error TEXT, UNIQUE (owner, ref)
                )''')
                yield connection
        except (OSError, sqlite3.Error):
            raise JobError('cloud_storage', 'Could not access the cloud image job records.') from None

    @staticmethod
    def _hash(value):
        return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':')).encode()).hexdigest()

    def _lookup(self, owner, *, identity=None, ref=None):
        with self._database() as db:
            if identity is not None:
                return db.execute('SELECT * FROM requests WHERE owner = ? AND id = ?', (owner, identity)).fetchone()
            return db.execute('SELECT * FROM requests WHERE owner = ? AND ref = ?', (owner, ref)).fetchone()

    @staticmethod
    def _view(row):
        result = dict(id=row['id'], backend=row['backend'], status=row['status'], created_at=iso(row['created_at']))
        if row['finished_at'] is not None:
            result['finished_at'] = iso(row['finished_at'])
        if row['result'] is not None:
            result['result'] = json.loads(row['result'])
        if (code := row['error']) is not None:
            if code == 'cloud_interrupted':
                reason = errors.build(code)
                result['error'] = {field: reason[field] for field in ('code', 'message', 'error_en', 'error_zh',
                                                                    'retryable', 'next') if field in reason}
            else:
                en, zh = MESSAGES.get(code, MESSAGES['cloud_failed'])
                result['error'] = dict(code=code, message=en, error_en=en, error_zh=zh, retryable=False)
        return result

    def _update(self, identity, status, *, result=None, error=None):
        value = json.dumps(result) if result is not None else None
        with self._database() as db:
            return db.execute('''UPDATE requests SET status = ?, finished_at = ?, result = ?, error = ?
                WHERE id = ? AND status IN ('queued', 'running')''',
                (status, None if status == 'running' else time.time(), value, error, identity)).rowcount == 1

    def _read(self, owner, identity):
        row = self._lookup(owner, identity=identity)
        if row is None:
            raise JobError('not_found', 'No such cloud image job.')
        if row['status'] in LIVE:
            try:
                with runtime_lock(self.lease, inherit=False):
                    # No worker holds this installation's dispatch lease. An earlier process could have sent the
                    # request before it disappeared. Leave its receipt in place and never replay the provider call.
                    self._update(identity, 'interrupted', error='cloud_interrupted')
                    row = self._lookup(owner, identity=identity)
            except BlockingIOError:
                pass
        return self._view(row)

    @staticmethod
    def _source(port, name):
        schema.validate(schema.FILE, name)
        root = port.input_root
        path = root / name
        info = path.lstat()
        if any(part.is_symlink() for part in (path, *path.parents) if part != root and part.is_relative_to(root)):
            raise JobError('invalid_media', 'The reference image is unavailable.')
        resolved = port.input_path(name)
        suffix = SOURCE_EXTENSIONS.get(path.suffix.lower())
        if not suffix or resolved != path or not stat.S_ISREG(info.st_mode):
            raise JobError('invalid_media', 'The reference image is unavailable.')
        return path, suffix, info

    def _copy(self, service, source, names):
        try:
            path, suffix, info = self._source(self.port, source)
            root = Path(service.input_directory()).resolve()
            name = f'freevideo-image-ref/{uuid.uuid4()}{suffix}'
            target = root / name
            target.parent.mkdir(exist_ok=True)
            if target.parent.is_symlink() or target.parent.resolve() != target.parent:
                raise OSError('Invalid reference directory')
            with path.open('rb') as incoming:
                if not os.path.samestat(info, os.fstat(incoming.fileno())):
                    raise ValueError('invalid_media')
                data = incoming.read(xai_image.MAX_SOURCE_BYTES + 1)
            if not 0 < len(data) <= xai_image.MAX_SOURCE_BYTES:
                raise ValueError('invalid_media')
            with target.open('xb') as output:
                names.append(name)
                output.write(data)
        except (OSError, ValueError):
            raise JobError('invalid_media', 'Could not copy the reference image.') from None

    def _finished(self, identity, state):
        phase = state.get('phase')
        if phase == 'complete':
            result = dict(assets.view(state['file'], 'input'), width=state['width'], height=state['height'],
                          seconds=state['seconds'])
            self._update(identity, 'succeeded', result=result)
        elif phase == 'cancelled':
            self._update(identity, 'cancelled', error='cancelled')
        else:
            error = state.get('error')
            if not isinstance(error, str) or error not in cloud.ERRORS:
                error = 'cloud_failed'
            self._update(identity, 'failed', error=error)

    def _replay(self, row, digest):
        if row['digest'] != digest:
            raise JobError('idempotency_conflict', 'This ref already identifies a different cloud image request.')
        return self._read(row['owner'], row['id'])

    def submit(self, value, *, ref=None, client=None):
        if not isinstance(value, dict) or set(value) - FIELDS:
            raise JobError('invalid_request', 'Invalid cloud image request.')
        alias = value.get('ref')
        if alias and ref and alias != ref:
            raise JobError('idempotency_conflict', 'Conflicting idempotency keys.')
        ref = ref or alias
        schema.validate(schema.REF, ref)
        backend, prompt = value.get('backend'), value.get('prompt')
        aspect, resolution = value.get('aspect', '1:1'), value.get('resolution', '1k')
        sources = value.get('images', [])
        if (not isinstance(backend, str) or backend not in cloud.PROVIDERS or not isinstance(prompt, str)
                or not prompt.strip() or len(prompt) > 2000 or not isinstance(sources, list)):
            raise JobError('invalid_request', 'Choose an explicit cloud model and provide a valid prompt.')
        _, limit, sizes = cloud.PROVIDERS[backend]
        if aspect not in cloud.ASPECTS or resolution not in (sizes or ('1k',)) or len(sources) > limit:
            raise JobError('invalid_request', 'The aspect, resolution, or reference count is unsupported by this model.')
        owner, ref = self._hash(client), self._hash(ref)
        digest = self._hash([backend, prompt, aspect, resolution, sources])
        row = self._lookup(owner, ref=ref)
        if row is not None:
            return self._replay(row, digest)

        lease = ExitStack()
        handed_off = False
        owned = []
        service = self.port.image
        try:
            try:
                lease.enter_context(runtime_lock(self.lease, inherit=False))
            except BlockingIOError:
                row = self._lookup(owner, ref=ref)
                if row is not None:
                    return self._replay(row, digest)
                raise JobError('busy', 'A cloud image request is already in progress.', retry_after_seconds=2) from None
            # A competing request can acquire, finish and release the lease between the read and acquisition.
            row = self._lookup(owner, ref=ref)
            if row is not None:
                lease.close()
                return self._replay(row, digest)
            with service.mutex:
                if service.cloud.active:
                    raise JobError('busy', 'A cloud image request is already in progress.', retry_after_seconds=2)
                try:
                    service.cloud.require_agent(backend)
                except ValueError:
                    raise JobError('cloud_agent_disabled', 'This cloud model is disabled for Agents.') from None
                for source in sources:
                    self._copy(service, source, owned)
                identity = 'ci' + uuid.uuid4().hex[:24]
                with self._database() as db:
                    # The dispatch lease is exclusive. Any live row left behind belongs to a previous worker.
                    db.execute('''UPDATE requests SET status = 'interrupted', finished_at = ?, error = 'cloud_interrupted'
                        WHERE status IN ('queued', 'running')''', (time.time(),))
                    db.execute('''INSERT INTO requests (id, owner, ref, digest, backend, status, created_at)
                        VALUES (?, ?, ?, ?, ?, 'queued', ?)''', (identity, owner, ref, digest, backend, time.time()))

                def started():
                    if not self._update(identity, 'running'):
                        raise ValueError('cancelled')

                def finished(state):
                    try:
                        self._finished(identity, state)
                    except JobError:
                        # Until storage recovers the retained receipt still prevents a duplicate paid request.
                        logging.getLogger(__name__).warning('Could not finish cloud image receipt')
                    finally:
                        lease.close()

                request = dict(backend=backend, prompt=prompt, aspect=aspect, resolution=resolution, images=owned)
                try:
                    service.cloud.start(request, agent=cloud.AgentDispatch(identity, started, finished))
                except (OSError, ValueError) as error:
                    self._update(identity, 'failed', error=cloud.CloudImages.error_code(error))
                else:
                    handed_off = True
            return self._view(self._lookup(owner, identity=identity))
        finally:
            if not handed_off:
                try:
                    service.remove_uploads(owned)
                finally:
                    lease.close()

    def get(self, identity, *, client=None):
        if not isinstance(identity, str) or not IDENTITY.fullmatch(identity):
            raise JobError('not_found', 'No such cloud image job.')
        return self._read(self._hash(client), identity)

    def cancel(self, identity, *, client=None):
        row = self.get(identity, client=client)
        if row['status'] not in LIVE:
            return row
        service = self.port.image
        with service.mutex:
            state = service.cloud.cancel(identity)
            if state and state['phase'] == 'cancelled':
                self._update(identity, 'cancelled', error='cancelled')
        return self.get(identity, client=client)
