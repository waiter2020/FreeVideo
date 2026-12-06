"""Cloud image jobs share the image library, independently of the GPU worker."""
from collections.abc import Callable
from copy import deepcopy
from dataclasses import dataclass, field
import io
import json
import os
from pathlib import Path
import secrets
import tempfile
import threading
import time

from . import xai_image
from .failure import ERRORS, FailureError
from .. import file_ops, job_record
from ..disk_space import ran_out


AUTH = 'grok-oauth'
KEY = 'xai-api'
ASPECTS = ('1:1', '16:9', '9:16', '4:3', '3:4', '3:2', '2:3', 'auto')
PROVIDERS = {
    AUTH: ('Grok Imagine · Grok', 3, ()),
    KEY: ('Grok Imagine 2.0 · API', xai_image.MAX_IMAGES, xai_image.RESOLUTIONS),
}
REQUEST_FIELDS = frozenset(('backend', 'prompt', 'images', 'aspect', 'resolution', 'history_prompt',
                            'retry_busy', 'purpose', 'source', 'prompt_ref', 'reference_refs'))
MAX_RESULT_BYTES = 64 * 1024 ** 2
MAX_RESULT_PIXELS = 32 * 1024 ** 2


@dataclass
class Job:
    id: str
    backend: str
    names: tuple
    started: float = field(default_factory=time.time)
    stop: threading.Event = field(default_factory=threading.Event)
    state: dict = field(default_factory=lambda: dict(phase='progress', stage='cloud'))


@dataclass(frozen=True)
class AgentDispatch:
    id: str
    started: Callable[[], None]
    finished: Callable[[dict], None]


class CloudImages:
    def __init__(self, service, *, prompt_limit, page_upload, purposes):
        self.service = service
        self.prompt_limit = prompt_limit
        self.page_upload = page_upload
        self.purposes = purposes
        self.active = None
        self.key = None
        self._oauth = None
        self._config_lock = threading.Lock()

    def _agent_settings_path(self):
        from ..desktop_runtime import launcher_root
        return launcher_root() / 'agent-cloud-images.json'

    def _agent_settings(self):
        try:
            value = json.loads(self._agent_settings_path().read_text(encoding='utf-8'))
        except (OSError, ValueError):
            value = None
        return {backend: isinstance(value, dict) and value.get(backend) is True for backend in PROVIDERS}

    def require_agent(self, backend):
        if not self._agent_settings().get(backend):
            raise ValueError('cloud_agent_disabled')

    def oauth(self):
        with self.service.mutex:
            if self._oauth is None:
                from .grok_oauth import GrokOAuth
                from ..desktop_runtime import launcher_root
                self._oauth = GrokOAuth(launcher_root() / 'grok-oauth')
            return self._oauth

    @staticmethod
    def failed(code):
        from .failure import MESSAGE_EN, MESSAGE_ZH
        return dict(phase='failed', stage='cloud', error=code, message_en=MESSAGE_EN.get(code),
                    message_zh=MESSAGE_ZH.get(code))

    def models(self):
        try:
            oauth = self.oauth().status()
        except (OSError, ValueError):
            oauth = dict(state='error', code='grok_login_failed')
        oauth_state = 'login_required' if oauth['state'] == 'signed_out' else oauth['state']
        enabled = self._agent_settings()
        models = []
        for backend, (name, count, resolutions) in PROVIDERS.items():
            state = oauth_state if backend == AUTH else ('ready' if self.key else 'key_required')
            row = dict(id=backend, name=name, ready=state == 'ready', auth_state=state,
                       max_images=count, resolutions=resolutions, agent_enabled=enabled[backend])
            if backend == AUTH:
                row.update({field: oauth[field] for field in ('code', 'verification_uri', 'user_code', 'expires_at')
                            if field in oauth})
            models.append(row)
        return models

    def config(self, value):
        action = value.get('action')
        fields = {'action', 'key'} if action == 'set_key' else (
            {'action', 'backend', 'enabled'} if action == 'set_agent_access' else {'action'})
        if set(value) != fields:
            raise ValueError('invalid_request')
        try:
            with self._config_lock:
                if action == 'login':
                    self.oauth().login()
                elif action == 'logout':
                    with self.service.mutex:
                        if self.active and self.active.backend == AUTH:
                            self.cancel(self.active.id)
                    self.oauth().logout()
                elif action == 'set_key':
                    if not xai_image.valid_key(value['key']):
                        raise ValueError('cloud_auth')
                    with self.service.mutex:
                        self.key = value['key']
                elif action == 'clear_key':
                    with self.service.mutex:
                        self.key = None
                elif action == 'set_agent_access':
                    backend, enabled = value['backend'], value['enabled']
                    if not isinstance(backend, str) or backend not in PROVIDERS or type(enabled) is not bool:
                        raise ValueError('invalid_request')
                    from ..monitoring import save
                    with self.service.mutex:
                        settings = self._agent_settings()
                        settings[backend] = enabled
                        save(self._agent_settings_path(), settings, durable=True)
                elif action != 'status':
                    raise ValueError('invalid_request')
        except Exception as error:
            code = self.error_code(error, 'grok_login_failed')
            raise FailureError(self.failed(code)) from None
        return dict(cloud_models=self.models())

    def references(self):
        return set(self.active.names) if self.active else set()

    @staticmethod
    def error_code(error, fallback='cloud_failed'):
        code = getattr(error, 'code', None)
        if code is None and isinstance(error, ValueError):
            code = str(error)
        return code if isinstance(code, str) and code in ERRORS else fallback

    def start(self, value, *, agent=None):
        service = self.service
        if set(value) - REQUEST_FIELDS:
            raise ValueError('invalid_request')
        backend = value.get('backend')
        if not isinstance(backend, str) or backend not in PROVIDERS:
            raise ValueError('invalid_request')
        _, max_images, resolutions = PROVIDERS[backend]
        prompt = value.get('prompt')
        if not isinstance(prompt, str) or not prompt.strip() or len(prompt) > self.prompt_limit:
            raise ValueError('invalid_prompt')
        aspect = value.get('aspect', '1:1')
        resolution = value.get('resolution', '1k')
        if aspect not in ASPECTS or resolution not in (resolutions or ('1k',)):
            raise ValueError('invalid_dimensions')
        names = value.get('images', [])
        if not isinstance(names, list) or any(not isinstance(name, str) or not self.page_upload.fullmatch(name)
                                              for name in names):
            raise ValueError('invalid_media')
        if len(names) > max_images:
            raise ValueError('too_many_images')
        purpose = value.get('purpose')
        if purpose is not None and (not isinstance(purpose, str) or purpose not in self.purposes):
            raise ValueError('invalid_request')
        record = service.work_record(value, self.purposes.get(purpose, 'generate'))
        with service.mutex:
            if service.closed:
                raise ValueError('closed')
            if self.active:
                raise ValueError('busy')
            if agent is not None:
                self.require_agent(backend)
            key = self.key if backend == KEY else None
            if backend == KEY and not key:
                raise ValueError('cloud_auth')
            if backend == AUTH and self.oauth().status()['state'] != 'ready':
                raise ValueError('grok_login_required')
            images = [Path(service.media_path(name)) for name in names]
            output = service.output_directory()
            job = Job(agent.id if agent is not None else secrets.token_urlsafe(24), backend, tuple(names))
            self.active = job
            thread = threading.Thread(target=self.run, name='freevideo-cloud-image', daemon=True,
                                      args=(job, key, prompt, images, aspect, resolution, record, output, agent))
            try:
                thread.start()
            except RuntimeError:
                self.active = None
                raise ValueError('cloud_failed') from None
            return dict(job=job.id)

    def status(self, key):
        if self.active and isinstance(key, str) and secrets.compare_digest(key.encode(), self.active.id.encode()):
            return deepcopy(self.active.state)
        return None

    def cancel(self, key):
        if self.status(key) is None:
            return None
        if self.active.state['phase'] == 'progress':
            self.active.stop.set()
            self.active.state = dict(phase='cancelled')
        return deepcopy(self.active.state)

    def close(self):
        self.key = None
        if self.active:
            self.cancel(self.active.id)
        if self._oauth is not None and hasattr(self._oauth, 'close'):
            self._oauth.close()

    @staticmethod
    def stage(picture, output):
        from PIL import Image
        if not isinstance(picture, bytes) or not 0 < len(picture) <= MAX_RESULT_BYTES:
            raise ValueError('cloud_bad_image')
        encoded = None
        try:
            with Image.open(io.BytesIO(picture), formats=('PNG', 'JPEG', 'WEBP')) as image:
                width, height = image.size
                if width * height > MAX_RESULT_PIXELS:
                    raise ValueError('cloud_bad_image')
                if getattr(image, 'is_animated', False):
                    raise ValueError('cloud_bad_image')
                image.load()
                suffix = '.jpg' if image.format == 'JPEG' else '.png'
                if image.format == 'WEBP':
                    encoded = io.BytesIO()
                    image.save(encoded, format='PNG')
        except (OSError, SyntaxError, Image.DecompressionBombError):
            raise ValueError('cloud_bad_image') from None
        with tempfile.NamedTemporaryFile(dir=output, prefix='.freevideo-cloud-', suffix='.partial',
                                         delete=False) as temporary:
            path = Path(temporary.name)
            try:
                temporary.write(encoded.getbuffer() if encoded else picture)
            except BaseException:
                temporary.close()
                path.unlink(missing_ok=True)
                raise
        return path, suffix, width, height

    def run(self, job, key, prompt, images, aspect, resolution, record, output, agent=None):
        service = self.service
        temp = None
        result = self.failed('cloud_failed')
        running_since = time.monotonic()
        try:
            if job.backend == AUTH:
                key = self.oauth().token(job.stop)
            if job.stop.is_set():
                return
            def before_submit():
                with service.mutex:
                    if job.stop.is_set():
                        raise ValueError('cancelled')
                    self.require_agent(job.backend)
                    if job.backend == KEY and key != self.key:
                        raise ValueError('cloud_auth')
                    agent.started()

            options = {'before_submit': before_submit} if agent is not None else {}
            picture = xai_image.generate(key, prompt, images, aspect, resolution, job.stop, **options)
            if job.stop.is_set():
                return
            temp, suffix, width, height = self.stage(picture, output)
            with service.trash_mutex:
                with service.mutex:
                    if job.stop.is_set():
                        return
                    target = Path(service.output_path(named=True, suffix=suffix))
                    file_ops.publish(temp, target)
                    service.note_model(target, job.backend)
                    service.note_record(target, record)
                    result = dict(phase='complete', file='freevideo-image/' + target.name, backend=job.backend,
                                  width=width, height=height, seconds=time.monotonic() - running_since)
                    job.state = result
                service.copy_to_output(target)
        except OSError as error:
            result = self.failed('disk_full' if ran_out(error) else 'output_unwritable')
        except Exception as error:
            code = self.error_code(error)
            if job.backend == AUTH:
                code = {'cloud_forbidden': 'grok_entitlement', 'cloud_auth': 'grok_login_required'}.get(code, code)
                if code == 'grok_login_required' and key:
                    try:
                        self.oauth().forget_access(key)
                    except (OSError, ValueError):
                        pass
            elif code == 'cloud_forbidden':
                code = 'cloud_auth'
            result = self.failed(code)
        finally:
            if temp is not None:
                try:
                    temp.unlink(missing_ok=True)
                except OSError:
                    pass
            try:
                with service.mutex:
                    if job.stop.is_set():
                        result = dict(phase='cancelled')
                    local_references = {name for names in service.uploads.values() for name in names}
                    try:
                        service.remove_uploads([name for name in job.names if name not in local_references])
                    finally:
                        service.remember(job.id, result)
                        self.active = None
            finally:
                if agent is not None:
                    agent.finished(result)
            job_record.image(job.id, result, started_at=job.started)
