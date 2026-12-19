"""Reuse Comfy's registered libraries and provision a separate engine environment.

Import/GET discovery is read-only. Only explicit inspect/install actions start
children. The existing installer owns content checks, consent, download recovery,
resource locks and readiness; this module does not run pip in ComfyUI.
"""
import asyncio
from collections import deque
from contextlib import nullcontext
import json
import os
from pathlib import Path
import secrets
import sys
import threading
import uuid

from . import windows_names
from .log_tail import tail as log_tail
from .long_paths import io_path, resolved, plain, plain_text, plain_errors
from .comfy_bridge import installation, installation_root, source_root
from .environments import ENVIRONMENTS
from .desktop_runtime import Runner, preflight_json
from .comfy_environment import isolated_environment
from .local_models import library_roots
from .monitoring import save
from .setup_progress import ProgressState


def discover_libraries(folder_paths, environ=None):
    env = os.environ if environ is None else environ
    from .launcher_settings import saved_model_libraries
    candidates = saved_model_libraries() + [str(folder_paths.models_dir)]
    # folder_paths already incorporates extra_model_paths.yaml, including paths
    # registered by other nodes. No second, subtly different YAML parser.
    for name in ('diffusion_models', 'unet', 'checkpoints', 'text_encoders', 'clip', 'vae'):
        try:
            candidates.extend(folder_paths.get_folder_paths(name))
        except KeyError:
            pass
    cache = env.get('HF_HUB_CACHE') or env.get('HUGGINGFACE_HUB_CACHE')
    if not cache and env.get('HF_HOME'):
        cache = str(Path(env['HF_HOME']) / 'hub')
    modelscope = env.get('MODELSCOPE_CACHE')
    if not cache or not modelscope:
        # Optional cache discovery must also work in portable/service Windows
        # environments without USERPROFILE. Evaluate defaults only if needed.
        try:
            home_cache = Path.home() / '.cache'
        except (OSError, RuntimeError):
            pass
        else:
            cache = cache or str(home_cache / 'huggingface/hub')
            modelscope = modelscope or str(home_cache / 'modelscope/hub')
    candidates.extend(value for value in (cache, modelscope) if value)
    existing = []
    for value in candidates:
        try:
            path = io_path(Path(value).expanduser())
            if path.is_dir():
                existing.append(plain(path))
        except (OSError, RuntimeError):
            pass
    # A folder registered under several model types is listed once; finding
    # more than 64 folders keeps the first 64 rather than failing setup.
    return library_roots(list(dict.fromkeys(existing)), keep_first=True)


# The calibration encodes this once and every variant reads it, so the
# comparison excludes text encoding and both halves see one input.
CALIBRATION_PROMPT = ('A neon-lit alley after heavy rain. The camera drifts forward past '
                      'reflected signage while distant thunder rolls and footsteps echo '
                      'on wet stone.')


def inspection_failed(value):
    """The first line of a failed inspection: what ran, how it ended and how much the child printed.

    Only integers, fixed words and an exception class name, so a report keeps it whole however the rest is cut."""
    code, failed = value.get('returncode'), value.get('failed_with')
    parts = [value.get('action') if value.get('action') in ('plan', 'setup') else 'other']
    if isinstance(code, int):
        # Windows reports a crash as a large unsigned code; its hex form is the one people search for
        parts.append('exit %d' % code + (' (0x%08X)' % code if 0xFFFF < code <= 0xFFFFFFFF else ''))
    else:
        parts.append('no exit code')
    parts.append('%d output lines' % int(value.get('lines') or 0))
    if type(value.get('winerror')) is int:
        parts.append('Windows error %d' % value['winerror'])
    # A cancelled run never gets here: only a complete or failed plan is read, so cancelling is not a failure to report.
    if failed in ('TimeoutExpired', 'TimeoutError'):
        parts.append('timed out')
    if isinstance(failed, str) and failed.isidentifier() and len(failed) <= 60:
        parts.append(failed)
    return 'Setup inspection failed (%s)' % ', '.join(parts)


class SetupRunner(Runner):
    token = ''

    def prepare(self, action, root, env, progress):
        if os.name == 'nt' and action in ('plan', 'setup'):
            from .curl_windows import ensure
            executable = ensure(root, env, progress=progress, cancelled=self.cancelled.is_set)
            env = dict(env, FREEVIDEO_CURL=executable)
            # The PowerShell bootstrap also needs curl before Python exists.
            env['PATH'] = str(Path(executable).parent) + os.pathsep + env.get('PATH', os.defpath)
        return env

    def command(self, root, arguments):
        if os.name == 'nt':
            return super().command(root, arguments)
        if sys.platform == 'darwin':
            if getattr(sys, 'frozen', False):
                return [sys.executable, '--managed', str(self.source), '--root', str(root), *arguments]
            return [sys.executable, '-B', '-X', 'utf8', '-m', 'freevideo_engine.managed',
                    '--root', str(root), *arguments]
        return ['/bin/bash', str(self.source / 'freevideo'), '--root', str(root), *arguments]

    def environment(self, root):
        from .hf_auth import environment
        return environment(self.token, isolated_environment(root, self.source))


class Events:
    """A closed browser must not block a worker or grow a queue indefinitely."""
    def __init__(self):
        self.lock = threading.Lock()
        self.rows = deque(maxlen=128)
        self.progress = ProgressState()

    def put(self, row):
        with self.lock:
            if row[0] == 'progress':
                self.progress.update(row[1])
            self.rows.append(row)

    def reset(self):
        with self.lock:
            self.rows.clear()
            self.progress = ProgressState()

    def snapshot(self):
        with self.lock:
            return self.progress.snapshot()

    def drain(self):
        with self.lock:
            rows = list(self.rows)
            self.rows.clear()
        return rows


def own_files(root, files):
    """./setup.sh keeps works, uploads and settings in <engine>/FreeVideo-files (in <engine>/ComfyUI when that version
    installed a ComfyUI): that folder is the engine's own."""
    from .installed_files import FOLDER
    root, files = io_path(root), io_path(files)
    if files == root / FOLDER:
        return True
    return files == root / 'ComfyUI' and (files / '.freevideo-comfy-source.json').is_file()


class Setup:
    @plain_errors
    def __init__(self, source, folder_paths, runner_factory=SetupRunner, *, comfy_h3_smoke=None):
        self.source = Path(plain(resolved(source)))
        self.folder_paths = folder_paths
        self.events = Events()
        self.logs = self.source / '.freevideo' / 'comfy-setup'
        self.runner = runner_factory(self.source, self.events, self.logs)
        self.state = {'status': 'idle'}
        self.plan = self.selection = None
        self.token = secrets.token_urlsafe(32)
        self._hub_models = {}
        self._hub_models_guard = threading.Lock()
        self._local_picker = threading.Lock()
        self._component_jobs = None
        self._component_delegate = None
        self.comfy_h3_smoke = comfy_h3_smoke
        from .download_settings import Probe
        self.download_probe = Probe()

    def hub_models(self, kind, queue_busy, release_idle):
        try:
            root, machine = installation(self.source)
        except (OSError, ValueError):
            return None
        if not (machine.get('gpu_uuid') or machine.get('device_identity')) or (kind == 'video' and machine.get('video_model') is False):
            return None
        with self._hub_models_guard:
            models = self._hub_models.get(kind)
            if models is None or models.root != root:
                if kind == 'video':
                    from .hf_video_models import VideoModels as Manager
                    options = {'comfy_smoke': self.comfy_h3_smoke}
                else:
                    from .hf_image_models import ImageModels as Manager
                    options = {'comfy_h3_smoke': self.comfy_h3_smoke}
                models = Manager(root, source=self.source, queue_busy=queue_busy,
                                 release_idle=release_idle, **options)
                self._hub_models[kind] = models
            return models

    def hub_model_status(self, kind, queue_busy, release_idle, *, local_available=False):
        models = self.hub_models(kind, queue_busy, release_idle)
        if models is not None:
            value = models.status()
            return self._hub_status(kind, value, local_available)
        return dict(available=False, local_available=False, families=[], active=None if kind == 'video' else {},
                    installed=[], task=None)

    def _hub_status(self, kind, value, local_available):
        result = dict(value, local_available=bool(local_available and value['available']), native_picker=os.name == 'nt')
        if kind == 'video':
            result['comfy_h3_available'] = result['local_available'] and self._comfy_h3_available()
            result['comfy_h3_hf_available'] = bool(value['available'] and self._comfy_h3_available())
        return result

    def _comfy_h3_available(self):
        return self.comfy_h3_smoke is not None and getattr(self.comfy_h3_smoke, 'available', lambda: True)()

    def hub_model_action(self, kind, name, value, queue_busy, release_idle, *, local_available=False):
        models = self.hub_models(kind, queue_busy, release_idle)
        if models is None:
            raise ValueError('Install the FreeVideo engine on a supported GPU first.')
        token = getattr(self.runner, 'token', '')
        if name == 'search':
            return dict(models=models.search(value.get('query'), token=token))
        if name == 'inspect':
            arguments = {'model': value.get('model'), 'component': value.get('component', 'dit')} if kind == 'image' else {}
            if kind == 'video' and value.get('preset'):
                arguments['preset'] = value['preset']
            return dict(candidate=models.inspect(value.get('reference'), token=token, **arguments))
        if name == 'local-pick':
            if not local_available:
                raise ValueError('Open FreeVideo directly on this computer to choose a local model.')
            chosen = self._pick_local_model(models, kind, value)
            if kind == 'video' and value.get('selection') == 'comfy_h3':
                return dict(video_models=self._hub_status(kind, models.status(), local_available), **(chosen or {}))
            return dict(candidate=chosen)
        if name == 'local-comfy-inspect':
            if kind != 'video' or not local_available or not self._comfy_h3_available():
                raise ValueError('Open FreeVideo directly on this computer to inspect a ComfyUI H3 model.')
            if self.runner.busy:
                raise ValueError('Wait for setup to finish before choosing another model.')
            return dict(candidate=models.inspect_comfy_h3(value.get('id'), value.get('preset')))
        if name in ('install', 'local-copy'):
            local = name == 'local-copy'
            if local and not local_available:
                raise ValueError('Open FreeVideo directly on this computer to copy a local model.')
            if self.runner.busy:
                raise ValueError('Wait for setup to finish before installing another model.')
            if value.get('accepted') is not True:
                raise ValueError('Confirm copying the local model first.' if local
                                 else 'Confirm the model download and license first.')
            component = {'model': value.get('model'), 'component': value.get('component')} if kind == 'image' else {}
            models.start(value.get('id'), token=token, local=local, **component)
        elif name == 'cancel':
            models.cancel()
        elif name == 'activate':
            if self.runner.busy:
                raise ValueError('Wait for setup to finish before switching models.')
            selection = {'model': value.get('model'), 'component': value.get('component', 'dit')} if kind == 'image' else {}
            models.activate(value.get('id'), **selection)
        elif name in ('verify', 'repair', 'remove'):
            if not local_available:
                raise ValueError('Open FreeVideo directly on this computer to manage installed models.')
            if name != 'verify' and value.get('accepted') is not True:
                raise ValueError('Confirm the model action first.')
            if self.runner.busy:
                raise ValueError('Wait for setup to finish before managing another model.')
            selection = {'model': value.get('model'), 'component': value.get('component', 'dit')} if kind == 'image' else {}
            if name == 'repair':
                selection['token'] = token
            getattr(models, name)(value.get('id'), **selection)
        else:
            raise ValueError('Unknown model action')
        status = models.status()
        return {kind + '_models': self._hub_status(kind, status, local_available)}

    def _pick_local_model(self, models, kind, value):
        from .local_model_picker import select

        if self.runner.busy:
            raise ValueError('Wait for setup to finish before choosing another model.')
        machine = models._machine()
        arguments = {}
        if kind == 'image':
            model = value.get('model')
            component = value.get('component', 'dit')
            picker_kind = models.local_picker_kind(model, component)
            arguments['model'] = model
            arguments['component'] = component
        else:
            picker_kind = value.get('selection')
            if picker_kind not in ('cache', 'source', 'comfy_h3'):
                raise ValueError('Choose a prepared cache, a VDN-H3 source folder, or ComfyUI H3 weights.')
            if picker_kind == 'comfy_h3' and not self._comfy_h3_available():
                raise ValueError('ComfyUI H3 imports need a compatible local ComfyUI generation queue.')
        if value.get('path'):
            from .model_component_jobs import approved_path
            selection = approved_path(value['path'], self.component_libraries(machine))
            if picker_kind == 'comfy_h3':
                return models.scan_comfy_h3(selection)
            return models.inspect_local(selection, **arguments)
        if os.name != 'nt':
            raise ValueError('Enter the path of a file or folder in a configured model library.')
        if not self._local_picker.acquire(blocking=False):
            raise ValueError('Close the other local model picker first.')
        try:
            selection = select(machine['python'], self.source, picker_kind)
            if selection is not None:
                if picker_kind == 'comfy_h3':
                    return models.scan_comfy_h3(selection)
                return models.inspect_local(selection, **arguments)
        finally:
            self._local_picker.release()

    def component_libraries(self, machine):
        from .launcher_settings import extra_model_directories
        return [*extra_model_directories(), *discover_libraries(self.folder_paths), machine.get('model_root')]

    def component_jobs(self, queue_busy, release_idle):
        from .model_component_jobs import ComponentJobs
        from .model_components import retained_use
        root, machine = installation(self.source)
        with self._hub_models_guard:
            if self._component_jobs is None or self._component_jobs.root != root:
                self._component_jobs = ComponentJobs(root, machine, source=self.source, queue_busy=queue_busy,
                                                     release_idle=release_idle,
                                                     retained=lambda identity: retained_use(self.folder_paths.get_output_directory(), identity))
            elif self._component_jobs.thread is None or not self._component_jobs.thread.is_alive():
                self._component_jobs.machine = machine
            return self._component_jobs

    def component_status(self, queue_busy, release_idle, local, managers=None):
        try:
            jobs = self.component_jobs(queue_busy, release_idle)
        except (OSError, ValueError):
            return dict(slots=[], job=None, local_available=False, native_picker=False)
        if managers is None:
            managers = {kind: self.hub_model_status(kind, queue_busy, release_idle, local_available=local)
                        for kind in ('video', 'image')}
        value = jobs.status(local=local, native_picker=local and os.name == 'nt', managers=managers)
        if self._component_delegate:
            kind, slot = self._component_delegate
            task = managers[kind].get('task')
            if task and task.get('phase') != 'idle':
                value['job'] = dict(task, slot=slot)
        return value

    def component_action(self, value, queue_busy, release_idle):
        jobs = self.component_jobs(queue_busy, release_idle)
        slot = jobs.slot(value.get('slot'))
        action = value.get('action')
        token = getattr(self.runner, 'token', '')
        if slot.manager:
            from .model_component_jobs import manager_versions, _known_default
            if action not in ('verify', 'activate', 'reset', 'remove', 'repair', 'cancel'):
                raise ValueError('Open this model’s import controls to add a version.')
            identity = value.get('version_id')
            if identity == 'builtin' or action == 'reset':
                default = _known_default(slot)
                manager = self.hub_model_status(slot.manager, queue_busy, release_idle, local_available=True)
                manager_versions(slot, default, {slot.manager: manager})
                if not default['installed']:
                    raise ValueError('The default model is unavailable.')
                identity = default['id']
            name = 'activate' if action == 'reset' else action
            self.hub_model_action(slot.manager, name, dict(id=identity, model=slot.model, component=slot.component,
                                                           accepted=value.get('accepted')), queue_busy, release_idle,
                                  local_available=True)
            self._component_delegate = (slot.manager, slot.id) if name != 'activate' else None
            return dict(model_components=self.component_status(queue_busy, release_idle, True))
        if action == 'inspect':
            return dict(candidate=jobs.inspect(slot, value, self.component_libraries(jobs.machine), token))
        if action == 'pick':
            from .local_model_picker import select
            if os.name != 'nt' or not slot.supported or slot.manager or slot.validate is None:
                raise ValueError('Enter the path of a file or folder in a configured model library.')
            modes = slot.local_selection
            kind = value.get('kind', 'file' if modes == ('file',) else 'directory')
            if kind not in modes:
                raise ValueError('Choose a selection type supported by this model.')
            if not self._local_picker.acquire(blocking=False):
                raise ValueError('Close the other local model picker first.')
            try:
                path = select(jobs.machine['python'], self.source, slot.file_picker if kind == 'file' else 'model-directory')
            finally:
                self._local_picker.release()
            if path:
                with jobs.mutex:
                    if len(jobs.picked) >= 24:
                        jobs.picked.clear()
                    jobs.picked.add((slot.id, path))
            return dict(path=path)
        if action in ('install', 'remove') and value.get('accepted') is not True:
            raise ValueError('Confirm the model action first.')
        if self.runner.busy and action != 'cancel':
            raise ValueError('Wait for setup to finish before changing another model.')
        self._component_delegate = None
        jobs.perform(slot, action, value, token)
        return dict(model_components=self.component_status(queue_busy, release_idle, True))

    @staticmethod
    def _package_status_access(value, local, image_status=None):
        if value is not None:
            value.update(local_available=local, native_picker=local and os.name == 'nt')
            task = (image_status or {}).get('task') or {}
            if task.get('operation') == 'set-shared-encoder':
                value['job'] = task
        return value

    def package_status(self, *, local, video_only=False, image_status=None):
        from .model_packages import status

        try:
            root, machine = installation(self.source)
            value = status(root, machine, video_only=video_only)
        except (OSError, ValueError):
            return None
        return self._package_status_access(value, local, image_status)

    def package_action(self, value, queue_busy, release_idle):
        from .model_packages import perform

        if self.runner.busy:
            raise ValueError('Wait for setup to finish before changing another model.')
        action = value.get('action')
        root, machine = installation(self.source)
        manager = None
        if action == 'set-shared-encoder':
            manager = self.hub_models('image', queue_busy, release_idle)
            if manager is None:
                raise ValueError('Install the FreeVideo image runtime before changing the shared encoder.')
        elif (action in ('activate', 'remove') or action == 'update' and value.get('bindings') is not None):
            if queue_busy():
                raise ValueError('Wait for the generation queue to finish.')
            release_idle()
        result = perform(root, value, machine, change_shared_encoder=manager.switch_shared_encoder if manager else None)
        with manager.mutex if manager else nullcontext():
            image_status = {'task': dict(manager.task)} if manager else None
        return dict(model_packages=self._package_status_access(result, True, image_status))

    def _release_idle_video_workers(self):
        from . import video_warm
        from .resident_process import OWNER
        video_warm.stop()
        self._stop_idle_prewarm()
        OWNER.release_idle('switch-video-model')

    def discovery(self, download_root=None):
        root = Path(self.selection['root']) if self.runner.busy and self.selection else installation_root(self.source)
        ready, detail, machine = False, '', None
        try:
            machine = installation(self.source)[1]
            ready = True
        except (OSError, ValueError) as error:
            detail = str(error)
        from .sampling_assets import total_bytes
        from .launcher_settings import extra_model_directories
        return dict(root=str(root), ready=ready, detail=detail,
                    libraries=discover_libraries(self.folder_paths), extra_libraries=extra_model_directories(), token=self.token,
                    environment='Managed FreeVideo environment; ComfyUI packages are kept',
                    restart_required=False, downloads=self.downloads(download_root or root),
                    resources=self.resource_settings(), resources_damaged=self.resources_damaged(),
                    sampling_cache_bytes=total_bytes(), video_model=self.video_model(machine))

    @staticmethod
    def video_model(machine):
        """The installed video model: its name and what it takes on disk — its base and checkpoint files, the text
        encoder it reads and the prepared cache generation runs from (each file once); None when there is none (an
        image-only installation) or the base and checkpoint cannot be read."""
        if not isinstance(machine, dict) or machine.get('video_model') is False:
            return None
        seen, total = set(), 0

        def count(path):
            nonlocal total
            for item in ([path] if path.is_file() else path.rglob('*')):
                if item.is_file():
                    st = item.stat()
                    if (st.st_dev, st.st_ino) not in seen:
                        seen.add((st.st_dev, st.st_ino))
                        total += st.st_size
        try:
            for key in ('base', 'checkpoint'):
                count(io_path(Path(machine[key])))
            if total <= 0:
                return None
            name = Path(machine['checkpoint']).name
        except (KeyError, OSError, TypeError, ValueError):
            return None
        # The encoder file and the prepared cache: counted when they can be read; the size above stands otherwise.
        extras = []
        if isinstance(machine.get('encoder'), str) and isinstance(machine.get('encoder_model_root'), str):
            # Where the engine reads it (encoder_prewarm's path, text_encoders/<encoder>), not a search for the name.
            from .encoder_prewarm import startup_files
            extras.append(lambda: [io_path(path) for path in startup_files(machine, None)])
        if isinstance(machine.get('cache'), str):
            extras.append(lambda: [io_path(Path(machine['cache']))])
        for paths in extras:
            try:
                for path in paths():
                    if path.exists():
                        count(path)
            except (OSError, TypeError, ValueError):
                pass
        return dict(bytes=total, name=name)


    @plain_errors
    def model_directories(self, value):
        if self.runner.busy:
            raise ValueError('Wait for setup to finish before saving model folders')
        from .launcher_settings import model_directory_store
        choices = model_directory_store().save_model_directories(value.get('extra_libraries'))
        missing = []
        for path in choices:
            try:
                exists = io_path(Path(path).expanduser()).is_dir()
            except (OSError, RuntimeError):
                exists = False
            if not exists:
                missing.append(path)
        self.plan = None
        self.state.pop('plan_id', None)
        self.state.pop('plan', None)
        return dict(saved=True, extra_libraries=choices, missing_libraries=missing)

    def resource_settings(self, value=None):
        from .resource_settings import read, write, setting
        root = installation_root(self.source)
        backend = 'mps' if sys.platform == 'darwin' else 'cuda'
        field, _, label = setting(backend)
        if value is None:
            return read(root, backend=backend)
        if field not in value:
            raise ValueError('Specify automatic (null) or ' + label + ' in GiB')
        return write(root, value[field], backend=backend)

    def resources_damaged(self):
        from .resource_settings import damaged
        return damaged(installation_root(self.source))

    def preview_style(self, value=None):
        from .preview_style import read, write
        root = installation_root(self.source)
        if value is None:
            return read(root)
        return write(root, value.get('style'))

    def output_settings(self, value=None):
        from .output_settings import available, read, write
        root = installation_root(self.source)
        if value is None:
            return dict(read(root), available=available())
        return dict(write(root, value.get('ten_bit'), value.get('image_copy')), available=available())

    def downloads(self, root=None):
        from .download_settings import read
        return dict(preferences=read(Path(root or installation_root(self.source))/'download-settings.json'),
                    probe=self.download_probe.snapshot(), hf_token_set=bool(getattr(self.runner, 'token', '')))

    def download_token(self, value):
        from .hf_auth import validate
        if self.runner.busy:
            raise ValueError('Stop setup before changing the token, then resume with retained downloads.')
        self.runner.token = validate(value.get('hf_token', ''))
        self.plan = None
        self.state.pop('plan_id', None)
        self.state.pop('plan', None)
        return dict(hf_token_set=bool(self.runner.token))

    def network_settings(self, value, *, probe=False):
        root=self.validate_root(value.get('root'))
        if self.runner.busy and self.selection and root!=Path(self.selection['root']):
            raise ValueError('Choose the active installation folder to switch its download')
        if probe:
            self.download_probe.start(root, getattr(self.runner, 'token', ''))
        else:
            self.download_probe.select(root,value.get('source'),proxy_mode=value.get('proxy_mode'))
        return self.downloads(root)

    def compatibility_settings(self, value, action):
        from .compatibility import Store, installed_identity, check_installation
        root = self.validate_root(value.get('root') or str(installation_root(self.source)))
        identity = installed_identity(root)
        store = Store(root)
        if action == 'compatibility-check':
            result = check_installation(root)
        elif action == 'compatibility-save':
            result = store.set(identity, value.get('level'), value.get('automatic'))
        elif action == 'compatibility-ack':
            result = store.acknowledge(identity, value.get('notice_id'))
        else:
            raise ValueError('Unknown compatibility action')
        return result

    @plain_errors
    def validate_root(self, value):
        if not isinstance(value, str) or not value.strip() or len(value) > 4096:
            raise ValueError('Choose an engine installation folder')
        windows_names.check(value)
        root = resolved(Path(value).expanduser())
        host = resolved(self.folder_paths.base_path)
        if root == Path(root.anchor) or root == host or (root in host.parents and not own_files(root, host)):
            raise ValueError('Use a dedicated FreeVideo folder, not the folder of your works or its parent')
        prefix = resolved(sys.prefix)
        # Refuse to pip into the interpreter that is running, and nothing more.
        # The earlier test asked whether the live interpreter lived anywhere
        # under `root/envs`, which is true of every working installation the
        # product builds: comfy_host puts ComfyUI in `root/envs/comfyui-<key>`
        # beside the engine's own env. So updating an installed FreeVideo from
        # inside its own ComfyUI was refused as "the active environment", with
        # nothing wrong and nothing to change. Only the engine's own
        # environment names are its install target; a ComfyUI sibling is not.
        engine_envs = {(root / 'envs' / name).resolve() for name in ENVIRONMENTS}
        if root == prefix or prefix in root.parents or prefix in engine_envs:
            raise ValueError('FreeVideo cannot install packages into the environment it is '
                             'running in. Run setup from the FreeVideo launcher instead of this panel.')
        selected = os.environ.get('FREEVIDEO_HOME')
        if selected and resolved(installation_root(self.source)) != root:
            raise ValueError('FREEVIDEO_HOME selects another installation. Change it before starting FreeVideo.')
        return Path(plain(root))

    @plain_errors
    def inspect(self, value):
        self.status()
        if self.runner.busy:
            raise ValueError('FreeVideo setup is already running')
        root = self.validate_root(value.get('root'))
        extra = value.get('extra_libraries', [])
        skipped = value.get('skip_libraries', [])
        if (not isinstance(extra, list) or not isinstance(value.get('copy', False), bool) or not isinstance(skipped, list)
                or any(not isinstance(path, str) for path in skipped)):
            raise ValueError('Invalid setup choices')
        # Folders the user chose are validated and kept first; folders found
        # automatically fill the remaining places. A folder the person chose to skip (it held too much to check) is
        # left out of this check only; nothing is saved.
        chosen = library_roots(extra, skip_missing=True)
        libraries = library_roots(chosen + discover_libraries(self.folder_paths), keep_first=True)
        if skipped:
            left_out = set(library_roots(skipped, skip_missing=True))
            libraries = [path for path in libraries if path not in left_out]
        io_path(self.logs).mkdir(parents=True, exist_ok=True)
        manifest = self.logs / ('libraries-' + uuid.uuid4().hex + '.json')
        # The plan worker adds the saved model folders itself, so the folders to skip travel in the manifest too; the
        # installation that follows this check runs with the same manifest.
        save(manifest, dict(version=1, roots=libraries, **({'skip': skipped} if skipped else {})))
        # A download that cannot resume (for example a Xet partial) starts again
        # instead of pausing every retry; the old partial is set aside.
        arguments = ['setup', '--reuse-models-manifest', str(manifest), '--allow-model-restart']
        if isinstance(value.get('sampling_caches'), bool):
            arguments.append('--sampling-caches' if value['sampling_caches'] else '--no-sampling-caches')
        if value.get('prepared_format') in ('int8', 'fp8'):
            arguments += ['--prepared-format', value['prepared_format']]
        if value.get('copy'):
            arguments.append('--copy-existing-models')
        if value.get('download_list'):
            arguments.append('--download-list')
        if value.get('only') in ('image', 'engine'):
            arguments += ['--only', value['only']]
            if value['only'] == 'image' and value.get('image_choice') in ('h3', 'qwen'):
                arguments += ['--image-choice', value['image_choice']]
        self.selection = dict(root=str(root), arguments=arguments)
        self.plan = None
        self.state = dict(status='running', action='plan', libraries=libraries)
        self.events.reset()
        self.runner.start('plan', root, [*arguments, '--plan', '--json'])
        return self.status()

    @plain_errors
    def bind(self, root):
        root = self.validate_root(root)
        installation(self.source, dict(os.environ, FREEVIDEO_HOME=str(root)))
        config = io_path(self.source) / 'comfyui.json'
        value = json.loads(config.read_text(encoding='utf-8')) if config.is_file() else {}
        value['installation'] = str(root)
        save(config, value)

    def install(self, value):
        self.status()
        if self.runner.busy or not self.plan or value.get('plan_id') != self.state.get('plan_id'):
            raise ValueError('Inspect this installation again before installing')
        if value.get('accept_licenses') is not True or self.plan.get('errors'):
            raise ValueError('Review the plan and accept its model/toolkit licenses first')
        # Inputs are held server-side; the browser cannot swap paths after consent.
        receipt = self.logs / ('approved-' + uuid.uuid4().hex + '.json')
        save(receipt, self.plan)
        selection = self.selection
        # Setup replaces engine packages. The resident worker keeps the ones it loaded after a video (on Windows
        # SageAttention's .pyd files cannot then be removed or replaced, and uv stops with "failed to rename file"),
        # so it is closed first, as the launcher stops its idle ComfyUI before setup and as calibrate does.
        released = self._release_workers()
        self.state = dict(status='running', action='setup', released=released)
        self.events.reset()
        self.plan = None  # Consent cannot be replayed, even if a worker fails.
        self.runner.start('setup', selection['root'], [*selection['arguments'], '--plain',
            '--yes', '--accept-model-license', '--approved-plan', str(receipt)])
        return self.status()

    def calibrate(self, value):
        """Start the placement sweep on the same worker the installer uses.

        It is a measurement, not a change: nothing it produces alters this
        installation's placement. It can run for hours, so it goes to the
        background runner and reports through the same status the panel already
        polls, and it refuses to start beside queued generation work rather
        than competing with it for the card.
        """
        if sys.platform == 'darwin':
            # The sweep measures NVIDIA cards; a Mac generates through its own backend and has nothing to measure here.
            raise ValueError('Needs an NVIDIA graphics card')
        state = self.status()
        # Order matters: a machine with no installation cannot calibrate no
        # matter how idle the worker is, and being told to wait for a task it
        # never started sends it looking for the wrong thing.
        root = installation_root(self.source)
        if not root or not Path(root).is_dir():
            raise ValueError('Install FreeVideo first. The placement test measures an '
                             'installed engine; it cannot run before setup finishes.')
        if self.runner.busy:
            # Name what is running. The panel shows its progress, and a user
            # who reads only this message otherwise has nothing to wait for.
            running = {'plan': 'the installation check', 'setup': 'the installation',
                       'calibrate': 'a placement test'}.get(
                           state.get('action'), state.get('action') or 'a setup task')
            raise ValueError('Wait for %s to finish; its progress is in this panel.' % running)
        repeats = value.get('repeats', 1)
        if type(repeats) is not int or not 1 <= repeats <= 4:
            raise ValueError('Repeats must be a whole number from 1 to 4')
        prompt = str(value.get('prompt') or CALIBRATION_PROMPT).strip()
        if not prompt:
            raise ValueError('Enter a prompt for the calibration to encode')
        run = self.logs / ('calibration-' + uuid.uuid4().hex)
        run.mkdir(parents=True, exist_ok=True)
        (run / 'prompt.txt').write_text(prompt, encoding='utf-8')
        arguments = ['calibrate', '--prompt-file', str(run / 'prompt.txt'),
                     '--out', str(run / 'report'), '--repeats', str(repeats)]
        # Hand the child a free card and a free lease, exactly as generation
        # does. The resident worker holds the lease while it works and the idle
        # prewarmer takes it between requests, and ComfyUI keeps its own models
        # resident: releasing only the first two left a 16 GiB RTX 5060 Ti with
        # ComfyUI's weights still on the card, and the text encoder died in
        # dequantize_int8_embedding with CUDA out of memory before any
        # measurement ran. The same prompt encodes in two and a half minutes on
        # a card that size when it is actually free. Best effort and in this
        # order: the workers exit first, so emptying the cache afterwards
        # returns what they held.
        released = self._release_workers()
        self.state = dict(status='running', action='calibrate', run=str(run),
                          released=released)
        self.events.reset()
        self.runner.start('calibrate', str(root), arguments)
        return self.status()

    def _release_workers(self):
        """Stop the idle prewarm and close the resident worker, best effort. Returns what was released, and the
        type of any error."""
        released = []
        for name, release in (('idle_prewarm', self._stop_idle_prewarm),
                              ('resident_worker', self._close_resident_worker)):
            try:
                release()
                released.append(name)
            except Exception as error:
                released.append('%s failed: %s' % (name, type(error).__name__))
        return released

    def _stop_idle_prewarm(self):
        from .background_compile import COMPILE
        from .encoder_prewarm import IDLE
        COMPILE.stop()
        IDLE.stop()

    def _close_resident_worker(self):
        from .resident_process import OWNER
        OWNER.close()

    @plain_errors
    def status(self):
        for kind, value in self.events.drain():
            if kind == 'started':
                self.state['log'] = value
            elif kind == 'progress':
                self.state['progress'] = value
            elif kind == 'log':
                self.state['tail'] = log_tail(self.state.get('tail', '') + value, 8192)
            elif kind == 'done':
                self.state.update({key: value[key] for key in ('status', 'action', 'error', 'wall_seconds', 'log')})
                if value['status'] == 'failed' and not value.get('error'):
                    # Older/bootstrap failures may not emit a structured error.
                    # Recover the complete retained output once, after exit.
                    try:
                        self.state['error'] = plain_text((io_path(value['log']) / 'launcher.log').read_text(encoding='utf-8', errors='replace'))
                    except OSError:
                        self.state['error'] = value.get('output') or self.state.get('tail', '')
                if value['action'] == 'plan' and value['status'] in ('complete', 'failed'):
                    try:
                        self.plan = preflight_json(value['output'])
                        self.state.update(plan=self.plan, plan_id=uuid.uuid4().hex)
                        if value['status'] == 'failed':
                            if (value.get('returncode') == 1 and not value.get('error') and not value.get('failed_with')
                                    and self.plan.get('errors')):
                                # The check ran to its end and listed what stands in the way of installing (it exits 1
                                # then): the page shows that list. The whole log is not an error to show or report.
                                self.state.update(status='complete', error=None)
                            else:
                                # A plan was printed, then the check failed anyway: say first how it ended.
                                self.state['error'] = inspection_failed(value) + '\n' + (self.state.get('error') or '')
                    except ValueError:
                        self.state.update(status='failed', error=inspection_failed(value) + '\n' +
                                          (self.state.get('error') or value.get('output', '')))
                elif value['action'] == 'setup' and value['status'] == 'complete':
                    try:
                        self.bind(value['root'])
                        self.state['ready'] = True
                    except (OSError, ValueError) as error:
                        self.state.update(status='failed', error=plain_text(error))
        return dict(self.state, **self.events.snapshot(), busy=self.runner.busy)


def register():
    from aiohttp import web
    from . import host
    folder_paths = host.folders()
    from .steward import STEWARD
    from .tasks.activity import ACTIVITY
    from .agent import access
    from .agent.jobs import JobError
    server = host.server()
    if server is None or getattr(server, '_freevideo_setup', None) is not None:
        return
    from .comfy_h3_smoke import smoke_runner
    setup = Setup(source_root(), folder_paths, comfy_h3_smoke=smoke_runner(server))
    server._freevideo_setup = setup

    def queue_busy():
        from . import comfy_chain
        picture = getattr(server, '_freevideo_image_gen', None)
        return bool(ACTIVITY.busy('video', 'image')
                    or (picture is not None and (picture.busy() or picture.pending))
                    or (comfy_chain.RUNNER is not None and comfy_chain.RUNNER.active_ids()))

    def release_idle():
        from .image_gen.service import release_idle_worker
        setup._release_idle_video_workers()
        release_idle_worker(server)

    def component_busy():
        if queue_busy() or ACTIVITY.busy('vlm', 'audio', 'encode', yielding=True):
            return True
        jobs = getattr(server, '_freevideo_agent', None)
        if jobs is not None:
            with jobs.lock:
                return any(row.get('status') in ('queued', 'running', 'cancelling') for row in jobs.jobs.values())
        return False

    def release_components():
        release_idle()
        vlm = getattr(server, '_freevideo_prompt_vlm', None)
        if vlm is not None:
            vlm.stop_prestart('switch-model')

    def local_model_access(request):
        try:
            access.check(request, local=True)
        except JobError:
            return False
        return True

    @server.routes.get('/freevideo/setup')
    async def info(request):
        try:
            local = local_model_access(request)
            view, root_query = request.query.get('view'), request.query.get('root')

            def snapshot():
                if view == 'video-packages':
                    manager = setup.hub_models('video', queue_busy, release_idle)
                    video = manager.status(active_only=True)['active'] if manager is not None else None
                    return dict(video_models=dict(active=video),
                                model_packages=setup.package_status(local=local, video_only=True))
                root = setup.validate_root(root_query) if root_query else None
                video = setup.hub_model_status('video', queue_busy, release_idle, local_available=local)
                image = setup.hub_model_status('image', queue_busy, release_idle, local_available=local)
                managers = dict(video=video, image=image)
                return dict(discovery=setup.discovery(root), task=setup.status(), video_models=video, image_models=image,
                            model_components=setup.component_status(component_busy, release_components, local, managers),
                            model_packages=setup.package_status(local=local, image_status=image))

            return web.json_response(await asyncio.to_thread(snapshot))
        except (OSError, ValueError) as error:
            return web.json_response({'error': str(error)}, status=400)

    @server.routes.post('/freevideo/setup/{action}')
    async def action(request):
        # Same-origin clients must first read the per-process token. Blind
        # cross-site forms cannot trigger filesystem changes or installations.
        if not secrets.compare_digest(request.headers.get('X-FreeVideo-Setup', ''), setup.token):
            return web.json_response({'error': 'Reload the setup panel'}, status=403)
        try:
            value = await request.json()
            if not isinstance(value, dict):
                raise ValueError('Invalid setup request')
            name = request.match_info['action']
            if name == 'model-component':
                if not local_model_access(request):
                    return web.json_response({'error': 'Open FreeVideo directly on this computer to manage models.'}, status=403)
                result = await asyncio.to_thread(setup.component_action, value, component_busy, release_components)
            elif name == 'model-package':
                if not local_model_access(request):
                    return web.json_response({'error': 'Open FreeVideo directly on this computer to manage models.'}, status=403)
                result = await asyncio.to_thread(setup.package_action, value, component_busy, release_components)
            elif name.startswith(('video-model-', 'image-model-')):
                kind, _, action = name.partition('-model-')
                local = local_model_access(request)
                if action in ('local-pick', 'local-copy', 'local-comfy-inspect') and not local:
                    return web.json_response({'error': 'Open FreeVideo directly on this computer to import local models.'}, status=403)
                result = await asyncio.to_thread(setup.hub_model_action, kind, action, value, queue_busy, release_idle,
                                                 local_available=local)
            elif name == 'inspect':
                result = setup.inspect(value)
            elif name == 'model-directories':
                result = setup.model_directories(value)
            elif name in ('network-probe','network-source'):
                result = setup.network_settings(value,probe=name=='network-probe')
            elif name == 'network-token':
                result = setup.download_token(value)
            elif name == 'resources':
                result = setup.resource_settings(value)
            elif name == 'preview-style':
                result = setup.preview_style(value)
            elif name == 'output-settings':
                result = setup.output_settings(value)
            elif name == 'calibrate':
                if STEWARD.video_busy(server):
                    raise ValueError('Finish or cancel queued requests before calibrating')
                result = setup.calibrate(value)
            elif name in ('compatibility-check', 'compatibility-save', 'compatibility-ack'):
                result = setup.compatibility_settings(value, name)
            elif name == 'install':
                if STEWARD.video_busy(server):
                    raise ValueError('Finish or cancel queued requests before installing')
                result = setup.install(value)
            elif name == 'use':
                if setup.runner.busy:
                    raise ValueError('Wait for setup to finish')
                setup.bind(value.get('root', ''))
                result = setup.discovery()
            elif name == 'cancel':
                setup.runner.cancel()
                result = setup.status()
            else:
                raise ValueError('Unknown setup action')
            return web.json_response(result)
        except (OSError, ValueError, RuntimeError) as error:
            return web.json_response({'error': str(error)}, status=400)
