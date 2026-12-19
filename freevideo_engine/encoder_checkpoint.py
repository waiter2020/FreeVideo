"""Read-only native encoder weights without Windows whole-file COW commit."""
import json
import math
import mmap
import os
from pathlib import Path
import stat
import struct
import sys
import warnings
import weakref


PACKAGE = Path(__file__).resolve().parent
ACTIVE_ENCODER = object()
BUILTIN_ENCODER = 'builtin'


def configured_component(machine, identity=ACTIVE_ENCODER):
    """Resolve the managed H3 encoder shared by pictures and video."""
    if identity in (None, '', BUILTIN_ENCODER) or identity is ACTIVE_ENCODER and not machine.get('root'):
        return None
    from .image_components import shared_encoder
    if identity is ACTIVE_ENCODER:
        return shared_encoder(machine)
    selected = shared_encoder(machine, identity=identity)
    if selected is None:
        raise ValueError('The selected H3 text encoder is unavailable. Select an installed encoder in Settings.')
    return selected


def configured_encoder_file(machine, identity=ACTIVE_ENCODER):
    selected = configured_component(machine, identity)
    if selected is not None:
        return Path(selected['path'])
    return Path(machine['encoder_model_root']) / 'text_encoders' / machine['encoder']


def encoder_options(machine, identity=ACTIVE_ENCODER):
    selected = configured_component(machine, identity)
    return dict(encoder=machine.get('encoder'), comfy_root=machine.get('comfy_root'),
                model_paths=machine.get('model_paths'), encoder_component=selected['id'] if selected else BUILTIN_ENCODER)


def encoder_resident_key(path, comfy_root):
    from .adaln_assets import digest
    from .long_paths import io_path, plain
    from .storage import fingerprint
    path = io_path(Path(path)).resolve()
    checkpoint = dict(path=plain(path), stamp=fingerprint(path))
    from . import text_encoder
    return digest(dict(file=checkpoint, library='text_encoder-%s' % text_encoder.VERSION, type='MINIMAX'))


def resolve_request_encoder(folder_paths, name, component_id=None):
    if component_id in (None, '', BUILTIN_ENCODER):
        return resolve_encoder(folder_paths, name)
    from .long_paths import io_path
    from .paths import data_root
    machine = json.loads(io_path(data_root() / 'machine.json').read_text(encoding='utf-8'))
    selected = configured_component(machine, component_id)
    path = io_path(Path(selected['path']))
    return str(path), dict(state='read_only_mmap' if sys.platform == 'win32' else 'native_mmap',
                           bytes=path.stat().st_size, component_id=selected['id'],
                           component_label=selected['label'], component_sha256=selected['sha256'])


def resolve_encoder(folder_paths, name):
    files = json.loads((PACKAGE / 'model_files.json').read_text(encoding='utf-8'))
    expected = next((row['bytes'] for row in files if row['file'] == 'text_encoders/' + name), None)
    path = None
    copies = {}
    if expected is not None:
        folders = folder_paths.get_folder_paths('text_encoders')
        models_dir = getattr(folder_paths, 'models_dir', None)
        if models_dir is not None:
            models_dir = os.path.normcase(os.path.realpath(models_dir))
            freevideo, bundled = [], []
            # FreeVideo paths stay preferred after a resident worker registers them.
            for folder in folders:
                resolved = os.path.normcase(os.path.realpath(folder))
                try:
                    in_models = os.path.commonpath([models_dir, resolved]) == models_dir
                except ValueError:
                    in_models = False  # Different Windows drives cannot share a model root.
                (bundled if in_models else freevideo).append(folder)
            folders = freevideo + bundled
        for folder in folders:
            candidate = os.path.realpath(os.path.join(folder, name))
            if candidate in copies:
                continue
            try:
                info = Path(candidate).stat()
            except OSError:
                continue
            if not stat.S_ISREG(info.st_mode):
                continue
            copies[candidate] = info.st_size
            if path is None and info.st_size == expected:
                path = candidate
    if path is None:
        path = folder_paths.get_full_path_or_raise('text_encoders', name)
    checkpoint = dict(state='read_only_mmap' if sys.platform == 'win32' else 'native_mmap',
                      bytes=Path(path).stat().st_size)
    if expected is not None:
        checkpoint.update(expected_bytes=expected, tested_size=checkpoint['bytes'] == expected)
        selected = os.path.realpath(path)
        mismatched = sum(size != expected for candidate, size in copies.items() if candidate != selected)
        if mismatched:
            checkpoint['mismatched_copies'] = mismatched
    return path, checkpoint


def preflight_encoder(root, name, model_paths=None, *, encoder_component=None):
    """Resolve the checkpoint from the worker's path file without importing its tensor runtime."""
    from .encoder_paths import folders_for
    try:
        return resolve_request_encoder(folders_for(root, model_paths), name, encoder_component)
    except FileNotFoundError as error:
        raise FileNotFoundError(
            "ENCODER_MODEL_MISSING: Model in folder 'text_encoders' with filename '%s' not found. "
            'Please repair the installation. 请修复安装。' % name) from error


def safetensors_dtypes():
    """Tensor dtypes of the public safetensors format (https://github.com/huggingface/safetensors), by header name."""
    import torch
    table = {'F64': 'float64', 'F32': 'float32', 'F16': 'float16', 'BF16': 'bfloat16', 'I64': 'int64',
             'I32': 'int32', 'I16': 'int16', 'I8': 'int8', 'U8': 'uint8', 'BOOL': 'bool',
             'F8_E4M3': 'float8_e4m3fn', 'F8_E5M2': 'float8_e5m2'}
    return {name: getattr(torch, attr) for name, attr in table.items() if hasattr(torch, attr)}


def read_only_state_dict(path, dtypes=None):
    """Only for immutable inference weights; tensors retain their mapping.

    safetensors' Torch mmap path briefly owns two whole-file copy-on-write
    mappings. Windows charges commit for both before any tensor is accessed.
    A read-only map needs no private backing for untouched checkpoint pages.
    In-place weight edits must operate on a clone, as with Comfy's native
    read-only model loader. No quantization or dtype conversion happens here.
    """
    import torch
    if dtypes is None:
        dtypes = safetensors_dtypes()

    def unique(pairs):
        value = {}
        for key, item in pairs:
            if key in value:
                raise ValueError('Duplicate safetensors header key')
            value[key] = item
        return value

    with open(path, 'rb') as stream:
        size = os.fstat(stream.fileno()).st_size
        prefix = stream.read(8)
        if len(prefix) != 8:
            raise ValueError('Incomplete safetensors header')
        header_size = struct.unpack('<Q', prefix)[0]
        if not 2 <= header_size <= min(100_000_000, size - 8):
            raise ValueError('Invalid safetensors header size')
        header = json.loads(stream.read(header_size), object_pairs_hook=unique)
        if not isinstance(header, dict):
            raise ValueError('Invalid safetensors header')
        metadata = header.pop('__metadata__', {})
        if not isinstance(metadata, dict) or any(not isinstance(k, str) or not isinstance(v, str)
                                                 for k, v in metadata.items()):
            raise ValueError('Invalid safetensors metadata')
        base = 8 + header_size
        specs = []
        for name, info in header.items():
            if not isinstance(info, dict):
                raise ValueError('Invalid safetensors tensor specification')
            dtype_name = info.get('dtype')
            dtype = dtypes.get(dtype_name) if isinstance(dtype_name, str) else None
            shape, offsets = info.get('shape'), info.get('data_offsets')
            if dtype is None or not isinstance(shape, list) or any(type(n) is not int or n < 0 for n in shape):
                raise ValueError('Invalid or unsupported safetensors tensor dtype/shape')
            if not isinstance(offsets, list) or len(offsets) != 2 or any(type(n) is not int for n in offsets):
                raise ValueError('Invalid safetensors tensor offsets')
            begin, end = offsets
            count = math.prod(shape)
            if not 0 <= begin <= end <= size - base or count * dtype.itemsize != end - begin:
                raise ValueError('Safetensors tensor shape/offsets do not match its bytes')
            specs.append((begin, end, name, dtype, shape, count))
        # Include empty tensors, reject overlaps, holes and trailing data before
        # exposing any tensor to the native model constructor.
        cursor = 0
        for begin, end, *_ in sorted(specs):
            if begin != cursor:
                raise ValueError('Non-contiguous or overlapping safetensors data')
            cursor = end
        if cursor != size - base or sys.byteorder != 'little':
            raise ValueError('Invalid safetensors data length or unsupported byte order')
        mapping = mmap.mmap(stream.fileno(), 0, access=mmap.ACCESS_READ)
    state = {}
    try:
        with warnings.catch_warnings():
            warnings.filterwarnings('ignore', message='The given buffer is not writable')
            for begin, end, name, dtype, shape, count in specs:
                state[name] = (torch.frombuffer(mapping, dtype=dtype, count=count, offset=base+begin).reshape(shape)
                               if count else torch.empty(shape, dtype=dtype))
    except BaseException:
        state.clear()
        mapping.close()
        raise
    # frombuffer retains the buffer owner, including across Parameter/views.
    if not state or not any(spec[-1] for spec in specs):
        mapping.close()
        return state, metadata
    # Hand back the mapping so a caller that has finished with the weights can
    # advise its pages away. fadvise cannot: it only drops pages no process
    # maps, and these are mapped for as long as a tensor points into them --
    # advising a consumed 14.61 GiB checkpoint moved the resident total by
    # 0.00 GiB at three GPU budgets. madvise on the mapping itself does drop
    # them, and a read-only immutable file refaults correctly.
    MAPPINGS.setdefault(os.path.realpath(path), []).append(weakref.ref(mapping))
    begin, _, name, _, _, _ = next(spec for spec in specs if spec[-1])
    address = state[name].data_ptr() - (base + begin)
    READ_ONLY_RANGES.append((weakref.ref(mapping), address, address + len(mapping)))
    return state, metadata


# Read-only checkpoint mappings by path, so their pages can be released after
# their weights have been transferred. Weak references only: the tensors own
# the mapping and the last of them must still be what closes it. A strong
# reference here kept every checkpoint mapped for the life of the process.
MAPPINGS = {}
READ_ONLY_RANGES = []


def owns_readonly_tensor(tensor):
    """Recognize mapped weights after native Parameter, view or quantized wraps.

    Pointer ranges, not Python tensor attributes, survive those wrappers. The
    weak mmap owner prevents recycled addresses being mistaken for old weights.
    """
    if getattr(getattr(tensor, 'device', None), 'type', None) != 'cpu':
        return False
    try:
        start, size = tensor.data_ptr(), tensor.nbytes
    except (AttributeError, RuntimeError, TypeError):
        return False
    if type(start) is not int or type(size) is not int or size <= 0:
        return False
    found = False
    for item in list(READ_ONLY_RANGES):
        reference, begin, end = item
        mapping = reference()
        if mapping is None or mapping.closed:
            READ_ONLY_RANGES.remove(item)
        elif begin <= start and start + size <= end:
            found = True
    return found


def release_mapped_pages(paths):
    """Advise away the pages of checkpoints already transferred elsewhere.

    Read-only immutable weights, so a dropped page refaults from the file. The
    mapping stays open because tensors still point into it; only the resident
    pages go. Returns what it advised, or None when mapping advice is unavailable
    (including Windows) or there are no live mappings to advise.
    """
    if not hasattr(mmap.mmap, 'madvise') or not hasattr(mmap, 'MADV_DONTNEED'):
        return None
    advised, errors = 0, []
    for item in paths or ():
        live = MAPPINGS.get(os.path.realpath(item), [])
        for reference in list(live):
            mapping = reference()
            if mapping is None:
                live.remove(reference)      # its tensors are gone; so is it
                continue
            try:
                mapping.madvise(mmap.MADV_DONTNEED)
                advised += len(mapping)
            except ValueError:
                # Closed, so its pages are already gone with it. A weak
                # reference stays alive while something else still holds the
                # closed object, so drop the entry rather than report it.
                live.remove(reference)
            except OSError as error:
                errors.append('%s: %s' % (os.path.basename(item), error))
    return dict(advised_bytes=advised, errors=errors) if advised or errors else None
