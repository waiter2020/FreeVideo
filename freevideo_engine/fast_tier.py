"""Two- and four-step pi-H3 DWD adapters on FreeVideo's installed INT8 weights.

The adapter's pixel head draws the final frames and the audio VAE decodes the sound.
Online LoRA applies the adapter's low-rank factors. The output heads, modulation and
the last four blocks' replacement matrices are changed only in the running engine.

The adapters were trained on plain H3. This integration applies them to FreeVideo's
VDN-derived base.

This module imports no Torch unless it runs as the adapter-preparation child.
"""
import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
import sys

from .long_paths import io_path

FOLDER = 'pi-h3'
CONSTANTS = 'pi_h3_adaln_constants.safetensors'
CONSTANTS_FILE = (19435680, '7949a370323b2a15e13f2e9160cfb1325207cde21b2629643f390be3e32f690b')
SNAPSHOT_ENV = 'FREEVIDEO_FAST_PACKAGE_SNAPSHOT'


def _grid(steps, maximum):
    # The author uses evenly spaced points with a last interval 0.6 times their size.
    interval = maximum / (steps - 1 + .6)
    return tuple(maximum - index * interval for index in range(steps)) + (0.,)


_MODES = {
    'fast2': dict(steps=2, raw_grid=_grid(2, .93), adapter='pi_h3_2step_dwd_adapter_int8_convrot.safetensors',
                  adapter_bytes=2192176240, adapter_sha256='ef98527409eee4eaec8183265f4ee22d265680524237fae7149dbc203e11e739'),
    'fast4': dict(steps=4, raw_grid=_grid(4, .96), adapter='pi_h3_4step_dwd_adapter_int8_convrot.safetensors',
                  adapter_bytes=2192176240, adapter_sha256='a2fa1caae2cd4a12f85cc3eccd2a360fe9dabf430623d47deca619605e96ee6d'),
}
MODES = tuple(_MODES)
RAW_GRID = _MODES['fast2']['raw_grid']
STEPS = _MODES['fast2']['steps']
# What the first Fast request adds to the page's estimate while the adapter's online LoRA folder is not built yet: it
# reads and writes about 390 MB of low-rank factors and hashes them (180 s measured on a heavily loaded host, about
# 10-20 s estimated on an idle one).
SETUP_SECONDS = 20


def setup_owed(cache, mode='fast2'):
    """Whether the first Fast request still builds the adapter's online LoRA folder beside this prepared cache.

    Reads only, without torch: a `vdn-online-lora-*` folder whose manifest names this adapter alone, the same source
    manifest and the same preparation code (lora_online_cache.prepare's identity) is reused, so nothing is owed.
    Anything unreadable counts as owed.
    """
    from .media_request import digest
    if not cache:
        return True
    try:
        cache = Path(cache)
        here = Path(__file__)
        wanted = dict(source_manifest_sha256=digest(io_path(cache / 'manifest.json')),
                      implementation_sha256=digest(here.with_name('lora_online_cache.py')),
                      index_sha256=digest(here.with_name('lora_cache.py')),
                      names_sha256=digest(here.with_name('lora_names.py')))
        for marker in sorted(io_path(cache.parent).glob('vdn-online-lora-*/manifest.json')):
            try:
                identity = json.loads(marker.read_text(encoding='utf-8'))['lora_identity']
                if (all(identity.get(k) == v for k, v in wanted.items())
                        and [row.get('sha256') for row in identity['adapters']] == [mode_spec(mode)['adapter_sha256']]):
                    return False
            except (OSError, ValueError, TypeError, KeyError, AttributeError):
                continue
    except (OSError, ValueError, TypeError):
        return True
    return True


def mode_spec(mode):
    try:
        return _MODES[mode]
    except (KeyError, TypeError):
        raise ValueError('Fast mode must be one of ' + ', '.join(MODES)) from None


def unsupported(*, mac=False, gpu_name=None, vendor=None, cuda_missing=False, precision=None):
    """Reason a known setup cannot execute a pi-H3 mode."""
    if mac:
        return 'mac'
    name = str(gpu_name or '').casefold()
    if ((vendor is not None and str(vendor).casefold() != 'nvidia') or cuda_missing
            or any(word in name for word in ('amd', 'radeon', 'instinct'))):
        return 'gpu'
    if precision is not None and not str(precision).startswith('int8'):
        return 'engine'
    return None


def setup_reason(machine=None, mode='fast2'):
    """Use saved setup facts when available, including on installations without a capability grid."""
    machine = machine or {}
    hardware = machine.get('hardware')
    hardware = hardware if isinstance(hardware, dict) else {}
    if sys.platform == 'darwin' or machine.get('device_backend') == 'mps':
        if mode != 'fast2':
            return 'mac'
        if machine.get('video_model') is False or not str(machine.get('prepared_format', 'int8')).startswith('int8'):
            return 'engine'
        if hardware.get('ram_total') and hardware['ram_total'] < 16 * 2**30:
            return 'memory'
        return None
    capability = hardware.get('capability')
    old_cuda = (isinstance(capability, (tuple, list)) and len(capability) == 2
                and all(type(part) is int for part in capability) and tuple(capability) < (8, 0))
    return unsupported(gpu_name=hardware.get('gpu_name') or machine.get('gpu_name'), vendor=machine.get('gpu_vendor'),
                       cuda_missing=old_cuda or ('cuda_version' in hardware and hardware['cuda_version'] in (None, '', 'None')),
                       precision='' if machine.get('video_model') is False else machine.get('prepared_format'))


def validate_setup(reason):
    if reason == 'mac':
        raise ValueError('Only the two-step pi-H3 mode is available on Mac')
    if reason == 'memory':
        raise ValueError('The fastest mode needs at least 16 GB of unified memory')
    if reason == 'gpu':
        raise ValueError('pi-H3 needs an NVIDIA CUDA GPU')
    if reason == 'engine':
        raise ValueError('The fastest mode needs the int8 model')


def files(model_root, mode='fast2', *, engine_root=None, package_id=None):
    """Return the selected, verified runtime files by their basenames."""
    from .model_packages import fast_files
    return fast_files(model_root, mode, engine_root=engine_root, package_id=package_id)


def component_hashes(model_root, mode, *, engine_root=None, package_id=None):
    from .model_packages import fast_hashes
    return fast_hashes(model_root, mode, engine_root=engine_root, package_id=package_id)


def checked_package_id(value):
    if value is None or value == '':
        return None
    from .model_packages import valid_package_id
    if not valid_package_id(value):
        raise ValueError('Choose a valid pi-H3 model package.')
    return value


def resolve(model_root, mode, *, engine_root=None, package_id=None, repair_receipts=True):
    from .model_packages import resolve_fast
    return resolve_fast(model_root, mode, engine_root=engine_root, package_id=checked_package_id(package_id),
                        repair_receipts=repair_receipts)


def snapshot(opened):
    """Identity passed from the cache lookup to the executor that reads the weights."""
    identity = {name: opened[name] for name in ('package_id', 'bindings', 'adapter_sha256', 'constants_sha256')}
    return sha256(json.dumps(identity, sort_keys=True, separators=(',', ':')).encode()).hexdigest()


def check_snapshot(opened, expected):
    if expected is not None and snapshot(opened) != expected:
        raise ValueError('The pi-H3 package changed while this video was starting. Submit it again.')


def installed_package(mode, package_id=None):
    from .paths import data_root, installed_model_root
    engine_root = data_root()
    if not io_path(engine_root / 'machine.json').is_file():
        engine_root = None
    return resolve(installed_model_root(), mode, engine_root=engine_root, package_id=package_id)


def recheck(spec):
    check_snapshot(installed_package(spec['mode'], spec['package_id']), spec['snapshot'])


def request(args, *, original_audio=False):
    """Check a generate command at its entry and set its steps; None without --fast-mode."""
    mode = getattr(args, 'fast_mode', None)
    package = checked_package_id(getattr(args, 'video_package', None))
    if mode is None and not package:
        return None
    if package and not mode:
        raise ValueError('A video package needs --fast-mode.')
    if sys.platform == 'darwin':
        validate_setup(setup_reason(mode=mode))
    spec = mode_spec(mode)
    upscale_factor = getattr(args, 'upscale_factor', None)
    sampling = bridge_steps(mode,
        preview=getattr(args, 'preview', False), refine_from=getattr(args, 'refine_from', None),
        continue_from=getattr(args, 'continue_from', None) or getattr(args, 'continue_anchor', None),
        upscale_from=getattr(args, 'upscale_from', None), original_audio=original_audio,
        redo_sound=getattr(args, 'redo_sound', None), step_cache=getattr(args, 'step_cache', None),
        region_edit=getattr(args, 'region_edit', None),
        upscale_factor=2 if upscale_factor is None else upscale_factor)
    selected = installed_package(mode, package)
    check_snapshot(selected, os.environ.get(SNAPSHOT_ENV))
    paths = selected['paths']
    args.two_pass, args.base_steps, args.refine_steps = sampling
    return dict(spec, mode=mode, adapter=str(paths[spec['adapter']]), constants=str(paths[CONSTANTS]),
                adapter_sha256=selected['adapter_sha256'], adapter_bytes=paths[spec['adapter']].stat().st_size,
                constants_sha256=selected['constants_sha256'], package_id=selected['package_id'],
                bindings=selected['bindings'], snapshot=snapshot(selected))


def bridge_steps(mode, *, preview=False, refine_from=None, continue_from=None, upscale_from=None, step_cache=None,
                 upscale_factor=2, parts=1, original_audio=False, redo_sound=False, region_edit=None):
    """(two_pass, base_steps, refine_steps) of a queued request, refused before anything is loaded."""
    spec = mode_spec(mode)
    for value, label in ((preview, 'a preview'), (refine_from, 'finishing a preview'),
                         (continue_from, 'a continued part'), (upscale_from, 'an upscale'),
                         (original_audio, 'the original sound of a video'), (redo_sound, 'redoing the sound'),
                         (step_cache not in (None, '', False, 'none'), 'a step cache'), (upscale_factor != 2, 'another upscale factor'),
                         (region_edit, 'redrawing an area'), (parts > 1, 'a video made in parts')):
        if value:
            raise ValueError('The fastest mode cannot be used with ' + label)
    return False, spec['steps'], 3


def adapter_row(spec):
    """The adapter as the first row of the online LoRA request."""
    return dict(path=spec['adapter'], sha256=spec['adapter_sha256'], bytes=spec['adapter_bytes'],
                strength=1., alpha=None, only_factors=True)


def factor_patches(row, targets):
    """The adapter's low-rank pairs. Its whole tensors are applied by fast_tier_runtime.

    The INT8 file names its layers the original way (blocks.N.mlp.fc1, ...); the shared
    LoRA name rules map them and swap fc1's [gate; value] halves, as for any such LoRA.
    """
    from .lora_names import _targets, resolve_target
    from .tensor_io import open_tensors
    suffix = '.lora_A.weight'
    result = []
    with open_tensors(row['path']) as source:
        for key in source.keys():
            if not key.endswith(suffix):
                continue
            other = key[:-len(suffix)] + '.lora_B.weight'
            ((name, split, swap),) = _targets(key[:-len(suffix)])
            target = resolve_target(name, targets)
            a, b = source.get_slice(key).get_shape(), source.get_slice(other).get_shape()
            if target not in targets or targets[target]['shape'] != [b[0], a[1]] or a[0] != b[1]:
                raise ValueError('The fastest mode adapter does not fit this model: ' + target)
            if split is not None:
                raise ValueError('The fastest mode adapter has a fused projection: ' + key)
            result.append(dict(A=key, B=other, target=target, split=None, swap=swap,
                               scale=float(row['strength']), file=row['path']))
    if not result:
        raise ValueError('The fastest mode adapter has no low-rank factors')
    return result


def built(value):
    """The child's answer ({'cache', 'report'}) for an online request whose adapter folder is already built and
    unchanged, read here without starting the child (its Torch import is most of a warm Fast video's "Loading LoRAs");
    None for anything else, which the child then checks, builds or refuses as before.

    The same steps as lora_online_cache.prepare when its folder is there: the adapters' files and sizes against their
    sha256, the folder named by the same identity (which hashes lora_online_cache.py, lora_cache.py and lora_names.py,
    so a change to how folders are built never reads an older one as current), its saved identity equal, every file's
    stamp the receipt's or its sha256 the manifest's (a stamp alone renewed in the manifest), then the use recorded and
    stale folders beside it removed. A test keeps the two in step on a folder prepare built.

    Only the fastest level's adapter alone (user LoRAs keep the child) and only the online placement."""
    import hashlib
    from .media_request import digest, verify_files
    from .monitoring import save
    from . import online_lora_folders
    from . import fast_pack
    from .storage import fingerprint
    adapters = [row for row in value.get('adapters') or [] if row.get('strength') != 0]
    if (value.get('mode') != 'online' or len(adapters) != 1 or not adapters[0].get('only_factors')
            or adapters[0].get('sha256') not in {spec['adapter_sha256'] for spec in _MODES.values()}):
        return None
    try:
        cache = Path(value['cache']).resolve()
        # The adapter as fast_pack received it (its exact receipt) is not hashed again; otherwise as the child does.
        row = adapters[0]
        if not (Path(row['path']).stat().st_size == row['bytes'] and fast_pack.verified(row['path'], row['sha256'])):
            verify_files({'loras': adapters})
        manifest = json.loads((cache / 'manifest.json').read_text(encoding='utf-8'))
        precision = manifest.get('precision')
        if manifest.get('online_lora') or precision not in ('fp8', 'int8'):
            return None
        here = Path(__file__)
        identity = dict(source_manifest_sha256=digest(cache / 'manifest.json'),
            implementation_sha256=digest(here.with_name('lora_online_cache.py')),
            index_sha256=digest(here.with_name('lora_cache.py')), names_sha256=digest(here.with_name('lora_names.py')),
            adapters=[{k: v for k, v in row.items() if k != 'path'} for row in adapters],
            arithmetic=('FP8' if precision == 'fp8' else 'ConvRot int8') + ' base plus independent BF16 low-rank branches')
        key = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()
        output = cache.parent / ('vdn-online-lora-' + key[:24])
        marker = output / 'manifest.json'
        if not marker.is_file():
            return None
        saved = json.loads(marker.read_text(encoding='utf-8'))
        if saved.get('lora_identity') != identity:
            return None
        refreshed = False
        for group in saved['groups']:
            path = output / group['file']
            stamp = fingerprint(path)
            if stamp != saved['lora_file_stamps'].get(group['file']):
                if digest(path) != group['sha256']:
                    return None
                saved['lora_file_stamps'][group['file']] = stamp
                refreshed = True
        if refreshed:
            save(marker, saved)
        summary = saved['online_lora']['summary']
    except (OSError, ValueError, TypeError, KeyError, AttributeError):
        return None
    online_lora_folders.touch(output)
    current = {k: identity[k] for k in ('source_manifest_sha256', 'implementation_sha256', 'index_sha256', 'names_sha256')}
    removed = []
    try:
        removed = [dict(event='lora_folder_removed', folder=Path(folder).name, reason=reason, bytes=freed)
                   for folder, reason, freed in online_lora_folders.prune(output.parent, current, keep=output)]
    except OSError:
        pass
    return dict(cache=str(output), report=dict(enabled=True, mode='online', cache_hit=True, **summary), removed=removed)


def main():
    """The LoRA preparation child for a fast request.

    The folder identity hashes lora_cache.py and lora_online_cache.py, so a change
    there would rebuild every installed LoRA folder. Only this process indexes the
    adapter row differently; user LoRA rows take the existing route.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--request', required=True, type=Path)
    args = parser.parse_args()
    value = json.loads(args.request.read_text(encoding='utf-8'))
    if value.get('mode') != 'online':
        raise ValueError('The fastest mode needs the online LoRA placement')
    import torch
    from . import lora_online_cache as online
    from .monitoring import save
    torch.set_num_threads(8)
    existing = online.index_adapter

    def index_adapter(row, targets, skipped=None):
        return factor_patches(row, targets) if row.get('only_factors') else existing(row, targets, skipped)
    online.index_adapter = index_adapter
    online.EVENT_EXTRA = dict(fast=True)
    output, report = online.prepare(value['cache'], value['adapters'])
    save(value['result'], {'cache': str(output), 'report': report})


if __name__ == '__main__':
    main()
