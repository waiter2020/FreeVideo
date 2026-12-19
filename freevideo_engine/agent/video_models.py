"""Resolve model selections before planning or accepting an Agent video job."""
import hashlib
import json
import os
from pathlib import Path

from .. import comfy_bridge, fast_tier, hf_video_models, model_packages

VDN = 'vdn'
NATIVE = 'comfy_h3'
PI = 'pi_h3'
NATIVE_MAX_FRAMES = 362


def _digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':')).encode()).hexdigest()


def _vdn_revision(machine):
    from ..storage import fingerprint
    if machine.get('video_model') is False:
        raise ValueError('FreeVideo video generation is not installed')
    manifest = Path(machine['cache']) / 'manifest.json'
    return _digest((machine.get('model_revision'), machine.get('prepared_format'), fingerprint(manifest)))


def _ready(row, resolve):
    try:
        return dict(row, ready=True, **resolve())
    except (OSError, ValueError, KeyError, TypeError, RuntimeError):
        return dict(row, ready=False)


def _native_available(port):
    server = getattr(getattr(port, 'port', port), 'server', None)
    return (os.name == 'nt' and getattr(server, '_freevideo_h3_lifecycle', None) is not None
            and getattr(server, '_freevideo_front', None) is None)


def _vdn(machine):
    from ..chain_plan import MAX_SECONDS
    return _ready(dict(id=VDN, kind='video', backend=VDN, label='FreeVideo', limits=dict(max_seconds=MAX_SECONDS)),
                  lambda: dict(revision=_vdn_revision(machine)))


def _pi(machine, identity, mode, package_id, *, label=None, active=False):
    from ..chain_plan import SINGLE_SECONDS

    def resolve():
        opened = comfy_bridge.require_fast_model(machine, mode, package_id=package_id, repair_receipts=False)
        package = fast_tier.snapshot(opened)
        return dict(package_id=opened['package_id'], revision=_digest((_vdn_revision(machine), package)))

    steps = fast_tier.mode_spec(mode)['steps']
    row = dict(id=identity, kind='video', backend=PI, label=label or f'pi-H3 · {steps} steps', fast_mode=mode,
               active=active, limits=dict(max_seconds=SINGLE_SECONDS, single_clip=True, steps=steps))
    return _ready(row, resolve)


def _native(root, machine, row, available):
    from ..comfy_h3_runtime import profile_revision

    def resolve():
        profile = hf_video_models.resolve_comfy_h3(root, row['id'], machine)
        return dict(revision=profile_revision(profile))

    candidate = dict(id=row['id'], kind='video', backend=NATIVE, label=row.get('label') or 'MiniMax H3 Base',
                     variant=row.get('preset'), active=(machine.get(hf_video_models.ACTIVE_KEY) or {}).get('id') == row['id'],
                     limits=dict(max_seconds=NATIVE_MAX_FRAMES / 24, single_clip=True))
    return _ready(candidate, resolve) if available else dict(candidate, ready=False)


def catalog(port):
    """Return public model choices and their revisions, without asset paths or account data."""
    try:
        root, machine = comfy_bridge.installation()
    except (OSError, ValueError):
        return [_vdn({})] + [_pi({}, mode, mode, None) for mode in fast_tier.MODES]
    rows = [_vdn(machine)] + [_pi(machine, mode, mode, None) for mode in fast_tier.MODES]
    try:
        document = model_packages.load(root)
        for identity, package in sorted(document['packages'].items()):
            mode = model_packages.type_map()[package['type']].get('mode')
            if mode in fast_tier.MODES:
                rows.append(_pi(machine, identity, mode, identity, label=package.get('name'),
                                active=document['legacy_fast'][mode] == identity))
    except (OSError, ValueError, KeyError, TypeError):
        pass
    try:
        models = hf_video_models.VideoModels(root).status()
        available = _native_available(port)
        rows.extend(_native(root, machine, row, available and not row.get('damaged'))
                    for row in (*models.get('installed', ()), *models.get('damaged', ()))
                    if row.get('backend') == NATIVE)
    except (OSError, ValueError, KeyError, TypeError):
        pass
    return rows


def _pi_limit(port, spec, mode):
    from ..chain_plan import BLOCK_SECONDS
    from ..geometry import geometry
    from .length import capability_table

    table = capability_table(port, spec) if port is not None else {}
    if table.get('status') != 'ready':
        return geometry(seconds=BLOCK_SECONDS)['frames']
    row = table.get('fast_modes', {}).get(mode) or (table.get('fast_mode') if mode == 'fast2' else None)
    if not row or not row.get('listed'):
        return 0
    size = next((i for i, size in enumerate(table['sizes'])
                 if (size['width'], size['height']) == (spec['width'], spec['height'])), None)
    maxima = row.get('max_frames') or []
    limit = maxima[size] if size is not None and size < len(maxima) else 0
    return limit if type(limit) is int else 0


def _sampling(row, spec, original, canvas, port, *, editor):
    backend = row['backend']
    if spec.get('fast_mode') and row.get('fast_mode') != spec['fast_mode']:
        raise ValueError('The Fast quality level uses a two-step pi-H3 model. Omit quality to use another model.')
    if backend == VDN:
        return {}
    if editor or spec.get('refine_from'):
        raise ValueError('This model supports a new independent clip. Choose FreeVideo for editor jobs or finishing a preview.')
    if 'quality' in original and not spec.get('fast_mode'):
        raise ValueError('Quality levels apply to FreeVideo. Omit quality to use the selected model settings.')

    sampling = original.get('sampling') or {}
    if sampling.get('two_pass') or 'refine_steps' in sampling:
        raise ValueError('This model generates in one pass. Remove two-pass and refinement settings.')
    if sampling.get('step_cache', 'none') != 'none' or sampling.get('upscale_factor', 2) != 2:
        raise ValueError('Choose FreeVideo to use a step cache or a different upscale factor.')
    if backend == PI:
        from ..chain_plan import SINGLE_SECONDS
        mode = row['fast_mode']
        original_audio = any(item.get('use') == 'original' for item in spec['media'].get('references', ()))
        _, steps, refine = fast_tier.bridge_steps(mode, preview=spec['preview'], continue_from=spec.get('continue_from'),
                                                  original_audio=original_audio)
        if sampling.get('base_steps', steps) != steps:
            raise ValueError(f'Choose {steps} sampling steps or omit base_steps for this pi-H3 mode.')
        limit = _pi_limit(port, spec, mode) if spec['seconds'] < SINGLE_SECONDS else 0
    else:
        from ..comfy_h3_runtime import _frame_count, _preflight_media, _unsupported
        from .spec import comfy_prompt

        _frame_count(spec['seconds'])
        steps, refine, limit = sampling.get('base_steps', 20), 3, NATIVE_MAX_FRAMES
        refs = spec['media'].get('references', ())
        assets = [dict(role=role) for role in ('first', 'last', 'middle') if spec['media'].get(role)]
        assets.extend(dict(item, role='reference') for item in refs)
        graph = comfy_prompt(dict(spec, two_pass=False, base_steps=steps, step_cache=None, upscale_factor=2),
                             '1', prompt='', assets=assets)
        inputs = dict(graph['1']['inputs'], continue_from=spec.get('continue_from'))
        _unsupported(inputs)
        _preflight_media(row['variant'], inputs, graph)
    if canvas['frames'] > limit:
        raise ValueError('This model cannot render the requested size and length as one clip. Shorten it or choose FreeVideo.')
    if 'block_seconds' in spec:
        from ..chain_plan import plan
        from .spec import plan_options
        if not plan(spec['seconds'], max_frames=limit, **plan_options(spec))['single']:
            raise ValueError('This model generates one clip. Remove block_seconds or choose FreeVideo.')
    return dict(quality='custom', two_pass=False, base_steps=steps, refine_steps=refine,
                upscale_factor=2, step_cache=None, sampling_note=None, single_max_frames=limit)


def bind(spec, original, canvas, port, *, editor=False):
    """Normalize and freeze the selected model, leaving implicit legacy jobs on VDN."""
    from .spec import fail

    selection = original.get('model_selection')
    if selection is None:
        return
    rows = catalog(port)
    candidates = [row for row in rows if row['id'] == selection.get('id')]
    automatic = selection['mode'] == 'auto'
    if automatic:
        native = sorted((row for row in rows if row['backend'] == NATIVE), key=lambda row: (not row['active'], row['id']))
        defaults = {row['id']: row for row in rows if row['id'] in (VDN, *fast_tier.MODES)}
        candidates = [*native, *(defaults[mode] for mode in ('fast4', 'fast2', VDN) if mode in defaults)]
    reason = 'a ready installed video model listed by freevideo_models'
    for row in candidates:
        if not row['ready']:
            continue
        try:
            effective = _sampling(row, spec, original, canvas, port, editor=editor)
        except ValueError as error:
            reason = str(error)
            continue
        if selection.get('revision', row['revision']) != row['revision']:
            fail('/model_selection/revision', 'the current revision returned by freevideo_models or plan')
        spec.update(effective)
        spec['resolved_model'] = {key: row[key] for key in ('id', 'backend', 'revision', 'package_id', 'fast_mode') if key in row}
        return
    fail('/model_selection' if automatic else '/model_selection/id', reason)


def prompt_inputs(spec):
    model = spec.get('resolved_model') or {}
    backend = model.get('backend')
    inputs = {'native_h3_preset': model['id'] if backend == NATIVE else ''}
    if model.get('revision'):
        inputs['video_model_revision'] = model['revision']
    if backend == PI:
        inputs['fast_mode'] = model['fast_mode']
        if model.get('package_id'):
            inputs['video_package'] = model['package_id']
    return inputs


def recheck_vdn(revision, mode=None, package=None):
    """Compare against the weights selected by the actual renderer."""
    _, machine = comfy_bridge.installation()
    found = _vdn_revision(machine)
    if mode is not None:
        opened = comfy_bridge.require_fast_model(machine, mode, package_id=package)
        found = _digest((found, fast_tier.snapshot(opened)))
    if found != revision:
        raise ValueError('The selected video model changed. Plan or submit the job again.')
