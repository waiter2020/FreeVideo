"""Agent discovery and admission for installed local image packages."""
from ..image_gen import image_model, image_pack
from ..image_gen.service import H3_MAX_AREA, H3_MAX_SIDE, MAX_IMAGES, MOSS_MAX_SIDE
from ..model_packages import valid_package_id


FAMILY_ORDER = (image_model.H3, image_model.QWEN, image_model.MOSS)


def dimensions(family, spec):
    """Size an Agent picture before the image service performs hardware fitting."""
    width, height = spec['width'], spec['height']
    if 'aspect' in spec:
        return image_model.size(family, spec['aspect'], spec.get('tier', 'standard')) or (width, height)
    return image_model.at_least_four_megapixels(family, width, height)


def _limits(family):
    qwen = family == image_model.QWEN
    max_side = {image_model.H3: H3_MAX_SIDE, image_model.MOSS: MOSS_MAX_SIDE, image_model.QWEN: 2048}[family]
    return dict(max_references=0 if family == image_model.MOSS else MAX_IMAGES,
                min_side=256, max_side=max_side, compose_people=qwen, loras=qwen,
                tiers=['standard', 'high'] if not qwen else [])


def used(identity, family, revision):
    """Public metadata for a verified selection or a completed image job."""
    return dict(id=identity, kind='image', backend='local', family=family, revision=revision)


def catalog(port):
    """Local image packages and opaque revisions, without file or component details."""
    from .jobs import JobError

    try:
        service = getattr(port, 'image', None)
        if service is None:
            return []
        info = service.info()
        _, machine = service.installation()
    except (JobError, OSError, ValueError, image_pack.PackError):
        return []

    rows = []
    for package in info.get('image_packages', ()):
        family, identity = package.get('family'), package.get('id')
        if family not in FAMILY_ORDER or not valid_package_id(identity):
            continue
        revision = None
        if package.get('ready'):
            try:
                _, revision = image_model.open_package(machine, family, identity)
            except (OSError, ValueError):
                pass  # The package can change between discovery and verification.
        rows.append(dict(used(identity, family, revision), name=package['name'], ready=revision is not None,
                         active=bool(package.get('active')), limits=_limits(family)))
    return rows


def _incompatible(row, spec):
    limits = row['limits']
    family = row['family']
    metadata = spec.get('metadata')
    if spec.get('people') and not limits['compose_people']:
        return '/people', 'an image package supporting people composition'
    if spec.get('loras') and not limits['loras']:
        return '/loras', 'an image package supporting LoRAs'
    if (isinstance(metadata, dict) and metadata.get('cast_card') and metadata.get('cast_part') == 'back'
            and family != image_model.QWEN):
        return '/model_selection', 'a Qwen image package for a character back view'
    if len(spec['images']) > limits['max_references']:
        return '/images', 'at most %d reference images for this package' % limits['max_references']
    width, height = dimensions(family, spec)
    if not all(limits['min_side'] <= side <= limits['max_side'] for side in (width, height)):
        return '/model_selection', 'an image package supporting the requested dimensions'
    if family == image_model.H3 and width * height > H3_MAX_AREA * 1.05:
        return '/model_selection', 'an image package supporting the requested area'
    return None


def resolve(port, spec):
    """Return the ready package selected for an Agent image request, without changing the request."""
    from .spec import fail

    selection = spec.get('model_selection')
    if selection is None:
        return None
    rows = catalog(port)
    if selection['mode'] == 'explicit':
        row = next((item for item in rows if item['id'] == selection['id']), None)
        if row is None or not row['ready']:
            fail('/model_selection/id', 'a ready local image package ID from GET /freevideo/agent/v1/models')
        problem = _incompatible(row, spec)
        if problem is not None:
            fail(*problem)
    else:
        candidates = [item for item in rows if item['ready'] and _incompatible(item, spec) is None]
        if not candidates:
            fail('/model_selection', 'a ready local image package that supports this request')
        row = min(candidates, key=lambda item: (not item['active'], FAMILY_ORDER.index(item['family']), item['id']))
    if selection.get('revision', row['revision']) != row['revision']:
        fail('/model_selection/revision', 'the current revision of the selected image package; refresh the model catalog or plan')
    return used(row['id'], row['family'], row['revision'])
