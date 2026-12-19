"""Picture model families, package identity and supported canvas sizes."""
import json
import math
from pathlib import Path

from ..monitoring import save

QWEN = 'qwen-image-2.1-turbo'
H3 = 'minimax-h3-image'
MOSS = 'moss-image-sft'
MODELS = (H3, QWEN, MOSS)
FILE = 'image-model.json'

# Side of the square whose area each size tier asks for. H3 Image starts at 4 MP (2048 x 2048) and goes to 16 MP;
# the same table as the picture page. Qwen keeps its own sizes.
H3_AREAS = {'standard': 2048, 'high': 4096}
# MOSS-Image: side of the square whose area each tier asks for (1 MP, 4 MP), in steps of 16.
MOSS_AREAS = {'standard': 1024, 'high': 2048}
RATIOS = {'1:1': (1, 1), '16:9': (16, 9), '9:16': (9, 16), '4:3': (4, 3), '3:4': (3, 4)}
# The most pixels each model makes, from its own description: 2400x1792 is Qwen-Image 2.1's largest recommended
# size, MOSS-Image takes any shape up to 4 MP, H3 Image up to 16 MP. The limit is the area, not a side.
MOST_PIXELS = {QWEN: 2400 * 1792, MOSS: MOSS_AREAS['high'] ** 2, H3: H3_AREAS['high'] ** 2}
# The longest side of a picture that can be saved and opened: JPEG holds 65500 pixels a side, a browser canvas 65535.
# This is the largest step of 32 under both. Only H3 Image's area reaches it (256 x 65536).
MOST_SIDE = 65472


def remembered(root):
    try:
        value = json.loads((Path(root) / FILE).read_text(encoding='utf-8')).get('model')
    except (OSError, ValueError, AttributeError):
        return None
    return value if value in MODELS else None


def remember(root, model):
    """Keep the model the page last generated with; a missing or unknown id changes nothing."""
    if model in MODELS and model != remembered(root):
        try:
            save(Path(root) / FILE, dict(model=model))
        except OSError:
            pass  # The choice only goes unremembered.


def open_package(machine, model, package=None, expected=None):
    """Resolve picture weights and check the identity stored when the request was accepted."""
    from ..image_components import ComponentError, digest, resolve
    from ..model_packages import PackageError, resolve_image

    try:
        if model is None:
            resolved = resolve_image(machine, package_id=package)
        else:
            resolved = resolve(machine, model, package=package) if package else resolve(machine, model)
    except PackageError as error:
        raise ComponentError(str(error)) from error
    identity = digest(resolved['identity'])
    if expected is not None and identity != expected:
        raise ComponentError('The image model package changed after this request was accepted. Try again.')
    return resolved, identity


def choose(info, prefer=None):
    """Choose the caller's preferred family, the active package's family, or a ready default."""
    info = info or {}
    ready = [row['id'] for row in info.get('models') or ()
             if row.get('ready') and row.get('available', True) and 'component_error' not in row and row.get('id') in MODELS]
    active = next((row for row in info.get('image_packages') or () if row.get('active')), None)
    if active and not active.get('ready'):
        ready = [family for family in ready if family != active.get('family')]
    if not ready:
        return QWEN
    if prefer in ready:
        return prefer
    if active and active.get('family') in ready:
        return active['family']
    return H3 if H3 in ready else ready[0]


def size(model, aspect, tier='standard'):
    """Width and height for an aspect at a tier: H3 Image at 4 or 16 MP in steps of 32, else None (Qwen's table)."""
    if model == MOSS:
        ratio_w, ratio_h = RATIOS[aspect]
        side = MOSS_AREAS.get(tier, MOSS_AREAS['standard'])
        scale = math.sqrt(side * side / (ratio_w * ratio_h))
        return within_most(MOSS, *(max(256, round(value * scale / 16) * 16) for value in (ratio_w, ratio_h)))
    if model != H3:
        return None
    ratio_w, ratio_h = RATIOS[aspect]
    side = H3_AREAS.get(tier, H3_AREAS['standard'])
    scale = math.sqrt(side * side / (ratio_w * ratio_h))
    return tuple(max(32, round(value * scale / 32) * 32) for value in (ratio_w, ratio_h))


def within_most(model, width, height):
    """The same shape inside the model's area and MOST_SIDE on the 32-pixel grid; a size inside both is unchanged.

    No model named is Qwen-Image. A side that would go under 256 stays at 256 and the other one gives way.
    """
    most = MOST_PIXELS[model or QWEN]
    if width * height <= most and max(width, height) <= MOST_SIDE:
        return width, height
    scale = min(math.sqrt(most / (width * height)), MOST_SIDE / max(width, height))
    sides = (width * scale, height * scale)
    if min(sides) < 256:
        long = min(most // 256 // 32 * 32, MOST_SIDE)
        return (long, 256) if width > height else (256, long)
    near = [(math.floor(side / 32 + 1e-6) * 32, math.ceil(side / 32 - 1e-6) * 32) for side in sides]
    return min(((w, h) for w in near[0] for h in near[1] if w * h <= most),
               key=lambda size: (abs(size[0] / size[1] - width / height), -size[0] * size[1]))


def at_least_four_megapixels(model, width, height):
    """H3 Image is asked for the same shape at 4 MP when the request is smaller; the picture is not scaled back."""
    if model != H3 or width * height >= H3_AREAS['standard'] ** 2:
        return width, height
    scale = math.sqrt(H3_AREAS['standard'] ** 2 / (width * height))
    return tuple(max(32, round(value * scale / 32) * 32) for value in (width, height))
