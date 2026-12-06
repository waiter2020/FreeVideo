"""The xAI HTTP transport for Grok Imagine still images."""

import asyncio
import base64
from io import BytesIO
import json
import re


MODEL = 'grok-imagine-image-2.0'
ENDPOINT = 'https://api.x.ai/v1/images/'
MAX_IMAGES = 5
RESOLUTIONS = ('1k', '2k')
MAX_SOURCE_BYTES = 32 * 1024 ** 2
MAX_SOURCE_PIXELS = 50 * 1024 ** 2
MAX_REFERENCE_BYTES = 5 * 1024 ** 2
MAX_RESPONSE_BYTES = 32 * 1024 ** 2
REQUEST_TIMEOUT = 300.

HTTP_ERRORS = {
    400: 'cloud_rejected', 401: 'cloud_auth', 402: 'cloud_quota', 403: 'cloud_forbidden',
    408: 'cloud_timeout', 413: 'cloud_rejected', 415: 'cloud_rejected', 422: 'cloud_rejected',
    429: 'cloud_rate_limit', 451: 'cloud_rejected', 504: 'cloud_timeout',
}


class ProviderError(RuntimeError):
    def __init__(self, code):
        super().__init__(code)
        self.code = code


def valid_bearer(value):
    return isinstance(value, str) and re.fullmatch(r'[!-~]{1,16384}', value) is not None


def valid_key(key):
    return valid_bearer(key) and len(key) <= 4096


def _reference(path):
    from PIL import Image, ImageOps

    try:
        with path.open('rb') as source:
            data = source.read(MAX_SOURCE_BYTES + 1)
        if len(data) > MAX_SOURCE_BYTES:
            raise ProviderError('invalid_media')
        with Image.open(BytesIO(data), formats=('JPEG', 'PNG', 'WEBP')) as source:
            if source.width * source.height > MAX_SOURCE_PIXELS or getattr(source, 'is_animated', False):
                raise ProviderError('invalid_media')
            alpha = 'A' in source.getbands() or 'transparency' in source.info
            source.thumbnail((2048, 2048), Image.Resampling.LANCZOS)
            ImageOps.exif_transpose(source, in_place=True)
            picture = source.convert('RGBA' if alpha else 'RGB')
        with picture, BytesIO() as encoded:
            # Only the selected pixels are sent. Remove EXIF, comments and other source metadata.
            picture.info.clear()
            file_format = 'PNG' if alpha else 'JPEG'
            picture.save(encoded, format=file_format, quality=90)
            if encoded.tell() > MAX_REFERENCE_BYTES:
                picture.thumbnail((1024, 1024), Image.Resampling.LANCZOS)
                encoded.seek(0)
                encoded.truncate()
                picture.save(encoded, format=file_format, quality=90)
            if encoded.tell() > MAX_REFERENCE_BYTES:
                raise ProviderError('invalid_media')
            payload = base64.b64encode(encoded.getbuffer()).decode('ascii')
    except (OSError, ValueError, SyntaxError, Image.DecompressionBombError):
        raise ProviderError('invalid_media') from None
    return {'type': 'image_url', 'url': 'data:image/%s;base64,%s' % (file_format.lower(), payload)}


def _picture(body):
    try:
        images = json.loads(body)['data']
        if not isinstance(images, list) or len(images) != 1:
            raise ValueError
        data = images[0]['b64_json']
        if not isinstance(data, str) or not data:
            raise ValueError
        return base64.b64decode(data, validate=True)
    except (IndexError, KeyError, TypeError, ValueError, RecursionError):
        raise ProviderError('cloud_failed') from None


async def _post(endpoint, key, payload):
    import aiohttp

    headers = {'Authorization': 'Bearer ' + key, 'Accept-Encoding': 'identity', 'User-Agent': 'FreeVideo'}
    try:
        timeout = aiohttp.ClientTimeout(total=REQUEST_TIMEOUT, connect=15.)
        async with aiohttp.ClientSession(timeout=timeout, trust_env=True, auto_decompress=False) as client:
            async with client.post(endpoint, json=payload, headers=headers, allow_redirects=False) as response:
                if response.status != 200:
                    raise ProviderError(HTTP_ERRORS.get(response.status, 'cloud_failed'))
                if response.headers.get('Content-Encoding', 'identity').lower() != 'identity':
                    raise ProviderError('cloud_failed')
                body = bytearray()
                async for chunk in response.content.iter_chunked(64 * 1024):
                    if len(body) + len(chunk) > MAX_RESPONSE_BYTES:
                        raise ProviderError('cloud_failed')
                    body.extend(chunk)
    except TimeoutError:
        raise ProviderError('cloud_timeout') from None
    except (aiohttp.ClientError, OSError, ValueError):
        raise ProviderError('cloud_failed') from None
    return _picture(body)


async def _request(endpoint, key, payload, stop):
    if stop.is_set():
        raise ProviderError('cancelled')
    task = asyncio.create_task(_post(endpoint, key, payload))
    try:
        async with asyncio.timeout(REQUEST_TIMEOUT):
            while not stop.is_set():
                done, _ = await asyncio.wait((task,), timeout=.1)
                if done and not stop.is_set():
                    return task.result()
            raise ProviderError('cancelled')
    except TimeoutError:
        raise ProviderError('cloud_timeout') from None
    finally:
        if not task.done():
            task.cancel()
        await asyncio.gather(task, return_exceptions=True)


def generate(key, prompt, images, aspect, resolution, stop, *, before_submit=None):
    """Submit one paid request from the image worker and return the decoded picture bytes."""
    if not valid_bearer(key):
        raise ProviderError('cloud_auth')
    if len(images) > MAX_IMAGES or resolution not in RESOLUTIONS:
        raise ProviderError('invalid_request')
    references = []
    for path in images:
        if stop.is_set():
            raise ProviderError('cancelled')
        references.append(_reference(path))
    payload = dict(model=MODEL, prompt=prompt, aspect_ratio=aspect, resolution=resolution,
                   quality='auto', response_format='b64_json', n=1)
    if len(references) == 1:
        payload['image'] = references[0]
    elif references:
        payload['images'] = references
    endpoint = ENDPOINT + ('edits' if references else 'generations')
    if before_submit is not None:
        before_submit()
    return asyncio.run(_request(endpoint, key, payload, stop))
