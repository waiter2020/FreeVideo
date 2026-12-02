"""Grok Imagine sends one request per image, with bounded data and local cancellation."""

import asyncio
import base64
from contextlib import asynccontextmanager
from io import BytesIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import threading
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import aiohttp
from PIL import Image, PngImagePlugin

from freevideo_engine.image_gen import xai_image


class Response:
    def __init__(self, status, body=b'', headers=None):
        self.status = status
        self.body = body
        self.headers = headers or {}
        self.content = self

    async def iter_chunked(self, size):
        for start in range(0, len(self.body), size):
            yield self.body[start:start + size]


class XaiImageTests(unittest.TestCase):
    def setUp(self):
        self.stop = threading.Event()
        self.requests = []
        self.key = 'mock-key'

    def call(self, handler, images=()):
        @asynccontextmanager
        async def post(url, *, json, headers, allow_redirects):
            request = SimpleNamespace(url=url, payload=json, headers=headers)
            self.requests.append(request)
            self.assertFalse(allow_redirects)
            result = handler(request)
            yield await result if asyncio.iscoroutine(result) else result

        @asynccontextmanager
        async def client_session(*, timeout, trust_env, auto_decompress):
            self.assertEqual(timeout.total, xai_image.REQUEST_TIMEOUT)
            self.assertTrue(trust_env)
            self.assertFalse(auto_decompress)
            yield SimpleNamespace(post=post)

        with patch.object(aiohttp, 'ClientSession', client_session):
            return xai_image.generate(self.key, '雪山', images, '16:9', '2k', self.stop)

    @staticmethod
    def success(request):
        body = json.dumps({'data': [{'b64_json': base64.b64encode(b'picture').decode('ascii')}]}).encode('ascii')
        return Response(200, body)

    def test_text_only_uses_generation_endpoint_once(self):
        self.assertEqual(self.call(self.success), b'picture')
        request, = self.requests
        self.assertEqual(request.url, 'https://api.x.ai/v1/images/generations')
        self.assertEqual(request.headers['Authorization'], 'Bearer mock-key')
        self.assertEqual(request.payload, {
            'model': 'grok-imagine-image-2.0', 'prompt': '雪山', 'aspect_ratio': '16:9',
            'resolution': '2k', 'quality': 'auto', 'response_format': 'b64_json', 'n': 1,
        })

    def test_edits_send_valid_images_in_order_without_source_metadata(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            references = []
            for index in range(5):
                path = root / ('picture-%s.png' % index)
                metadata = PngImagePlugin.PngInfo()
                metadata.add_text('Comment', 'private metadata')
                with Image.new('RGBA', (8, 8), (index, 0, 0, 128)) as image:
                    image.save(path, pnginfo=metadata)
                references.append(path)

            self.call(self.success, references[:1])
            self.call(self.success, references)

        single, multiple = self.requests
        self.assertTrue(all(request.url == 'https://api.x.ai/v1/images/edits' for request in self.requests))
        payload = single.payload
        self.assertNotIn('images', payload)
        single_ref = payload['image']
        payload = multiple.payload
        self.assertNotIn('image', payload)
        self.assertEqual(len(payload['images']), 5)
        self.assertEqual(payload['images'][0], single_ref)
        for index, reference in enumerate(payload['images']):
            self.assertEqual(reference['type'], 'image_url')
            prefix, encoded = reference['url'].split(',', 1)
            self.assertEqual(prefix, 'data:image/png;base64')
            with Image.open(BytesIO(base64.b64decode(encoded))) as picture:
                self.assertEqual(picture.getpixel((0, 0)), (index, 0, 0, 128))
                self.assertNotIn('Comment', picture.info)

    def test_errors_are_stable_and_redirect_is_never_followed(self):
        for status, code in ((401, 'cloud_auth'), (402, 'cloud_quota'), (403, 'cloud_forbidden'), (429, 'cloud_rate_limit'),
                             (422, 'cloud_rejected'), (504, 'cloud_timeout'), (307, 'cloud_failed')):
            with self.subTest(status=status):
                self.requests.clear()
                with self.assertRaisesRegex(xai_image.ProviderError, '^' + code + '$'):
                    self.call(lambda request: Response(status, b'upstream private data',
                                                       headers={'Location': 'https://example.org'}))
                self.assertEqual(len(self.requests), 1)

    def test_long_oauth_bearer_uses_the_same_pinned_endpoint(self):
        self.key = 'a' * 5000
        self.assertFalse(xai_image.valid_key(self.key))
        self.assertEqual(self.call(self.success), b'picture')
        request, = self.requests
        self.assertEqual(request.headers['Authorization'], 'Bearer ' + self.key)
        self.assertEqual(request.url, 'https://api.x.ai/v1/images/generations')

    def test_invalid_or_overlarge_data_is_rejected(self):
        with self.assertRaisesRegex(xai_image.ProviderError, '^cloud_failed$'):
            self.call(lambda request: Response(200, b'{"data":[{"b64_json":"!!!"}]}'))
        with patch.object(xai_image, 'MAX_RESPONSE_BYTES', 10):
            with self.assertRaisesRegex(xai_image.ProviderError, '^cloud_failed$'):
                self.call(self.success)

    def test_bad_reference_never_submits(self):
        with TemporaryDirectory() as folder:
            path = Path(folder) / 'not-an-image.png'
            path.write_bytes(b'invalid')
            with self.assertRaisesRegex(xai_image.ProviderError, '^invalid_media$'):
                self.call(self.success, [path])
        self.assertEqual(self.requests, [])

    def test_cancellation_abandons_request_without_resending(self):
        async def interrupt(request):
            self.stop.set()
            await asyncio.sleep(60)

        with self.assertRaisesRegex(xai_image.ProviderError, '^cancelled$'):
            self.call(interrupt)
        self.assertEqual(len(self.requests), 1)
        with self.assertRaisesRegex(xai_image.ProviderError, '^cancelled$'):
            self.call(self.success)
        self.assertEqual(len(self.requests), 1)


if __name__ == '__main__':
    unittest.main()
