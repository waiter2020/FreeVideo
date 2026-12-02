"""Grok credentials and jobs through the normal image service entry points."""
import atexit
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
import threading
import unittest
from unittest.mock import Mock, patch
import uuid

from PIL import Image

from freevideo_engine.image_gen import cloud, service, xai_image


class CloudImageTests(unittest.TestCase):
    def setUp(self):
        folder = TemporaryDirectory(prefix='freevideo-cloud-images-')
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        self.images = service.Service(lambda: (self.root, {}), lambda: self.root, video_busy=lambda: True)
        self.addCleanup(atexit.unregister, self.images.close)
        self.addCleanup(self.images.close)
        self.oauth = Mock()
        self.oauth.status.return_value = {'state': 'ready'}
        self.oauth.token.return_value = 'account-bearer'
        self.images.cloud._oauth = self.oauth
        self.finished = threading.Event()
        self.record = self.enterContext(patch.object(cloud.job_record, 'image', side_effect=lambda *_a, **_kw: self.finished.set()))
        self.call = self.enterContext(patch.object(xai_image, 'generate'))
        with BytesIO() as data:
            Image.new('RGB', (96, 64), 'red').save(data, format='PNG')
            self.call.return_value = data.getvalue()

    def submit(self, backend, **extra):
        self.finished.clear()
        return self.images.start('generate', dict(backend=backend, prompt='A red kite', **extra))['job']

    def result(self, job):
        self.assertTrue(self.finished.wait(3), 'cloud job never reached its terminal state')
        return self.images.status(job)

    def upload(self):
        path = self.root / service.PAGE_FOLDER / f'{uuid.uuid4()}.png'
        path.parent.mkdir(exist_ok=True)
        path.write_bytes(self.call.return_value)
        return path.relative_to(self.root).as_posix()

    def test_account_and_key_are_selected_explicitly_and_saved_as_works(self):
        configured = self.images.cloud.config(dict(action='set_key', key='console-key'))
        self.assertNotIn('console-key', str(configured))
        # A local worker owns the first filename even when it hasn't published it.
        self.images.active_output = 'image-20010101-120000-01'
        self.images._busy = True
        self.addCleanup(setattr, self.images, '_busy', False)
        with patch.object(service.time, 'strftime', return_value='image-20010101-120000'):
            first = self.result(self.submit(cloud.AUTH, aspect='16:9'))
            self.assertEqual(self.call.call_args.args[:5], ('account-bearer', 'A red kite', [], '16:9', '1k'))
            second = self.result(self.submit(cloud.KEY, aspect='1:1', resolution='2k'))
        self.assertEqual(self.call.call_args.args[:5], ('console-key', 'A red kite', [], '1:1', '2k'))
        self.assertEqual((first['width'], first['height']), (96, 64))
        self.assertTrue(first['file'].endswith('-02.png'))
        self.assertTrue(second['file'].endswith('-03.png'))
        for row, backend in ((first, cloud.AUTH), (second, cloud.KEY)):
            self.assertEqual(row['phase'], 'complete')
            self.assertTrue(self.images.history_path(row['file']).is_file())
            self.assertEqual(next(r for r in self.images.history()['items'] if r['file'] == row['file'])['model'], backend)

    def test_entitlement_failure_never_falls_back_to_the_api_key(self):
        self.images.cloud.config(dict(action='set_key', key='console-key'))
        self.call.side_effect = xai_image.ProviderError('cloud_forbidden')
        result = self.result(self.submit(cloud.AUTH))
        self.assertEqual(result['error'], 'grok_entitlement')
        self.call.assert_called_once()
        self.assertEqual(self.images.history()['total'], 0)

    def test_cancel_discards_a_late_result_and_releases_reference(self):
        entered, release = threading.Event(), threading.Event()
        self.addCleanup(release.set)
        name = self.upload()

        def generate(*_):
            entered.set()
            release.wait(3)
            return self.call.return_value

        self.call.side_effect = generate
        job = self.submit(cloud.AUTH, images=[name])
        self.assertTrue(entered.wait(3))
        self.images.discard_uploads([name])
        self.assertTrue((self.root / name).exists())
        self.assertEqual(self.images.cancel(job)['phase'], 'cancelled')
        release.set()
        self.assertEqual(self.result(job)['phase'], 'cancelled')
        self.assertFalse((self.root / name).exists())
        self.assertEqual(self.images.history()['total'], 0)

    def test_bad_input_is_rejected_before_contacting_grok(self):
        with self.assertRaisesRegex(ValueError, '^invalid_media$'):
            self.submit(cloud.AUTH, images=['../private.png'])
        with self.assertRaisesRegex(ValueError, '^invalid_dimensions$'):
            self.submit(cloud.AUTH, resolution='2k')
        with self.assertRaisesRegex(ValueError, '^too_many_images$'):
            self.submit(cloud.AUTH, images=[self.upload() for _ in range(4)])
        with self.assertRaisesRegex(ValueError, '^cloud_auth$'):
            self.submit(cloud.KEY)
        self.call.assert_not_called()


if __name__ == '__main__':
    unittest.main()
