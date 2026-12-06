import asyncio
import atexit
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
import threading
import unittest
from unittest.mock import Mock, patch

from PIL import Image

from freevideo_engine.agent.cloud_images import CloudImageJobs
from freevideo_engine.agent.jobs import JobError
from freevideo_engine.image_gen import cloud, service, xai_image


class Port:
    def __init__(self, input_root, output_root, images):
        self.input_root = input_root.resolve()
        self.output_root = output_root.resolve()
        self.image = images

    def input_path(self, name):
        path = (self.input_root / name).resolve()
        if not path.is_relative_to(self.input_root):
            raise JobError('invalid_media', 'Reference outside input')
        return path


class AgentCloudImageTests(unittest.TestCase):
    def setUp(self):
        temporary = self.enterContext(TemporaryDirectory(prefix='freevideo-agent-cloud-'))
        self.root = Path(temporary)
        self.images = service.Service(lambda: (self.root, {}), lambda: self.root)
        self.addCleanup(atexit.unregister, self.images.close)
        self.addCleanup(self.images.close)
        self.enterContext(patch.object(self.images.cloud, '_agent_settings_path', return_value=self.root / 'opt-in.json'))
        port = Port(self.root, self.root / 'output', self.images)
        self.jobs = CloudImageJobs(port)
        self.oauth = Mock()
        self.oauth.status.return_value = dict(state='ready', verification_uri='https://accounts.x.ai/example', user_code='ABC-123')
        self.oauth.token.return_value = 'mock-account-credential'
        self.images.cloud._oauth = self.oauth
        self.done = threading.Event()
        self.enterContext(patch.object(cloud.job_record, 'image', side_effect=lambda *_a, **_kw: self.done.set()))
        with BytesIO() as blob:
            Image.new('RGB', (48, 32), 'green').save(blob, format='PNG')
            self.picture = blob.getvalue()
        self.provider = self.enterContext(patch.object(xai_image, '_request', return_value=self.picture))

    def allow(self, backend=cloud.AUTH, enabled=True):
        self.images.cloud.config(dict(action='set_agent_access', backend=backend, enabled=enabled))

    def submit(self, ref='once', backend=cloud.AUTH, **updates):
        value = dict(backend=backend, prompt='Kite above a park', **updates)
        return self.jobs.submit(value, ref=ref, client='test-agent')

    def read(self, identity, jobs=None):
        self.assertTrue(self.done.wait(3), 'Cloud worker did not finish')
        return (jobs or self.jobs).get(identity, client='test-agent')

    def test_provider_opt_in_defaults_off_and_catalog_hides_login_metadata(self):
        rows = {row['id']: row for row in self.jobs.catalog()}
        self.assertTrue(rows[cloud.AUTH]['auth_ready'])
        self.assertFalse(rows[cloud.AUTH]['ready'])
        self.assertNotIn('ABC-123', str(rows))
        self.assertNotIn('verification_uri', str(rows))
        with self.assertRaisesRegex(JobError, 'disabled'):
            self.submit()
        self.provider.assert_not_called()
        self.allow(cloud.KEY)
        self.assertFalse(self.jobs.catalog()[0]['enabled'])
        self.images.cloud.config(dict(action='set_key', key='mock-key'))
        self.assertTrue(self.jobs.catalog()[1]['ready'])

    def test_published_result_is_durable_and_originals_are_never_owned_uploads(self):
        self.allow()
        originals = ['freevideo-image/image-20260101-120000-01.png', 'freevideo/agent/assets/example.png']
        for name in originals:
            image = self.root / name
            image.parent.mkdir(parents=True, exist_ok=True)
            image.write_bytes(self.picture)

        job = self.submit(images=originals)
        outcome = self.read(job['id'], CloudImageJobs(self.jobs.port))
        result = outcome['result']
        self.assertEqual(outcome['status'], 'succeeded')
        self.assertEqual((result['width'], result['height']), (48, 32))
        self.assertTrue(result['url'].startswith('/freevideo/agent/v1/media/input/freevideo-image/'))
        self.assertTrue(self.images.history_path(result['file']).is_file())
        self.assertEqual(len(self.provider.await_args.args[2]['images']), 2)
        for name in originals:
            self.assertEqual((self.root / name).read_bytes(), self.picture)
        self.assertEqual(list((self.root / 'freevideo-image-ref').glob('*.png')), [])
        self.assertEqual(self.submit(images=originals), outcome)
        ledger = self.jobs.path.read_bytes()
        self.assertNotIn(b'Kite above a park', ledger)
        self.assertNotIn(b'mock-account-credential', ledger)
        with self.assertRaisesRegex(JobError, 'different'):
            self.submit(aspect='16:9', images=originals)
        with self.assertRaisesRegex(JobError, 'No such'):
            self.jobs.get(job['id'], client='different-agent')
        self.provider.assert_awaited_once()

    def test_rechecking_opt_in_after_reference_encoding_prevents_dispatch(self):
        self.allow()
        image = self.root / 'reference.png'
        image.write_bytes(self.picture)
        entered, release = threading.Event(), threading.Event()
        reference = xai_image._reference

        def delayed(path):
            entered.set()
            release.wait(3)
            return reference(path)

        with patch.object(xai_image, '_reference', side_effect=delayed):
            job = self.submit(images=[image.name])
            try:
                self.assertTrue(entered.wait(3))
                self.allow(enabled=False)
            finally:
                release.set()
            result = self.read(job['id'])
        self.assertEqual(result['status'], 'failed')
        self.assertEqual(result['error']['code'], 'cloud_agent_disabled')
        self.assertTrue(image.is_file())
        self.provider.assert_not_awaited()

    def test_timeout_is_not_replayed(self):
        self.allow()
        self.provider.side_effect = xai_image.ProviderError('cloud_timeout')
        job = self.submit()
        result = self.read(job['id'])
        self.assertEqual(result['error']['code'], 'cloud_timeout')
        self.assertFalse(result['error']['retryable'])
        self.assertEqual(self.submit(), result)
        self.provider.assert_awaited_once()

    def test_restart_keeps_uncertain_receipt_without_retry(self):
        self.allow()
        with self.assertLogs('freevideo_engine.agent.cloud_images', level='WARNING'), patch.object(
                self.jobs, '_finished', side_effect=JobError('cloud_storage', 'Stop before final receipt')):
            job = self.submit()
            self.assertTrue(self.done.wait(3))
        reopened = CloudImageJobs(self.jobs.port)
        result = self.read(job['id'], reopened)
        self.assertEqual(result['status'], 'interrupted')
        self.assertEqual(result['error']['code'], 'cloud_interrupted')
        self.assertIn('before submitting', result['error']['next'])
        self.assertEqual(reopened.submit(dict(backend=cloud.AUTH, prompt='Kite above a park'), ref='once', client='test-agent'), result)
        self.provider.assert_awaited_once()

    def test_in_flight_replay_and_cancel_share_the_same_receipt(self):
        self.allow()
        entered = threading.Event()

        async def waiting(_endpoint, _key, _payload, stop):
            entered.set()
            await asyncio.to_thread(stop.wait, 3)
            raise xai_image.ProviderError('cancelled')

        self.provider.side_effect = waiting
        job = self.submit()
        self.assertTrue(entered.wait(3))
        self.assertEqual(self.submit()['id'], job['id'])
        self.assertEqual(self.jobs.cancel(job['id'], client='test-agent')['status'], 'cancelled')
        self.assertEqual(self.read(job['id'])['status'], 'cancelled')
        self.assertEqual(self.submit()['status'], 'cancelled')
        self.provider.assert_awaited_once()


if __name__ == '__main__':
    unittest.main()
