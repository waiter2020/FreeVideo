"""Shared request and MCP contracts for model selection and cloud images."""
import unittest
from unittest.mock import Mock, patch

from freevideo_engine.agent import mcp, schema
from freevideo_engine.agent.spec import SpecError


class ModelToolTests(unittest.TestCase):
    def setUp(self):
        self.client = Mock(call_headers=None)
        self.server = mcp.Server(self.client)

    def call(self, name, arguments):
        return self.server.call(1, name, arguments, None)

    def test_video_omission_and_explicit_selection(self):
        value = {'kind': 'generate', 'prompt': 'A kite'}
        schema.validate_job(value)
        schema.validate_job(dict(value, model_selection={'mode': 'auto'}))
        schema.validate_job(dict(value, model_selection={'mode': 'explicit', 'id': 'vdn', 'revision': 'a1'}))
        for bad in ({'mode': 'explicit'}, {'mode': 'auto', 'id': 'vdn'}, {'mode': 'remote'}):
            with self.subTest(selection=bad), self.assertRaises(SpecError):
                schema.validate_job(dict(value, model_selection=bad))

    def test_local_image_selection_is_distinct_from_legacy_family(self):
        value = {'kind': 'image', 'prompt': 'A kite'}
        schema.validate_job(dict(value, model='moss-image-sft'))
        schema.validate_job(dict(value, model_selection={'mode': 'explicit', 'id': 'builtin:moss-image-sft'}))
        with self.assertRaises(SpecError):
            schema.validate_job(dict(value, model='moss-image-sft', model_selection={'mode': 'auto'}))
        schema.validate(schema.image_result(), dict(file='image.png', url='/view', width=1024, height=1024,
            thumbnail='/view', package_id='builtin:moss-image-sft',
            model_used=dict(id='builtin:moss-image-sft', kind='image', backend='local',
                            family='moss-image-sft', revision='r1')))

    def test_model_catalog_and_image_plan_are_discoverable_and_dispatched(self):
        names = {row['name'] for row in mcp.listed_tools()}
        self.assertIn('freevideo_models', names)
        self.assertIn('freevideo_plan_image', mcp.hidden_tools())
        self.client.get.return_value = {'models': []}
        result = self.call('freevideo_models', {'kind': 'image'})
        self.assertEqual(result['structuredContent'], {'models': []})
        self.client.get.assert_called_once_with('/models', kind='image')

        self.client.plan.return_value = {'kind': 'image', 'width': 1024, 'height': 1024}
        args = {'prompt': 'A kite', 'model_selection': {'mode': 'auto'}}
        result = self.call('freevideo_call', {'tool': 'freevideo_plan_image', 'arguments': args})
        self.assertFalse(result['isError'])
        self.client.plan.assert_called_once_with(dict(args, kind='image'))

    def test_image_selection_observes_masks_and_family_limits(self):
        from freevideo_engine.agent import image_models, spec
        from freevideo_engine.image_gen.image_model import H3, QWEN

        catalog = [dict(id=family, family=family, ready=True, active=family == H3, revision='v1',
                        limits=image_models._limits(family)) for family in (H3, QWEN)]
        request = dict(kind='image', prompt='x' * 2048, model_selection=dict(mode='auto'), images=['one.png'])
        with patch.object(image_models, 'catalog', return_value=catalog):
            masked = spec.normalize(dict(request, mask='mask.png', width=2400, height=1792))
            self.assertEqual(image_models.resolve(None, masked)['family'], QWEN)
            with self.assertRaisesRegex(SpecError, '/mask'):
                image_models.resolve(None, dict(masked, model_selection=dict(mode='explicit', id=H3)))
            catalog[0]['active'], catalog[1]['active'] = False, True
            for extra in (dict(images=['ref.png'] * 16), dict(width=4096, height=4096)):
                sample = spec.normalize(dict(request, **extra))
                self.assertEqual(image_models.resolve(None, sample)['family'], H3)
        with self.assertRaises(SpecError):
            schema.validate(schema.cloud_image(), dict(backend='xai-api', prompt=request['prompt']))

    def test_cloud_submit_requires_provider_and_stable_ref(self):
        value = {'prompt': 'A kite', 'backend': 'xai-api', 'images': ['input.png']}
        self.assertTrue(self.call('freevideo_generate_cloud_image', value)['isError'])
        self.client.post.assert_not_called()
        self.client.post.return_value = {'id': 'ci' + '1' * 24, 'status': 'queued'}
        result = self.call('freevideo_generate_cloud_image', dict(value, ref='kite-1'))
        self.assertFalse(result['isError'])
        self.client.post.assert_called_once_with('/cloud-images', dict(value, ref='kite-1'))
        with self.assertRaises(SpecError):
            schema.validate_job(dict(value, kind='image'))

    def test_cloud_status_and_cancellation_have_local_contracts(self):
        identity = 'ci' + '1' * 24
        self.client.get.return_value = {'id': identity, 'status': 'running'}
        self.client.post.return_value = {'id': identity, 'status': 'cancelled'}
        self.assertFalse(self.call('freevideo_cloud_image_job', {'id': identity})['isError'])
        self.assertFalse(self.call('freevideo_cancel_cloud_image', {'id': identity})['isError'])
        self.client.get.assert_called_once_with('/cloud-images/' + identity)
        self.client.post.assert_called_once_with('/cloud-images/' + identity + '/cancel', {})
        for (method, path), definition in schema.contracts().items():
            if path.startswith('/cloud-images'):
                self.assertTrue(definition['local'], (method, path))
                self.assertTrue(definition.get('auth', True), (method, path))


if __name__ == '__main__':
    unittest.main()
