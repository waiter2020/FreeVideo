"""CPU coverage for planning, pinning and replaying Agent video model selections."""
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import RLock
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from freevideo_engine import comfy_h3_runtime, fast_tier
from freevideo_engine.agent import spec, video_models
from freevideo_engine.agent.jobs import Jobs
from freevideo_engine.agent.routes import plan
from freevideo_engine.chain_plan import FULL_PART_FRAMES, MAX_PARTS
from freevideo_engine.geometry import geometry


class Port:
    def __init__(self, root):
        self.input_root = self.output_root = Path(root)
        self.capabilities = {'status': 'unavailable'}
        self.runner = SimpleNamespace(lock=RLock(), max_parts=MAX_PARTS, full_part_frames=FULL_PART_FRAMES)

    def capability_snapshot(self, query):
        return self.capabilities

    def chain_runner(self):
        return self.runner

    def check(self, request):
        pass


class VideoModelTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory()))
        self.port = Port(self.root)
        self.vdn = dict(id='vdn', backend='vdn', ready=True, revision='a' * 64)
        self.native = dict(id='b' * 24, backend='comfy_h3', active=True, ready=True, variant='fl2va', revision='b' * 64)
        self.pi = dict(id='fast4', backend='pi_h3', ready=True, revision='c' * 64, fast_mode='fast4', package_id='d' * 32)
        self.catalog = self.enterContext(patch.object(video_models, 'catalog', return_value=[self.vdn, self.native, self.pi]))

    def test_legacy_workflows_bypass_an_active_native_profile(self):
        normalized = spec.normalize(dict(prompt='A tree'), port=self.port)
        original = spec.comfy_prompt(normalized, '1', prompt='A tree', assets=[])
        refine = spec.upscale_prompt('1', 'preview.mp4')

        def lookup(identity):
            self.fail('VDN workflows must bypass native preset lookup')

        for workflow in (original, refine):
            payload = {'prompt': workflow}
            self.assertEqual(workflow['1']['inputs']['native_h3_preset'], '')
            self.assertIs(comfy_h3_runtime.expand_prompt(payload, lookup), payload)
        self.catalog.assert_not_called()

    def test_auto_uses_native_only_for_a_compatible_request(self):
        request = dict(prompt='A tree', seconds=5, model_selection=dict(mode='auto'))
        chosen = plan(self.port, request)
        self.assertEqual(chosen['spec']['resolved_model']['id'], self.native['id'])
        self.assertEqual(chosen['sampling']['total_steps'], 20)
        self.assertFalse(chosen['sampling']['two_pass'])
        self.assertTrue(chosen['chain_plan']['single'])
        self.assertEqual(chosen['geometry']['frames'], geometry(seconds=5)['frames'])
        self.assertEqual(chosen['sampling']['first_pass']['width'], chosen['geometry']['width'])
        for extra in (dict(seconds=40), dict(quality='light'), dict(preview=True)):
            with self.subTest(extra=extra):
                chosen = spec.normalize(dict(request, **extra), port=self.port)
                self.assertEqual(chosen['resolved_model']['backend'], 'vdn')

    def test_native_requested_media_and_revisions_are_checked_in_plan(self):
        selection = dict(mode='explicit', id=self.native['id'], revision=self.native['revision'])
        request = dict(prompt='A tree', seconds=5, model_selection=selection, sampling=dict(base_steps=17))
        chosen = plan(self.port, request)
        self.assertEqual(chosen['sampling']['total_steps'], 17)
        graph = spec.comfy_prompt(chosen['spec'], '1', prompt='A tree', assets=[])
        self.assertEqual(graph['1']['inputs']['native_h3_preset'], self.native['id'])
        self.assertEqual(graph['1']['inputs']['video_model_revision'], self.native['revision'])
        with self.assertRaisesRegex(spec.SpecError, 'Ref2VA'):
            plan(self.port, dict(request, media=dict(references=[{'file': 'uploaded.png'}])))
        with self.assertRaisesRegex(spec.SpecError, 'current revision'):
            plan(self.port, dict(request, model_selection=dict(selection, revision='9' * 64)))

    def test_pi_uses_the_fast_capability_row_and_one_clip(self):
        frames = geometry(seconds=10)['frames']
        self.port.capabilities = dict(status='ready', revision='grid', sizes=[dict(width=1344, height=768)],
                                      lengths=[dict(frames=frames)], fast_modes={
                                          'fast4': dict(listed=True, max_frames=[frames], estimate_seconds=[[42]])})
        request = dict(prompt='A tree', seconds=10, model_selection=dict(mode='explicit', id='fast4'))
        chosen = plan(self.port, request)
        graph = spec.comfy_prompt(chosen['spec'], '1', prompt='A tree', assets=[])
        self.assertEqual(chosen['sampling']['total_steps'], 4)
        self.assertEqual(chosen['estimate']['seconds'], 42)
        self.assertEqual(graph['1']['inputs']['fast_mode'], 'fast4')
        self.assertEqual(graph['1']['inputs']['video_package'], self.pi['package_id'])
        self.assertEqual(graph['1']['inputs']['native_h3_preset'], '')
        with self.assertRaisesRegex(spec.SpecError, 'as one clip'):
            plan(self.port, dict(request, seconds=11))

    def test_engine_executor_preserves_model_identity_and_rejects_incompatible_sampling(self):
        from freevideo_engine.tasks.engine_chain import graph_inputs
        from freevideo_engine.tasks.engine_executor import EngineExecutor

        request = dict(prompt='A tree', seconds=10, model_selection=dict(mode='explicit', id='fast4'))
        normalized = spec.normalize(request, port=self.port)
        graph, _ = EngineExecutor(None, None).request(normalized, '1', 'A tree', [])
        inputs = graph_inputs(graph, '1', None)
        self.assertEqual(inputs['native_h3_preset'], '')
        self.assertEqual(inputs['video_model_revision'], self.pi['revision'])
        self.assertEqual(inputs['video_package'], self.pi['package_id'])
        self.assertEqual(inputs['fast_mode'], 'fast4')
        for extra in (dict(block_seconds=5), dict(sampling=dict(step_cache='fbcache')), dict(quality='fast')):
            with self.subTest(extra=extra), self.assertRaises(spec.SpecError):
                spec.normalize(dict(request, **extra), port=self.port)

    def test_fast_level_with_model_selection_resolves_a_two_step_package(self):
        fast = dict(self.pi, fast_mode='fast2', id='fast2')
        self.catalog.return_value.append(fast)
        request = dict(prompt='A tree', quality='fast', model_selection=dict(mode='auto'))
        normalized = spec.normalize(request, port=self.port)
        self.assertEqual(normalized['resolved_model']['id'], fast['id'])
        self.assertEqual(normalized['base_steps'], 2)
        with self.assertRaises(spec.SpecError):
            spec.normalize(dict(request, model_selection=dict(mode='explicit', id='vdn')), port=self.port)

    def test_accepted_model_is_saved_and_replay_does_not_resolve_again(self):
        jobs = Jobs(self.port, self.root / 'receipts')
        self.addCleanup(jobs.close)
        request = dict(prompt='A tree', seconds=5, ref='same-request', model_selection=dict(mode='auto'))
        rows, replay = jobs.submit_request(request, client='fixture')
        self.assertFalse(replay)
        accepted = rows[0]
        self.assertEqual(accepted['spec']['resolved_model']['id'], self.native['id'])
        restored = Jobs(self.port, jobs.directory)
        self.addCleanup(restored.close)
        self.catalog.return_value = [self.vdn]
        rows, replay = restored.submit_request(request, client='fixture')
        self.assertTrue(replay)
        self.assertEqual(rows[0]['id'], accepted['id'])
        self.assertEqual(rows[0]['spec']['resolved_model'], accepted['spec']['resolved_model'])

    def test_vdn_manifest_and_pi_package_changes_invalidate_the_expected_revision(self):
        cache = self.root / 'cache'
        cache.mkdir()
        manifest = cache / 'manifest.json'
        manifest.write_text('{}', encoding='utf-8')
        machine = dict(cache=str(cache), prepared_format='int8_convrot')
        opened = dict(package_id='d' * 32, bindings={'adapter': 'a'}, adapter_sha256='a', constants_sha256='b')
        current = video_models._vdn_revision(machine)
        fast = video_models._digest((current, fast_tier.snapshot(opened)))
        with (patch.object(video_models.comfy_bridge, 'installation', return_value=(self.root, machine)),
              patch.object(video_models.comfy_bridge, 'require_fast_model', return_value=opened)):
            video_models.recheck_vdn(current)
            video_models.recheck_vdn(fast, 'fast4', opened['package_id'])
            opened['bindings']['adapter'] = 'b'
            with self.assertRaisesRegex(ValueError, 'changed'):
                video_models.recheck_vdn(fast, 'fast4', opened['package_id'])
            manifest.write_text('{"changed": true}', encoding='utf-8')
            with self.assertRaisesRegex(ValueError, 'changed'):
                video_models.recheck_vdn(current)

    def test_native_revision_includes_the_vae_and_is_checked_before_loading(self):
        assets = {}
        for role in ('model', 'text_encoder', 'video_vae', 'audio_vae'):
            asset = self.root / (role + '.safetensors')
            asset.write_bytes(role.encode())
            assets[role] = str(asset)
        profile = dict(id=self.native['id'], preset='fl2va', assets=assets)
        revision = comfy_h3_runtime.profile_revision(profile)
        payload = {'prompt': {'1': {'class_type': 'FreeVideoGenerate', 'inputs': {
            'native_h3_preset': profile['id'], 'video_model_revision': revision, 'seconds': 5}}}}
        first = comfy_h3_runtime.expand_prompt(payload, lambda identity: profile)['prompt']
        self.assertEqual(first['freevideo_h3_1_models']['inputs']['revision'], revision)
        Path(assets['video_vae']).write_bytes(b'new VAE')
        second = comfy_h3_runtime.expand_prompt(payload, lambda identity: profile)['prompt']
        self.assertIn('model changed', second['1']['inputs']['native_h3_error'])


if __name__ == '__main__':
    unittest.main()
