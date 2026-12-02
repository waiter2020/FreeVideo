"""Exercise Hermes-compatible device authorization without contacting xAI."""
from concurrent.futures import ThreadPoolExecutor
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import threading
import time
import unittest
from unittest.mock import patch

from freevideo_engine.image_gen import grok_oauth


DEVICE = {
    'device_code': 'private-device-grant',
    'user_code': 'ABCD-1234',
    'verification_uri': 'https://accounts.x.ai/oauth2/device',
    'verification_uri_complete': 'https://accounts.x.ai/oauth2/device?user_code=ABCD-1234',
    'expires_in': 30,
    'interval': 1,
}
TOKENS = {'access_token': 'oauth-access', 'refresh_token': 'oauth-refresh', 'expires_in': 300}


class GrokOAuthTests(unittest.TestCase):
    def setUp(self):
        folder = self.enterContext(TemporaryDirectory(prefix='fv-grok-oauth-'))
        self.oauth = grok_oauth.GrokOAuth(Path(folder) / 'grok')
        self.addCleanup(self.oauth.close)

    def wait_until(self, predicate):
        deadline = time.monotonic() + 5
        while time.monotonic() < deadline:
            value = self.oauth.status()
            if predicate(value):
                return value
            time.sleep(.02)
        self.fail('Device flow did not reach the expected state')

    def save_expired(self):
        with self.oauth._store_lock(threading.Event()):
            self.oauth._save({**TOKENS, 'expires_at': 0})

    def test_device_grant_returns_public_fields_only_and_persists_oauth_tokens(self):
        expected_poll = {'grant_type': grok_oauth.DEVICE_GRANT, 'client_id': grok_oauth.CLIENT_ID,
                         'device_code': DEVICE['device_code']}
        with patch.object(grok_oauth, '_request', side_effect=[(200, DEVICE), (200, TOKENS)]) as request:
            self.assertEqual(self.oauth.status(), {'state': 'signed_out'})
            self.assertEqual(self.oauth.login(), {'state': 'signing_in'})
            pending = self.wait_until(lambda value: 'user_code' in value)
            self.assertEqual(pending['verification_uri'], DEVICE['verification_uri_complete'])
            self.assertEqual(pending['user_code'], 'ABCD-1234')
            self.assertGreater(pending['expires_at'], time.time())
            self.assertEqual(set(pending), {'state', 'verification_uri', 'user_code', 'expires_at'})
            self.wait_until(lambda value: value['state'] == 'ready')
            self.assertEqual(self.oauth.token(threading.Event()), TOKENS['access_token'])
            self.assertEqual(request.call_count, 2)
            self.assertEqual(request.call_args_list[0].args, (grok_oauth.DEVICE_URL, {
                'client_id': grok_oauth.CLIENT_ID, 'scope': grok_oauth.SCOPE}))
            self.assertEqual(request.call_args_list[1].args, (grok_oauth.TOKEN_URL, expected_poll))
        self.assertEqual(self.oauth.logout(), {'state': 'signed_out'})
        self.assertEqual(self.oauth.status(), {'state': 'signed_out'})

    def test_rejects_untrusted_verification_url_before_polling(self):
        bad = {**DEVICE, 'verification_uri': 'https://accounts.x.ai@evil.invalid/device',
               'verification_uri_complete': 'https://auth.x.ai.evil.invalid/device'}
        with patch.object(grok_oauth, '_request', return_value=(200, bad)) as request:
            self.oauth.login()
            state = self.wait_until(lambda value: value['state'] != 'signing_in')
            self.assertEqual(state, {'state': 'error', 'code': 'grok_login_failed'})
            self.assertEqual(request.call_count, 1)

    def test_logout_from_another_provider_discards_in_flight_device_exchange(self):
        entered, release = threading.Event(), threading.Event()

        def reply(url, _data):
            if url == grok_oauth.DEVICE_URL:
                return 200, DEVICE
            entered.set()
            release.wait(5)
            return 200, TOKENS

        with patch.object(grok_oauth, '_request', side_effect=reply):
            self.oauth.login()
            self.assertTrue(entered.wait(5))
            other = grok_oauth.GrokOAuth(self.oauth.home)
            other.logout()
            release.set()
            self.assertEqual(self.wait_until(lambda value: value['state'] != 'signing_in')['state'], 'signed_out')
            self.assertFalse(self.oauth.path.exists())

    def test_concurrent_refresh_rotates_once_and_preserves_new_token(self):
        self.save_expired()
        other = grok_oauth.GrokOAuth(self.oauth.home)
        token = {**TOKENS, 'access_token': 'new-access', 'refresh_token': 'new-refresh'}
        entered, release = threading.Event(), threading.Event()

        def refresh(_url, _data):
            entered.set()
            release.wait(5)
            return 200, token

        with patch.object(grok_oauth, '_request', side_effect=refresh) as request, ThreadPoolExecutor(2) as pool:
            first = pool.submit(self.oauth.token, threading.Event())
            self.assertTrue(entered.wait(5))
            second = pool.submit(other.token, threading.Event())
            release.set()
            self.assertEqual([first.result(5), second.result(5)], ['new-access', 'new-access'])
            request.assert_called_once_with(grok_oauth.TOKEN_URL, {
                'grant_type': 'refresh_token', 'client_id': grok_oauth.CLIENT_ID, 'refresh_token': TOKENS['refresh_token']})
        self.assertEqual(other._load()['refresh_token'], 'new-refresh')
        self.oauth.forget_access(TOKENS['access_token'])
        self.assertGreater(other._load()['expires_at'], time.time())

    def test_terminal_refresh_requires_sign_in_without_retrying(self):
        self.save_expired()
        with patch.object(grok_oauth, '_request', return_value=(400, {'error': 'invalid_grant'})) as request:
            for _ in range(2):
                with self.assertRaisesRegex(grok_oauth.ProviderError, '^grok_login_required$'):
                    self.oauth.token(threading.Event())
            self.assertEqual(request.call_count, 1)
        self.assertEqual(self.oauth.status(), {'state': 'signed_out'})

    def test_api_key_does_not_substitute_for_oauth(self):
        with patch.dict(os.environ, {'XAI_API_KEY': 'xai-irrelevant'}), patch.object(grok_oauth, '_request') as request:
            with self.assertRaisesRegex(grok_oauth.ProviderError, '^grok_login_required$'):
                self.oauth.token(threading.Event())
            request.assert_not_called()


if __name__ == '__main__':
    unittest.main()
