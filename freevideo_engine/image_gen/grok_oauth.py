"""Sign in to xAI with the OAuth device flow and keep a FreeVideo-only grant."""
from contextlib import ExitStack, contextmanager
import json
import os
from pathlib import Path
import re
import stat
import threading
import time
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode, urlsplit
from urllib.request import HTTPRedirectHandler, Request, build_opener
from uuid import uuid4

from ..agent.private_file import create
from ..locking import runtime_lock


# Public client and scopes used by Hermes's xAI device authorization flow.
CLIENT_ID = 'b1a00492-073a-47ea-816f-4c329264a828'
SCOPE = 'openid profile email offline_access grok-cli:access api:access'
DEVICE_URL = 'https://auth.x.ai/oauth2/device/code'
TOKEN_URL = 'https://auth.x.ai/oauth2/token'
DEVICE_GRANT = 'urn:ietf:params:oauth:grant-type:device_code'
TIMEOUT = 20
TOKEN_SKEW = 60
MAX_RESPONSE = 64 * 1024


class ProviderError(RuntimeError):
    def __init__(self, code):
        super().__init__(code)
        self.code = code


class _NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, request, response, code, message, headers, url):
        return None


def _request(url, data):
    """Post a form only to xAI auth endpoints. Never forward codes or refresh tokens."""
    if url not in (DEVICE_URL, TOKEN_URL):
        raise ProviderError('cloud_failed')
    request = Request(url, data=urlencode(data).encode('ascii'), headers={
        'Accept': 'application/json', 'Content-Type': 'application/x-www-form-urlencoded', 'User-Agent': 'FreeVideo',
    })
    try:
        try:
            response = build_opener(_NoRedirect()).open(request, timeout=TIMEOUT)
        except HTTPError as error:
            response = error
        with response:
            status = response.getcode()
            raw = response.read(MAX_RESPONSE + 1)
    except (TimeoutError, URLError, OSError) as error:
        code = 'cloud_timeout' if isinstance(getattr(error, 'reason', error), TimeoutError) else 'cloud_failed'
        raise ProviderError(code) from None
    try:
        value = json.loads(raw) if len(raw) <= MAX_RESPONSE else None
    except (ValueError, UnicodeError):
        value = None
    return status, value if isinstance(value, dict) else {}


def _verification_url(value):
    if not isinstance(value, str) or len(value) > 2048 or any(c.isspace() for c in value) or '\\' in value:
        return None
    try:
        url = urlsplit(value)
    except ValueError:
        return None
    if url.scheme == 'https' and url.netloc in ('auth.x.ai', 'accounts.x.ai') and url.path.startswith('/'):
        return value
    return None


def _secret(value):
    return value if isinstance(value, str) and 0 < len(value) <= 16384 and all(32 < ord(c) < 127 for c in value) else None


def _seconds(value, upper):
    try:
        count = int(value)
    except (ValueError, TypeError, OverflowError):
        return None
    return count if not isinstance(value, bool) and 0 < count <= upper else None


def _tokens(value, old_refresh=None):
    access = _secret(value.get('access_token'))
    refresh = _secret(value.get('refresh_token')) if 'refresh_token' in value else old_refresh
    kind = value.get('token_type', 'Bearer')
    if not access or not refresh or not isinstance(kind, str) or kind.lower() != 'bearer':
        raise ProviderError('cloud_failed')
    lifetime = _seconds(value.get('expires_in'), 365 * 86400) or 300
    return {'access_token': access, 'refresh_token': refresh, 'expires_at': time.time() + lifetime}


def _code(status, value):
    if status in (402, 403):
        return 'grok_entitlement'
    if status == 429:
        return 'cloud_rate_limit'
    if value.get('error') in ('access_denied', 'expired_token', 'invalid_grant') or status == 401:
        return 'grok_login_required'
    return 'cloud_failed'


def _safe_kind(info, test):
    return test(info.st_mode) and not getattr(info, 'st_file_attributes', 0) & 0x400


class GrokOAuth:
    def __init__(self, home):
        self.home = Path(home).absolute()
        self.path = self.home / 'auth.json'
        self.login_marker = self.home / 'login.json'
        self.lock = threading.Lock()
        self.attempt = None
        self.login_status = None

    def _check_home(self):
        info = self.home.lstat()
        if not _safe_kind(info, stat.S_ISDIR):
            raise OSError('Expected a private OAuth folder')
        if os.name != 'nt' and (info.st_mode & 0o077 or info.st_uid != os.geteuid()):
            raise OSError('Expected a private OAuth folder')

    @contextmanager
    def _store_lock(self, stop):
        """Serialize refresh exchanges across processes sharing the credential file."""
        try:
            self.home.mkdir(parents=True, exist_ok=True, mode=0o700)
            self._check_home()
            lock_path = self.home / 'auth.lock'
            try:
                lock_info = lock_path.lstat()
            except FileNotFoundError:
                pass
            else:
                if not _safe_kind(lock_info, stat.S_ISREG):
                    raise OSError('Expected a regular lock file')
            deadline = time.monotonic() + TIMEOUT + 2
            with ExitStack() as stack:
                while not stop.is_set():
                    try:
                        stack.enter_context(runtime_lock(lock_path, inherit=False, wait_seconds=.15))
                    except BlockingIOError:
                        if time.monotonic() >= deadline:
                            raise ProviderError('cloud_timeout') from None
                    else:
                        break
                if stop.is_set():
                    raise ProviderError('cancelled')
                yield
        except OSError:
            raise ProviderError('cloud_failed') from None

    def _load_json(self, path):
        try:
            self._check_home()
            before = path.lstat()
            if (not _safe_kind(before, stat.S_ISREG) or before.st_size > MAX_RESPONSE
                    or (os.name != 'nt' and (before.st_mode & 0o077 or before.st_uid != os.geteuid()))):
                raise OSError('Expected a private OAuth credential file')
            flags = os.O_RDONLY | getattr(os, 'O_BINARY', 0) | getattr(os, 'O_NOFOLLOW', 0)
            with os.fdopen(os.open(path, flags), 'rb') as stream:
                if not os.path.samestat(before, os.fstat(stream.fileno())):
                    raise OSError('OAuth credential file changed')
                raw = stream.read(MAX_RESPONSE + 1)
            value = json.loads(raw) if len(raw) <= MAX_RESPONSE else None
        except FileNotFoundError:
            return None
        except (OSError, ValueError, UnicodeError):
            raise ProviderError('cloud_failed') from None
        if not isinstance(value, dict):
            raise ProviderError('cloud_failed')
        return value

    def _load(self):
        value = self._load_json(self.path)
        if value is None:
            return None
        if not _secret(value.get('access_token')) or not _secret(value.get('refresh_token')):
            raise ProviderError('cloud_failed')
        expiry = value.get('expires_at')
        if type(expiry) not in (int, float) or not 0 <= expiry <= 10 ** 11:
            raise ProviderError('cloud_failed')
        return value

    def _save(self, value, path=None):
        temporary = self.home / f'auth-{uuid4().hex}.tmp'
        try:
            with os.fdopen(create(temporary), 'w', encoding='utf-8') as stream:
                json.dump(value, stream)
                stream.flush()
                os.fsync(stream.fileno())
            target = self.path if path is None else path
            deadline = time.monotonic() + 1
            while True:
                try:
                    os.replace(temporary, target)
                    break
                except PermissionError:
                    if os.name != 'nt' or time.monotonic() >= deadline:
                        raise
                    time.sleep(.025)
        finally:
            temporary.unlink(missing_ok=True)

    def status(self, refresh=False):
        with self.lock:
            if self.attempt is not None:
                return dict(self.login_status)
            login_status = self.login_status
        try:
            if refresh:
                self.token(threading.Event())
            elif self._load() is None:
                return dict(login_status or {'state': 'signed_out'})
        except ProviderError as error:
            if error.code == 'grok_login_required':
                return dict(login_status or {'state': 'signed_out'})
            return {'state': 'error', 'code': error.code}
        return {'state': 'ready'}

    def login(self):
        with self.lock:
            if self.attempt is None:
                self.attempt = threading.Event()
                self.login_status = {'state': 'signing_in'}
                thread = threading.Thread(target=self._login, args=(self.attempt,), daemon=True, name='freevideo-grok-login')
                thread.start()
            return dict(self.login_status)

    def _login(self, stop):
        try:
            marker = {'attempt': uuid4().hex}
            with self._store_lock(stop):
                self._save(marker, self.login_marker)
            status, value = _request(DEVICE_URL, {'client_id': CLIENT_ID, 'scope': SCOPE})
            if status != 200:
                raise ProviderError(_code(status, value))
            code = _secret(value.get('device_code'))
            user_code = value.get('user_code')
            primary = _verification_url(value.get('verification_uri'))
            uri = _verification_url(value.get('verification_uri_complete')) or primary
            lifetime = _seconds(value.get('expires_in'), 3600)
            interval = _seconds(value.get('interval', 5), 600)
            if (not code or not uri or not primary or not isinstance(user_code, str)
                    or not re.fullmatch(r'[A-Za-z0-9-]{3,64}', user_code) or not lifetime or not interval):
                raise ProviderError('cloud_failed')
            with self.lock:
                if self.attempt is not stop:
                    return
                self.login_status = {'state': 'signing_in', 'verification_uri': uri, 'user_code': user_code,
                                     'expires_at': time.time() + lifetime}
            value = self._poll(code, lifetime, interval, stop)
            with self._store_lock(stop):
                with self.lock:
                    if self.attempt is not stop:
                        return
                    if self._load_json(self.login_marker) != marker:
                        raise ProviderError('cancelled')
                    self._save(value)
                    self.login_marker.unlink(missing_ok=True)
            result = None
        except ProviderError as error:
            state = 'signed_out' if error.code in ('grok_login_required', 'cancelled') else 'error'
            code = 'grok_login_failed' if error.code in ('cloud_failed', 'cloud_timeout') else error.code
            result = {'state': state, 'code': code}
        with self.lock:
            if self.attempt is stop:
                self.attempt = None
                self.login_status = result

    @staticmethod
    def _poll(code, lifetime, interval, stop):
        deadline = time.monotonic() + lifetime
        form = {'grant_type': DEVICE_GRANT, 'client_id': CLIENT_ID, 'device_code': code}
        while True:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise ProviderError('cloud_timeout')
            if stop.wait(min(interval, remaining)):
                raise ProviderError('cancelled')
            if time.monotonic() >= deadline:
                raise ProviderError('cloud_timeout')
            try:
                status, value = _request(TOKEN_URL, form)
            except ProviderError:
                interval = min(interval * 2, 600)
                continue
            if status == 200:
                return _tokens(value)
            error = value.get('error')
            if error == 'slow_down' or status == 429:
                interval += 5
            elif status >= 500:
                interval = min(interval * 2, 600)
            elif error != 'authorization_pending':
                raise ProviderError(_code(status, value))

    def close(self):
        with self.lock:
            if self.attempt is not None:
                self.attempt.set()
                self.attempt = None
            self.login_status = None

    def logout(self):
        self.close()
        with self._store_lock(threading.Event()):
            self.path.unlink(missing_ok=True)
            self.login_marker.unlink(missing_ok=True)
        return {'state': 'signed_out'}

    def token(self, stop):
        with self._store_lock(stop):
            value = self._load()
            if value is None:
                raise ProviderError('grok_login_required')
            if value['expires_at'] <= time.time() + TOKEN_SKEW:
                status, response = _request(TOKEN_URL, {'grant_type': 'refresh_token', 'client_id': CLIENT_ID,
                                                        'refresh_token': value['refresh_token']})
                if status != 200:
                    code = _code(status, response)
                    if code == 'grok_login_required':
                        self.path.unlink(missing_ok=True)
                    raise ProviderError(code)
                value = _tokens(response, value['refresh_token'])
                # Persist a rotated grant even if this image job was cancelled during refresh.
                self._save(value)
            if stop.is_set():
                raise ProviderError('cancelled')
            return value['access_token']

    def forget_access(self, token):
        """Mark a rejected access token expired. A future image job may refresh it."""
        with self._store_lock(threading.Event()):
            value = self._load()
            if value is not None and value['access_token'] == token and value['expires_at'] != 0:
                self._save({**value, 'expires_at': 0})
