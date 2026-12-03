"""Password hashing + tokens + wrong-password limiter for the account site.

The hash format MUST stay identical to src/gate_anpr/dashboard/security.py:
the gate dashboard checks these hashes after syncing them
(tests/test_admin_site.py checks that both sides agree).
"""

import hashlib
import hmac
import secrets
import threading
import time

ITERATIONS = 240_000
MIN_PASSWORD = 8
MAX_FAILURES = 5
FAILURE_WINDOW = 300.0
WEAK = {"password", "password1", "12345678", "123456789", "qwertyui", "admin123", "anpr1234", "11111111"}


def hash_password(password, salt=None, iterations=ITERATIONS):
    salt = salt or secrets.token_bytes(16)
    digest = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), salt, iterations)
    return f"pbkdf2_sha256${iterations}${salt.hex()}${digest.hex()}"


def check_password(password, stored):
    try:
        algo, iterations, salt, digest = stored.split("$")
        if algo != "pbkdf2_sha256":
            return False
        test = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), bytes.fromhex(salt), int(iterations))
        return hmac.compare_digest(test.hex(), digest)
    except (ValueError, AttributeError):
        return False


DUMMY_HASH = hash_password(secrets.token_hex(16))


def new_token():
    return secrets.token_urlsafe(32)


def token_hash(token):
    return hashlib.sha256(token.encode("utf-8")).hexdigest()


def same_secret(a, b):
    """Constant-time comparison of two secrets (False when either is empty)."""
    return bool(a) and bool(b) and hmac.compare_digest(str(a).encode(), str(b).encode())


def password_problem(password):
    if len(password) < MIN_PASSWORD:
        return f"Password must be at least {MIN_PASSWORD} characters."
    if len(password) > 256:
        return "Password is too long."
    if password.lower() in WEAK:
        return "That password is too easy to guess."
    return ""


class FailureLimiter:
    def __init__(self, max_failures=MAX_FAILURES, window=FAILURE_WINDOW):
        self.max_failures, self.window = max_failures, window
        self.failures = {}
        self.lock = threading.Lock()

    def blocked_for(self, key):
        now = time.time()
        with self.lock:
            recent = [t for t in self.failures.get(key, []) if now - t < self.window]
            self.failures[key] = recent
            if len(recent) >= self.max_failures:
                return int(self.window - (now - recent[0])) + 1
        return 0

    def failed(self, key):
        with self.lock:
            self.failures.setdefault(key, []).append(time.time())

    def left(self, key):
        with self.lock:
            return self.max_failures - len(self.failures.get(key, []))

    def reset(self, key):
        with self.lock:
            self.failures.pop(key, None)
