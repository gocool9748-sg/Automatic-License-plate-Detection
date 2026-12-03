"""Password hashing, session tokens and the wrong-password limiter."""

import hashlib
import hmac
import secrets
import threading
import time

ITERATIONS = 240_000
MIN_PASSWORD = 8
MAX_FAILURES = 5            # wrong passwords from one address ...
FAILURE_WINDOW = 300.0      # ... within this many seconds -> blocked for the rest of it


def hash_password(password, salt=None, iterations=ITERATIONS):
    salt = salt or secrets.token_bytes(16)
    digest = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), salt, iterations)
    return f"pbkdf2_sha256${iterations}${salt.hex()}${digest.hex()}"


def check_password(password, stored):
    try:
        algo, iterations, salt, digest = stored.split("$")
        if algo != "pbkdf2_sha256":
            return False
        test = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"),
                                   bytes.fromhex(salt), int(iterations))
        return hmac.compare_digest(test.hex(), digest)
    except (ValueError, AttributeError):
        return False


# Compared against when the user name does not exist, so a wrong name takes as
# long as a wrong password (user names cannot be probed by timing).
DUMMY_HASH = hash_password(secrets.token_hex(16))


def new_token():
    return secrets.token_urlsafe(32)


def token_hash(token):
    """Sessions are stored by hash: a copy of the database cannot be used to log in."""
    return hashlib.sha256(token.encode("utf-8")).hexdigest()


def password_problem(password):
    """Why a new password is not acceptable, or '' when it is."""
    if len(password) < MIN_PASSWORD:
        return f"Password must be at least {MIN_PASSWORD} characters."
    if len(password) > 256:
        return "Password is too long."
    if password.lower() in {"password", "password1", "12345678", "123456789", "qwertyui",
                            "admin123", "anpr1234", "11111111"}:
        return "That password is too easy to guess."
    return ""


class FailureLimiter:
    def __init__(self, max_failures=MAX_FAILURES, window=FAILURE_WINDOW):
        self.max_failures = max_failures
        self.window = window
        self.failures = {}
        self.lock = threading.Lock()

    def blocked_for(self, address):
        """Seconds this address must wait before trying again (0 = may try)."""
        now = time.time()
        with self.lock:
            recent = [t for t in self.failures.get(address, []) if now - t < self.window]
            self.failures[address] = recent
            if len(recent) >= self.max_failures:
                return int(self.window - (now - recent[0])) + 1
        return 0

    def failed(self, address):
        with self.lock:
            self.failures.setdefault(address, []).append(time.time())

    def reset(self, address):
        with self.lock:
            self.failures.pop(address, None)
