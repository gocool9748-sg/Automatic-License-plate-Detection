"""Dashboard logins: user accounts, sessions and brute-force protection.

Accounts live in config/dashboard_users.json (not in git). Passwords are never
stored - only a salted PBKDF2-SHA256 hash. Manage them with

    python dashboard.py --add-user NAME       (also changes an existing password)
    python dashboard.py --remove-user NAME
    python dashboard.py --list-users

Sessions are random tokens kept in memory (restarting the dashboard logs
everyone out) and sent as an HttpOnly, SameSite=Strict cookie.
"""

import hashlib
import hmac
import json
import os
import secrets
import threading
import time

ITERATIONS = 240_000
SESSION_SECONDS = 12 * 3600
MAX_FAILURES = 5            # wrong passwords from one address ...
FAILURE_WINDOW = 300.0      # ... within this many seconds -> blocked for the rest of it
MIN_PASSWORD = 8
COOKIE = "anpr_session"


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


# A real hash to compare against when the user name does not exist, so a
# wrong name takes as long as a wrong password (names cannot be probed).
_DUMMY = hash_password(secrets.token_hex(16))


class UserStore:
    def __init__(self, path):
        self.path = path

    def load(self):
        if not os.path.isfile(self.path):
            return {}
        with open(self.path, encoding="utf-8") as f:
            data = json.load(f)
        return {k: v for k, v in (data.get("users") or {}).items() if isinstance(v, dict)}

    def _save(self, users):
        os.makedirs(os.path.dirname(os.path.abspath(self.path)), exist_ok=True)
        tmp = self.path + ".tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump({"users": users}, f, indent=2)
        os.replace(tmp, self.path)

    def set_password(self, name, password):
        name = name.strip()
        if not name or len(name) > 64 or any(c.isspace() for c in name):
            raise ValueError("user name must be 1-64 characters without spaces")
        if len(password) < MIN_PASSWORD:
            raise ValueError(f"password must be at least {MIN_PASSWORD} characters")
        users = self.load()
        created = users.get(name, {}).get("created", time.strftime("%Y-%m-%d %H:%M:%S"))
        users[name] = {"hash": hash_password(password), "created": created}
        self._save(users)

    def remove(self, name):
        users = self.load()
        if name not in users:
            return False
        del users[name]
        self._save(users)
        return True

    def verify(self, name, password):
        user = self.load().get(name)
        ok = check_password(password, user["hash"] if user else _DUMMY)
        return bool(user) and ok


class Auth:
    """Login checks + in-memory sessions + per-address failure limit."""

    def __init__(self, users, session_seconds=SESSION_SECONDS):
        self.users = users
        self.session_seconds = session_seconds
        self.sessions = {}      # token -> (user, expires)
        self.failures = {}      # address -> [times of wrong passwords]
        self.lock = threading.Lock()

    def blocked_for(self, address):
        """Seconds this address must wait before trying again (0 = may try)."""
        now = time.time()
        with self.lock:
            recent = [t for t in self.failures.get(address, []) if now - t < FAILURE_WINDOW]
            self.failures[address] = recent
            if len(recent) >= MAX_FAILURES:
                return int(FAILURE_WINDOW - (now - recent[0])) + 1
        return 0

    def login(self, name, password, address):
        """Returns a session token, or None for a wrong name / password."""
        if self.users.verify(name, password):
            with self.lock:
                self.failures.pop(address, None)
                token = secrets.token_urlsafe(32)
                self.sessions[token] = (name, time.time() + self.session_seconds)
                return token
        with self.lock:
            self.failures.setdefault(address, []).append(time.time())
        return None

    def user_for(self, token):
        if not token:
            return None
        with self.lock:
            entry = self.sessions.get(token)
            if not entry:
                return None
            name, expires = entry
            if expires < time.time():
                del self.sessions[token]
                return None
        # A removed account loses its open sessions too.
        if name not in self.users.load():
            self.logout(token)
            return None
        return name

    def logout(self, token):
        with self.lock:
            self.sessions.pop(token, None)
