"""Pull the user accounts from the account site (admin_site/, on Render).

When the dashboard is linked (config/account_sync.json, made by
`python dashboard.py --link-account-server URL`), the account site is the
master copy of the accounts: every minute the dashboard fetches the list over
HTTPS with the sync key and makes its own accounts equal to it. The local copy
is what sign-in checks, so the gate keeps working when the internet or the
account site is down.

Safety: a list is refused (and the last good copy kept) when it
  * has no active admin, or an account that does not look valid, or
  * comes from a different database than the one linked (Render's free
    Postgres is deleted after ~44 days: a fresh, empty database must never
    wipe the gate's accounts). Link again to accept the new database.
"""

import json
import logging
import os
import socket
import threading
import time
import urllib.error
import urllib.request

from .. import config as cfgmod
from .appdb import AppError

log = logging.getLogger("anpr.dashboard.sync")

LINK_FILE = os.path.join(cfgmod.ROOT_DIR, "config", "account_sync.json")
INTERVAL = 60.0
USER_AGENT = "gate-anpr-dashboard/2"


def link_file():
    """config/account_sync.json, or ANPR_ACCOUNT_LINK (another link file, e.g. for a test site)."""
    return os.environ.get("ANPR_ACCOUNT_LINK") or LINK_FILE


class SyncError(Exception):
    pass


def load_link(path=None):
    path = path or link_file()
    try:
        with open(path, encoding="utf-8") as f:
            data = json.load(f)
    except (OSError, ValueError):
        return None
    return data if data.get("url") and data.get("key") else None


def save_link(data, path=None):
    path = path or link_file()
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)
    os.replace(tmp, path)


def remove_link(path=None):
    path = path or link_file()
    try:
        os.remove(path)
        return True
    except OSError:
        return False


def default_gate_name():
    return socket.gethostname() or "gate"


def fetch_accounts(url, key, gate_name, timeout=75.0):
    """GET <url>/api/sync/accounts. The timeout is long because a sleeping
    free Render service takes up to a minute to wake up."""
    req = urllib.request.Request(url.rstrip("/") + "/api/sync/accounts", headers={
        "Authorization": f"Bearer {key}", "X-Gate-Name": gate_name, "X-Gate-Version": USER_AGENT,
        "User-Agent": USER_AGENT, "Accept": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            payload = json.loads(r.read().decode("utf-8"))
    except urllib.error.HTTPError as e:
        try:
            msg = json.loads(e.read().decode("utf-8")).get("error", "")
        except (ValueError, OSError):
            msg = ""
        if e.code == 401:
            raise SyncError("the sync key was refused - check SYNC_KEY on Render and link again") from None
        raise SyncError(f"account site answered {e.code} {msg}".strip()) from None
    except (urllib.error.URLError, OSError, ValueError) as e:
        reason = getattr(e, "reason", e)
        raise SyncError(f"cannot reach the account site ({reason})") from None
    if not isinstance(payload, dict) or not isinstance(payload.get("users"), list) or not payload.get("instance_id"):
        raise SyncError("unexpected answer from the account site")
    return payload


def summarize(users):
    admins = [u["username"] for u in users if u.get("role") == "admin" and u.get("active")]
    operators = [u["username"] for u in users if u.get("role") == "operator" and u.get("active")]
    disabled = [u["username"] for u in users if not u.get("active")]
    return admins, operators, disabled


class AccountSync(threading.Thread):
    def __init__(self, appdb, link, interval=INTERVAL):
        super().__init__(name="account-sync", daemon=True)
        self.appdb = appdb
        self.link = link
        self.interval = interval
        self.stop_event = threading.Event()

    def sync_once(self):
        """One pull. Returns the change counts, or raises SyncError (status
        is recorded in the dashboard database either way)."""
        now = time.time()
        meta = self.appdb.get_meta()
        try:
            payload = fetch_accounts(self.link["url"], self.link["key"], self.link.get("gate_name") or default_gate_name())
            if payload["instance_id"] != self.link.get("instance_id"):
                raise SyncError("the account site has a NEW database (it was reset or recreated) - the gate keeps its "
                                "current accounts. Run `python dashboard.py --link-account-server` again to accept it.")
            revision = str(payload.get("revision", ""))
            changes = None
            if revision != meta.get("sync_revision") or meta.get("sync_instance") != payload["instance_id"]:
                try:
                    changes = self.appdb.replace_users(payload["users"])
                except AppError as e:
                    raise SyncError(f"refused the account list: {e}") from None
                if any(changes.values()):
                    self.appdb.audit("", "accounts.sync", ", ".join(f"{k} {v}" for k, v in changes.items() if v))
                    log.info("accounts synced: %s", changes)
            self.appdb.set_meta(sync_last_ok=now, sync_last_attempt=now, sync_error="", sync_revision=revision,
                                sync_instance=payload["instance_id"], sync_users=len(payload["users"]))
            return changes
        except SyncError as e:
            if meta.get("sync_error") != str(e):
                log.warning("account sync: %s", e)
                self.appdb.audit("", "accounts.sync_failed", str(e))
            self.appdb.set_meta(sync_last_attempt=now, sync_error=str(e))
            raise

    def run(self):
        while not self.stop_event.is_set():
            try:
                self.sync_once()
            except SyncError:
                pass
            except Exception:
                log.exception("account sync failed")
            self.stop_event.wait(self.interval)

    def stop(self):
        self.stop_event.set()
