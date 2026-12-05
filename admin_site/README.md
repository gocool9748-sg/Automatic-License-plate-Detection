# Gate ANPR online sites (Render)

Two websites that share **one database**:

| Site | Address | For |
|---|---|---|
| **Accounts** | `https://gate-anpr-accounts.onrender.com` | Admins: add users, reset passwords, disable accounts, and see every sign-in on both sites (Audit log). |
| **Monitoring** | `https://gate-anpr-monitor.onrender.com` | Everyone: Live camera, Vehicle log with plate photos, Reports, Watchlist, Gate sync (admins). |

A user created on the accounts site can sign in to the monitoring site right
away with the same user name and password. Disabling a user or resetting
their password signs them out of both sites. Both sites run the same code
(`python -m admin_site`); the `SITE` setting (`accounts` / `monitor`) decides
which pages each one serves. `SITE=all` puts everything on one site.

Until a camera sends anything, the monitoring site's Live page shows
**"Connect a camera"** with the steps.

## How the data gets here

The gate PC runs the cameras and the recognition model (`python anpr.py`).
When the PC is linked to this site, `anpr.py` also starts an uploader
(`src/gate_anpr/cloud.py`) that **connects out** over HTTPS with the sync key:

* every new or changed vehicle (plate, details, the plate crop and a 480 px
  vehicle photo) within a few seconds;
* each camera's status and a still picture every 10 seconds;
* the accounts are fetched every minute, so the gate PC's own sign-in keeps
  working offline.

Nothing on the internet connects in to the gate PC. If the internet drops,
the uploader retries and then sends what it missed. Test runs (`--video`,
`--webcam`, `--source`) only upload with `--upload`.

## Deploy on Render (free plan)

1. Push the branch to GitHub: `git push`. Render redeploys automatically
   after every push to the branch it watches.
2. First time only: on <https://dashboard.render.com> choose **New → Blueprint**,
   pick this repository and the `gate-anpr-service` branch, then click
   **Apply**. This creates `gate-anpr-accounts-db` (free Postgres) and the
   free web services `gate-anpr-accounts` and `gate-anpr-monitor`. If the
   Blueprint already exists, open it and press **Manual sync** so Render adds
   the monitoring site. If Render gives a site a different address, update
   `MONITOR_URL` / `ACCOUNTS_URL` in the other site's Environment tab.
3. Copy **SETUP_TOKEN** from `gate-anpr-accounts` → **Environment**, open the
   accounts site, and create the first admin. Add users under **Users**.
4. On the gate PC, link it **to the monitoring site** once, then start the
   cameras:

   ```
   python dashboard.py --link-account-server https://gate-anpr-monitor.onrender.com
   python anpr.py
   ```

   The first command asks for **SYNC_KEY** (in `gate-anpr-accounts` →
   Environment; the monitoring site uses the same key). After that, Live on
   the monitoring site shows the cameras within seconds.

## Free plan limits

* **The database is 1 GB.** Photos are kept `IMAGE_DAYS` (5) days and
  vehicles `EVENT_DAYS` (30) days. Gate sync shows how full it is. About
  30 vehicles with photos use roughly 2–3 MB.
* **The free Postgres expires 30 days after creation**, and Render deletes it
  after a further 14 days unless you upgrade it. If that happens, the gate PC
  keeps its accounts, and the uploader re-sends the last day to the new
  database. Create the first admin again at `/setup`, then run
  `--link-account-server` again on the gate PC.
* **The service sleeps after 15 minutes with no traffic**, and the first page
  then takes up to about a minute. While the cameras run, the uploads keep it
  awake.
* **Time zone.** "Today" and the hours of the day use `TZ` (Asia/Kolkata).

## Security

* Every page, photo and camera picture needs a sign-in. Passwords are
  salted PBKDF2 hashes. Cookies are HttpOnly, SameSite=Strict and Secure,
  with HSTS and a strict Content-Security-Policy.
* **Roles.** Admins can manage users, the watchlist, Gate sync and the audit
  log. Operators (guards) can watch, search, export, correct plates and
  acknowledge alerts.
* **SYNC_KEY lets a gate PC upload vehicles and download the account list.**
  Keep it secret. If it leaks, change it on Render and link the gate PC
  again. On the gate PC it is saved in `config/account_sync.json`, which git
  ignores. `ANPR_ACCOUNT_LINK` can point to a different link file.
* After 5 wrong passwords, that address is blocked for 5 minutes. Wrong sync
  keys are also limited and logged.

## Run it locally

```
pip install "psycopg[binary]" PyYAML
set SYNC_KEY=some-long-random-text-1234
set SETUP_TOKEN=another-long-random-text
python -m admin_site                 # http://127.0.0.1:8090, SQLite file accounts.db
```

The tests (`tests/test_admin_site.py`) use SQLite. Set
`ANPR_TEST_PG_URL=postgresql://...` to also run them against Postgres.
