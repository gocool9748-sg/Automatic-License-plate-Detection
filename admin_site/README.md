# Gate ANPR account site (Render)

A small website for admins to manage the gate dashboard's user accounts from
anywhere: add guards, reset passwords, disable or delete accounts, see which
gate computers are in sync, and read the audit log. Guards (operators) can
sign in here only to change their own password.

The gate dashboard on the lab PC **pulls** the accounts from this site every
minute and keeps its own copy. That means:

* changes made here reach the gate within about a minute;
* sign-in at the gate keeps working if this site, Render or the internet is down;
* the lab PC never accepts connections from the internet.

The site uses only the Python standard library plus `psycopg` (Postgres).
It reuses the dashboard's styles and pages from `src/gate_anpr/dashboard/web/static/`.

## Deploy on Render (free plan)

1. **Put the code on GitHub.** On this computer:
   `git push -u origin gate-anpr-service` (or merge the branch into `main` and push `main`).
   `render.yaml` holds no secrets: Render generates them.
2. On <https://dashboard.render.com>: **New → Blueprint**. Connect your GitHub
   account, pick this repository and the branch you pushed. Render reads
   `render.yaml` and shows two things to create:
   * `gate-anpr-accounts-db`, a free Postgres database;
   * `gate-anpr-accounts`, the free Python web service.

   Click **Apply** (or **Deploy Blueprint**). The first build takes a few minutes.
3. Open the web service. Its address is at the top, e.g.
   `https://gate-anpr-accounts.onrender.com` (Render adds a suffix if the name is taken).
4. Go to **Environment** on the web service and copy the value of **SETUP_TOKEN**.
5. Open the site's address. It shows **Create the first admin**. Paste the setup
   token, choose a user name and password, and press **Create admin and sign in**.
   This page works only once, while there are no accounts.
6. Add the other users under **Users**. Use the *Operator* role for guards.
7. **Link the gate computer.** Copy **SYNC_KEY** from the same Environment tab.
   On the lab PC, in the project folder, run:

   ```
   python dashboard.py --link-account-server https://<your-site>.onrender.com
   ```

   Paste the sync key when asked. The command lists the accounts it found,
   says which local accounts will lose access, and asks before replacing them.
   Then restart the dashboard. **Gate sync** on the site shows the lab PC as
   *In sync* after its first pull.

To stop syncing, run `python dashboard.py --unlink-account-server`. The
current accounts stay on the lab PC and can be edited there again.

## Free plan limits (read this)

* **The free Postgres database expires 30 days after it is created.** Render
  then gives a 14-day grace period, after which it **deletes the database and
  all accounts**. To keep it, upgrade the database to a paid plan in Render
  before then (check <https://render.com/pricing>). This setup is meant as a demo.
* If the database is deleted or recreated, the gate notices that it is a
  *different* database and **keeps its current accounts** (it shows "Account
  sync problem" in the dashboard's Users page and audit log). To start over:
  create the first admin again at `/setup`, add the users, and run
  `--link-account-server` again on the lab PC.
* A free web service sleeps after 15 minutes without requests, and the first
  request then takes up to about a minute. The gate's sync every minute keeps
  it awake. One always-on free service uses about 744 of the 750 free hours a
  month, so don't run another free service in the same Render workspace.

## Security

* Passwords are stored only as salted PBKDF2-SHA256 hashes, the same format
  the gate dashboard uses. The sync sends hashes, never passwords.
* Sign-in cookies are HttpOnly, SameSite=Strict and Secure (HTTPS on Render).
  Sessions last 12 hours, and HSTS and a strict Content-Security-Policy are sent.
* After 5 wrong passwords from one address, that address is blocked for 5
  minutes. Wrong sync keys are also limited and logged.
* **Keep SYNC_KEY secret.** With it, anyone can download the account list (user
  names and password hashes). If it leaks, change SYNC_KEY on Render (the
  service restarts) and run `--link-account-server` again on the lab PC.
* The sync key is saved on the lab PC in `config/account_sync.json`, which is
  ignored by git.

## Run it locally

```
pip install "psycopg[binary]"        # only needed for Postgres
set SYNC_KEY=some-long-random-text-1234
set SETUP_TOKEN=another-long-random-text
python -m admin_site                 # http://127.0.0.1:8090, SQLite file accounts.db
```

The tests (`tests/test_admin_site.py`) use SQLite. Set
`ANPR_TEST_PG_URL=postgresql://...` to run them against Postgres too.
