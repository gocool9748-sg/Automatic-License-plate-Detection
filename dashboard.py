"""Gate ANPR dashboard - open it in a browser.

    python dashboard.py --add-user admin     once: create the first (admin) account
    python dashboard.py                      http://localhost:8080 (this PC only)
    python dashboard.py --host 0.0.0.0       also reachable from other PCs on the network
    python dashboard.py --out outputs/test_runs/gtm_anpr_final   look at a test run

It only reads outputs/anpr.db, so it can be started and stopped at any time
while anpr.py is running. See docs/ANPR.md ("Dashboard").
"""

import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "src"))

from gate_anpr.dashboard import main  # noqa: E402

if __name__ == "__main__":
    sys.exit(main())
