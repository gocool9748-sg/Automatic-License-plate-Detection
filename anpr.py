"""ANPR for the main gate - start here.

    python anpr.py                        all cameras in config/anpr.yaml (service mode)
    python anpr.py --camera gate_in       one camera, in this process (with a window)
    python anpr.py --video videos/gtm.mp4 test on a recording, played like a live camera
    python anpr.py --video videos/gtm.mp4 --every-frame --headless
    python anpr.py --webcam 0
    python anpr.py --export-csv today.csv --day 2026-11-17

Settings: config/anpr.yaml (any of them can be overridden with
--set section.key=value). See docs/ANPR.md.
"""

import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "src"))

from gate_anpr.runner import main  # noqa: E402

if __name__ == "__main__":
    sys.exit(main())
