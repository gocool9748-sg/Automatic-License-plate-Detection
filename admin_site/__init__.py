"""Gate ANPR online site (Render): the online gate dashboard + user accounts.

It reuses the gate dashboard's code from src/gate_anpr/dashboard (pages,
queries, routes), so src/ is put on the import path here.
"""

import os
import sys

_SRC = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src")
if _SRC not in sys.path:
    sys.path.insert(0, _SRC)
