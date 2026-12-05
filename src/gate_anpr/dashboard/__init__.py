"""Web dashboard for the gate ANPR log - see server.py (python dashboard.py).

Nothing is imported here on purpose: the online dashboard (admin_site/) imports
single modules (events, appdb, security) without pulling in the whole server.
"""


def main(argv=None):
    from .server import main as _main
    return _main(argv)
