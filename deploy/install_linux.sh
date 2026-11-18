#!/usr/bin/env bash
# Install anpr.py as a systemd service that starts at boot and restarts
# after a crash or power cut.
#
#   sudo deploy/install_linux.sh [path/to/venv/bin/python] [user]
#
# Defaults: the python of ./venv (or python3 on PATH), and the user who ran sudo.
set -euo pipefail

REPO="$(cd "$(dirname "$0")/.." && pwd)"
PYTHON="${1:-}"
USER_NAME="${2:-${SUDO_USER:-$(whoami)}}"

if [ -z "$PYTHON" ]; then
    for p in "$REPO/venv/bin/python" "$REPO/.venv/bin/python" "$(command -v python3)"; do
        if [ -x "$p" ]; then PYTHON="$p"; break; fi
    done
fi
[ -x "$PYTHON" ] || { echo "python not found - pass it as the first argument"; exit 1; }

"$PYTHON" -c "import torch, ultralytics, onnxruntime" || {
    echo "the python at $PYTHON lacks the requirements (pip install -r requirements.txt)"; exit 1; }

sed -e "s#@REPO@#$REPO#g" -e "s#@PYTHON@#$PYTHON#g" -e "s#@USER@#$USER_NAME#g" \
    "$REPO/deploy/anpr.service.template" > /etc/systemd/system/anpr.service

systemctl daemon-reload
systemctl enable --now anpr
echo "Installed. Watch it with: journalctl -u anpr -f"
