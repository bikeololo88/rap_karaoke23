#!/bin/sh
set -eu
cd -- "$(dirname -- "$0")"
if [ -n "${DISPLAY:-}${WAYLAND_DISPLAY:-}" ] && python3 -c "import tkinter" >/dev/null 2>&1; then
    exec python3 installer_gui.py "$@"
fi
exec python3 install.py "$@"
