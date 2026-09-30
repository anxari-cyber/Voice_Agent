"""Create "Nexa" shortcuts (Desktop + Start menu) with the Nexa icon.

Usage: python -m app.shortcut            (run again any time; it overwrites the old shortcuts)
       python -m app.shortcut --remove
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

from config.settings import PROJECT_DIR

ICON = PROJECT_DIR / "ui" / "web" / "icon.ico"


def target() -> Path:
    exe = Path(sys.executable).with_name("nexa.exe")
    if not exe.exists():
        raise SystemExit("nexa.exe not found. Run:  python -m pip install -e .")
    return exe


def _powershell(script: str) -> str:
    result = subprocess.run(["powershell", "-NoProfile", "-NonInteractive", "-Command", script],
                            capture_output=True, text=True, check=False)
    if result.returncode != 0:
        raise SystemExit(result.stderr.strip() or "PowerShell failed")
    return result.stdout.strip()


def folders() -> list[str]:
    return [
        _powershell("[Environment]::GetFolderPath('Desktop')"),
        _powershell("[Environment]::GetFolderPath('Programs')"),  # Start menu > Programs
    ]


def create() -> list[str]:
    exe = target()
    made = []
    for folder in folders():
        link = str(Path(folder) / "Nexa.lnk")
        _powershell(
            "$s = (New-Object -ComObject WScript.Shell).CreateShortcut('{link}');"
            "$s.TargetPath = '{exe}'; $s.WorkingDirectory = '{wd}'; $s.IconLocation = '{icon},0';"
            "$s.Description = 'Nexa - your private voice assistant'; $s.Save()".format(
                link=link.replace("'", "''"), exe=str(exe).replace("'", "''"),
                wd=str(PROJECT_DIR).replace("'", "''"), icon=str(ICON).replace("'", "''")))
        made.append(link)
    return made


def remove() -> list[str]:
    removed = []
    for folder in folders():
        link = Path(folder) / "Nexa.lnk"
        if link.exists():
            link.unlink()
            removed.append(str(link))
    return removed


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--remove", action="store_true")
    args = parser.parse_args()
    for path in (remove() if args.remove else create()):
        print(("Removed " if args.remove else "Created ") + path)


if __name__ == "__main__":
    main()
