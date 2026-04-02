"""mailflow-doctor — CLI health checks and launchd daemon management.

Usage
-----
    mailflow-doctor                  # run health checks (default)
    mailflow-doctor install-daemon   # install launchd plist + load
    mailflow-doctor uninstall-daemon # unload + remove launchd plist

Health checks (exit 0 if all pass, 1 if any fail):
  1. Full Disk Access   — can we read ~/Library/Mail/?
  2. Mail data path     — discover_mail_path() succeeds?
  3. State DB           — can we open + write-test the state DB?
  4. Daemon running     — Unix socket reachable?
  5. Ollama available   — HTTP GET http://localhost:11434/api/tags
  6. Search index       — search_index_meta row count
"""

from __future__ import annotations

import argparse
import os
import socket
import sqlite3
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import NamedTuple

from mailflow.core.sqlite_reader import discover_mail_path
from mailflow.protocol import SOCKET_PATH

# ─────────────────────────────────────────────
# Paths (mirrors daemon.py constants)
# ─────────────────────────────────────────────

_APP_SUPPORT = Path.home() / "Library" / "Application Support" / "mailflow"
_STATE_DB = _APP_SUPPORT / "state.db"
_LOGS_DIR = Path.home() / "Library" / "Logs" / "mailflow"
_LAUNCHAGENTS = Path.home() / "Library" / "LaunchAgents"
_PLIST_PATH = _LAUNCHAGENTS / "com.mailflow.daemon.plist"
_PLIST_LABEL = "com.mailflow.daemon"

# ─────────────────────────────────────────────
# Color output (TTY-only)
# ─────────────────────────────────────────────

_USE_COLOR = sys.stdout.isatty()


def _green(text: str) -> str:
    return f"\033[32m{text}\033[0m" if _USE_COLOR else text


def _red(text: str) -> str:
    return f"\033[31m{text}\033[0m" if _USE_COLOR else text


def _bold(text: str) -> str:
    return f"\033[1m{text}\033[0m" if _USE_COLOR else text


# ─────────────────────────────────────────────
# Check result type
# ─────────────────────────────────────────────

class CheckResult(NamedTuple):
    name: str
    passed: bool
    detail: str


def _print_result(result: CheckResult) -> None:
    tag = _green("[PASS]") if result.passed else _red("[FAIL]")
    print(f"{tag} {result.name}: {result.detail}")


# ─────────────────────────────────────────────
# Individual health checks
# ─────────────────────────────────────────────

def check_full_disk_access() -> CheckResult:
    """Try listing ~/Library/Mail/ — requires Full Disk Access on macOS."""
    mail_root = Path.home() / "Library" / "Mail"
    try:
        _ = list(mail_root.iterdir())
        # Find the most specific accessible path for a friendlier message.
        for version in ("V11", "V10", "V9"):
            candidate = mail_root / version
            if candidate.is_dir():
                display = str(candidate).replace(str(Path.home()), "~")
                return CheckResult("Full Disk Access", True, f"{display} accessible")
        display = str(mail_root).replace(str(Path.home()), "~")
        return CheckResult("Full Disk Access", True, f"{display} accessible")
    except PermissionError:
        return CheckResult(
            "Full Disk Access",
            False,
            "permission denied — grant Full Disk Access in "
            "System Settings › Privacy & Security › Full Disk Access",
        )
    except FileNotFoundError:
        return CheckResult(
            "Full Disk Access",
            False,
            "~/Library/Mail not found — is Mail.app installed?",
        )


def check_mail_data_path() -> CheckResult:
    """Confirm discover_mail_path() resolves to an existing directory."""
    try:
        path = discover_mail_path()
        display = str(path).replace(str(Path.home()), "~")
        return CheckResult("Mail data path", True, display)
    except FileNotFoundError:
        return CheckResult(
            "Mail data path",
            False,
            "Mail.app not configured — open Mail.app and add an account",
        )


def check_state_db() -> CheckResult:
    """Open state DB and write a test row to verify read/write access."""
    try:
        if not _STATE_DB.exists():
            return CheckResult(
                "State DB",
                False,
                f"{_STATE_DB} does not exist — run mailflow-daemon to initialize",
            )

        conn = sqlite3.connect(str(_STATE_DB), timeout=3.0)
        try:
            # Count tables as a sanity check.
            row = conn.execute(
                "SELECT COUNT(*) FROM sqlite_master WHERE type='table'"
            ).fetchone()
            table_count = row[0] if row else 0

            # Write-test: insert into preferences table (safe idempotent upsert).
            conn.execute(
                "INSERT OR REPLACE INTO preferences (key, value, updated_at) "
                "VALUES ('_doctor_ping', '1', ?)",
                (time.time(),),
            )
            conn.commit()
        finally:
            conn.close()

        display = str(_STATE_DB).replace(str(Path.home()), "~")
        return CheckResult(
            "State DB", True, f"{display} ({table_count} tables)"
        )
    except sqlite3.OperationalError as exc:
        display = str(_STATE_DB).replace(str(Path.home()), "~")
        return CheckResult("State DB", False, f"{display}: {exc}")
    except Exception as exc:  # noqa: BLE001
        return CheckResult("State DB", False, str(exc))


def check_daemon() -> CheckResult:
    """Probe the Unix socket to determine whether the daemon is running."""
    sock_path = SOCKET_PATH
    try:
        with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as s:
            s.settimeout(2.0)
            s.connect(sock_path)
            # Send a ping-style request (move_message with sentinel IDs is noisy;
            # instead send an unknown command — daemon will reply {"ok":false,...}
            # which still proves it's alive).
            import json
            payload = json.dumps({"cmd": "ping", "args": {}}) + "\n"
            s.sendall(payload.encode())
            raw = b""
            try:
                while not raw.endswith(b"\n"):
                    chunk = s.recv(4096)
                    if not chunk:
                        break
                    raw += chunk
            except socket.timeout:
                pass

        # If we connected at all the daemon is running.
        # Try to read the PID file for a friendlier message.
        pid_file = _APP_SUPPORT / "daemon.pid"
        pid_str = ""
        if pid_file.exists():
            try:
                pid_str = f" (pid {pid_file.read_text().strip()})"
            except OSError:
                pass
        return CheckResult("Daemon", True, f"running{pid_str}")

    except FileNotFoundError:
        return CheckResult(
            "Daemon", False, "not running (start with: mailflow-daemon)"
        )
    except ConnectionRefusedError:
        return CheckResult(
            "Daemon", False, "socket exists but connection refused (start with: mailflow-daemon)"
        )
    except OSError as exc:
        return CheckResult("Daemon", False, f"not running: {exc}")


def check_ollama() -> CheckResult:
    """HTTP GET http://localhost:11434/api/tags to verify Ollama is up."""
    url = "http://localhost:11434/api/tags"
    try:
        req = urllib.request.Request(url, headers={"Accept": "application/json"})
        with urllib.request.urlopen(req, timeout=3) as resp:
            import json
            data = json.loads(resp.read().decode())
            models = data.get("models", [])
            count = len(models)
            noun = "model" if count == 1 else "models"
            return CheckResult("Ollama", True, f"running ({count} {noun} available)")
    except urllib.error.URLError:
        return CheckResult(
            "Ollama",
            False,
            "not running — install from https://ollama.com or run: ollama serve",
        )
    except Exception as exc:  # noqa: BLE001
        return CheckResult("Ollama", False, f"unreachable: {exc}")


def check_search_index() -> CheckResult:
    """Query search_index_meta count from the state DB."""
    if not _STATE_DB.exists():
        return CheckResult(
            "Search index", False, "state DB not found — daemon not initialized"
        )
    try:
        conn = sqlite3.connect(str(_STATE_DB), timeout=3.0)
        try:
            # Table may not exist yet if the indexer hasn't run.
            row = conn.execute(
                "SELECT COUNT(*) FROM sqlite_master "
                "WHERE type='table' AND name='search_index_meta'"
            ).fetchone()
            if not row or row[0] == 0:
                return CheckResult(
                    "Search index",
                    False,
                    "not indexed — run the indexer: mailflow-daemon (index builds on start)",
                )
            count_row = conn.execute(
                "SELECT COUNT(*) FROM search_index_meta"
            ).fetchone()
            count = count_row[0] if count_row else 0
        finally:
            conn.close()

        if count == 0:
            return CheckResult(
                "Search index",
                False,
                "0 messages indexed — indexer hasn't run yet",
            )
        return CheckResult("Search index", True, f"{count:,} messages indexed")
    except sqlite3.OperationalError as exc:
        return CheckResult("Search index", False, str(exc))


# ─────────────────────────────────────────────
# Doctor subcommand
# ─────────────────────────────────────────────

def run_doctor() -> int:
    """Run all health checks and return exit code (0=all pass, 1=any fail)."""
    print(_bold("mailflow doctor"))
    print("=" * 15)

    checks = [
        check_full_disk_access,
        check_mail_data_path,
        check_state_db,
        check_daemon,
        check_ollama,
        check_search_index,
    ]

    results: list[CheckResult] = []
    for check_fn in checks:
        result = check_fn()
        _print_result(result)
        results.append(result)

    all_passed = all(r.passed for r in results)
    return 0 if all_passed else 1


# ─────────────────────────────────────────────
# Plist template
# ─────────────────────────────────────────────

_PLIST_TEMPLATE = """\
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
    <key>Label</key>
    <string>com.mailflow.daemon</string>
    <key>ProgramArguments</key>
    <array>
        <string>{python_path}</string>
        <string>-m</string>
        <string>mailflow.daemon</string>
    </array>
    <key>RunAtLoad</key>
    <true/>
    <key>KeepAlive</key>
    <true/>
    <key>StandardOutPath</key>
    <string>{log_path}/mailflow-daemon.log</string>
    <key>StandardErrorPath</key>
    <string>{log_path}/mailflow-daemon.err</string>
</dict>
</plist>
"""


# ─────────────────────────────────────────────
# install-daemon subcommand
# ─────────────────────────────────────────────

def run_install_daemon() -> int:
    """Generate plist, write to LaunchAgents, and load it via launchctl."""
    python_path = sys.executable
    log_path = str(_LOGS_DIR)

    plist_content = _PLIST_TEMPLATE.format(
        python_path=python_path,
        log_path=log_path,
    )

    # Ensure directories exist.
    _LAUNCHAGENTS.mkdir(parents=True, exist_ok=True)
    _LOGS_DIR.mkdir(parents=True, exist_ok=True)

    # If already loaded, unload first so we get a clean reload.
    if _PLIST_PATH.exists():
        print(f"Existing plist found — unloading {_PLIST_LABEL} before reinstall...")
        subprocess.run(
            ["launchctl", "unload", str(_PLIST_PATH)],
            check=False,
            capture_output=True,
        )

    _PLIST_PATH.write_text(plist_content, encoding="utf-8")
    print(f"Wrote plist: {_PLIST_PATH}")

    result = subprocess.run(
        ["launchctl", "load", str(_PLIST_PATH)],
        capture_output=True,
        text=True,
    )
    if result.returncode != 0:
        print(
            _red(
                f"launchctl load failed (exit {result.returncode}):\n"
                f"{result.stderr.strip()}"
            ),
            file=sys.stderr,
        )
        return 1

    print(
        _green(
            f"Daemon installed and started.\n"
            f"  Label:  {_PLIST_LABEL}\n"
            f"  Python: {python_path}\n"
            f"  Logs:   {log_path}/mailflow-daemon.{{log,err}}\n"
            f"\nTo stop:  mailflow-doctor uninstall-daemon\n"
            f"To check: mailflow-doctor"
        )
    )
    return 0


# ─────────────────────────────────────────────
# uninstall-daemon subcommand
# ─────────────────────────────────────────────

def run_uninstall_daemon() -> int:
    """Unload the launchd job and remove the plist file."""
    if not _PLIST_PATH.exists():
        print(
            _red(f"Plist not found: {_PLIST_PATH}"),
            file=sys.stderr,
        )
        return 1

    result = subprocess.run(
        ["launchctl", "unload", str(_PLIST_PATH)],
        capture_output=True,
        text=True,
    )
    if result.returncode != 0:
        # Print but don't abort — still remove the file.
        print(
            _red(
                f"launchctl unload returned exit {result.returncode}:\n"
                f"{result.stderr.strip()}"
            ),
            file=sys.stderr,
        )

    _PLIST_PATH.unlink(missing_ok=True)
    print(
        _green(
            f"Daemon uninstalled.\n"
            f"  Removed: {_PLIST_PATH}\n"
            f"\nLogs remain at: {_LOGS_DIR}"
        )
    )
    return 0


# ─────────────────────────────────────────────
# CLI entry point
# ─────────────────────────────────────────────

def main() -> None:
    parser = argparse.ArgumentParser(
        prog="mailflow-doctor",
        description="mailflow diagnostic tool and launchd daemon manager",
    )
    subparsers = parser.add_subparsers(dest="subcommand")

    subparsers.add_parser(
        "install-daemon",
        help="Install and start the mailflow daemon via launchd",
    )
    subparsers.add_parser(
        "uninstall-daemon",
        help="Stop and remove the mailflow daemon from launchd",
    )

    args = parser.parse_args()

    if args.subcommand == "install-daemon":
        sys.exit(run_install_daemon())
    elif args.subcommand == "uninstall-daemon":
        sys.exit(run_uninstall_daemon())
    else:
        # Default: run health checks.
        sys.exit(run_doctor())


if __name__ == "__main__":
    main()
