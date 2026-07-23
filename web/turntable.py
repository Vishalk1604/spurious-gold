"""Turntable relay: the laptop talks to the ESP32 turntable over WiFi.

The ESP32 joins the same hotspot as the laptop and runs a tiny HTTP server
(see firmware/esp32_turntable/). The phone's browser drives the capture loop and
calls the laptop's /turntable/rotate endpoint, which this module relays to the
ESP32 as  GET http://<esp32-ip>/rotate?deg=72  and blocks until the servo settles.

Dependency-free on purpose (stdlib urllib only) so it adds nothing to
requirements.txt. The ESP32 IP is entered once in the phone UI and persisted to
calib/turntable.json so it survives a server restart.
"""
from __future__ import annotations

import json
import os
import urllib.error
import urllib.request

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CONFIG_PATH = os.path.join(ROOT, "calib", "turntable.json")


class TurntableError(RuntimeError):
    """Raised when the ESP32 is unset, unreachable, or returns an error."""


def _normalize_base(ip: str) -> str:
    """'192.168.1.50' / 'http://192.168.1.50:80/' -> 'http://192.168.1.50'.

    Accepts a bare IP/host, an optional http[s] scheme, and an optional :port,
    and returns a clean scheme+host[:port] base URL with no trailing slash.
    """
    s = (ip or "").strip().strip("/")
    if not s:
        raise TurntableError("empty turntable address")
    if "://" not in s:
        s = "http://" + s
    # keep scheme://host[:port] only, drop any path/query the user pasted
    scheme, rest = s.split("://", 1)
    host = rest.split("/", 1)[0]
    if not host:
        raise TurntableError(f"invalid turntable address: {ip!r}")
    return f"{scheme}://{host}"


def get_base() -> str | None:
    """Current ESP32 base URL (e.g. 'http://192.168.1.50'), or None if unset."""
    try:
        with open(CONFIG_PATH) as fh:
            base = json.load(fh).get("base")
        return base or None
    except (OSError, ValueError):
        return None


def set_ip(ip: str) -> str:
    """Persist the ESP32 address (normalized) and return the stored base URL."""
    base = _normalize_base(ip)
    os.makedirs(os.path.dirname(CONFIG_PATH), exist_ok=True)
    with open(CONFIG_PATH, "w") as fh:
        json.dump({"base": base}, fh)
    return base


def _get_json(url: str, timeout: float) -> dict:
    """GET a URL and return parsed JSON (or {'ok': True} for a bare-200 body)."""
    try:
        with urllib.request.urlopen(url, timeout=timeout) as resp:
            body = resp.read().decode("utf-8", "replace").strip()
    except urllib.error.HTTPError as e:
        raise TurntableError(f"turntable HTTP {e.code} from {url}") from e
    except (urllib.error.URLError, OSError) as e:  # unreachable / timeout / DNS
        reason = getattr(e, "reason", e)
        raise TurntableError(f"turntable unreachable ({reason})") from e
    if not body:
        return {"ok": True}
    try:
        return json.loads(body)
    except ValueError:
        return {"ok": True, "raw": body[:200]}


def rotate(deg: float = 72.0, timeout: float = 15.0) -> dict:
    """Ask the ESP32 to rotate the turntable ~`deg` degrees; block until done.

    Returns the ESP32's JSON (e.g. {'ok': True, 'ms': 900}). Raises
    TurntableError if no ESP32 is configured or it can't be reached.
    """
    base = get_base()
    if not base:
        raise TurntableError("no turntable configured -- set its IP first")
    result = _get_json(f"{base}/rotate?deg={deg:g}", timeout=timeout)
    result.setdefault("deg", deg)
    return result


def ping(timeout: float = 4.0) -> dict:
    """Health-check the ESP32 (GET /status). Raises TurntableError if down."""
    base = get_base()
    if not base:
        raise TurntableError("no turntable configured -- set its IP first")
    return _get_json(f"{base}/status", timeout=timeout)
