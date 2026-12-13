"""Take docs/session.png from a real browser session, headless.

    python scripts/screenshot.py

Starts the server, opens the client in headless Chrome with the demo clip
queued up (``/?demo=1`` streams fixtures/demo-weather.wav through the same
WebSocket the microphone uses), waits for the reply, and captures the page.
Needs Chrome on PATH; no display server, no audio device.
"""

from __future__ import annotations

import argparse
import asyncio
import base64
import json
import shutil
import socket
import subprocess
import sys
import tempfile
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def wait_http(url: str, timeout: float = 20.0) -> None:
    deadline = time.time() + timeout
    while time.time() < deadline:
        try:
            with urllib.request.urlopen(url, timeout=1) as response:
                response.read(1)
                return
        except Exception:
            time.sleep(0.1)
    raise RuntimeError(f"{url} never came up")


async def capture(debug_port: int, app_url: str, out: Path, wait_s: float) -> None:
    from websockets.asyncio.client import connect

    targets = json.loads(urllib.request.urlopen(f"http://127.0.0.1:{debug_port}/json/list").read())
    page = next(t for t in targets if t["type"] == "page")
    async with connect(page["webSocketDebuggerUrl"], max_size=None) as ws:
        counter = 0

        async def call(method: str, **params) -> dict:
            nonlocal counter
            counter += 1
            await ws.send(json.dumps({"id": counter, "method": method, "params": params}))
            while True:
                message = json.loads(await ws.recv())
                if message.get("id") == counter:
                    return message.get("result", {})
                method = message.get("method", "")
                if method == "Runtime.consoleAPICalled":
                    args = " ".join(str(a.get("value", a.get("description", ""))) for a in message["params"]["args"])
                    print(f"  console: {args}")
                elif method == "Runtime.exceptionThrown":
                    details = message["params"]["exceptionDetails"]
                    desc = details.get("exception", {}).get("description", "")
                    print(f"  page error: {details.get('text')} {desc[:400]}")

        await call("Page.enable")
        await call("Runtime.enable")
        await call(
            "Emulation.setDeviceMetricsOverride",
            width=1280, height=900, deviceScaleFactor=2, mobile=False,
        )
        await call("Page.navigate", url=app_url)
        await asyncio.sleep(wait_s)
        shot = await call("Page.captureScreenshot", format="png")
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_bytes(base64.b64decode(shot["data"]))
        print(f"wrote {out.relative_to(ROOT)} ({out.stat().st_size // 1024} KiB)")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default=str(ROOT / "docs" / "session.png"))
    parser.add_argument("--wait", type=float, default=11.0)
    parser.add_argument("--demo", default="1")
    args = parser.parse_args()

    chrome = shutil.which("google-chrome") or shutil.which("chromium") or shutil.which("chromium-browser")
    if not chrome:
        print("no Chrome found on PATH", file=sys.stderr)
        return 1

    port, debug_port = free_port(), free_port()
    profile = tempfile.mkdtemp(prefix="voice-ai-chrome-")
    server = subprocess.Popen(
        [sys.executable, "-m", "voice_ai.server", "--port", str(port)],
        cwd=str(ROOT), stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
    )
    browser = subprocess.Popen(
        [
            chrome, "--headless=new", "--no-sandbox", "--disable-gpu", "--hide-scrollbars",
            "--autoplay-policy=no-user-gesture-required", "--mute-audio",
            "--disable-background-timer-throttling", "--disable-renderer-backgrounding",
            "--disable-backgrounding-occluded-windows",
            f"--remote-debugging-port={debug_port}", f"--user-data-dir={profile}",
            "--window-size=1280,900", "about:blank",
        ],
        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
    )
    try:
        wait_http(f"http://127.0.0.1:{port}/", timeout=20)
        wait_http(f"http://127.0.0.1:{debug_port}/json/version", timeout=30)
        asyncio.run(capture(debug_port, f"http://127.0.0.1:{port}/?demo={args.demo}", Path(args.out), args.wait))
    finally:
        browser.terminate()
        server.terminate()
        browser.wait(timeout=10)
        server.wait(timeout=10)
        shutil.rmtree(profile, ignore_errors=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
