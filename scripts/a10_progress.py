#!/usr/bin/env python3
"""View an Ark-Vision campaign in a terminal or over an SSH port forward."""

import argparse
from collections import defaultdict
from datetime import datetime, timezone
from html import escape
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import re
import shlex
import sys
from time import sleep
from urllib.parse import urlsplit


LOG_BYTES = 32_768
LOG_LINES = 24
TENSORBOARD_URL = "http://127.0.0.1:6006"
ANSI = re.compile(r"\x1b\[[0-?]*[ -/]*[@-~]|\x1b\][^\x07\x1b]*(?:\x07|\x1b\\)")
CONTROL = re.compile(r"[\x00-\x08\x0b-\x1f\x7f-\x9f]")
LOG_PROGRESS = re.compile(
    r"\b(train|val|epoch|step|batch)(?:\s*:\s*|\s+)(\d[\d,]*)\s*/\s*(\d[\d,]*)", re.IGNORECASE
)
LOG_UNITS = {"train": "training images", "val": "validation images", "epoch": "epochs",
             "step": "steps", "batch": "batches"}
STYLES = """
:root {
  color-scheme: dark;
  font-family: system-ui, sans-serif;
  color: #e6eef5;
  background: #0c1219;
}
* { box-sizing: border-box; }
body { margin: 0; }
main { width: min(1120px, 100%); margin: 0 auto; padding: 40px clamp(16px, 4vw, 44px); }
header { display: flex; flex-wrap: wrap; gap: 16px; align-items: start;
         justify-content: space-between; border-bottom: 1px solid #293748; padding-bottom: 20px; }
h1 { margin: 0 0 8px; font-size: clamp(1.55rem, 4vw, 2.2rem); }
h2 { margin: 30px 0 10px; font-size: 1.12rem; }
p { margin: 0; }
a { color: #87d8f7; }
.muted { color: #a8b9c9; }
.item { background: #141e2a; border: 1px solid #293748; border-radius: 9px;
        margin: 8px 0; padding: 13px 15px; }
.line { display: flex; align-items: baseline; justify-content: space-between; gap: 12px; }
.status { color: #b3c0ce; text-align: right; }
.status[data-state=running] { color: #7ad8fa; }
.status[data-state=complete], .status[data-state=completed], .status[data-state=succeeded], .status[data-state=done],
.status[data-state=success] { color: #8ad6a2; }
.status[data-state=failed], .status[data-state=error] { color: #ff9f9a; }
.status[data-state=blocked], .status[data-state=waiting] { color: #f3cb82; }
.note, .command, .timing, .progress { margin-top: 8px; }
.command { color: #cce2ef; overflow-wrap: anywhere; }
.progress { display: flex; align-items: center; flex-wrap: wrap; gap: 8px 12px; }
progress { width: min(260px, 100%); height: 12px; accent-color: #62c7eb; }
details { margin-top: 10px; }
summary { cursor: pointer; color: #9fdcf5; }
pre { background: #090f16; border: 1px solid #293748; border-radius: 6px;
      margin: 8px 0 0; padding: 10px; max-height: 24rem; overflow: auto;
      font-size: .82rem; white-space: pre-wrap; overflow-wrap: anywhere; }
footer { margin-top: 26px; }
@media (max-width: 520px) { main { padding-top: 24px; } }
"""


def plain(value):
    return CONTROL.sub("", ANSI.sub("", str(value)))


def tail_log(root, location):
    if not isinstance(location, str) or not location or Path(location).is_absolute():
        return []
    try:
        path = (root / location).resolve()
        if not path.is_relative_to(root) or not path.is_file():
            return []
        with path.open("rb") as log:
            size = log.seek(0, 2)
            offset = max(0, size - LOG_BYTES)
            log.seek(offset)
            lines = log.read(LOG_BYTES).decode("utf-8", errors="replace").splitlines()
        if offset:
            lines = lines[1:]
        return [plain(line) for line in lines if line.strip()][-LOG_LINES:]
    except (OSError, RuntimeError, ValueError):
        return []


def load_state(root):
    try:
        with (root / "state.json").open(encoding="utf-8") as state_file:
            state = json.load(state_file)
        if not isinstance(state, dict) or not isinstance(state.get("items"), list):
            raise ValueError("Expected a state object with an items list")
        return state
    except FileNotFoundError:
        items = []
        for item_id, title, filename in (
            ("restore", "ImageNet restore", "restore.log"),
            ("uv-setup", "uv environment setup", "uv-setup.log"),
        ):
            if (root / filename).is_file():
                items.append({"id": item_id, "title": title, "stage": "Preparation",
                              "status": "log available", "log": filename})
        return {"campaign": "Ark-Vision A10", "items": items,
                "notice": "Waiting for the training controller to publish campaign state."}
    except (OSError, UnicodeError, ValueError) as error:
        return {"campaign": "Ark-Vision A10", "items": [],
                "notice": f"Campaign state is unavailable. {error}"}


def format_command(command):
    if isinstance(command, list):
        return shlex.join([plain(argument) for argument in command])
    return plain(command) if command else ""


def progress_snapshot(item, lines):
    recorded = item.get("progress")
    if isinstance(recorded, dict):
        current, total = recorded.get("current"), recorded.get("total")
        if isinstance(current, int) and isinstance(total, int) and 0 <= current <= total and total > 0:
            return current, total, plain(recorded.get("unit") or "steps")

    for line in reversed(lines):
        if line.startswith("{"):
            try:
                record = json.loads(line)
            except ValueError:
                continue
            current = record.get("epoch")
            total = record.get("total_epochs") or record.get("epochs") or item.get("epochs") or item.get("total_epochs")
            if isinstance(current, int) and isinstance(total, int) and 0 <= current <= total and total > 0:
                return current, total, "epochs"
        for match in reversed(list(LOG_PROGRESS.finditer(line))):
            label, current, total = match.groups()
            current, total = int(current.replace(",", "")), int(total.replace(",", ""))
            if 0 <= current <= total and total > 0:
                return current, total, LOG_UNITS[label.lower()]
    return None


def grouped_items(root, state):
    stages = defaultdict(list)
    for item in state["items"]:
        if not isinstance(item, dict):
            continue
        item = dict(item)
        item["lines"] = tail_log(root, item.get("log"))
        item["snapshot"] = progress_snapshot(item, item["lines"])
        stages[plain(item.get("stage") or "Other")].append(item)
    return stages


def item_times(item):
    times = []
    if item.get("started_at"):
        times.append(f"Started {plain(item['started_at'])}")
    if item.get("finished_at"):
        times.append(f"Finished {plain(item['finished_at'])}")
    return " · ".join(times)


def item_label(item):
    return plain(item.get("title") or item.get("id") or "Command")


def terminal_view(root):
    state = load_state(root)
    lines = [plain(state.get("campaign") or "Ark-Vision A10"), f"TensorBoard {TENSORBOARD_URL}"]
    if state.get("updated_at"):
        lines.append(f"Updated {plain(state['updated_at'])}")
    if state.get("notice"):
        lines.append(plain(state["notice"]))
    for stage, items in grouped_items(root, state).items():
        lines.extend(("", stage))
        for item in items:
            status = plain(item.get("status") or "pending")
            lines.append(f"  {item_label(item)}  [{status}]")
            if item.get("command"):
                lines.append(f"    $ {format_command(item['command'])}")
            if item.get("note"):
                lines.append(f"    {plain(item['note'])}")
            if item_times(item):
                lines.append(f"    {item_times(item)}")
            if item["snapshot"]:
                current, total, unit = item["snapshot"]
                lines.append(f"    {current:,} / {total:,} {unit} ({current / total:.1%})")
            if status.lower() in {"running", "failed", "error", "log available"}:
                lines.extend(f"      {line}" for line in item["lines"][-8:])
    return "\n".join(lines)


def render_item(item):
    status = plain(item.get("status") or "pending")
    state = status.lower()
    blocks = [
        '<article class="item"><div class="line">',
        f"<strong>{escape(item_label(item))}</strong>",
        f'<span class="status" data-state="{escape(state)}">{escape(status)}</span></div>',
    ]
    if item.get("command"):
        blocks.append(f'<p class="command"><code>{escape(format_command(item["command"]))}</code></p>')
    if item.get("note"):
        blocks.append(f'<p class="note">{escape(plain(item["note"]))}</p>')
    if item_times(item):
        blocks.append(f'<p class="timing muted">{escape(item_times(item))}</p>')
    if item["snapshot"]:
        current, total, unit = item["snapshot"]
        blocks.append(
            f'<p class="progress"><progress value="{current}" max="{total}" '
            f'aria-label="{escape(unit)}"></progress>'
            f'<span>{current:,} / {total:,} {escape(unit)} ({current / total:.1%})</span></p>'
        )
    if item["lines"]:
        expanded = " open" if state in {"running", "failed", "error", "log available"} else ""
        logs = escape("\n".join(item["lines"]))
        blocks.append(f"<details{expanded}><summary>Latest log lines</summary><pre>{logs}</pre></details>")
    blocks.append("</article>")
    return "\n".join(blocks)


def html_view(root, interval):
    state = load_state(root)
    title = escape(plain(state.get("campaign") or "Ark-Vision A10"))
    updated = escape(plain(state.get("updated_at") or "Waiting for campaign state"))
    sections = []
    for stage, items in grouped_items(root, state).items():
        cards = "\n".join(render_item(item) for item in items)
        sections.append(f"<section><h2>{escape(stage)}</h2>{cards}</section>")
    notice = ""
    if state.get("notice"):
        notice = f'<p class="note muted">{escape(plain(state["notice"]))}</p>'
    refreshed = datetime.now(timezone.utc).strftime("%H:%M:%S UTC")
    return f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<meta http-equiv="refresh" content="{interval}">
<title>{title}</title><style>{STYLES}</style></head>
<body><main><header><div><h1>{title}</h1><p class="muted">{updated}</p></div>
<a href="{TENSORBOARD_URL}">Training curves in TensorBoard</a></header>
{notice}{''.join(sections)}
<footer class="muted">Refreshed {refreshed} · Updates every {interval} seconds</footer>
</main></body></html>"""


def serve(root, port, interval):
    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            if urlsplit(self.path).path != "/":
                self.send_error(404)
                return
            page = html_view(root, interval).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(page)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("Content-Security-Policy", "default-src 'none'; style-src 'unsafe-inline'; frame-ancestors 'none'")
            self.end_headers()
            self.wfile.write(page)

        def log_message(self, format, *args):
            pass

    with ThreadingHTTPServer(("127.0.0.1", port), Handler) as server:
        print(f"Campaign progress at http://127.0.0.1:{server.server_port}", flush=True)
        server.serve_forever()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--campaign-dir", type=Path, default=Path("runs/a10/campaign"))
    parser.add_argument("--interval", type=int, default=5, help="Refresh interval in seconds.")
    parser.add_argument("--port", type=int, default=8765, help="Loopback port for --serve.")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--watch", action="store_true", help="Refresh the terminal display.")
    mode.add_argument("--serve", action="store_true", help="Serve the live page on loopback.")
    args = parser.parse_args()
    if args.interval < 1 or not 1 <= args.port <= 65_535:
        parser.error("Use a positive interval and a port from 1 to 65535.")

    root = args.campaign_dir.expanduser().resolve()
    try:
        if args.serve:
            serve(root, args.port, args.interval)
        elif args.watch:
            while True:
                print("\033[H\033[2J" if sys.stdout.isatty() else "", end="")
                print(terminal_view(root), flush=True)
                sleep(args.interval)
        else:
            print(terminal_view(root))
    except KeyboardInterrupt:
        return


if __name__ == "__main__":
    main()
