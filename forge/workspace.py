"""Per-user workspaces: every user sees only their own agents and chat history.

data/workspaces/<username>/
    runs/<run_slug>/           factory output (same layout as the CLI)
    uploads/<run_slug>/        uploaded documents
    chats/<session_id>.json    chat sessions
    activity.jsonl             audit trail (builds, chats, logins)
The committed demo runs in runs/ are a read-only "showcase" visible to everyone.
"""
from __future__ import annotations

import json
import re
import secrets
import time
from pathlib import Path

from .auth import DATA_DIR
from .config import ROOT

SHOWCASE = ROOT / "runs"
ALLOWED_EXT = {".pdf", ".txt", ".md", ".csv", ".tsv", ".json", ".html", ".htm", ".docx"}
MAX_FILE_MB = 10
MAX_FILES = 20


def slugify(name: str, max_len: int = 40) -> str:
    s = re.sub(r"[^a-z0-9_-]+", "_", (name or "").lower()).strip("_-")
    return s[:max_len] or "agent"


def safe_filename(name: str) -> str:
    """Strip any directory parts and unsafe characters (blocks ../ path traversal)."""
    base = Path(name.replace("\\", "/")).name
    stem, ext = Path(base).stem, Path(base).suffix.lower()
    stem = re.sub(r"[^A-Za-z0-9_.-]+", "_", stem).strip("._")[:60] or "file"
    return stem + ext


def check_upload(name: str, size_bytes: int) -> str | None:
    ext = Path(name).suffix.lower()
    if ext not in ALLOWED_EXT:
        return f"{name}: file type {ext or '(none)'} is not allowed"
    if size_bytes > MAX_FILE_MB * 1024 * 1024:
        return f"{name}: larger than {MAX_FILE_MB} MB"
    return None


def purge_guest(username: str) -> None:
    """Delete a reviewer's agents, uploads and chats. The activity log is kept so the shared build cap holds."""
    import shutil

    if not username.startswith("guest_"):
        return
    root = DATA_DIR / "workspaces" / username
    for sub in ("runs", "uploads", "chats"):
        shutil.rmtree(root / sub, ignore_errors=True)


def purge_stale_guests(max_age_s: int = 24 * 3600) -> int:
    """Reviewer sessions that were closed without logging out are cleared after 24 hours."""
    root = DATA_DIR / "workspaces"
    n = 0
    if not root.exists():
        return 0
    now = time.time()
    for ws in root.glob("guest_*"):
        act = ws / "activity.jsonl"
        last = act.stat().st_mtime if act.exists() else ws.stat().st_mtime
        if now - last > max_age_s and any((ws / s).exists() for s in ("runs", "uploads", "chats")):
            purge_guest(ws.name)
            n += 1
    return n


class Workspace:
    def __init__(self, username: str):
        if not re.match(r"^[a-z0-9_]{3,24}$", username):
            raise ValueError("invalid username")
        self.user = username
        self.root = DATA_DIR / "workspaces" / username
        for sub in ("runs", "uploads", "chats"):
            (self.root / sub).mkdir(parents=True, exist_ok=True)

    # ---------------------------------------------------------------- paths (always inside the workspace)
    def _inside(self, p: Path) -> Path:
        p = p.resolve()
        if self.root.resolve() not in p.parents and p != self.root.resolve():
            raise PermissionError("path escapes the user workspace")
        return p

    def run_dir(self, name: str) -> Path:
        return self._inside(self.root / "runs" / slugify(name))

    def upload_dir(self, name: str) -> Path:
        return self._inside(self.root / "uploads" / slugify(name))

    # ---------------------------------------------------------------- agents
    def my_runs(self) -> list[Path]:
        runs = [p for p in (self.root / "runs").iterdir() if (p / "agent.yaml").exists()]
        return sorted(runs, key=lambda p: p.stat().st_mtime, reverse=True)

    @staticmethod
    def showcase_runs() -> list[Path]:
        if not SHOWCASE.exists():
            return []
        return sorted(p for p in SHOWCASE.iterdir() if p.is_dir() and not p.name.startswith("_")
                      and (p / "agent.yaml").exists())

    def can_read(self, run: Path) -> bool:
        run = run.resolve()
        return run.parent == (self.root / "runs").resolve() or run.parent == SHOWCASE.resolve()

    # ---------------------------------------------------------------- activity log
    def log(self, event: str, **data) -> None:
        with (self.root / "activity.jsonl").open("a", encoding="utf-8") as f:
            f.write(json.dumps({"t": int(time.time()), "event": event, **data}, ensure_ascii=False) + "\n")

    def activity(self, limit: int = 200) -> list[dict]:
        p = self.root / "activity.jsonl"
        if not p.exists():
            return []
        lines = p.read_text(encoding="utf-8").splitlines()[-limit:]
        return [json.loads(l) for l in reversed(lines)]

    # ---------------------------------------------------------------- chats
    def new_chat(self, run: Path) -> str:
        sid = time.strftime("%Y%m%d-%H%M%S") + "-" + secrets.token_hex(3)
        self.save_chat(sid, {"run": str(run), "agent": run.name, "created": int(time.time()), "messages": []})
        return sid

    def save_chat(self, sid: str, data: dict) -> None:
        if not re.match(r"^[0-9a-f-]{10,40}$", sid):
            raise ValueError("bad chat id")
        data["updated"] = int(time.time())
        (self.root / "chats" / f"{sid}.json").write_text(json.dumps(data, ensure_ascii=False, indent=1), encoding="utf-8")

    def load_chat(self, sid: str) -> dict | None:
        p = self.root / "chats" / f"{sid}.json"
        return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None

    def chats(self) -> list[tuple[str, dict]]:
        out = []
        for p in sorted((self.root / "chats").glob("*.json"), key=lambda p: p.stat().st_mtime, reverse=True):
            out.append((p.stem, json.loads(p.read_text(encoding="utf-8"))))
        return out

    def delete_chat(self, sid: str) -> None:
        p = self.root / "chats" / f"{sid}.json"
        if p.exists():
            p.unlink()
