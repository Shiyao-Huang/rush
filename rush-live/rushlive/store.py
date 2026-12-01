"""Model downloads for the Mac app, from the internal model download service (GB10).

Service layout (static files, see packaging/gb10/):
  {RUSH_MODEL_SERVER}/index.json               {"schema": 1, "models": {id: {"version", "total_bytes"}}}
  {RUSH_MODEL_SERVER}/{model}/manifest.json    {"model", "version", "total_bytes", "files": [{"path", "bytes", "sha256"}]}
  {RUSH_MODEL_SERVER}/{model}/files/{path}
Files land in RUSH_USER_WEIGHTS_DIR with the same tree as the bundled weights (e.g. Qwen3.5-0.8B/…,
cache/adapters/…), so rushlive.paths finds them like bundled ones. Every file is checked against the manifest's
SHA-256 before it is moved into place; partial files resume with HTTP Range. Paths from the server are validated
(relative, no "..", only known top-level directories), so a server can never write outside that directory.
"""
from __future__ import annotations

import hashlib
import json
import os
import shutil
import threading
import time
import urllib.parse
import urllib.request
from pathlib import Path, PurePosixPath
from typing import Callable, Dict, Optional

from .paths import USER_WEIGHTS

SERVER = os.environ.get("RUSH_MODEL_SERVER", "").rstrip("/")
CHUNK = 1 << 20
MARGIN = 512 * 2 ** 20  # keep this much disk free after a download
ALLOWED_TOP = {"cache", "Qwen3.5-0.8B", "MNN-Pocket-0.3B", "audio_pkg"}


class Cancelled(Exception):
    pass


def _get_json(url: str, timeout: float = 8.0) -> dict:
    with urllib.request.urlopen(url, timeout=timeout) as r:
        return json.loads(r.read().decode("utf-8"))


def _dest(rel: str) -> Path:
    p = PurePosixPath(rel)
    if p.is_absolute() or ".." in p.parts or not p.parts or p.parts[0] not in ALLOWED_TOP:
        raise ValueError(f"unexpected path in manifest: {rel!r}")
    return USER_WEIGHTS.joinpath(*p.parts)


def _verified_marker(sha: str) -> Path:
    return USER_WEIGHTS / ".verified" / sha


def _ok(dst: Path, f: dict) -> bool:
    return dst.exists() and dst.stat().st_size == int(f["bytes"]) and _verified_marker(f["sha256"]).exists()


class Downloads:
    def __init__(self) -> None:
        self.state: Dict[str, dict] = {}
        self._cancel: Dict[str, threading.Event] = {}
        self._lock = threading.Lock()
        self._catalog: Optional[dict] = None
        self._catalog_at = 0.0
        self._catalog_busy = False

    @property
    def enabled(self) -> bool:
        return bool(SERVER and USER_WEIGHTS)

    # ---- catalog (sizes for the UI) ---------------------------------------------------------
    def catalog(self) -> Dict[str, dict]:
        """Cached index.json models; refreshed in the background (never blocks a request)."""
        if not self.enabled:
            return {}
        if time.time() - self._catalog_at > (300 if self._catalog else 20) and not self._catalog_busy:
            self._catalog_busy = True
            threading.Thread(target=self._refresh_catalog, daemon=True).start()
        return (self._catalog or {}).get("models", {})

    def _refresh_catalog(self) -> None:
        try:
            self._catalog = _get_json(f"{SERVER}/index.json")
        except Exception as e:  # service unreachable (e.g. outside the office network)
            self._catalog = {"models": (self._catalog or {}).get("models", {}), "error": repr(e)[:200]}
        finally:
            self._catalog_at = time.time()
            self._catalog_busy = False

    @property
    def reachable(self) -> Optional[bool]:
        if not self.enabled or self._catalog is None:
            return None
        return "error" not in self._catalog

    # ---- downloads ------------------------------------------------------------------------------
    def info(self, model: str) -> Optional[dict]:
        st = self.state.get(model)
        return dict(st) if st else None

    def start(self, model: str, on_done: Optional[Callable[[str], None]] = None) -> bool:
        with self._lock:
            st = self.state.get(model)
            if st and st["state"] in ("starting", "downloading"):
                return False
            self._cancel[model] = threading.Event()
            self.state[model] = {"state": "starting", "bytes_done": 0, "bytes_total": None, "error": None,
                                 "started": time.time(), "bytes_per_s": None}
        threading.Thread(target=self._run, args=(model, on_done), daemon=True, name=f"download-{model}").start()
        return True

    def cancel(self, model: str) -> None:
        ev = self._cancel.get(model)
        if ev:
            ev.set()

    def _run(self, model: str, on_done) -> None:
        st, cancel = self.state[model], self._cancel[model]
        try:
            man = _get_json(f"{SERVER}/{urllib.parse.quote(model)}/manifest.json")
            files = man["files"]
            total = sum(int(f["bytes"]) for f in files)
            st.update(bytes_total=total, version=man.get("version"))
            need = sum(int(f["bytes"]) for f in files if not _ok(_dest(f["path"]), f))
            USER_WEIGHTS.mkdir(parents=True, exist_ok=True)
            free = shutil.disk_usage(USER_WEIGHTS).free
            if need + MARGIN > free:
                raise RuntimeError(f"磁盘空间不足：需要 {need / 2 ** 30:.1f} GB，只剩 {free / 2 ** 30:.1f} GB")
            st["state"] = "downloading"
            done, t0 = total - need, time.time()
            st["bytes_done"] = done
            st["resume_base"] = done  # speed counts only bytes fetched now
            for f in files:
                dst = _dest(f["path"])
                if _ok(dst, f):
                    continue
                self._fetch(model, f, dst, st, done, cancel, t0)
                done += int(f["bytes"])
                st["bytes_done"] = done
            inst = USER_WEIGHTS / "installed"
            inst.mkdir(parents=True, exist_ok=True)
            (inst / f"{model}.json").write_text(json.dumps(man, ensure_ascii=False, indent=1), encoding="utf-8")
            st.update(state="done", finished=time.time())
            if on_done:
                on_done(model)
        except Cancelled:
            st.update(state="cancelled")
        except Exception as e:
            st.update(state="failed", error=str(e)[:300])

    def _fetch(self, model: str, f: dict, dst: Path, st: dict, base_done: int, cancel: threading.Event,
               t0: float) -> None:
        size, want = int(f["bytes"]), f["sha256"]
        part = dst.parent / (dst.name + ".part")
        dst.parent.mkdir(parents=True, exist_ok=True)
        url = f"{SERVER}/{urllib.parse.quote(model)}/files/{urllib.parse.quote(f['path'])}"
        h = hashlib.sha256()
        have = part.stat().st_size if part.exists() else 0
        if have > size:
            part.unlink()
            have = 0
        if have:
            with open(part, "rb") as fh:
                for blk in iter(lambda: fh.read(CHUNK), b""):
                    h.update(blk)
        for attempt in range(6):
            try:
                req = urllib.request.Request(url, headers={"Range": f"bytes={have}-"} if have else {})
                with urllib.request.urlopen(req, timeout=30) as r:
                    if have and r.status != 206:  # server ignored the range: start this file over
                        have, h = 0, hashlib.sha256()
                    with open(part, "ab" if have else "wb") as out:
                        while True:
                            if cancel.is_set():
                                raise Cancelled()
                            blk = r.read(CHUNK)
                            if not blk:
                                break
                            out.write(blk)
                            h.update(blk)
                            have += len(blk)
                            st["bytes_done"] = base_done + have
                            dt = time.time() - t0
                            if dt > 1:
                                st["bytes_per_s"] = round((st["bytes_done"] - (st.get("resume_base") or 0)) / dt)
                break
            except Cancelled:
                raise
            except Exception:
                if attempt == 5:
                    raise
                time.sleep(2 * (attempt + 1))
        if have != size:
            raise RuntimeError(f"{f['path']}：大小不对（{have} ≠ {size}）")
        if h.hexdigest() != want:
            part.unlink(missing_ok=True)
            raise RuntimeError(f"{f['path']}：SHA-256 校验失败")
        os.replace(part, dst)
        m = _verified_marker(want)
        m.parent.mkdir(parents=True, exist_ok=True)
        m.touch()

    def remove(self, model: str) -> int:
        """Delete a downloaded model's files (only files listed in its installed manifest). Returns bytes freed."""
        if not USER_WEIGHTS:
            return 0
        mf = USER_WEIGHTS / "installed" / f"{model}.json"
        if not mf.exists():
            return 0
        freed = 0
        for f in json.loads(mf.read_text(encoding="utf-8")).get("files", []):
            try:
                dst = _dest(f["path"])
            except ValueError:
                continue
            if dst.exists():
                freed += dst.stat().st_size
                dst.unlink()
        mf.unlink()
        self.state.pop(model, None)
        return freed
