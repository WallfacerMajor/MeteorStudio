"""Bounded, optional disk cache for reproducible small analysis results.

The shared analysis store holds application-owned metadata. A separate caller-
owned store can use the same bounded database for derived pixel patches.
Never cache source files, project state, or user decisions.
"""
from __future__ import annotations

import hashlib
from contextlib import contextmanager
import json
import os
from pathlib import Path
import shutil
import sqlite3
import stat
import threading
import time
from collections import OrderedDict

_OWNER = "MeteorStudio analysis cache v1\n"
_DB = "entries.sqlite3"
_LOCK = threading.RLock()
_INSTANCE = None
_SIGNATURE = None
_MAX_ENTRY = 512 * 1024
_SCREENING_MEMORY_LIMIT = 12 * 1024 * 1024


def _app_home() -> Path:
    if os.name == "nt":
        return Path(os.environ.get("LOCALAPPDATA") or Path.home() / "AppData" / "Local") / "MeteorStudio"
    if os.sys.platform == "darwin":
        return Path.home() / "Library" / "Caches" / "MeteorStudio"
    return Path(os.environ.get("XDG_CACHE_HOME") or Path.home() / ".cache") / "MeteorStudio"


def _config_path() -> Path:
    return Path(os.environ.get("METEOR_CACHE_CONFIG") or _app_home() / "cache-settings.json").expanduser()


def _safe_path(path: Path) -> bool:
    """Reject links in the entire existing ancestry, not just the leaf."""
    try:
        path = path.absolute()
        for item in (path, *path.parents):
            if item.is_symlink():
                return False
        return True
    except OSError:
        return False


def _settings() -> dict:
    config_path = _config_path()
    config = {}
    try:
        if config_path.is_file() and _safe_path(config_path):
            value = json.loads(config_path.read_text(encoding="utf-8"))
            if isinstance(value, dict):
                config = value
    except (OSError, ValueError):
        pass
    path = os.environ.get("METEOR_CACHE_DIR") or config.get("directory") or str(_app_home() / "persistent-cache-v1")
    mb = os.environ.get("METEOR_CACHE_MB") or config.get("max_mb", 128)
    free = os.environ.get("METEOR_CACHE_MIN_FREE_GB") or config.get("min_free_gb", 32)
    disabled = os.environ.get("METEOR_CACHE_DISABLE")
    disabled = config.get("disabled", False) if disabled is None else disabled.lower() in {"1", "true", "yes", "on"}
    try:
        mb = max(1, min(1024, int(mb)))
        free = max(0, min(1024, float(free)))
    except (TypeError, ValueError):
        mb, free = 128, 32
    # The system volume always has a conservative hard cap, even if an older
    # settings file or an environment variable requests a larger cache.
    cache_path = Path(path).expanduser().absolute()
    if os.name == "nt" and cache_path.drive.lower() == (os.environ.get("SystemDrive") or "C:").lower():
        mb = min(mb, 192)
    return {"directory": str(Path(path).expanduser().absolute()), "max_bytes": mb * 1024 * 1024,
            "min_free_bytes": int(free * 1024 ** 3), "disabled": bool(disabled),
            "config_path": str(config_path.absolute())}


def get_cache():
    """Shared process cache; notices configuration and environment changes."""
    global _INSTANCE, _SIGNATURE
    with _LOCK:
        settings = _settings()
        signature = tuple(sorted(settings.items()))
        if _INSTANCE is None or signature != _SIGNATURE:
            _INSTANCE = PersistentCache(settings)
            _SIGNATURE = signature
        return _INSTANCE


def configure(*, directory: str | None = None, max_mb: int | None = None,
              min_free_gb: float | None = None, disabled: bool | None = None) -> dict:
    """Save user settings without modifying an existing foreign config file."""
    global _INSTANCE, _SIGNATURE
    path = _config_path()
    if not _safe_path(path):
        raise ValueError("cache config path contains a symbolic link")
    current = {}
    if path.exists():
        current = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(current, dict):
            raise ValueError("cache config is not an object")
    if directory is not None:
        target = Path(directory).expanduser().absolute()
        if not _safe_path(target):
            raise ValueError("cache directory contains a symbolic link")
        current["directory"] = str(target)
    if max_mb is not None:
        if not 1 <= max_mb <= 1024:
            raise ValueError("max_mb must be 1..1024")
        current["max_mb"] = max_mb
    if min_free_gb is not None:
        if not 0 <= min_free_gb <= 1024:
            raise ValueError("min_free_gb must be 0..1024")
        current["min_free_gb"] = min_free_gb
    if disabled is not None:
        current["disabled"] = disabled
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    if tmp.exists() or not _safe_path(tmp):
        raise ValueError("cache config temporary path is occupied")
    created = False
    try:
        with tmp.open("x", encoding="utf-8") as file:
            created = True
            json.dump(current, file, ensure_ascii=False, indent=2)
        os.replace(tmp, path)
    finally:
        if created:
            tmp.unlink(missing_ok=True)
    with _LOCK:
        _INSTANCE = _SIGNATURE = None
    return get_cache().stats()


def make_file_key(path, *, algorithm: str, parameters=None, companions=(), full_content=False) -> str:
    """Fingerprint source identity and parameters; call again after any input change."""
    def file_record(item):
        source = Path(item).expanduser().absolute()
        st = source.stat()
        if not stat.S_ISREG(st.st_mode):
            raise ValueError("cache source must be a regular file")
        # Distributed samples and ctime catch common same-size, restored-mtime
        # edits without rereading a whole RAW. Strict callers may opt in to
        # full SHA256 when the extra I/O is justified.
        with source.open("rb") as stream:
            if full_content:
                digest = hashlib.sha256()
                if st.st_size <= 1024 * 1024:
                    # Small JPG/PNG and sidecars retain the original read path.
                    for block in iter(lambda: stream.read(256 * 1024), b""):
                        digest.update(block)
                else:
                    # Reuse one bounded buffer across a large RAW/TIFF read.
                    # Short reads are hashed exactly; zero marks EOF.
                    block = bytearray(1024 * 1024)
                    view = memoryview(block)
                    while size := stream.readinto(block):
                        digest.update(view[:size])
            else:
                digest = hashlib.sha256()
                for offset in (0, st.st_size // 4, st.st_size // 2,
                               3 * st.st_size // 4, max(0, st.st_size - 4096)):
                    stream.seek(offset)
                    digest.update(stream.read(4096))
        final = source.stat()
        if (st.st_size, st.st_mtime_ns, st.st_ctime_ns) != (final.st_size, final.st_mtime_ns, final.st_ctime_ns):
            raise ValueError("cache source changed during fingerprint")
        return [str(source), st.st_size, st.st_mtime_ns, st.st_ctime_ns,
                digest.hexdigest()]
    record = {"version": 1, "algorithm": algorithm, "parameters": parameters,
              "sources": [file_record(path), *(file_record(item) for item in companions)]}
    raw = json.dumps(record, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


class PersistentCache:
    def __init__(self, settings: dict, *, max_entry_bytes: int = _MAX_ENTRY):
        self.settings = settings
        self._max_entry_bytes = min(max_entry_bytes, settings["max_bytes"] // 2)
        self.path = Path(settings["directory"])
        self.reason = "disabled" if settings["disabled"] else "ready"
        self.hits = self.misses = self.skips = 0
        self._screening_memory: OrderedDict[str, bytes] = OrderedDict()
        self._screening_memory_bytes = 0
        if self.reason == "ready":
            self._prepare()

    def _prepare(self):
        try:
            if not _safe_path(self.path):
                self.reason = "unsafe_path"
                return
            if self.path.exists() and not self.path.is_dir():
                self.reason = "path_occupied"
                return
            if self.path.exists() and not (self.path / ".owner").exists():
                if any(self.path.iterdir()):
                    self.reason = "foreign_directory"
                    return
            ancestor = self.path
            while not ancestor.exists():
                if ancestor.parent == ancestor:
                    self.reason = "unavailable"
                    return
                ancestor = ancestor.parent
            if (not (self.path / _DB).exists() and
                    shutil.disk_usage(ancestor).free < self.settings["min_free_bytes"] + 1024 * 1024):
                self.reason = "low_space"
                return
            self.path.mkdir(parents=True, exist_ok=True)
            marker = self.path / ".owner"
            if not marker.exists():
                with marker.open("x", encoding="utf-8") as file:
                    file.write(_OWNER)
            if not _safe_path(marker) or marker.read_text(encoding="utf-8") != _OWNER:
                self.reason = "foreign_directory"
                return
            allowed = {".owner", _DB, _DB + "-journal"}
            if any(p.name not in allowed or p.is_symlink() for p in self.path.iterdir()):
                self.reason = "foreign_directory"
                return
            db = self.path / _DB
            if db.exists() and (not db.is_file() or db.stat().st_nlink != 1):
                self.reason = "unsafe_database"
                return
            if db.exists() and shutil.disk_usage(self.path).free < self.settings["min_free_bytes"] + 1024 * 1024:
                self.reason = "low_space_readonly"
                return
            with self._connect() as conn:
                conn.execute(f"PRAGMA max_page_count={max(256, self.settings['max_bytes'] // 4096)}")
                conn.execute("CREATE TABLE IF NOT EXISTS entries (namespace TEXT NOT NULL, key TEXT NOT NULL, payload BLOB NOT NULL, checksum TEXT NOT NULL, size INTEGER NOT NULL, used_ns INTEGER NOT NULL, PRIMARY KEY(namespace,key))")
                conn.execute("CREATE INDEX IF NOT EXISTS entries_lru ON entries(used_ns)")
            if db.stat().st_size > self.settings["max_bytes"]:
                with self._connect() as conn:
                    target = self.settings["max_bytes"] // 2
                    total = conn.execute("SELECT COALESCE(SUM(size),0) FROM entries").fetchone()[0]
                    while total > target:
                        victims = conn.execute("SELECT namespace,key,size FROM entries ORDER BY used_ns LIMIT 128").fetchall()
                        if not victims:
                            break
                        conn.executemany("DELETE FROM entries WHERE namespace=? AND key=?",
                                         ((ns, key) for ns, key, _ in victims))
                        total -= sum(size for _, _, size in victims)
                with self._connect() as conn:
                    conn.execute("VACUUM")
                if db.stat().st_size > self.settings["max_bytes"]:
                    self.reason = "over_budget"
        except (OSError, sqlite3.Error, UnicodeError):
            self.reason = "over_budget" if (self.path / _DB).is_file() and (self.path / _DB).stat().st_size > self.settings["max_bytes"] else "unavailable"

    def _refresh_space_state(self):
        if self.reason not in {"ready", "low_space", "low_space_readonly"}:
            return
        try:
            location = self.path
            while not location.exists():
                if location.parent == location:
                    return
                location = location.parent
            low = shutil.disk_usage(location).free < self.settings["min_free_bytes"] + 1024 * 1024
            if low:
                self.reason = "low_space_readonly" if (self.path / _DB).is_file() else "low_space"
            elif self.reason == "low_space":
                self.reason = "ready"
                self._prepare()
            else:
                self.reason = "ready"
        except OSError:
            self.reason = "unavailable"

    @contextmanager
    def _connect(self, *, readonly=False):
        marker, db = self.path / ".owner", self.path / _DB
        if (not _safe_path(self.path) or not _safe_path(marker)
                or marker.read_text(encoding="utf-8") != _OWNER
                or not _safe_path(db) or (db.exists() and
                (not db.is_file() or db.stat().st_nlink != 1))
                or any(p.name not in {".owner", _DB, _DB + "-journal"} or p.is_symlink()
                       for p in self.path.iterdir())):
            raise OSError("cache ownership or path changed")
        if readonly:
            conn = sqlite3.connect(db.as_uri() + "?mode=ro", uri=True, timeout=3)
        else:
            if shutil.disk_usage(self.path).free < self.settings["min_free_bytes"] + 1024 * 1024:
                raise OSError("cache volume is below free-space reserve")
            conn = sqlite3.connect(str(db), timeout=3)
        try:
            conn.execute("PRAGMA busy_timeout=3000")
            if not readonly:
                conn.execute("PRAGMA journal_mode=DELETE")
                page_size = conn.execute("PRAGMA page_size").fetchone()[0]
                conn.execute(f"PRAGMA max_page_count={max(256, self.settings['max_bytes'] // page_size)}")
            yield conn
            if not readonly:
                conn.commit()
        except BaseException:
            if not readonly:
                conn.rollback()
            raise
        finally:
            conn.close()

    @staticmethod
    def _valid(namespace, key):
        return isinstance(namespace, str) and 0 < len(namespace) <= 80 and all(c.isalnum() or c in "._-" for c in namespace) and isinstance(key, str) and 0 < len(key) <= 512

    def get(self, namespace: str, key: str) -> bytes | None:
        return self.get_many(namespace, [key]).get(key)

    def put(self, namespace: str, key: str, data: bytes) -> bool:
        return self.put_many(namespace, {key: data}) == 1

    @staticmethod
    def _screening_memory_size(key: str, data: bytes) -> int:
        # Account for keys and a conservative per-entry Python container cost.
        return len(key.encode("utf-8")) + len(data) + 128

    def screening_memory_get_many(self, keys) -> dict[str, bytes]:
        """Read only low-space screening results kept by this cache instance."""
        with _LOCK:
            self._refresh_space_state()
            if self.reason not in {"low_space", "low_space_readonly"} or self.settings["disabled"]:
                self._clear_screening_memory()
                return {}
            found = {}
            for key in dict.fromkeys(keys):
                if self._valid("screening-raw-v1", key) and key in self._screening_memory:
                    found[key] = self._screening_memory[key]
                    self._screening_memory.move_to_end(key)
            return found

    def screening_memory_put_many(self, entries: dict[str, bytes]) -> int:
        """Keep small serialized screening results in RAM when disk is read-only."""
        with _LOCK:
            self._refresh_space_state()
            if self.reason not in {"low_space", "low_space_readonly"} or self.settings["disabled"]:
                self._clear_screening_memory()
                return 0
            added = 0
            for key, data in entries.items():
                if not (self._valid("screening-raw-v1", key) and isinstance(data, bytes)
                        and len(data) <= _MAX_ENTRY):
                    continue
                size = self._screening_memory_size(key, data)
                if size > _SCREENING_MEMORY_LIMIT:
                    continue
                previous = self._screening_memory.pop(key, None)
                if previous is not None:
                    self._screening_memory_bytes -= self._screening_memory_size(key, previous)
                self._screening_memory[key] = data
                self._screening_memory_bytes += size
                added += 1
                while self._screening_memory_bytes > _SCREENING_MEMORY_LIMIT:
                    old_key, old_data = self._screening_memory.popitem(last=False)
                    self._screening_memory_bytes -= self._screening_memory_size(old_key, old_data)
            return added

    def _clear_screening_memory(self) -> None:
        self._screening_memory.clear()
        self._screening_memory_bytes = 0

    def screening_memory_stats(self) -> dict[str, int]:
        with _LOCK:
            return {"entries": len(self._screening_memory),
                    "bytes": self._screening_memory_bytes}

    def get_many(self, namespace: str, keys) -> dict[str, bytes]:
        self._refresh_space_state()
        keys = list(dict.fromkeys(keys))
        if self.reason not in {"ready", "over_budget", "low_space_readonly"} or any(not self._valid(namespace, key) for key in keys):
            self.skips += len(keys)
            return {}
        found = {}
        try:
            with _LOCK, self._connect(readonly=True) as conn:
                for offset in range(0, len(keys), 128):
                    batch = keys[offset:offset + 128]
                    if not batch:
                        continue
                    slots = ",".join("?" for _ in batch)
                    rows = conn.execute(f"SELECT key,payload,checksum FROM entries WHERE namespace=? AND key IN ({slots})",
                                        (namespace, *batch))
                    for key, data, checksum in rows:
                        if hashlib.sha256(data).hexdigest() == checksum:
                            found[key] = bytes(data)
            self.hits += len(found)
            self.misses += len(keys) - len(found)
            # Touch only once per batch and only while comfortably above the
            # reserve. Reads still work from read-only/low-space volumes.
            if found and self.reason == "ready" and shutil.disk_usage(self.path).free >= self.settings["min_free_bytes"] + 1024 * 1024:
                try:
                    with _LOCK, self._connect() as conn:
                        stamp = time.time_ns()
                        conn.executemany("UPDATE entries SET used_ns=? WHERE namespace=? AND key=?",
                                         ((stamp, namespace, key) for key in found))
                except (OSError, sqlite3.Error):
                    pass
            return found
        except (OSError, sqlite3.Error):
            self.skips += len(keys)
            return {}

    def put_many(self, namespace: str, entries: dict[str, bytes], _retry=False) -> int:
        self._refresh_space_state()
        if self.reason != "ready":
            self.skips += len(entries)
            return 0
        valid = {key: data for key, data in entries.items() if self._valid(namespace, key)
                 and isinstance(data, bytes) and len(data) <= self._max_entry_bytes}
        self.skips += len(entries) - len(valid)
        if not valid:
            return 0
        try:
            if shutil.disk_usage(self.path).free < self.settings["min_free_bytes"] + sum(len(x) for x in valid.values()) + 1024 * 1024:
                self.skips += len(valid)
                return 0
            with _LOCK, self._connect() as conn:
                budget = self.settings["max_bytes"]
                current = conn.execute("SELECT COALESCE(SUM(size),0) FROM entries").fetchone()[0]
                old = {}
                key_list = list(valid)
                for offset in range(0, len(key_list), 128):
                    batch = key_list[offset:offset + 128]
                    old.update(conn.execute(
                        "SELECT key,size FROM entries WHERE namespace=? AND key IN (" + ",".join("?" for _ in batch) + ")",
                        (namespace, *batch)).fetchall())
                needed = current + sum(len(data) - old.get(key, 0) for key, data in valid.items())
                target = budget - min(2 * 1024 * 1024, budget // 4)
                while needed > target:
                    victims = conn.execute("SELECT namespace,key,size FROM entries ORDER BY used_ns LIMIT 128").fetchall()
                    if not victims:
                        break
                    conn.executemany("DELETE FROM entries WHERE namespace=? AND key=?",
                                     ((ns, key) for ns, key, _ in victims))
                    needed -= sum(size for _, _, size in victims)
                conn.executemany("INSERT OR REPLACE INTO entries VALUES (?,?,?,?,?,?)",
                                 ((namespace, key, data, hashlib.sha256(data).hexdigest(), len(data), time.time_ns())
                                  for key, data in valid.items()))
            return len(valid)
        except sqlite3.OperationalError as exc:
            if "full" in str(exc).lower() and not _retry:
                try:
                    with _LOCK, self._connect() as conn:
                        conn.execute("DELETE FROM entries WHERE rowid IN (SELECT rowid FROM entries ORDER BY used_ns LIMIT (SELECT MAX(1, COUNT(*) / 4) FROM entries))")
                    with _LOCK, self._connect() as conn:
                        conn.execute("VACUUM")
                    return self.put_many(namespace, valid, _retry=True)
                except (OSError, sqlite3.Error):
                    pass
            self.skips += len(valid)
            return 0
        except (OSError, sqlite3.Error):
            self.skips += len(valid)
            return 0

    def clear(self) -> dict:
        """Delete only rows in the verified owned database; reclaim empty pages."""
        with _LOCK:
            memory_cleared = bool(self._screening_memory)
            self._clear_screening_memory()
        self._refresh_space_state()
        if self.reason not in {"ready", "disabled", "over_budget", "low_space_readonly"} or not (self.path / _DB).is_file():
            return {**self.stats(), "cleared": memory_cleared}
        cleared = False
        try:
            low_space = shutil.disk_usage(self.path).free < self.settings["min_free_bytes"] + 1024 * 1024
            if low_space:
                # Reclaim space without a journal/VACUUM allocation. Only the
                # verified application-owned database file may be removed.
                with _LOCK:
                    db = self.path / _DB
                    marker = self.path / ".owner"
                    if (not _safe_path(self.path) or not _safe_path(db) or
                            not _safe_path(marker) or marker.read_text(encoding="utf-8") != _OWNER or
                            not db.is_file() or db.stat().st_nlink != 1 or
                            any(p.name not in {".owner", _DB} or p.is_symlink() for p in self.path.iterdir()) or
                            (self.path / (_DB + "-journal")).exists()):
                        raise OSError("cache ownership or active journal changed")
                    with db.open("rb") as file:
                        if file.read(16) != b"SQLite format 3\x00":
                            raise OSError("cache database signature changed")
                    db.unlink()
                    if self.reason != "disabled":
                        self.reason = "low_space"
            else:
                with _LOCK, self._connect() as conn:
                    conn.execute("DELETE FROM entries")
                    conn.commit()
                    conn.execute("VACUUM")
            cleared = True
        except (OSError, sqlite3.Error):
            self.skips += 1
        result = self.stats()
        return {**result, "cleared": cleared and result["entries"] == 0}

    def stats(self) -> dict:
        self._refresh_space_state()
        result = {"path": str(self.path), "config_path": self.settings["config_path"],
                  "reason": self.reason, "disabled": self.settings["disabled"],
                  "writable": self.reason == "ready", "readable": self.reason in {"ready", "low_space_readonly", "over_budget"},
                  "budget_bytes": self.settings["max_bytes"], "min_free_bytes": self.settings["min_free_bytes"],
                  "hits": self.hits, "misses": self.misses, "skips": self.skips,
                  "entries": 0, "payload_bytes": 0, "disk_bytes": 0}
        try:
            db = self.path / _DB
            if self.reason in {"ready", "disabled", "over_budget", "low_space_readonly"} and db.is_file():
                with _LOCK, self._connect(readonly=True) as conn:
                    result["entries"], result["payload_bytes"] = conn.execute("SELECT COUNT(*), COALESCE(SUM(size),0) FROM entries").fetchone()
                result["disk_bytes"] = db.stat().st_size
                result["free_bytes"] = shutil.disk_usage(self.path).free
        except (OSError, sqlite3.Error):
            pass
        return result
