"""Explicit, immutable, development-only text evidence for reward agents.

Callers enumerate every permitted file. There is no directory traversal API and
no implicit recursive discovery. A manifest is a snapshot: changed files require
a new store. Paths and contents are checked again on every read.
"""
from __future__ import annotations

import hashlib
import re
from pathlib import Path, PurePosixPath, PureWindowsPath
from typing import Mapping


SOURCE_ROOTS = frozenset({"incentive_aware", "mappo", "overcooked"})
SOURCE_FILES = frozenset({"run.py"})
SOURCE_SUFFIXES = frozenset({".py", ".md", ".txt"})
DEVELOPMENT_STAGES = frozenset({"development", "search", "pilot", "calibration"})
TEXT_SUFFIXES = SOURCE_SUFFIXES | {".csv", ".json", ".jsonl", ".log"}
FORBIDDEN_COMPONENTS = frozenset({
    ".git", ".aws", ".codex", ".agents", "__pycache__", "final", "finals",
    "heldout", "held_out", "held-out", "final_seeds", "final-seeds",
})
SECRET_NAME = re.compile(
    r"(^|[._-])(credentials?|secrets?|tokens?|private[_-]?keys?|api[_-]?keys?|id_rsa|id_ed25519)([._-]|$)", re.I)
SECRET_CONTENT = re.compile(
    r"\bsk-(?:proj-|svcacct-)?[A-Za-z0-9_-]{16,}"
    r"|\bBearer\s+[A-Za-z0-9_.-]{16,}"
    r"|-----BEGIN (?:RSA |EC |OPENSSH )?PRIVATE KEY-----"
    r"|(?im:^\s*(?:export\s+)?(?:OPENAI_API_KEY|AWS_SECRET_ACCESS_KEY|API_KEY)\s*[=:]\s*[\"']?[A-Za-z0-9_-]{12,})"
)


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _relative_path(path: str) -> str:
    if not isinstance(path, str) or not path or "\\" in path:
        raise ValueError("Evidence paths must be nonempty relative POSIX paths")
    if any(ord(char) < 32 for char in path) or ":" in path:
        raise ValueError("Invalid evidence path")
    pure = PurePosixPath(path)
    if pure.is_absolute() or PureWindowsPath(path).is_absolute():
        raise ValueError("Absolute evidence paths are forbidden")
    # Check raw components too: PurePath normalizes away a single dot.
    if any(part in {"", ".", ".."} for part in path.split("/")):
        raise ValueError("Traversal and ambiguous evidence paths are forbidden")
    if any(part.endswith((".", " ")) for part in path.split("/")):
        raise ValueError("Windows-ambiguous evidence paths are forbidden")
    return pure.as_posix()


def _check_policy(path: str, kind: str) -> None:
    parts = PurePosixPath(path).parts
    lowered = [part.lower() for part in parts]
    for part in lowered:
        if (part in FORBIDDEN_COMPONENTS or part.startswith("final_seed")
                or part.startswith(".env") or SECRET_NAME.search(part)):
            raise ValueError("Forbidden evidence path")
    suffix = PurePosixPath(path).suffix.lower()
    if kind == "source":
        if not (parts[0] in SOURCE_ROOTS or path in SOURCE_FILES) or suffix not in SOURCE_SUFFIXES:
            raise ValueError("Source evidence must be an allowlisted code or specification file")
        # Manuscripts and packaged results may contain held-out evaluations.
        if (parts[0] == "incentive_aware" and len(parts) > 1
                and (parts[1].lower().startswith("paper")
                     or parts[1].lower() in {"reporting", "reports", "results"})):
            raise ValueError("Paper/reporting artifacts are outside source evidence")
    elif kind == "development":
        if parts[0] != "runs" or not DEVELOPMENT_STAGES.intersection(lowered[1:-1]):
            raise ValueError("Development evidence must be inside an explicit development/search stage")
        if suffix not in TEXT_SUFFIXES:
            raise ValueError("Only textual development records are readable")
    else:
        raise ValueError("Evidence kind must be source or development")


class EvidenceStore:
    """A content-hashed allowlist of text files, with one-based paged reads."""

    def __init__(self, root: str | Path, allowed_paths: Mapping[str, str]):
        self.root = Path(root).resolve(strict=True)
        if not self.root.is_dir() or not isinstance(allowed_paths, Mapping) or not allowed_paths:
            raise ValueError("A workspace directory and nonempty explicit allowlist are required")
        self._entries = {}
        for raw_path, kind in allowed_paths.items():
            path = _relative_path(raw_path)
            _check_policy(path, kind)
            data = self._safe_bytes(path, kind)
            text = data.decode("utf-8-sig")
            self._entries[path] = {"path": path, "kind": kind,
                                   "sha256": sha256_bytes(data), "bytes": len(data),
                                   "total_lines": len(text.splitlines())}

    def _safe_bytes(self, path: str, kind: str) -> bytes:
        _check_policy(path, kind)
        candidate = self.root.joinpath(*PurePosixPath(path).parts)
        current = self.root
        for part in PurePosixPath(path).parts:
            current = current / part
            stat = current.lstat()
            # On Windows, junctions are reparse points even on Python versions
            # without Path.is_junction(). Reject both junctions and symlinks.
            if current.is_symlink() or getattr(stat, "st_file_attributes", 0) & 0x400:
                raise ValueError("Symlinks and junctions are forbidden in evidence paths")
        resolved = candidate.resolve(strict=True)
        try:
            canonical = resolved.relative_to(self.root).as_posix()
        except ValueError as exc:
            raise ValueError("Evidence escapes workspace") from exc
        _check_policy(canonical, kind)
        if not resolved.is_file():
            raise ValueError("Evidence entry must be a regular file")
        data = resolved.read_bytes()
        try:
            decoded = data.decode("utf-8-sig")
        except UnicodeDecodeError as exc:
            raise ValueError("Evidence must be UTF-8 text") from exc
        if "\x00" in decoded or SECRET_CONTENT.search(decoded):
            raise ValueError("Evidence contains binary data or credential-like content")
        return data

    def index(self) -> dict:
        return {"schema_version": 1, "scope": "explicit development and source evidence only",
                "page_limits": {"max_lines": 500, "max_chars": 64000},
                "files": [dict(self._entries[key]) for key in sorted(self._entries)]}

    def read_full(self, path: str, max_chars: int) -> dict:
        """Controller-side complete read with one integrity check, no truncation.

        Unlike model-facing pages, this avoids repeatedly scanning a large bank
        while loading it for numerical audits. A character limit is mandatory.
        """
        path = _relative_path(path)
        if path not in self._entries:
            raise ValueError("Path is not in the evidence allowlist")
        if type(max_chars) is not int or max_chars < 1:
            raise ValueError("max_chars must be a positive integer")
        entry = self._entries[path]
        data = self._safe_bytes(path, entry["kind"])
        if sha256_bytes(data) != entry["sha256"]:
            raise ValueError("Evidence changed after manifest creation; create a new store")
        content = data.decode("utf-8-sig")
        if len(content) > max_chars:
            raise ValueError("Complete record exceeds configured bound; nothing was truncated")
        return {**entry, "start_line": 1, "end_line": entry["total_lines"],
                "content": content, "has_more": False}

    def read(self, path: str, start_line: int = 1, max_lines: int = 100) -> dict:
        path = _relative_path(path)
        if path not in self._entries:
            raise ValueError("Path is not in the evidence allowlist")
        if (type(start_line) is not int or start_line < 1 or type(max_lines) is not int
                or not 1 <= max_lines <= 500):
            raise ValueError("Use start_line >= 1 and 1 <= max_lines <= 500")
        entry = self._entries[path]
        data = self._safe_bytes(path, entry["kind"])
        if sha256_bytes(data) != entry["sha256"]:
            raise ValueError("Evidence changed after manifest creation; create a new store")
        lines = data.decode("utf-8-sig").splitlines()
        if start_line > len(lines) + 1:
            raise ValueError("start_line is beyond end of file")
        selected = lines[start_line - 1:start_line - 1 + max_lines]
        content = "\n".join(selected)
        if len(content) > 64000:
            raise ValueError("Page exceeds text limit; request fewer lines")
        end_line = start_line + len(selected) - 1
        return {**entry, "start_line": start_line, "end_line": end_line,
                "content": content, "has_more": end_line < len(lines)}
