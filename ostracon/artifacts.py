"""Publish complete artifacts with hashes and verification provenance."""
from __future__ import annotations

import hashlib
import json
import tempfile
from pathlib import Path

from .executor.sandbox import normalize_package
from .guardrails.paths import escapes_work_dir, is_reserved
from .state import suite_hash

NOTE = "OSTRACON_RESULT.md"
MANIFEST = "OSTRACON_MANIFEST.json"


def _available(root: Path) -> None:
    if root.is_symlink() or (root.exists() and (not root.is_dir() or any(root.iterdir()))):
        raise FileExistsError(f"artifact destination must be absent or empty: {root}")


def check_destination(directory: str | Path) -> None:
    _available(Path(directory).absolute())


def emit(final: dict, reason: str, directory: str | Path, metadata: dict | None = None) -> list[Path]:
    """Stage and atomically publish; refuse to overwrite existing artifacts.

    Only a new sibling staging directory is cleaned on failure. The explicitly
    selected destination is never recursively removed or replaced.
    """
    selected = Path(directory).absolute()
    _available(selected)
    root = selected.resolve()
    root.parent.mkdir(parents=True, exist_ok=True)
    planned: dict[str, str] = {}
    excluded: list[str] = []
    for path, source in (final.get("files") or {}).items():
        normal = path.replace("\\", "/")
        if (not escapes_work_dir(path) and not is_reserved(path)
                and normal != "tests" and not normal.startswith("tests/")
                and path not in (NOTE, MANIFEST)):
            planned[path] = source
        else:
            excluded.append(path)
    # the sandbox runs `python -m tool` through the entry shim it adds when the files have no
    # tool/__main__.py; the export must hold the same file or it runs differently from what was tested
    planned = normalize_package(planned)
    exported_tests: dict[str, str] = {}
    for path, source in (final.get("tests") or {}).items():
        if not escapes_work_dir(path) and path not in (NOTE, MANIFEST):
            planned[path] = source
            exported_tests[path] = source
        else:
            excluded.append(path)
    status = {
        "shipped": "SHIPPED (INTERNAL TESTS PASSED): the frozen suite passed and the review gate accepted it",
        "unverified": "UNVERIFIED: internal verification is incomplete.\n\nReason: " + reason,
    }.get(final.get("verdict", ""), "NOT SHIPPED: " + reason)
    planned[NOTE] = (f"# Ostracon result\n\n{status}\n\n"
                     "Run it with `python -m tool` from this folder.\n")
    with tempfile.TemporaryDirectory(prefix=".ostracon-export-", dir=root.parent) as temporary:
        stage = Path(temporary).resolve()
        if stage.parent != root.parent:
            raise ValueError("staging directory escaped the selected destination parent")
        for path, source in planned.items():
            target = (stage / path).resolve()
            if target == stage or not target.is_relative_to(stage):
                raise ValueError("artifact path escaped staging")
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(source, encoding="utf-8", newline="\n")
        actual_hash = suite_hash(exported_tests) if exported_tests else ""
        manifest = {
            "schema_version": 1, "verdict": final.get("verdict", ""), "reason": reason,
            "review": {"failure_kind": final.get("review_failure_kind", "none"),
                       "failure_reason": final.get("review_failure_reason", "")},
            "verification": {"tests_frozen": bool(final.get("tests_frozen")),
                             "recorded_suite_hash": final.get("tests_hash", ""),
                             "actual_suite_hash": actual_hash,
                             "suite_hash_matches": bool(actual_hash and actual_hash == final.get("tests_hash"))},
            "metadata": metadata or {},
            "excluded_paths": sorted(set(excluded)),
            "sha256": {path: hashlib.sha256((stage / path).read_bytes()).hexdigest()
                       for path in sorted(planned)},
        }
        (stage / MANIFEST).write_text(json.dumps(manifest, indent=2, ensure_ascii=False,
                                                sort_keys=True) + "\n", encoding="utf-8", newline="\n")
        _available(selected)
        if root.exists():
            root.rmdir()  # Only an empty explicitly selected destination, never recursive.
        stage.rename(root)
    return [root / path for path in [*planned, MANIFEST]]
