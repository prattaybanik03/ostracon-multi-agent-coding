"""Packaging of generated code: make sure `python -m tool` has something to run."""
from __future__ import annotations


def _find_entry(files: dict[str, str]) -> str | None:
    """Best-effort: which file the model intended as the CLI entry point."""
    named_main = [p for p in files if p.endswith("__main__.py")]
    if named_main:
        return named_main[0]
    for path, source in files.items():
        if "__main__" in source and "sys.argv" in source:
            return path
    return None


def normalize_package(files: dict[str, str]) -> dict[str, str]:
    """Make sure `python -m tool` has something to run.

    The Developer reliably writes internally-consistent code but unreliably
    names its package `tool`, even when the Planner's system prompt states the
    rule directly (see PLANNER_SYS in nodes.py) — a small model following its
    own file plan is not the same as it obeying a structural naming rule every
    time. Rewriting the model's own import statements to relocate its files
    under tool/ is fragile and can introduce a bug of our own. Instead every
    file is left exactly where the model put it — its own imports keep
    resolving exactly as it wrote them — and one small tool/__main__.py is
    added that re-executes whichever file looks like the model's entry point.
    The sandbox writes only files under tool/ (guardrails/paths.py: is_tool_file),
    so in a scored run the shim helps only an entry file elsewhere under tool/.
    """
    if "tool/__main__.py" in files:
        return files                      # already correct, nothing to do
    entry = _find_entry(files)
    if entry is None:
        return files                      # can't tell; let the Executor report it plainly
    shim = f"import runpy\nrunpy.run_path({entry!r}, run_name='__main__')\n"
    return {**files, "tool/__main__.py": shim}
