"""SG_UBEM pipeline package.

This __init__ installs a UTF-8 stdout/stderr guard so unicode characters
(checkmarks, warnings, arrows etc.) inside print() calls do not crash on
Windows when the default console encoding is cp1252 and stdout is
redirected to a file.

The guard runs once at first import of the pipeline package, which
covers all entrypoints (any tools/* script or pipeline/* module that
does `from pipeline import ...` or `from pipeline.X import ...`).
"""
import sys as _sys

try:
    if hasattr(_sys.stdout, "reconfigure"):
        _sys.stdout.reconfigure(encoding="utf-8", errors="replace")
        _sys.stderr.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    # Best-effort: if the underlying stream cannot be reconfigured
    # (e.g. detached, already-wrapped), fall through silently.
    pass
