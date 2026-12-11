"""The sandbox worker: a separate Python process that keeps the dataset in memory and runs analyst code.

Runs as ``python -I sandbox_worker.py <csv>``, so it never imports this package, and the guard below is self-contained.
The parent imports ``check`` and ``to_jsonable`` from this file too, so there is one source of truth.

Protocol: one JSON line in (``{"code": ...}``), one JSON line out (``{"ok", "stdout", "result", "chart", "error", "seconds"}``).

Layers of protection (defence in depth, *not* a hard security boundary; see the README):
1. AST guard: no imports, no dunder or private attributes, no file, network or eval-like APIs, no ``exec``/``open``/...
2. A minimal set of builtins.
3. A separate process with a memory limit, killed and restarted by the parent on timeout.
4. Each run gets a fresh copy of the DataFrame, so one analysis can't corrupt the next.
"""

from __future__ import annotations

import ast
import contextlib
import io
import json
import math
import sys
import time
from typing import Any

MAX_CODE_CHARS = 8000
BANNED_NAMES = {"open", "exec", "eval", "compile", "__import__", "globals", "locals", "vars", "getattr", "setattr",
                "delattr", "input", "breakpoint", "help", "exit", "quit", "memoryview", "classmethod", "staticmethod",
                "super", "object", "type"}
BANNED_ATTRS = {"eval", "query", "io", "load", "save", "savez", "savetxt", "loadtxt", "genfromtxt", "fromfile", "tofile",
                "memmap", "lib", "ctypeslib", "system", "plot", "style", "pipe", "ctypes", "testing", "api", "options",
                "set_option", "show_versions", "DataFrame.to_pickle"}
ALLOWED_TO = {"to_dict", "to_list", "to_frame", "to_period", "to_timestamp", "to_numpy", "to_string", "to_datetime",
              "to_numeric", "to_records", "to_series", "to_timedelta", "to_flat_index", "to_pydatetime", "tolist"}
SAFE_BUILTINS = {name: __builtins__[name] if isinstance(__builtins__, dict) else getattr(__builtins__, name) for name in (
    "abs", "all", "any", "bool", "dict", "enumerate", "filter", "float", "int", "isinstance", "len", "list", "map", "max",
    "min", "print", "range", "reversed", "round", "set", "sorted", "str", "sum", "tuple", "zip", "slice", "divmod", "pow",
    "frozenset", "next", "iter", "Exception", "ValueError", "KeyError", "TypeError", "ZeroDivisionError", "IndexError")}


def check(code: str) -> str | None:
    """Return a reason the code is refused, or None if it may run."""
    if len(code) > MAX_CODE_CHARS:
        return f"code is longer than {MAX_CODE_CHARS} characters"
    try:
        tree = ast.parse(code)
    except SyntaxError as e:
        return f"SyntaxError: {e.msg} (line {e.lineno})"
    for node in ast.walk(tree):
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            return "imports are not allowed: pd, np and math are already available"
        if isinstance(node, (ast.Global, ast.Nonlocal)):
            return "global/nonlocal are not allowed"
        if isinstance(node, ast.Name) and (node.id in BANNED_NAMES or node.id.startswith("__")):
            return f"name '{node.id}' is not allowed"
        if isinstance(node, ast.Attribute):
            a = node.attr
            if a.startswith("_"):
                return f"private/dunder attribute '.{a}' is not allowed"
            if a in BANNED_ATTRS or a.startswith("read_") or (a.startswith("to_") and a not in ALLOWED_TO):
                return f"'.{a}' is not allowed in the sandbox (no file, network or eval APIs)"
    return None


def to_jsonable(obj: Any, depth: int = 0) -> Any:
    """Convert pandas/numpy results into small JSON values (tables are capped at 40 rows)."""
    import numpy as np
    import pandas as pd

    if depth > 4:
        return str(obj)[:200]
    if isinstance(obj, pd.DataFrame):
        obj = obj.head(40)
        return {"columns": [str(c) for c in obj.columns],
                "index": [to_jsonable(i, depth + 1) for i in obj.index],
                "rows": [[to_jsonable(v, depth + 1) for v in row] for row in obj.itertuples(index=False)]}
    if isinstance(obj, pd.Series):
        return {str(to_jsonable(k, depth + 1)): to_jsonable(v, depth + 1) for k, v in obj.head(60).items()}
    if isinstance(obj, dict):
        return {str(to_jsonable(k, depth + 1)): to_jsonable(v, depth + 1) for k, v in list(obj.items())[:60]}
    if isinstance(obj, (list, tuple, set, np.ndarray, pd.Index)):
        return [to_jsonable(v, depth + 1) for v in list(obj)[:400]]
    if isinstance(obj, (np.bool_, bool)):
        return bool(obj)
    if isinstance(obj, (np.integer, int)):
        return int(obj)
    if isinstance(obj, (np.floating, float)):
        f = float(obj)
        return None if math.isnan(f) or math.isinf(f) else round(f, 4)
    if obj is None or isinstance(obj, str):
        return obj
    return str(obj)


def clean_chart(chart: Any) -> dict | None:
    if not isinstance(chart, dict) or "x" not in chart or "y" not in chart:
        return None
    y = chart["y"]
    return {"kind": chart.get("kind", "bar") if chart.get("kind") in ("bar", "line") else "bar",
            "title": str(chart.get("title", ""))[:120], "x": to_jsonable(list(chart["x"]))[:400],
            "y": {str(k): to_jsonable(list(v))[:400] for k, v in y.items()} if isinstance(y, dict) else to_jsonable(list(y))[:400]}


def execute(code: str, base_df: Any) -> dict[str, Any]:
    import numpy as np
    import pandas as pd

    t0 = time.time()
    reason = check(code)
    if reason:
        return {"ok": False, "stdout": "", "result": None, "chart": None, "error": f"Blocked: {reason}", "seconds": 0.0}
    ns: dict[str, Any] = {"__builtins__": SAFE_BUILTINS, "pd": pd, "np": np, "math": math, "df": base_df.copy()}
    out = io.StringIO()
    try:
        with contextlib.redirect_stdout(out):
            exec(compile(code, "<analysis>", "exec"), ns)  # noqa: S102 - guarded above, isolated process
        ok, error = True, None
    except Exception as e:
        ok, error = False, f"{type(e).__name__}: {e}"[:1500]
    return {"ok": ok, "stdout": out.getvalue()[-4000:], "result": to_jsonable(ns.get("result")),
            "chart": clean_chart(ns.get("chart")), "error": error, "seconds": round(time.time() - t0, 3)}


def main() -> None:
    import pandas as pd

    df = pd.read_csv(sys.argv[1], parse_dates=["order_date"], keep_default_na=False,
                     dtype={"app_version": str, "promo_code": str})
    print(json.dumps({"ready": True, "rows": len(df)}), flush=True)
    for line in sys.stdin:
        reply = execute(json.loads(line)["code"], df)
        print(json.dumps(reply, default=str), flush=True)


if __name__ == "__main__":
    main()
