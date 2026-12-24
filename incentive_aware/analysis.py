"""Model-written numerical Python over explicit recorded evidence in a worker.

This is a restricted analysis runtime, not an arbitrary shell or general Python
sandbox. Imports, filesystem/network/process APIs, reflection, and private names
are unavailable to submitted code. A credential-free subprocess adds wall-time,
CPU/memory, numerical allocation, instruction, and output bounds. Windows uses
a Job Object and fails closed if that resource boundary cannot be installed.
"""
from __future__ import annotations

import ast
import asyncio
from contextlib import contextmanager
import csv
from dataclasses import asdict, dataclass
import hashlib
import io
import importlib.util
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import time
from typing import Sequence
import uuid


NUMPY_FUNCTIONS = frozenset({
    "array", "asarray", "zeros", "ones", "full", "arange", "linspace",
    "mean", "median", "std", "var", "sum", "min", "max", "abs", "sqrt",
    "log", "log1p", "exp", "clip", "where", "minimum", "maximum", "diff",
    "cumsum", "cumprod", "sort", "argsort", "unique", "bincount", "histogram",
    "corrcoef", "percentile", "quantile", "isfinite", "isnan", "isinf",
    "concatenate", "stack", "vstack", "hstack", "polyfit", "round", "all", "any",
})
NUMPY_VALUES = frozenset({"float64", "float32", "int64", "int32", "nan", "inf", "pi"})
METHODS = frozenset({"get", "items", "keys", "values", "copy", "append", "extend",
    "pop", "setdefault", "update", "tolist", "reshape", "astype", "flatten", "ravel",
    "transpose", "mean", "sum", "std", "var", "min", "max", "round", "sort",
    "split", "strip", "lower", "startswith", "endswith", "count", "index"})
ATTRIBUTES = METHODS | {"shape", "size", "ndim", "T", "real", "imag"}
BUILTIN_NAMES = frozenset({"len", "range", "enumerate", "zip", "float", "int", "bool",
    "str", "list", "dict", "tuple", "set", "abs", "min", "max", "sum", "round",
    "sorted", "all", "any", "print"})
NODES = (ast.Module, ast.Assign, ast.AugAssign, ast.Expr, ast.For, ast.While, ast.If,
    ast.FunctionDef, ast.arguments, ast.arg, ast.Return, ast.Break, ast.Continue, ast.Pass,
    ast.Name, ast.Load, ast.Store, ast.Constant, ast.List, ast.Tuple, ast.Dict, ast.Set,
    ast.Subscript, ast.Slice, ast.Attribute, ast.Call, ast.keyword, ast.BinOp, ast.UnaryOp,
    ast.BoolOp, ast.Compare, ast.IfExp, ast.ListComp, ast.DictComp, ast.SetComp,
    ast.GeneratorExp, ast.comprehension, ast.JoinedStr, ast.FormattedValue,
    ast.Add, ast.Sub, ast.Mult, ast.Div, ast.FloorDiv, ast.Mod, ast.Pow, ast.MatMult,
    ast.USub, ast.UAdd, ast.Not, ast.And, ast.Or, ast.Eq, ast.NotEq, ast.Lt, ast.LtE,
    ast.Gt, ast.GtE, ast.In, ast.NotIn, ast.Is, ast.IsNot, ast.BitAnd, ast.BitOr,
    ast.BitXor, ast.Invert)


def _json(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, allow_nan=False)


def _sha(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


@dataclass(frozen=True)
class AnalysisLimits:
    max_code_chars: int = 32_000
    max_ast_nodes: int = 4_000
    max_input_chars: int = 32_000_000
    max_result_chars: int = 128_000
    max_stdout_chars: int = 16_000
    max_array_elements: int = 500_000
    max_instruction_events: int = 2_000_000
    timeout_seconds: float = 20.0
    memory_mb: int = 512

    def __post_init__(self):
        for key, value in asdict(self).items():
            if key == "timeout_seconds":
                if not isinstance(value, (int, float)) or not math.isfinite(value) or value <= 0:
                    raise ValueError("Analysis timeout must be finite and positive")
            elif type(value) is not int or value < 1:
                raise ValueError("Analysis bounds must be positive integers")
        if self.memory_mb < 128:
            raise ValueError("Analysis memory bound must allow the Python/NumPy runtime")


def validate_analysis_code(code: str, limits: AnalysisLimits | None = None):
    limits = limits or AnalysisLimits()
    if not isinstance(code, str) or not code.strip() or len(code) > limits.max_code_chars:
        raise ValueError("Analysis code is empty or exceeds its explicit bound")
    try:
        tree = ast.parse(code, mode="exec")
    except SyntaxError as exc:
        raise ValueError("Analysis syntax error: " + str(exc)) from exc
    nodes = list(ast.walk(tree))
    if len(nodes) > limits.max_ast_nodes:
        raise ValueError("Analysis AST exceeds its explicit bound")
    functions = {node.name for node in nodes if isinstance(node, ast.FunctionDef)}
    for node in nodes:
        if not isinstance(node, NODES):
            raise ValueError("Unsupported analysis syntax: " + type(node).__name__)
        if isinstance(node, (ast.Name, ast.arg, ast.FunctionDef)):
            name = getattr(node, "id", getattr(node, "arg", getattr(node, "name", "")))
            if name.startswith("_"):
                raise ValueError("Private names and reflection are unavailable")
        if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Store) and node.id in {"np", "records", "data", "__builtins__"}:
            raise ValueError("Analysis input/namespace names cannot be rebound")
        if isinstance(node, ast.FunctionDef) and (node.decorator_list or node.returns is not None):
            raise ValueError("Decorators and function annotations are unavailable")
        if isinstance(node, ast.arg) and node.annotation is not None:
            raise ValueError("Function annotations are unavailable")
        if isinstance(node, ast.Attribute):
            if isinstance(node.value, ast.Name) and node.value.id == "np":
                if node.attr not in NUMPY_FUNCTIONS | NUMPY_VALUES:
                    raise ValueError("NumPy capability is unavailable: " + node.attr)
            elif node.attr not in ATTRIBUTES:
                raise ValueError("Attribute is unavailable: " + node.attr)
        if isinstance(node, ast.Call):
            if isinstance(node.func, ast.Name):
                if node.func.id not in BUILTIN_NAMES | functions:
                    raise ValueError("Function is unavailable: " + node.func.id)
            elif not isinstance(node.func, ast.Attribute):
                raise ValueError("Indirect calls are unavailable")
            if any(keyword.arg is None for keyword in node.keywords):
                raise ValueError("Expanded call keyword arguments are unavailable")
        if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Pow):
            if not isinstance(node.right, ast.Constant) or type(node.right.value) is not int or not 0 <= node.right.value <= 8:
                raise ValueError("Powers require a literal exponent between zero and eight")
        if isinstance(node, ast.Constant) and isinstance(node.value, (bytes, complex)):
            raise ValueError("Only ordinary text and real numeric literals are available")
        if isinstance(node, ast.comprehension) and node.is_async:
            raise ValueError("Async comprehensions are unavailable")
    return tree


def _parse_record(record):
    suffix = Path(record["path"]).suffix.lower()
    text = record["content"]
    if suffix == ".csv":
        reader = csv.DictReader(io.StringIO(text))
        if not reader.fieldnames or len(reader.fieldnames) != len(set(reader.fieldnames)):
            raise ValueError("Analysis CSV needs unique column names")
        value = []
        for row in reader:
            if None in row:
                raise ValueError("Analysis CSV has a malformed row")
            parsed = {}
            for key, item in row.items():
                if isinstance(item, str) and item.lstrip().startswith(("[", "{")):
                    try:
                        item = json.loads(item)
                    except json.JSONDecodeError:
                        pass
                parsed[key] = item
            value.append(parsed)
        return {**record, "format": "csv_rows", "data": value}
    if suffix == ".json":
        return {**record, "format": "json", "data": json.loads(text)}
    if suffix == ".jsonl":
        rows = [json.loads(line) for line in text.splitlines() if line.strip()]
        if rows and isinstance(rows[0], dict) and rows[0].get("schema_version") == 1 and "provenance" in rows[0] and "transitions" not in rows[0]:
            value = {**rows[0], "transitions": rows[1:]}
            return {**record, "format": "transition_bank", "data": value}
        return {**record, "format": "jsonl_rows", "data": rows}
    raise ValueError("Numerical analyses accept complete CSV/JSON/JSONL development records")


@contextmanager
def _windows_job(process, limits):
    if os.name != "nt":
        yield
        return
    import ctypes
    from ctypes import wintypes

    class BasicLimits(ctypes.Structure):
        _fields_ = [("process_time", ctypes.c_longlong), ("job_time", ctypes.c_longlong),
            ("flags", wintypes.DWORD), ("min_working_set", ctypes.c_size_t),
            ("max_working_set", ctypes.c_size_t), ("active_processes", wintypes.DWORD),
            ("affinity", ctypes.c_size_t), ("priority", wintypes.DWORD), ("scheduling", wintypes.DWORD)]
    class IOCounts(ctypes.Structure):
        _fields_ = [(name, ctypes.c_ulonglong) for name in
                    ("read_ops", "write_ops", "other_ops", "read_bytes", "write_bytes", "other_bytes")]
    class ExtendedLimits(ctypes.Structure):
        _fields_ = [("basic", BasicLimits), ("io", IOCounts),
            ("process_memory", ctypes.c_size_t), ("job_memory", ctypes.c_size_t),
            ("peak_process_memory", ctypes.c_size_t), ("peak_job_memory", ctypes.c_size_t)]
    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel.CreateJobObjectW.argtypes, kernel.CreateJobObjectW.restype = [ctypes.c_void_p, wintypes.LPCWSTR], wintypes.HANDLE
    kernel.SetInformationJobObject.argtypes = [wintypes.HANDLE, ctypes.c_int, ctypes.c_void_p, wintypes.DWORD]
    kernel.SetInformationJobObject.restype = wintypes.BOOL
    kernel.AssignProcessToJobObject.argtypes, kernel.AssignProcessToJobObject.restype = [wintypes.HANDLE, wintypes.HANDLE], wintypes.BOOL
    kernel.CloseHandle.argtypes, kernel.CloseHandle.restype = [wintypes.HANDLE], wintypes.BOOL
    handle = kernel.CreateJobObjectW(None, None)
    if not handle:
        raise RuntimeError("Cannot create analysis resource boundary")
    try:
        info = ExtendedLimits()
        # Process CPU time, one active process, per-process memory, kill on close.
        info.basic.flags = 0x2 | 0x8 | 0x100 | 0x2000
        info.basic.process_time = math.ceil(limits.timeout_seconds) * 10_000_000
        info.basic.active_processes = 1
        info.process_memory = limits.memory_mb * 1024 * 1024
        if not kernel.SetInformationJobObject(handle, 9, ctypes.byref(info), ctypes.sizeof(info)):
            raise RuntimeError("Cannot configure analysis resource boundary")
        if not kernel.AssignProcessToJobObject(handle, wintypes.HANDLE(int(process._handle))):
            raise RuntimeError("Cannot install analysis resource boundary")
        yield
    finally:
        kernel.CloseHandle(handle)


class AnalysisWorker:
    """Execute model-authored numerical analyses over exact allowlisted records.

    User code receives `records[path]` (metadata plus parsed data) and the shorter
    alias `data[path]` (parsed data only), and `paths=list(data)` listing precisely
    the selected record paths. Code must assign a JSON-compatible `result`.
    CSV cell strings can be converted with float/int; component JSON
    cells are already dictionaries. JSONL banks expose data[path]['transitions'].
    Small functions, loops, comprehensions, NumPy statistics and array arithmetic
    are supported. Input records are copied into an isolated worker, not mounted
    as arbitrary files. Every job retains its code, full inputs, outputs and hashes.
    `type()` and class/reflection access are deliberately unsupported; use the
    documented CSV/JSON/transition-bank schemas, `.get`, lengths and numeric casts.
    """
    def __init__(self, evidence_store, output_root: str | Path, *, limits: AnalysisLimits | None = None):
        self.store = evidence_store
        self.directory = Path(output_root).resolve()
        self.directory.mkdir(parents=True, exist_ok=True)
        self.limits = limits or AnalysisLimits()
        self.implementation_sha256 = _sha(Path(__file__).read_text(encoding="utf-8"))

    async def arun(self, code: str, paths: Sequence[str]) -> dict:
        return await asyncio.to_thread(self.run, code, paths)

    def run(self, code: str, paths: Sequence[str]) -> dict:
        if _sha(Path(__file__).read_text(encoding="utf-8")) != self.implementation_sha256:
            raise ValueError("Analysis implementation changed; create a new worker/protocol identity")
        validate_analysis_code(code, self.limits)
        if isinstance(paths, str) or not paths or len(set(paths)) != len(paths):
            raise ValueError("Provide unique explicit development record paths")
        records = {}
        used = len(code)
        for path in paths:
            record = self.store.read_full(path, max_chars=self.limits.max_input_chars)
            if record["kind"] != "development":
                raise ValueError("Numerical worker accepts development records only")
            used += len(record["content"])
            if used > self.limits.max_input_chars:
                raise ValueError("Combined complete analysis input exceeds bound; nothing was truncated")
            parsed = _parse_record(record)
            # The exact content is archived in input.json. Avoid doubling it in
            # the subprocess payload: parsed records still cover every row.
            records[path] = {key: value for key, value in parsed.items() if key != "content"}
        payload = {"code": code, "records": records, "limits": asdict(self.limits)}
        rendered = _json(payload)
        if len(rendered) > self.limits.max_input_chars:
            raise ValueError("Parsed complete analysis input exceeds bound; nothing was truncated")
        directory = self.directory / ("analysis_" + uuid.uuid4().hex)
        directory.mkdir()
        (directory / "input.json").write_text(rendered, encoding="utf-8")
        (directory / "analysis.py").write_text(code, encoding="utf-8")
        environment = {"OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1",
                       "NUMEXPR_NUM_THREADS": "1", "PYTHONNOUSERSITE": "1"}
        if os.name == "nt":
            # Explicit noncredential operating-system location only; PATH,
            # API keys, home/configuration and the parent environment are absent.
            environment["SystemRoot"] = os.environ.get("SystemRoot", r"C:\Windows")
            environment["WINDIR"] = environment["SystemRoot"]
        # Find NumPy in this Python installation. The isolated worker receives
        # this explicit dependency directory, not the repository or PYTHONPATH.
        numpy_spec = importlib.util.find_spec("numpy")
        if numpy_spec is None or numpy_spec.origin is None:
            raise ImportError("Install NumPy with the repository requirements")
        numpy_directory = Path(numpy_spec.origin).resolve().parent.parent
        executable = sys.executable
        if os.name == "nt" and sys.prefix != sys.base_prefix:
            # The Windows venv redirector starts a second process. Launch the
            # interpreter identified by CPython so the Job Object can keep its
            # one-process limit and bind the actual numerical worker.
            base_executable = Path(getattr(sys, "_base_executable", "") or "")
            if not base_executable.is_absolute() or not base_executable.is_file():
                raise RuntimeError("Cannot locate the current Python runtime for isolated numerical analysis")
            executable = str(base_executable.resolve(strict=True))
        command = [executable, "-I", "-S", str(Path(__file__).resolve()), "--worker",
                   str(numpy_directory)]
        started = time.monotonic()
        process = subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
            stderr=subprocess.PIPE, cwd=str(directory), env=environment,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        try:
            with _windows_job(process, self.limits):
                try:
                    stdout, stderr = process.communicate(rendered.encode("utf-8"), timeout=self.limits.timeout_seconds)
                except subprocess.TimeoutExpired:
                    process.kill()
                    stdout, stderr = process.communicate()
                    report = {"ok": False, "error": "Analysis exceeded wall-time bound"}
                else:
                    if process.returncode != 0:
                        report = {"ok": False, "error": "Analysis worker exited within its resource boundary",
                                  "returncode": process.returncode}
                    elif len(stdout) > self.limits.max_result_chars + self.limits.max_stdout_chars + 16_000:
                        report = {"ok": False, "error": "Analysis worker protocol output exceeded bound"}
                    else:
                        try:
                            report = json.loads(stdout.decode("utf-8"))
                        except (ValueError, UnicodeDecodeError):
                            report = {"ok": False, "error": "Analysis worker returned invalid protocol output"}
        except Exception as exc:
            process.kill()
            stdout, stderr = process.communicate()
            report = {"ok": False, "error": type(exc).__name__ + ": " + str(exc)}
        report.update(analysis_sha256=_sha(code), analysis_code=code,
            evidence=[{key: record[key] for key in ("path", "sha256", "format", "total_lines")}
                      for record in records.values()],
            elapsed_seconds=time.monotonic() - started, limits=asdict(self.limits),
            execution="isolated restricted numerical subprocess",
            artifact_directory=str(directory))
        (directory / "worker_stdout.txt").write_bytes(stdout)
        (directory / "worker_stderr.txt").write_bytes(stderr)
        (directory / "result.json").write_text(_json(report), encoding="utf-8")
        return report


def _worker(payload):
    """Runs only after parent installs Windows limits and supplies stdin."""
    limits = AnalysisLimits(**payload["limits"])
    if os.name != "nt":
        import resource
        resource.setrlimit(resource.RLIMIT_AS, (limits.memory_mb * 1024 * 1024,) * 2)
        resource.setrlimit(resource.RLIMIT_CPU, (math.ceil(limits.timeout_seconds),) * 2)
    import numpy as numpy
    limit = limits.max_array_elements

    def guard_shape(shape):
        if math.prod(shape) > limit:
            raise ValueError("Numerical allocation exceeds element bound")

    def unwrap(value):
        if isinstance(value, BoundedArray):
            return value.view(numpy.ndarray)
        if isinstance(value, tuple):
            return tuple(unwrap(item) for item in value)
        if isinstance(value, list):
            return [unwrap(item) for item in value]
        return value

    def wrap(value):
        if isinstance(value, numpy.ndarray):
            guard_shape(value.shape)
            if value.dtype.kind not in "biuf":
                raise ValueError("Only real numeric NumPy arrays are available")
            return value.view(BoundedArray)
        if isinstance(value, tuple):
            return tuple(wrap(item) for item in value)
        if isinstance(value, numpy.generic):
            return value.item()
        return value

    class BoundedArray(numpy.ndarray):
        def __array_ufunc__(self, ufunc, method, *inputs, **kwargs):
            arrays = [numpy.asarray(item) for item in inputs if isinstance(item, numpy.ndarray)]
            if method == "__call__" and arrays:
                guard_shape(numpy.broadcast_shapes(*(item.shape for item in arrays)))
            elif method == "outer" and arrays:
                guard_shape(tuple(item.size for item in arrays))
            elif method not in {"reduce", "accumulate", "reduceat"}:
                raise ValueError("Unsupported numerical ufunc method")
            if "out" in kwargs:
                kwargs["out"] = unwrap(kwargs["out"])
            return wrap(getattr(ufunc, method)(*(unwrap(item) for item in inputs), **kwargs))

        def __array_function__(self, function, types, args, kwargs):
            if function.__name__ not in NUMPY_FUNCTIONS:
                raise ValueError("Unsupported array function: " + function.__name__)
            return numeric(function.__name__, *args, **kwargs)

        def reshape(self, *shape, **kwargs):
            requested = shape[0] if len(shape) == 1 and isinstance(shape[0], (tuple, list)) else shape
            if all(value >= 0 for value in requested):
                guard_shape(requested)
            return wrap(numpy.ndarray.reshape(self, *shape, **kwargs))

    def numeric(name, *args, **kwargs):
        if name in {"zeros", "ones", "full"}:
            shape = args[0] if args else kwargs.get("shape")
            guard_shape((shape,) if isinstance(shape, int) else shape)
        elif name == "linspace":
            count = args[2] if len(args) > 2 else kwargs.get("num", 50)
            guard_shape((count,))
        elif name == "arange":
            start, stop, step = (0, args[0], 1) if len(args) == 1 else (args[0], args[1], args[2] if len(args) > 2 else 1)
            guard_shape((max(0, math.ceil((stop - start) / step)),))
        elif name == "polyfit":
            degree = args[2] if len(args) > 2 else kwargs.get("deg")
            if type(degree) is not int or not 0 <= degree <= 8:
                raise ValueError("Polynomial degree must be between zero and eight")
        elif name == "corrcoef":
            first = numpy.asarray(unwrap(args[0]))
            variables = first.shape[0 if kwargs.get("rowvar", True) else 1] if first.ndim == 2 else (2 if len(args) > 1 else 1)
            guard_shape((variables, variables))
        elif name == "histogram":
            bins = args[1] if len(args) > 1 else kwargs.get("bins", 10)
            if isinstance(bins, int):
                guard_shape((bins,))
        elif name == "bincount":
            values = numpy.asarray(unwrap(args[0]))
            if values.size:
                guard_shape((int(values.max()) + 1,))
            guard_shape((kwargs.get("minlength", 0),))
        elif name in {"concatenate", "stack", "vstack", "hstack"}:
            guard_shape((sum(numpy.asarray(unwrap(item)).size for item in args[0]),))
        return wrap(getattr(numpy, name)(*(unwrap(item) for item in args),
                    **{key: unwrap(value) for key, value in kwargs.items()}))

    class NumericNamespace:
        pass
    namespace = NumericNamespace()
    for name in NUMPY_FUNCTIONS:
        setattr(namespace, name, (lambda name: lambda *args, **kwargs: numeric(name, *args, **kwargs))(name))
    for name in NUMPY_VALUES:
        setattr(namespace, name, getattr(numpy, name))
    captured = io.StringIO()

    def bounded_print(*args, sep=" ", end="\n"):
        value = sep.join(str(item) for item in args) + end
        if captured.tell() + len(value) > limits.max_stdout_chars:
            raise ValueError("Analysis printed output exceeds bound")
        captured.write(value)

    def bounded_range(*args):
        values = range(*args)
        if len(values) > limits.max_instruction_events:
            raise ValueError("Analysis range exceeds instruction bound")
        return values

    builtins = {"len": len, "range": bounded_range, "enumerate": enumerate, "zip": zip,
        "float": float, "int": int, "bool": bool, "str": str, "list": list, "dict": dict,
        "tuple": tuple, "set": set, "abs": abs, "min": min, "max": max, "sum": sum,
        "round": round, "sorted": sorted, "all": all, "any": any, "print": bounded_print}
    tree = validate_analysis_code(payload["code"], limits)
    scope = {"__builtins__": builtins, "np": namespace, "records": payload["records"],
             "data": {path: record["data"] for path, record in payload["records"].items()},
             "paths": list(payload["records"])}
    events = 0
    def trace(frame, event, arg):
        nonlocal events
        if frame.f_code.co_filename == "<recorded-data-analysis>":
            frame.f_trace_opcodes = True
            events += 1
            if events > limits.max_instruction_events:
                raise ValueError("Analysis exceeded instruction-event bound")
        return trace
    try:
        sys.settrace(trace)
        exec(compile(tree, "<recorded-data-analysis>", "exec"), scope, scope)
    finally:
        sys.settrace(None)
    if "result" not in scope:
        raise ValueError("Analysis must assign a JSON-compatible result")
    def plain(value):
        if isinstance(value, numpy.ndarray):
            return plain(value.tolist())
        if isinstance(value, numpy.generic):
            return plain(value.item())
        if isinstance(value, dict):
            return {str(key): plain(item) for key, item in value.items()}
        if isinstance(value, (list, tuple)):
            return [plain(item) for item in value]
        if value is None or isinstance(value, (str, bool, int, float)):
            return value
        raise ValueError("Analysis result contains unsupported objects")
    result = plain(scope["result"])
    if len(_json(result)) > limits.max_result_chars:
        raise ValueError("Complete numerical result exceeds bound; nothing was truncated")
    return {"ok": True, "result": result, "stdout": captured.getvalue(),
            "instruction_events": events, "worker_pid": os.getpid()}


if __name__ == "__main__":
    if len(sys.argv) != 3 or sys.argv[1] != "--worker":
        raise SystemExit("This module is launched only by AnalysisWorker")
    # -I -S ignores parent PYTHONPATH and site customizations; add only the
    # installed numerical dependency directory, after stdin arrives.
    raw = sys.stdin.buffer.read()
    try:
        payload = json.loads(raw.decode("utf-8"))
        sys.path.insert(0, sys.argv[2])
        answer = _worker(payload)
    except Exception as exc:
        answer = {"ok": False, "error": type(exc).__name__ + ": " + str(exc)}
    sys.stdout.buffer.write(_json(answer).encode("utf-8"))
