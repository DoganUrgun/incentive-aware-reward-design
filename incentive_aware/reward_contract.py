"""Bounded, deterministic, named shaping programs shared by both search arms."""
from __future__ import annotations

import ast
from types import SimpleNamespace

import numpy as np


NP_FUNCTIONS = {
    "array", "asarray", "zeros", "ones", "full", "zeros_like", "ones_like",
    "clip", "where", "minimum", "maximum", "abs", "sum", "mean", "min", "max",
    "sqrt", "tanh", "sign", "log1p", "exp", "float32", "float64",
}
BUILTINS = {"float": float, "int": int, "min": min, "max": max, "abs": abs, "len": len}
MAX_SOURCE_CHARS = 16_000
MAX_AST_NODES = 800
MAX_ARRAY_ELEMENTS = 64
MAX_TERM_ABS = 1_000_000.0
RESERVED_TERM = "clipping_adjustment"


def _small_array(value, dtype=None):
    array = np.asarray(value, dtype=dtype)
    if array.ndim > 1 or array.size > MAX_ARRAY_ELEMENTS or array.dtype.kind not in "biuf":
        raise ValueError("Only small numeric scalars and one-dimensional vectors are available")
    return array


def _restricted_numpy():
    """Keep constructors small and disallow NumPy output-buffer mutations."""
    constructors = {"zeros", "ones", "full"}
    unary = {"abs", "sqrt", "tanh", "sign", "log1p", "exp", "zeros_like", "ones_like"}
    reductions = {"sum", "mean", "min", "max"}

    def wrapped(name):
        def call(*args, **kwargs):
            allowed_keywords = {"dtype"} if name in constructors | {"array", "asarray", "zeros_like", "ones_like"} else set()
            if name in reductions:
                allowed_keywords = {"axis"} | ({"dtype"} if name in {"sum", "mean"} else set())
            if name == "clip":
                allowed_keywords = {"a_min", "a_max"}
            if set(kwargs) - allowed_keywords:
                raise ValueError("Unsupported NumPy keyword; output buffers are unavailable")
            if "dtype" in kwargs and kwargs["dtype"] not in (np.float32, np.float64):
                raise ValueError("Only float32 and float64 dtypes are available")
            if "axis" in kwargs and kwargs["axis"] not in (None, 0, -1):
                raise ValueError("Only vector reductions are available")
            limits = {"array": 2, "asarray": 2, "zeros": 2, "ones": 2, "full": 3,
                      "clip": 3, "where": 3, "minimum": 2, "maximum": 2}
            max_args = limits.get(name, 1)
            if not args or len(args) > max_args:
                raise ValueError(f"Unsupported arguments for np.{name}")
            if name in constructors:
                raw_shape = args[0]
                if isinstance(raw_shape, (tuple, list)):
                    if len(raw_shape) != 1:
                        raise ValueError("Only one-dimensional allocations are available")
                    raw_shape = raw_shape[0]
                if not isinstance(raw_shape, (int, np.integer)) or not 0 <= raw_shape <= MAX_ARRAY_ELEMENTS:
                    raise ValueError("Allocation exceeds the small-vector limit")
                numeric = args[1:2] if name == "full" else ()
                for value in numeric:
                    _small_array(value)
                dtype_position = 2 if name == "full" else 1
                if len(args) > dtype_position and args[dtype_position] not in (np.float32, np.float64):
                    raise ValueError("Only numeric floating dtypes are available")
            else:
                data_args = args[:1] if name in {"array", "asarray"} | unary | reductions else args
                for value in data_args:
                    _small_array(value)
                if name in {"array", "asarray"} and len(args) == 2 and args[1] not in (np.float32, np.float64):
                    raise ValueError("Only numeric floating dtypes are available")
                for key, value in kwargs.items():
                    if key in {"a_min", "a_max"}:
                        _small_array(value)
            with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
                result = getattr(np, name)(*args, **kwargs)
            return _small_array(result)
        return call

    functions = {name: wrapped(name) for name in NP_FUNCTIONS - {"float32", "float64"}}
    functions.update(float32=np.float32, float64=np.float64)
    return SimpleNamespace(**functions)


def _numeric_builtin(name):
    def call(*args):
        for value in args:
            _small_array(value)
        return BUILTINS[name](*args)
    return call


def _checked_clip(clip_abs):
    value = float(clip_abs)
    if not np.isfinite(value) or not 0.0 <= value <= MAX_TERM_ABS:
        raise ValueError("clip_abs must be finite and between zero and 1000000")
    return value


def compile_shaping(source: str):
    if not isinstance(source, str) or len(source) > MAX_SOURCE_CHARS:
        raise ValueError("Reward source exceeds the size limit")
    tree = ast.parse(source)
    if len(tree.body) != 1 or not isinstance(tree.body[0], ast.FunctionDef):
        raise ValueError("Exactly one top-level function is required")
    fn = tree.body[0]
    if (fn.name != "candidate_shaping" or [a.arg for a in fn.args.args] != ["features", "n_agents"]
            or fn.args.posonlyargs or fn.args.kwonlyargs):
        raise ValueError("Use def candidate_shaping(features, n_agents)")
    if (fn.decorator_list or fn.args.defaults or fn.args.kwarg or fn.args.vararg
            or fn.args.kw_defaults or fn.returns or any(arg.annotation for arg in fn.args.args)):
        raise ValueError("Decorators, annotations, defaults, and variadic arguments are unavailable")
    nodes = list(ast.walk(fn))
    if len(nodes) > MAX_AST_NODES:
        raise ValueError("Reward source exceeds the operation limit")
    allowed_nodes = (ast.FunctionDef, ast.arguments, ast.arg, ast.Return, ast.Assign, ast.Expr,
                     ast.If, ast.IfExp, ast.Name, ast.Load, ast.Store, ast.Constant, ast.Dict,
                     ast.List, ast.Tuple, ast.Subscript, ast.Slice, ast.BinOp, ast.UnaryOp,
                     ast.BoolOp, ast.Compare, ast.Call, ast.Attribute, ast.keyword,
                     ast.Add, ast.Sub, ast.Mult, ast.Div, ast.FloorDiv, ast.Mod, ast.Pow,
                     ast.USub, ast.UAdd, ast.Not, ast.Invert, ast.And, ast.Or,
                     ast.BitAnd, ast.BitOr, ast.BitXor, ast.Eq, ast.NotEq, ast.Lt,
                     ast.LtE, ast.Gt, ast.GtE, ast.Is, ast.IsNot, ast.In, ast.NotIn)
    parents = {child: node for node in nodes for child in ast.iter_child_nodes(node)}
    forbidden = (ast.Import, ast.ImportFrom, ast.While, ast.For, ast.AsyncFor,
                 ast.With, ast.AsyncWith, ast.Try, ast.Raise, ast.ClassDef,
                 ast.Lambda, ast.Global, ast.Nonlocal, ast.Delete, ast.ListComp,
                 ast.SetComp, ast.DictComp, ast.GeneratorExp, ast.Await, ast.Yield)
    for node in nodes:
        if not isinstance(node, allowed_nodes):
            raise ValueError(f"Unsupported operation: {type(node).__name__}")
        if isinstance(node, forbidden):
            raise ValueError(f"Unsupported operation: {type(node).__name__}")
        if isinstance(node, ast.FunctionDef) and node is not fn:
            raise ValueError("Nested functions are unavailable")
        if isinstance(node, ast.Name) and node.id.startswith("_"):
            raise ValueError("Private names are unavailable")
        if isinstance(node, ast.Attribute):
            if not isinstance(node.value, ast.Name):
                raise ValueError("Chained attributes are unavailable")
            allowed = ((node.value.id == "np" and node.attr in NP_FUNCTIONS)
                       or (node.value.id == "features" and node.attr == "get"))
            if not allowed:
                raise ValueError(f"Unsupported attribute {node.value.id}.{node.attr}")
        if isinstance(node, ast.Call):
            if not isinstance(node.func, (ast.Name, ast.Attribute)):
                raise ValueError("Only direct numerical calls are available")
            if isinstance(node.func, ast.Name) and node.func.id not in BUILTINS:
                raise ValueError(f"Unsupported call {node.func.id}")
            if any(keyword.arg is None for keyword in node.keywords):
                raise ValueError("Expanded keyword arguments are unavailable")
        if isinstance(node, (ast.Assign, ast.AugAssign, ast.AnnAssign)):
            targets = node.targets if isinstance(node, ast.Assign) else [node.target]
            if any(not isinstance(t, ast.Name) for t in targets):
                raise ValueError("Only local variable assignment is permitted")
            if any(t.id in {"features", "n_agents", "np", "candidate_shaping"} | set(BUILTINS) for t in targets):
                raise ValueError("Input and numerical helper names cannot be reassigned")
        if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Pow):
            if not isinstance(node.right, ast.Constant) or not isinstance(node.right.value, (int, float)) or abs(node.right.value) > 4:
                raise ValueError("Powers require a small constant exponent")
        if isinstance(node, (ast.List, ast.Tuple)):
            parent = parents[node]
            if (len(node.elts) > MAX_ARRAY_ELEMENTS or not isinstance(parent, ast.Call)
                    or not isinstance(parent.func, ast.Attribute) or not isinstance(parent.func.value, ast.Name)
                    or parent.func.value.id != "np"
                    or parent.func.attr not in {"array", "asarray", "zeros", "ones", "full"}):
                raise ValueError("Literal vectors are available only in small NumPy constructors")
        if isinstance(node, ast.Subscript) and isinstance(node.slice, (ast.Tuple, ast.Constant)):
            if isinstance(node.slice, ast.Tuple) or node.slice.value is None or node.slice.value is Ellipsis:
                raise ValueError("Vector indexing cannot introduce dimensions")
        if isinstance(node, ast.Dict) and any(key is None for key in node.keys):
            raise ValueError("Dictionary expansion is unavailable")
        if isinstance(node, ast.Constant):
            if isinstance(node.value, float) and not np.isfinite(node.value):
                raise ValueError("Numeric constants must be finite")
            if isinstance(node.value, str):
                parent = parents[node]
                is_key = isinstance(parent, ast.Dict) and node in parent.keys
                is_lookup = (isinstance(parent, ast.Call) and isinstance(parent.func, ast.Attribute)
                             and isinstance(parent.func.value, ast.Name) and parent.func.value.id == "features"
                             and parent.func.attr == "get" and parent.args and node is parent.args[0])
                is_subscript = (isinstance(parent, ast.Subscript) and node is parent.slice
                                and isinstance(parent.value, ast.Name) and parent.value.id == "features")
                is_docstring = isinstance(parent, ast.Expr) and parent is fn.body[0]
                if not (is_key or is_lookup or is_subscript or is_docstring):
                    raise ValueError("Strings are available only as fixed keys and docstrings")
    numerical_builtins = {name: _numeric_builtin(name) for name in BUILTINS if name != "len"}
    numerical_builtins["len"] = len
    scope = {"__builtins__": numerical_builtins, "np": _restricted_numpy()}
    exec(compile(tree, "<bounded-shaping>", "exec"), scope, scope)
    return scope["candidate_shaping"]


SPARSE_SOURCE = '''def candidate_shaping(features, n_agents):
    return {"no_shaping": np.zeros(n_agents)}
'''
OVERCOOKED_MANUAL_SOURCE = '''def candidate_shaping(features, n_agents):
    z = np.zeros(n_agents)
    return {"potting": 3.0 * (features.get("event_potting_onion", z) + features.get("event_potting_tomato", z)),
            "useful_dish": 3.0 * features.get("event_useful_dish_pickup", z),
            "soup_pickup": 5.0 * features.get("event_pot_soup_pickup", z)}
'''
