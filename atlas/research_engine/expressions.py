"""A small, validated language for mathematical expressions on completed bars (spec V2.0.16).

An expression is text such as `ret(5) / atr(14)` or `zs(ret(4) - gret(4), 100)`.
It is parsed into a tree of whitelisted nodes and evaluated with numpy. It is
never executed as code: there are no names, attributes, subscripts, strings,
imports or calls outside the two tables below, and the size of the tree and of
every window is bounded.

Every feature at bar t uses bar t and earlier bars only, so a value never
depends on a later bar. A test asserts it by changing later bars.

Features (pips are 0.0001):
    ret(n)    mid close now minus the mid close n bars ago, in pips
    gret(n)   the same for GBP_USD (0 bars of look-ahead; the last completed value)
    xret(n)   the same for EUR_GBP
    atr(n)    average true range of the last n bars, in pips
    vol(n)    standard deviation of the last n one-bar moves, in pips
    z(n)      close minus its n-bar mean, in units of its n-bar standard deviation
    pos(n)    where the close sits in the n-bar high-low range, from -1 (low) to +1 (high)
    rng()     this bar's high minus low, in pips
    body()    this bar's close minus open, as a share of its range, -1 to +1
    spread()  quoted spread at the close, in pips
    tri()     log(EUR_USD) - log(GBP_USD) - log(EUR_GBP), in units of 0.0001
    hour()    UTC hour the bar belongs to, 0 to 23
    dow()     weekday the bar belongs to, 0 Monday to 6 Sunday

Functions of expressions:
    abs(x) sign(x) lag(x, k) mean(x, n) std(x, n) zs(x, n) max(a, b) min(a, b)
and + - * / with numbers, unary minus, and a < b or a > b (1 where true, 0 where false).
"""

from __future__ import annotations

import ast
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

PIP = 1e-4
MAX_NODES = 40
MAX_DEPTH = 8
MAX_WINDOW = 500
MAX_NUMBER = 1000.0
# A signal is the expression's distance from its own mean over this many bars, in standard deviations.
STANDARD_WINDOW = 500
STANDARD_MIN = 100
ID_BITS = 40
REGISTRY_PATH = Path("research") / "memory" / "expressions.jsonl"

# name -> number of window arguments
FEATURES = {"ret": 1, "gret": 1, "xret": 1, "atr": 1, "vol": 1, "z": 1, "pos": 1, "rng": 0, "body": 0, "spread": 0, "tri": 0, "hour": 0, "dow": 0}
# name -> (expression arguments, window arguments)
FUNCTIONS = {"abs": (1, 0), "sign": (1, 0), "lag": (1, 1), "mean": (1, 1), "std": (1, 1), "zs": (1, 1), "max": (2, 0), "min": (2, 0)}
_BINARY = {ast.Add: "+", ast.Sub: "-", ast.Mult: "*", ast.Div: "/"}
_COMPARE = {ast.Lt: "<", ast.Gt: ">"}


class ExpressionError(ValueError):
    """The text is not an expression of this language."""


# ----- parsing --------------------------------------------------------------------


def _window(node) -> int:
    if not isinstance(node, ast.Constant) or isinstance(node.value, bool) or not isinstance(node.value, int):
        raise ExpressionError("a window is a whole number written out")
    if not 1 <= node.value <= MAX_WINDOW:
        raise ExpressionError(f"a window is between 1 and {MAX_WINDOW} bars")
    return int(node.value)


def _build(node, depth: int, counter: list) -> tuple:
    """A checked tree: nested tuples of ("num", x), ("feat", name, n), ("call", name, args, n), ("bin", op, a, b), ("neg", a), ("cmp", op, a, b)."""
    counter[0] += 1
    if counter[0] > MAX_NODES:
        raise ExpressionError(f"an expression has at most {MAX_NODES} parts")
    if depth > MAX_DEPTH:
        raise ExpressionError(f"an expression is nested at most {MAX_DEPTH} deep")
    if isinstance(node, ast.Constant):
        if isinstance(node.value, bool) or not isinstance(node.value, (int, float)):
            raise ExpressionError("only numbers may be written")
        value = float(node.value)
        if not np.isfinite(value) or abs(value) > MAX_NUMBER:
            raise ExpressionError(f"a number is between -{MAX_NUMBER:g} and {MAX_NUMBER:g}")
        return ("num", value)
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
        return ("neg", _build(node.operand, depth + 1, counter))
    if isinstance(node, ast.BinOp) and type(node.op) in _BINARY:
        return ("bin", _BINARY[type(node.op)], _build(node.left, depth + 1, counter), _build(node.right, depth + 1, counter))
    if isinstance(node, ast.Compare) and len(node.ops) == 1 and type(node.ops[0]) in _COMPARE:
        return ("cmp", _COMPARE[type(node.ops[0])], _build(node.left, depth + 1, counter), _build(node.comparators[0], depth + 1, counter))
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and not node.keywords:
        name = node.func.id
        if name in FEATURES:
            if len(node.args) != FEATURES[name]:
                raise ExpressionError(f"{name} takes {FEATURES[name]} window")
            return ("feat", name, _window(node.args[0]) if FEATURES[name] else 0)
        if name in FUNCTIONS:
            inner, windows = FUNCTIONS[name]
            if len(node.args) != inner + windows:
                raise ExpressionError(f"{name} takes {inner + windows} arguments")
            args = tuple(_build(arg, depth + 1, counter) for arg in node.args[:inner])
            return ("call", name, args, _window(node.args[inner]) if windows else 0)
        raise ExpressionError(f"unknown function {name}")
    raise ExpressionError("only numbers, + - * /, < >, and the listed functions may be used")


def parse(text: str) -> tuple:
    """The checked tree of an expression. Raises ExpressionError for anything outside the language."""
    if not isinstance(text, str) or not text.strip() or len(text) > 400:
        raise ExpressionError("an expression is a short line of text")
    try:
        module = ast.parse(text.strip(), mode="eval")
    except SyntaxError as exc:
        raise ExpressionError("not a well-formed expression") from exc
    tree = _build(module.body, 1, [0])
    if not _has_feature(tree):
        raise ExpressionError("an expression has to read the market: it needs at least one feature")
    return tree


def _has_feature(tree: tuple) -> bool:
    kind = tree[0]
    if kind == "feat":
        return True
    if kind == "num":
        return False
    if kind == "neg":
        return _has_feature(tree[1])
    if kind == "call":
        return any(_has_feature(arg) for arg in tree[2])
    return _has_feature(tree[2]) or _has_feature(tree[3])


def _number(value: float) -> str:
    return str(int(value)) if float(value).is_integer() else format(value, ".6g")


def canonical(tree: tuple) -> str:
    """One spelling for one expression: fixed spacing, fixed number format, every operation in brackets."""
    kind = tree[0]
    if kind == "num":
        return _number(tree[1])
    if kind == "feat":
        return f"{tree[1]}({tree[2]})" if FEATURES[tree[1]] else f"{tree[1]}()"
    if kind == "neg":
        return f"(-{canonical(tree[1])})"
    if kind == "call":
        inner = ", ".join(canonical(arg) for arg in tree[2])
        return f"{tree[1]}({inner}, {tree[3]})" if FUNCTIONS[tree[1]][1] else f"{tree[1]}({inner})"
    return f"({canonical(tree[2])} {tree[1]} {canonical(tree[3])})"


def skeleton(tree: tuple) -> str:
    """The expression with every number and window replaced by a mark: the same shape with other parameters has the same skeleton."""
    kind = tree[0]
    if kind == "num":
        return "#"
    if kind == "feat":
        return f"{tree[1]}(#)" if FEATURES[tree[1]] else f"{tree[1]}()"
    if kind == "neg":
        return f"(-{skeleton(tree[1])})"
    if kind == "call":
        inner = ", ".join(skeleton(arg) for arg in tree[2])
        return f"{tree[1]}({inner}, #)" if FUNCTIONS[tree[1]][1] else f"{tree[1]}({inner})"
    return f"({skeleton(tree[2])} {tree[1]} {skeleton(tree[3])})"


def normalize(text: str) -> str:
    return canonical(parse(text))


def expression_id(text: str) -> int:
    """First forty bits of the hash of the canonical text."""
    return int(hashlib.sha256(normalize(text).encode("utf-8")).hexdigest()[: ID_BITS // 4], 16)


# ----- evaluation -----------------------------------------------------------------


def _column(frame: pd.DataFrame, name: str) -> np.ndarray | None:
    return frame[name].to_numpy(dtype=float) if name in frame.columns else None


def _shift(values: np.ndarray, bars: int) -> np.ndarray:
    out = np.full(values.shape, np.nan)
    if bars == 0:
        return values.astype(float, copy=True)
    if bars < len(values):
        out[bars:] = values[:-bars]
    return out


def _rolling(values: np.ndarray, bars: int, how: str) -> np.ndarray:
    window = pd.Series(values).rolling(bars, min_periods=bars)
    return getattr(window, how)().to_numpy(dtype=float)


class _Bars:
    """The series an expression can read, taken from a frame of completed bars."""

    def __init__(self, frame: pd.DataFrame):
        self.n = len(frame)
        bid_c = _column(frame, "bid_c")
        ask_c = _column(frame, "ask_c")
        self.close = bid_c
        self.mid = bid_c if ask_c is None else (bid_c + ask_c) / 2
        self.ask_c = ask_c
        self.open = _column(frame, "bid_o")
        self.high = _column(frame, "bid_h")
        self.low = _column(frame, "bid_l")
        self.pound = _column(frame, "gu_mid")
        self.cross = _column(frame, "eg_mid")
        self.triangle = _column(frame, "triangle_residual")
        stamps = None
        for name in ("decision_time", "close_time"):
            if name in frame.columns:
                stamps = pd.to_datetime(frame[name], utc=True) - pd.Timedelta(microseconds=1)
                break
        self.stamps = stamps
        self._true_range = None

    def nothing(self) -> np.ndarray:
        return np.full(self.n, np.nan)

    def true_range(self) -> np.ndarray:
        if self._true_range is None:
            if self.high is None or self.low is None:
                self._true_range = self.nothing()
            else:
                before = _shift(self.close, 1)
                self._true_range = np.fmax(self.high - self.low, np.fmax(np.abs(self.high - before), np.abs(self.low - before))) / PIP
        return self._true_range

    def feature(self, name: str, bars: int) -> np.ndarray:
        if name == "ret":
            return (self.mid - _shift(self.mid, bars)) / PIP
        if name in ("gret", "xret"):
            other = self.pound if name == "gret" else self.cross
            return self.nothing() if other is None else (other - _shift(other, bars)) / PIP
        if name == "atr":
            return _rolling(self.true_range(), bars, "mean")
        if name == "vol":
            return _rolling((self.mid - _shift(self.mid, 1)) / PIP, bars, "std")
        if name == "z":
            spread = _rolling(self.mid, bars, "std")
            with np.errstate(invalid="ignore", divide="ignore"):
                return np.where(spread > 0, (self.mid - _rolling(self.mid, bars, "mean")) / spread, np.nan)
        if name == "pos":
            if self.high is None or self.low is None:
                return self.nothing()
            top, bottom = _rolling(self.high, bars, "max"), _rolling(self.low, bars, "min")
            with np.errstate(invalid="ignore", divide="ignore"):
                return np.where(top > bottom, 2 * (self.close - bottom) / (top - bottom) - 1, np.nan)
        if name == "rng":
            return self.nothing() if self.high is None or self.low is None else (self.high - self.low) / PIP
        if name == "body":
            if self.high is None or self.low is None or self.open is None:
                return self.nothing()
            with np.errstate(invalid="ignore", divide="ignore"):
                return np.where(self.high > self.low, (self.close - self.open) / (self.high - self.low), 0.0)
        if name == "spread":
            return self.nothing() if self.ask_c is None else (self.ask_c - self.close) / PIP
        if name == "tri":
            return self.nothing() if self.triangle is None else self.triangle * 1e4
        if name == "hour":
            return self.nothing() if self.stamps is None else self.stamps.dt.hour.to_numpy(dtype=float)
        if name == "dow":
            return self.nothing() if self.stamps is None else self.stamps.dt.day_of_week.to_numpy(dtype=float)
        raise ExpressionError(f"unknown feature {name}")


def _value(tree: tuple, bars: _Bars) -> np.ndarray:
    kind = tree[0]
    if kind == "num":
        return np.full(bars.n, tree[1])
    if kind == "feat":
        return bars.feature(tree[1], tree[2])
    if kind == "neg":
        return -_value(tree[1], bars)
    if kind == "call":
        name, args, window = tree[1], tree[2], tree[3]
        first = _value(args[0], bars)
        if name == "abs":
            return np.abs(first)
        if name == "sign":
            return np.sign(first)
        if name == "lag":
            return _shift(first, window)
        if name == "mean":
            return _rolling(first, window, "mean")
        if name == "std":
            return _rolling(first, window, "std")
        if name == "zs":
            spread = _rolling(first, window, "std")
            with np.errstate(invalid="ignore", divide="ignore"):
                return np.where(spread > 0, (first - _rolling(first, window, "mean")) / spread, np.nan)
        second = _value(args[1], bars)
        return np.fmax(first, second) if name == "max" else np.fmin(first, second)
    left, right = _value(tree[2], bars), _value(tree[3], bars)
    with np.errstate(invalid="ignore", divide="ignore"):
        if kind == "cmp":
            out = (left < right) if tree[1] == "<" else (left > right)
            return np.where(np.isfinite(left) & np.isfinite(right), out.astype(float), np.nan)
        if tree[1] == "+":
            return left + right
        if tree[1] == "-":
            return left - right
        if tree[1] == "*":
            return left * right
        return np.where(right != 0, left / right, np.nan)


def evaluate(text: str, frame: pd.DataFrame) -> np.ndarray:
    """The expression's value at the close of every bar of `frame`. NaN where it cannot be computed."""
    values = _value(parse(text), _Bars(frame)).astype(float)
    values[~np.isfinite(values)] = np.nan
    return values


def standardized(values: np.ndarray) -> np.ndarray:
    """Distance from the mean of the last STANDARD_WINDOW bars, in standard deviations of those bars."""
    series = pd.Series(values)
    window = series.rolling(STANDARD_WINDOW, min_periods=STANDARD_MIN)
    mean, spread = window.mean().to_numpy(dtype=float), window.std().to_numpy(dtype=float)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(spread > 0, (values - mean) / spread, np.nan)


def signal(text: str, k_tenths: int, follow: int, frame: pd.DataFrame) -> np.ndarray:
    """Direction (-1, 0, +1) at the close of every bar: where the standardized value is at least k tenths from zero.

    `follow` 1 trades with the sign of the value, 0 against it.
    """
    score = standardized(evaluate(text, frame))
    limit = int(k_tenths) / 10.0
    out = np.zeros(len(score), dtype=int)
    with np.errstate(invalid="ignore"):
        out[score >= limit] = 1
        out[score <= -limit] = -1
    return out if int(follow) == 1 else -out


# ----- registry -------------------------------------------------------------------


class ExpressionRegistry:
    """Canonical texts by id, in an append-only file. An id is content: the same text has the same id on any machine."""

    def __init__(self, path: Path):
        self.path = Path(path)
        self._texts: dict[int, str] = {}
        if self.path.exists():
            for line in self.path.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    record = json.loads(line)
                    self._texts[int(record["id"])] = record["expression"]

    def register(self, text: str) -> tuple:
        """(id, canonical text). Written once; a second registration of the same expression changes nothing."""
        normal = normalize(text)
        key = expression_id(normal)
        known = self._texts.get(key)
        if known is None:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with self.path.open("a", encoding="utf-8") as handle:
                handle.write(json.dumps({"id": key, "expression": normal}) + "\n")
            self._texts[key] = normal
        elif known != normal:
            raise ExpressionError(f"two expressions share the id {key}; the registry refuses the second")
        return key, normal

    def lookup(self, key: int) -> str | None:
        return self._texts.get(int(key))

    def __len__(self) -> int:
        return len(self._texts)


_REGISTRY: ExpressionRegistry | None = None


def use_registry(path: Path | None = None) -> ExpressionRegistry:
    """Point the `expr` signal family at a registry file. Without a path, the project's own."""
    global _REGISTRY
    _REGISTRY = ExpressionRegistry(REGISTRY_PATH if path is None else path)
    return _REGISTRY


def registry() -> ExpressionRegistry:
    return _REGISTRY if _REGISTRY is not None else use_registry()


def registered_signal(key: int, k_tenths: int, follow: int, frame: pd.DataFrame) -> np.ndarray:
    """The signal of a registered expression. An id that is not registered gives no signal."""
    text = registry().lookup(key)
    if text is None:
        return np.zeros(len(frame), dtype=int)
    return signal(text, k_tenths, follow, frame)
