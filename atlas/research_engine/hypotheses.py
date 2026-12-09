"""Where hypotheses come from (spec V2.0.6, V2.0.9, built as V2.0.16).

Three sources, each producing the same thing: a claim that can fail.

1. A written catalog: relationships with a stated reason, across the horizons
   from one hour to ten days. Written before any of them was tested.
2. The language model on this computer. It is shown the features and
   functions of the expression language, what a round trip costs, and what
   research memory already holds, and replies with one hypothesis: a
   statement, the reason it might hold, an expression, a timeframe, a hold,
   and whether the market should move with the expression or against it. The
   reply is data. It is parsed, the expression is checked against the
   language, and anything else is dropped. The model computes nothing.
3. A seeded sampler over the catalog's templates, so that research goes on
   when the model is unreachable.

A hypothesis is a dict:
    {"source", "statement", "rationale", "expression", "timeframe", "hold", "k", "follow"}
`k` is the threshold in tenths of a standard deviation; `follow` is 1 when the
claim is that price moves with the expression's sign and 0 when against it.
"""

from __future__ import annotations

import json
import random
import urllib.request

from atlas.research_engine.expressions import ExpressionError, FEATURES, FUNCTIONS, normalize

# Holds a signal timeframe may be tested with, in minutes: never shorter than one bar, and inside the hold grid.
HOLDS = {
    "M15": (60, 240, 480),
    "M30": (120, 240, 480, 960),
    "H1": (240, 480, 960, 1440, 2880),
    "H4": (480, 1440, 2880, 5760, 7200, 14400),
    "D": (1440, 2880, 7200, 14400),
}
THRESHOLDS = (10, 15, 20)
OLLAMA_URL = "http://127.0.0.1:11434/api/generate"
DEFAULT_MODEL = "qwen3.5:9b"
BANNED = ("import", "subprocess", "os.", "eval(", "exec(", "http", "socket", "/orders", "token", "password", "__", "2024", "2025", "2026", "validation", "holdout")


def category(hold_minutes: int) -> str:
    """The research category of spec V2.0.10 a hold belongs to."""
    if hold_minutes <= 480:
        return "intraday"
    if hold_minutes <= 2880:
        return "short_swing"
    if hold_minutes <= 7200:
        return "swing"
    return "extended_swing"


def make(source: str, statement: str, rationale: str, expression: str, timeframe: str, hold: int, follow: int, k: int = 10) -> dict:
    """A checked hypothesis. Raises ExpressionError or ValueError when it is not one."""
    if timeframe not in HOLDS:
        raise ValueError(f"signals come from {', '.join(HOLDS)}")
    if int(hold) not in HOLDS[timeframe]:
        raise ValueError(f"a {timeframe} signal is tested with a hold of {HOLDS[timeframe]} minutes")
    if int(k) not in THRESHOLDS or int(follow) not in (0, 1):
        raise ValueError("k is 10, 15 or 20 and follow is 0 or 1")
    return {"source": source, "statement": statement.strip(), "rationale": rationale.strip(), "expression": normalize(expression), "timeframe": timeframe,
            "hold": int(hold), "k": int(k), "follow": int(follow)}


def definition(hypothesis: dict) -> dict:
    """Exactly what is claimed: this is the identity of a hypothesis and of its relationship test."""
    return {"kind": "expression", "pair": "EUR_USD", "expression": hypothesis["expression"], "timeframe": hypothesis["timeframe"], "hold": hypothesis["hold"],
            "k": hypothesis["k"], "follow": hypothesis["follow"]}


# ----- 1. the written catalog -----------------------------------------------------

_TEMPLATES = (
    # (name, expression with {n}, follow, reason, {timeframe: ((n, hold), ...)})
    ("trend persistence", "ret({n})", 1,
     "Exchange rates have shown time-series momentum over weeks to months: a pair that has risen tends to keep rising, as positions are built slowly and news is absorbed slowly.",
     {"D": ((5, 1440), (5, 7200), (20, 7200), (20, 14400), (60, 14400)), "H4": ((6, 1440), (30, 2880), (30, 5760)), "H1": ((24, 480), (24, 1440))}),
    ("short-term reversal", "ret({n})", 0,
     "A fast move often overshoots when it is driven by a burst of one-sided orders rather than by news, and part of it is given back once those orders are done.",
     {"D": ((1, 1440), (3, 2880)), "H4": ((1, 480), (3, 1440)), "H1": ((4, 240), (4, 480)), "M15": ((4, 60), (16, 240))}),
    ("displacement in units of range, continuing", "ret({n}) / atr(14)", 1,
     "A move that is large against the recent range is more likely to be information than noise, and informed moves tend to continue.",
     {"H1": ((4, 480), (8, 960)), "H4": ((2, 1440), (6, 2880)), "D": ((1, 2880), (2, 7200))}),
    ("displacement in units of range, reversing", "ret({n}) / atr(14)", 0,
     "A move that is large against the recent range may exhaust the orders behind it, and price then falls back toward where it started.",
     {"M15": ((4, 240),), "H1": ((4, 240),), "H4": ((2, 480),), "D": ((1, 1440),)}),
    ("stretch from the mean, reverting", "z({n})", 0,
     "Price far from its own recent average, measured in its own variation, has moved further than is usual, and tends to come part of the way back.",
     {"D": ((10, 2880), (20, 7200)), "H4": ((20, 1440), (20, 2880)), "H1": ((24, 480), (24, 960)), "M30": ((20, 240),)}),
    ("position in the range, continuing", "pos({n})", 1,
     "A close near the top of a multi-day range shows buyers in control through the whole range, and a break of such a range tends to run.",
     {"D": ((20, 7200), (20, 14400), (5, 7200)), "H4": ((30, 2880), (30, 5760))}),
    ("euro stronger than pound, continuing", "ret({n}) - gret({n})", 1,
     "When the euro rises against the dollar by more than the pound does, the move is about the euro and not about the dollar, and currency-specific moves persist longer than dollar moves that both pairs share.",
     {"H1": ((4, 480), (24, 1440)), "H4": ((6, 1440), (6, 2880)), "D": ((5, 7200),)}),
    ("euro stronger than pound, converging", "ret({n}) - gret({n})", 0,
     "The two dollar pairs move together most of the time, so a gap that opens between them tends to close, with the pair that ran ahead giving some back.",
     {"M15": ((4, 60), (16, 240)), "H1": ((4, 240),), "H4": ((6, 1440),)}),
    ("pound leads euro", "gret({n})", 1,
     "The two pairs share the dollar leg. If dollar news reaches the pound first, the pound's last move says something about the euro's next one.",
     {"M15": ((1, 60), (4, 240)), "M30": ((1, 120),), "H1": ((1, 240),)}),
    ("euro cross strength", "xret({n})", 1,
     "A rise in the euro against the pound is euro strength with the dollar taken out, and may show in the euro's dollar price with a delay.",
     {"H1": ((4, 480),), "H4": ((6, 1440),), "D": ((5, 7200),)}),
    ("triangle residual closing", "tri()", 0,
     "The three pairs are tied by arithmetic. When the euro's dollar price is high against what the other two imply, quotes are out of step and the gap closes.",
     {"M15": ((0, 60),), "H1": ((0, 240),)}),
    ("volatility expansion with the move", "sign(ret({n})) * (atr(5) / atr(50))", 1,
     "A range that widens while price moves one way shows new participation on that side; trends that begin with expanding range tend to last.",
     {"H4": ((6, 1440), (6, 5760)), "D": ((5, 7200), (5, 14400))}),
    ("momentum accelerating", "ret({n}) - lag(ret({n}), {n})", 1,
     "A move that is faster than the move before it is gaining participants; one that is slowing is losing them.",
     {"D": ((5, 7200),), "H4": ((6, 2880),)}),
    ("candle bodies leaning one way", "mean(body(), {n})", 1,
     "A run of bars that close near their highs shows buying into every close, which is how accumulation looks on a chart.",
     {"H4": ((6, 1440),), "D": ((5, 7200),), "H1": ((12, 480),)}),
    ("quiet before a move, with drift", "sign(ret({n})) * (atr(50) / atr(5))", 1,
     "When the range has contracted, a small drift is the only information there is about where the eventual expansion will go.",
     {"H4": ((30, 5760),), "D": ((20, 14400),)}),
    # Multi-day claims decided in liquid hours. A daily bar closes at 17:00 New York, where the quoted spread is at its
    # widest (the cost audit: about 3 pips against 1.3 in the London and New York day). The same claim written on H1 or
    # H4 bars with a long window and an hours condition is decided when a fill is cheap. Added from the cost audit on
    # 9 December 2026, 17:00 UTC, before any of these was tested.
    ("multi-day trend, decided in liquid hours", "ret({n}) * ((hour() > 6) * (hour() < 16))", 1,
     "Time-series momentum over days, as in the daily claims, entered during the London and New York day when the spread is a third of what it is at the daily close.",
     {"H1": ((120, 1440), (120, 2880), (480, 2880))}),
    ("multi-day stretch reverting, decided in liquid hours", "z({n}) * ((hour() > 6) * (hour() < 16))", 0,
     "Price far from its average of the last one to three weeks tends to come part of the way back; entered in liquid hours so that the reversion is not spent on the spread.",
     {"H1": ((240, 1440), (480, 2880))}),
    ("weekly trend on four-hour bars, away from the rollover", "ret({n}) * (hour() < 20)", 1,
     "A week's or a month's move continuing over the next days, decided on any four-hour close except the one at the New York close.",
     {"H4": ((30, 5760), (30, 7200), (120, 7200), (120, 14400))}),
    ("one-day move reverting, away from the rollover", "ret({n}) * (hour() < 20)", 0,
     "A one-day burst of one-sided orders gives part of its move back over the following day.",
     {"H4": ((6, 1440),)}),
    ("euro stronger than pound over a week, continuing, in liquid hours", "(ret({n}) - gret({n})) * ((hour() > 6) * (hour() < 16))", 1,
     "A week in which the euro outruns the pound is euro-specific news, which real-money accounts act on over days.",
     {"H1": ((120, 2880),)}),
    ("euro stronger than pound over a week, continuing, away from the rollover", "(ret({n}) - gret({n})) * (hour() < 20)", 1,
     "The same claim on four-hour bars, held for a week.",
     {"H4": ((30, 7200),)}),
    ("top of the monthly range, continuing, away from the rollover", "pos({n}) * (hour() < 20)", 1,
     "A close near the top of a month's range shows buyers in control of the whole range; breaks of long ranges tend to run for days.",
     {"H4": ((120, 7200), (120, 14400))}),
)


def catalog() -> list:
    """Every written hypothesis, each at a threshold of one standard deviation. Fixed order."""
    out = []
    for name, template, follow, reason, grid in _TEMPLATES:
        for timeframe, cells in grid.items():
            for n, hold in cells:
                expression = template.replace("{n}", str(n))
                statement = f"{name}: on {timeframe} bars, {'with' if follow else 'against'} the sign of {expression}, over the next {hold} minutes"
                out.append(make("catalog", statement, reason, expression, timeframe, hold, follow, 10))
    return out


# ----- 3. the sampler -------------------------------------------------------------


def sampled(seed: int) -> dict:
    """A hypothesis drawn from the catalog's templates with other numbers. The same seed gives the same one."""
    rng = random.Random(seed)
    name, template, follow, reason, grid = rng.choice(_TEMPLATES)
    timeframe = rng.choice(sorted(HOLDS))
    hold = rng.choice(HOLDS[timeframe])
    n = rng.choice((1, 2, 3, 4, 5, 6, 8, 10, 12, 16, 20, 24, 30, 40, 60))
    expression = template.replace("{n}", str(n))
    statement = f"{name} (sampled): on {timeframe} bars, {'with' if follow else 'against'} the sign of {expression}, over the next {hold} minutes"
    return make("sampler", statement, reason, expression, timeframe, hold, follow, rng.choice(THRESHOLDS))


# ----- 2. the language model ------------------------------------------------------

INSTRUCTIONS = (
    "You are a quantitative researcher studying the EUR_USD exchange rate. Propose ONE new hypothesis: a measurable relationship between something "
    "computed from completed price bars and where the price goes next. It will be tested on history by a program; you do not compute anything. "
    "Reply with one JSON object and nothing else: "
    '{"statement": one sentence saying what is claimed, "rationale": one or two sentences on the economic or behavioural reason it might hold, '
    '"expression": a formula in the expression language, "timeframe": one of the listed timeframes, "hold": minutes from the list for that timeframe, '
    '"direction": "follow" if price should move with the sign of the formula or "fade" if against it, "k": 10, 15 or 20}. '
    "The formula's value is standardized over the last 500 bars; a signal is given when it is k tenths of a standard deviation from its mean. "
    "Use only the features and functions listed. Windows are whole numbers from 1 to 500. "
    "The statement must say exactly what the formula computes: if the statement mentions the pound, the formula must use gret or xret. "
    "Do not subtract a formula's own average from it; that is already done when it is standardized. "
    "Think about WHY a relationship would exist and persist: who is forced to trade, what information arrives slowly, what the other two pairs know. "
    "Do not repeat anything in already_tested, and do not propose a small change of numbers to something that failed: memory lists what failed and why. "
    "Holding longer costs less per pip moved: prefer ideas whose expected move is several times the cost listed for that hold. "
    "A D bar closes at 17:00 New York, when the spread is widest (about 3 pips instead of 1.3), so a D signal pays that at both ends. "
    "A multi-day idea can instead be written on H1 or H4 bars with a long window (24 H1 bars or 6 H4 bars are one day) multiplied by an hours condition, "
    "for example ret(120) * ((hour() > 6) * (hour() < 16)) on H1, or ret(30) * (hour() < 20) on H4: the formula is then zero outside those hours and gives no signal there."
)
REFERENCE = {
    "features": {
        "ret(n)": "EUR_USD close now minus n bars ago, in pips",
        "gret(n)": "the same for GBP_USD",
        "xret(n)": "the same for EUR_GBP",
        "atr(n)": "average true range of n bars, pips",
        "vol(n)": "standard deviation of the last n one-bar moves, pips",
        "z(n)": "close minus its n-bar mean, in its n-bar standard deviations",
        "pos(n)": "position of the close in the n-bar high-low range, -1 to +1",
        "rng()": "this bar's range in pips",
        "body()": "this bar's close minus open as a share of its range",
        "spread()": "quoted spread in pips",
        "tri()": "triangle residual log(EUR_USD)-log(GBP_USD)-log(EUR_GBP), units of 0.0001",
        "hour()": "UTC hour 0-23",
        "dow()": "weekday 0 Monday to 6 Sunday",
    },
    "functions": ["abs(x)", "sign(x)", "lag(x, k)", "mean(x, n)", "std(x, n)", "zs(x, n)", "max(a, b)", "min(a, b)", "+ - * /", "a < b and a > b give 1 or 0"],
    "timeframes_and_holds_in_minutes": {name: list(values) for name, values in HOLDS.items()},
    "round_trip_cost_in_pips_by_hold": {"60": 1.9, "240": 2.1, "480": 2.3, "960": 2.8, "1440": 3.3, "2880": 4.3, "5760": 5.8, "7200": 9.0, "14400": 9.5},
    "average_move_in_pips_by_hold": {"60": 8, "240": 17, "480": 25, "1440": 44, "2880": 60, "5760": 80, "7200": 87, "14400": 125},
}
EXAMPLE = {
    "statement": "After the euro has outrun the pound over a day, the euro keeps rising against the dollar over the next day.",
    "rationale": "A move the pound does not share is about the euro itself, and currency-specific news is absorbed more slowly than dollar news.",
    "expression": "ret(24) - gret(24)",
    "timeframe": "H1",
    "hold": 1440,
    "direction": "follow",
    "k": 10,
}


def prompt(memory_summary: dict) -> str:
    body = {"language": REFERENCE, "memory": memory_summary, "example_reply": EXAMPLE}
    text = json.dumps(body)
    low = text.lower()
    if any(word in low for word in ("2024", "2025", "2026", "validation", "holdout", "token", "password")):
        raise ValueError("the request to the model carries something it must not see")
    return INSTRUCTIONS + "\n" + text


def parse_reply(raw: str) -> dict | None:
    """A model reply as a checked hypothesis, or None when it is not one. Nothing in a reply is executed."""
    try:
        payload = json.loads(raw)
    except (TypeError, ValueError):
        return None
    if not isinstance(payload, dict) or set(payload) - {"statement", "rationale", "expression", "timeframe", "hold", "direction", "k"}:
        return None
    blob = json.dumps(payload).lower()
    if any(word in blob for word in BANNED):
        return None
    statement, rationale, expression = payload.get("statement"), payload.get("rationale"), payload.get("expression")
    if not all(isinstance(item, str) for item in (statement, rationale, expression)) or not 10 <= len(statement) <= 400 or not 10 <= len(rationale) <= 600:
        return None
    direction = payload.get("direction")
    if direction not in ("follow", "fade"):
        return None
    try:
        hold, k = int(payload.get("hold")), int(payload.get("k", 10))
        return make("model", statement, rationale, expression, str(payload.get("timeframe")), hold, 1 if direction == "follow" else 0, k)
    except (ExpressionError, ValueError, TypeError):
        return None


def ollama_transport(model: str = DEFAULT_MODEL, url: str = OLLAMA_URL, timeout: float = 180.0):
    """A function that sends a prompt to the model on this computer and returns its reply text."""
    if not url.startswith(("http://127.0.0.1:", "http://localhost:")):
        raise ValueError("the research model is reached on this computer only")

    def send(text: str, seed: int) -> str:
        body = {"model": model, "prompt": text, "format": "json", "stream": False, "think": False,
                "options": {"temperature": 0.9, "seed": int(seed), "num_predict": 500, "num_ctx": 8192}}
        request = urllib.request.Request(url, data=json.dumps(body).encode("utf-8"), headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(request, timeout=timeout) as response:
            return json.loads(response.read())["response"]

    return send


# Names the model is told about, kept in step with the language itself by a test.
LANGUAGE_NAMES = (set(FEATURES), set(FUNCTIONS))
