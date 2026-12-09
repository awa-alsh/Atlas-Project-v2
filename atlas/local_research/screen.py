"""Idea screen (ATLAS_MASTER_SPEC.md V1.5.6).

The continuous search tried over a hundred thousand variations and kept the top
of each slice. On its own stored trials the early winners were no better than
average later (docs/DECISIONS.md, 9 December 2026). The screen works the other
way round:

- an idea is a short list of variants written down before anything is run,
  together with the reason it might work;
- every variant is simulated by `atlas.execution.simulate` on three separate
  periods, 2011-2016, 2017-2020 and 2021-2023, under the discovery cost model;
- a variant passes only if it makes money in each period, clears the written
  gates, stands above what the best of every variant screened so far would
  reach by luck, and still makes money in each period at 1.5x costs.

Only pre-2024 candles are read. Nothing here opens the validation years, and
nothing here knows a validation result.

V2.0.7: "every variant screened so far" is N, the count of everything tried:
each variant once per cost model it was judged under, plus every preliminary
experiment recorded beside the screen log (`atlas.atlas_core.accounting`).
The pass rule itself is unchanged.
"""

from __future__ import annotations

import json
import math
import os
from dataclasses import dataclass, replace
from datetime import datetime, timezone
from decimal import Decimal
from fractions import Fraction
from pathlib import Path
from typing import Callable

import numpy as np

from atlas.atlas_core.accounting import SCREEN_LOG, research_count, screened_keys
from atlas.atlas_core.metrics import expected_max_sharpe
from atlas.atlas_core.policy import DISCOVERY_CONFIG
from atlas.atlas_core.splits import Fold
from atlas.atlas_core.version import DISCOVERY_SCORE_WARNING
from atlas.atlas_core.simulator import ExecutionTape
from atlas.execution import widen_quotes
from atlas.local_research.book import book_monthly_returns, correlation
from atlas.local_research.evaluate import DiscoveryContext, make_candidate

UTC = timezone.utc


def _dt(*parts) -> datetime:
    return datetime(*parts, tzinfo=UTC)


# Three periods that share no month. A variant has to make money in each.
SCREEN_FOLDS = (
    Fold("s2011_2016", _dt(2010, 12, 31, 23, 59, 59), _dt(2011, 1, 1), _dt(2016, 12, 31, 23, 59, 59)),
    Fold("s2017_2020", _dt(2016, 12, 31, 23, 59, 59), _dt(2017, 1, 1), _dt(2020, 12, 31, 23, 59, 59)),
    Fold("s2021_2023", _dt(2020, 12, 31, 23, 59, 59), _dt(2021, 1, 1), _dt(2023, 12, 31, 23, 59, 59)),
)
STRESS_FACTOR = Decimal("1.5")
DEFAULT_DIR = Path("research") / "screen"
LOG_NAME = SCREEN_LOG
# An idea is a short list. A long one is a search, and a search is what failed.
MAX_VARIANTS = 60


@dataclass(frozen=True)
class Idea:
    name: str
    reason: str
    variants: Callable[[], list]


def _intraday_seasonality() -> list:
    out = []
    for side, hours in ((0, (6, 7, 8)), (1, (14, 15, 16))):
        for hour in hours:
            for hold in (240, 480):
                for stop in (60, 120):
                    out.append(make_candidate("clock", "H1", {"hour": hour, "side": side}, None, stop_pips=stop, reward_risk="3.0", hold=hold))
    return out


def _asian_range_reversion() -> list:
    specs = [("mean_reversion", {"lookback": look, "z": z}) for look in (10, 20, 40) for z in (2, 3)]
    specs += [("rsi", {"period": period, "low": low, "high": 100 - low}) for period in (7, 14) for low in (20, 30)]
    specs += [("vol_bands", {"period": period, "k": k}) for period in (20, 40) for k in (2, 3)]
    return [
        make_candidate(family, timeframe, params, {"session": "tokyo"}, stop_pips=30, reward_risk="1.0", hold=hold)
        for family, params in specs
        for timeframe in ("M15", "M30")
        for hold in (120, 240)
    ]


def _liquid_hours_trend() -> list:
    specs = [("momentum", {"lookback": look, "threshold_pips": pips}) for look in (12, 48, 96) for pips in (5, 10)]
    specs += [("breakout", {"lookback": look}) for look in (24, 48, 96)]
    specs += [("ma_trend", {"fast": fast, "slow": slow}) for fast, slow in ((12, 48), (24, 96))]
    return [
        make_candidate(family, timeframe, params, {"session": session}, stop_pips=45, reward_risk="2.0", hold=480)
        for family, params in specs
        for timeframe in ("M30", "H1")
        for session in ("london", "new_york")
    ]


IDEAS = {
    idea.name: idea
    for idea in (
        Idea(
            "intraday_seasonality",
            "Published studies of exchange rates find that a currency tends to weaken during its own region's trading hours "
            "and recover afterwards. For EUR_USD: sell at the European open, or buy in the US afternoon, every day, and hold "
            "for four or eight hours with a wide stop so the result is the drift and not the stop.",
            _intraday_seasonality,
        ),
        Idea(
            "asian_range_reversion",
            "EUR_USD moves little in Tokyo hours, when neither Europe nor the US is trading. A stretched price in a quiet "
            "market may come back. Fade extremes (z-score, RSI, bands) only during Tokyo hours.",
            _asian_range_reversion,
        ),
        Idea(
            "liquid_hours_trend",
            "Moves that start while London or New York is open have real volume behind them and the spread is at its "
            "smallest. Follow momentum, breakouts and moving-average trend only in those hours, with a 45 pip stop so "
            "the cost per trade is small.",
            _liquid_hours_trend,
        ),
    )
}


def monthly_t(returns) -> float | None:
    """Mean of the monthly returns over its standard error. None when it cannot be computed."""
    values = np.asarray([value for value in returns if value is not None], dtype=float)
    if values.size < 3:
        return None
    spread = float(values.std(ddof=1))
    if spread == 0.0:
        return None
    return float(values.mean() / spread * math.sqrt(values.size))


def luck_hurdle(count: int) -> float:
    """The t a variant has to beat: about the best of `count` variants that have no edge, sqrt(2 ln count)."""
    return float(expected_max_sharpe(max(int(count), 2)))


def summarise(payload: dict) -> dict:
    """The numbers of one evaluated variant that the screen reads. All from simulator output."""
    folds = payload["folds"]
    returns = [value for fold in folds for value in fold["monthly_returns"]]
    trades = payload["closed_trades"]
    risk = float(DISCOVERY_CONFIG.risk_fraction)
    clean = [value for value in returns if value is not None]
    row = {key: payload[key] for key in ("candidate_hash", "instrument", "family", "timeframe", "params", "calendar", "slice", "stop_pips", "range_stop", "reward_risk", "hold", "direction", "status", "qualified", "reasons", "score", "max_drawdown", "closed_trades")}
    row["periods"] = {fold["fold_id"]: {"score": fold["geometric_monthly"], "trades": fold["closed_trades"], "max_drawdown": fold["max_drawdown"]} for fold in folds}
    row["months"] = len(returns)
    # A variant with too few trades has no score and was not simulated on every period. It gets no t either,
    # so it can never be listed as an idea's best version.
    row["t"] = monthly_t(returns) if payload["score"] is not None else None
    # Average result of a trade in multiples of the amount risked on it. Approximate: it ignores compounding.
    row["per_trade_r"] = None if not trades or len(clean) != len(returns) else sum(clean) / trades / risk
    # V1.5.10. Only a variant that was judged on every period has these.
    judged = payload["score"] is not None and row["per_trade_r"] is not None and len(returns) > 0
    row["trades_per_month"] = trades / len(returns) if judged else None
    row["r_per_month"] = row["per_trade_r"] * row["trades_per_month"] if judged else None
    row["monthly_returns"] = returns if judged else None
    row["m1_unresolved"] = (payload.get("m1") or {}).get("unresolved")
    return row


def why_not(row: dict, hurdle: float, periods: int) -> list:
    """Every reason a variant does not pass before the cost stress. Empty when it may go on to the stress."""
    reasons = []
    if len(row["periods"]) < periods or row["score"] is None:
        reasons.append("too few trades to judge")
    else:
        for name, period in row["periods"].items():
            if period["score"] is None or period["score"] <= 0:
                reasons.append(f"lost money in {name}")
    gates = [reason for reason in row["reasons"] if not reason.startswith(("nonpositive_geo", "trade_count", "trades_per_year"))]
    if gates:
        reasons.append("gates: " + ", ".join(gates))
    if row["t"] is None or row["t"] < hurdle:
        shown = "none" if row["t"] is None else f"{row['t']:.2f}"
        reasons.append(f"t {shown} is below the luck hurdle {hurdle:.2f}")
    return reasons


def widen_tape(tape: ExecutionTape, factor: Decimal) -> ExecutionTape | None:
    """`widen_quotes` applied to a prepared tape, in whole price ticks.

    Each bar's bid falls and its ask rises by (factor - 1) times half that
    bar's open spread, on open, high, low and close alike. That is what
    `widen_quotes` does to a candle frame. Done on the integer arrays it takes
    milliseconds and no extra memory. None is returned when some bar's extra is
    not a whole number of ticks; nothing is rounded here.
    """
    share = Fraction(Decimal(factor) - 1) / 2
    scaled = (tape.ask_o - tape.bid_o) * share.numerator
    if np.any(scaled % share.denominator != 0):
        return None
    extra = scaled // share.denominator
    return replace(
        tape,
        bid_o=tape.bid_o - extra, bid_h=tape.bid_h - extra, bid_l=tape.bid_l - extra, bid_c=tape.bid_c - extra,
        ask_o=tape.ask_o + extra, ask_h=tape.ask_h + extra, ask_l=tape.ask_l + extra, ask_c=tape.ask_c + extra,
    )


def stressed_context(context: DiscoveryContext) -> DiscoveryContext:
    """The same tapes with quotes widened and slippage and financing scaled by 1.5."""
    config = replace(context.config, cost_multiplier=STRESS_FACTOR)
    tapes = [widen_tape(tape, STRESS_FACTOR) for tape in context.execution_tapes]
    if any(tape is None for tape in tapes):
        # A spread that does not split into whole ticks: use the frame transform, which is exact for any price.
        return context.variant(config=config, transform=lambda frame: widen_quotes(frame, STRESS_FACTOR))
    other = context.variant(config=config)
    other.execution_tapes = tapes
    # As with the frame transform: the M1 check belongs to the unstressed run.
    other.m1 = None
    return other


def screen_idea(context: DiscoveryContext, candidates: list, *, already_screened: set = frozenset(), earlier_count: int | None = None, say=None, book_monthly: list | None = None) -> dict:
    """Judge every variant of one idea.

    `already_screened` holds the ids of variants screened before, in any idea, under this context's cost model.
    `earlier_count` is N before this idea: everything screened under any cost model plus every recorded
    preliminary experiment (spec V2.0.7). Left out, it is the size of `already_screened`.
    `book_monthly` is the current book's monthly returns on the same months; each judged variant's correlation with it is stored.
    """
    say = say if say is not None else (lambda line: None)
    hashes = [candidate["candidate_hash"] for candidate in candidates]
    if len(set(hashes)) != len(hashes):
        raise ValueError("an idea lists the same variant twice")
    if not 0 < len(candidates) <= MAX_VARIANTS:
        raise ValueError(f"an idea has 1 to {MAX_VARIANTS} variants")
    known = set(already_screened)
    earlier = len(known) if earlier_count is None else int(earlier_count)
    if earlier < len(known):
        raise ValueError("the count of everything tried cannot be smaller than the variants already screened")
    # Every variant of this idea that is new under this cost model is one more try. The hurdle is for all of them.
    count = earlier + sum(1 for digest in hashes if digest not in known)
    hurdle = luck_hurdle(count)
    periods = len(context.folds)
    stressed = None
    rows = []
    for candidate in candidates:
        row = summarise(context.evaluate(candidate))
        reasons = why_not(row, hurdle, periods)
        if not reasons:
            # Only a variant that cleared everything else is worth the slow cost stress.
            if stressed is None:
                say("a variant cleared the first checks; building the 1.5x cost tapes")
                stressed = stressed_context(context)
            stress = stressed.evaluate(candidate)
            row["stress_1_5x"] = {fold["fold_id"]: fold["geometric_monthly"] for fold in stress["folds"]}
            lost = [name for name, value in row["stress_1_5x"].items() if value is None or value <= 0]
            if len(row["stress_1_5x"]) < periods or lost:
                reasons.append("lost money at 1.5x costs" + (f" in {', '.join(lost)}" if lost else ""))
        row["why_not"] = reasons
        row["passed"] = not reasons
        row["correlation_with_book"] = None if book_monthly is None or row["monthly_returns"] is None else correlation(row["monthly_returns"], book_monthly)
        rows.append(row)
    rows.sort(key=lambda row: (-(row["t"] if row["t"] is not None else -1e9), row["candidate_hash"]))
    every = [row for row in rows if len(row["periods"]) == periods and all(period["score"] is not None and period["score"] > 0 for period in row["periods"].values())]
    return {
        "variants_in_idea": len(rows),
        "variants_screened_so_far": count,
        "luck_hurdle_t": hurdle,
        "positive_in_every_period": len(every),
        "passed": [row["candidate_hash"] for row in rows if row["passed"]],
        "variants": rows,
    }


def screened_hashes(log_path: Path, cost_model: str | None = None) -> set:
    """Ids of every variant screened so far, in any idea.

    With `cost_model`, only those judged under that cost model: a variant judged
    under an earlier cost model may be judged once more under the current one,
    and that second look is counted (spec V2.0.7).
    """
    keys = screened_keys(Path(log_path))
    return {digest for digest, model in keys if cost_model is None or model == cost_model}


def screen_and_record(context: DiscoveryContext, name: str, reason: str, candidates: list, out_dir: Path = DEFAULT_DIR, say=None) -> dict:
    """Screen one idea, write its report, and add its variants to the count of everything tried.

    N for the luck hurdle is `research_count(out_dir)`: every (variant, cost model) in the screen log
    plus every preliminary experiment recorded in the same folder (spec V2.0.7).
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    log_path = out_dir / LOG_NAME
    before = screened_hashes(log_path, context.cost_model)
    result = screen_idea(context, candidates, already_screened=before, earlier_count=research_count(out_dir), say=say, book_monthly=book_monthly_returns(out_dir))
    stamp = datetime.now(UTC).isoformat()
    body = {
        "idea": name,
        "reason": reason,
        "warning": DISCOVERY_SCORE_WARNING,
        "generated_utc": stamp,
        "cost_model": context.cost_model,
        "periods": [{"id": fold.fold_id, "start": fold.test_start.isoformat(), "end": fold.test_end.isoformat()} for fold in context.folds],
        "rule": "A variant passes when it makes money in every period, clears the written gates, its monthly t is at or above the luck hurdle, and it makes money in every period at 1.5x costs.",
        **result,
    }
    target = out_dir / f"{name}.json"
    temporary = target.with_name(target.name + ".tmp")
    temporary.write_text(json.dumps(body, indent=1, default=str), encoding="utf-8")
    os.replace(temporary, target)
    with log_path.open("a", encoding="utf-8") as handle:
        for row in result["variants"]:
            if row["candidate_hash"] not in before:
                handle.write(json.dumps({"utc": stamp, "idea": name, "candidate_hash": row["candidate_hash"], "t": row["t"], "score": row["score"], "passed": row["passed"], "cost_model": context.cost_model}) + "\n")
    return body


def run_screen(parquet_root: Path, name: str, *, out_dir: Path = DEFAULT_DIR, say=None) -> dict:
    """Screen a named idea on the snapshot's pre-2024 candles."""
    if name not in IDEAS:
        raise KeyError(f"unknown idea {name}; known: {', '.join(sorted(IDEAS))}")
    idea = IDEAS[name]
    candidates = idea.variants()
    timeframes = sorted({candidate["timeframe"] for candidate in candidates})
    context = DiscoveryContext.from_snapshot(Path(parquet_root), timeframes=timeframes, folds=SCREEN_FOLDS)
    return screen_and_record(context, idea.name, idea.reason, candidates, out_dir, say)


def describe(row: dict) -> str:
    """One line for a variant."""
    periods = " ".join(f"{name[1:]} {'none' if period['score'] is None else format(period['score'] * 100, '+.3f') + '%'}" for name, period in row["periods"].items())
    shown = "none" if row["t"] is None else f"{row['t']:+.2f}"
    per_trade = "none" if row["per_trade_r"] is None else f"{row['per_trade_r']:+.3f}R"
    if row.get("r_per_month") is not None:
        per_trade += f", {row['trades_per_month']:.1f} a month, {row['r_per_month']:+.2f}R a month"
    where = "" if not row["calendar"] else " " + ",".join(f"{key}={value}" for key, value in row["calendar"].items())
    return (
        f"{'PASS' if row['passed'] else 'fail'} t {shown} | {periods} | {row['closed_trades']} trades, {per_trade} each | "
        f"{row.get('instrument', 'EUR_USD')} {row['timeframe']} {row['family']} {row['params']}{where} stop {row['stop_pips']}p rr {row['reward_risk']} hold {row['hold']}m"
    )
