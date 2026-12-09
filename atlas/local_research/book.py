"""The book: every variant that passed the screen, run together (ATLAS_MASTER_SPEC.md V1.5.9).

Each member is simulated by `atlas.execution.simulate` on its own pair's M5
tape, one position per member, all at one risk per trade, over 2011-2023 as one
continuous period. Book equity is the starting equity plus the sum of the
members' marked profit and loss. At most `MAX_OPEN` positions are open at once,
and nothing new is opened once the book is 15% below its high.

Risk per trade is the largest value, in steps of 0.05% and at most 2%, at which
the book's worst fall over 2011-2023 is at most 12%.

Only pre-2024 candles are read here. The book's run on the validation years is
done by the separate validation process.
"""

from __future__ import annotations

import heapq
import json
import math
import os
from dataclasses import replace
from datetime import datetime, timezone
from decimal import Decimal
from pathlib import Path

import numpy as np

from atlas.atlas_core.metrics import discovery_score, eligible_month_returns, eligible_months
from atlas.atlas_core.money import MONEY_SCALE, decimal_to_ticks
from atlas.atlas_core.rewards import execution_template
from atlas.atlas_core.splits import Fold
from atlas.atlas_core.stops import verify_stops
from atlas.atlas_core.timealign import ns
from atlas.atlas_core.version import DISCOVERY_SCORE_WARNING
from atlas.execution import simulate
from atlas.local_research.dsl import intents_at, thin_entries
from atlas.local_research.evaluate import DiscoveryContext, candidate_from_payload

UTC = timezone.utc
BOOK_FOLD = Fold("b2011_2023", datetime(2010, 12, 31, 23, 59, 59, tzinfo=UTC), datetime(2011, 1, 1, tzinfo=UTC), datetime(2023, 12, 31, 23, 59, 59, tzinfo=UTC))
BASE_RISK = Decimal("0.0025")
RISK_STEP = Decimal("0.0005")
RISK_CAP = Decimal("0.02")
# Worst fall on 2011-2023 the risk is sized to, and the fall at which nothing new is opened.
FALL_TARGET = 0.12
HALT = 0.15
# Positions open at once, at most. Open risk is at most this many times the risk per trade.
MAX_OPEN = 4
# A variant whose monthly returns correlate with the book above this is left out.
MAX_CORRELATION = 0.6
BOOK_NAME = "book.json"
DEFAULT_INSTRUMENT = "EUR_USD"
MAX_PASSES = 12


def member_intents(context: DiscoveryContext, member: dict) -> list:
    """Every order of one member inside the context's single window."""
    if len(context.folds) != 1:
        raise ValueError("a book is simulated as one continuous period")
    candidate = candidate_from_payload(member)
    tape = context.signals[candidate["timeframe"]]
    directions = context.decisions(candidate)
    distances = context.stop_distances(candidate)
    low, high = tape.fold_bounds[0]
    window = directions[low:high]
    stamps = tape.stamp_ns[low:high]
    kept = thin_entries(window, stamps, candidate["hold"])
    return intents_at(
        kept,
        window,
        stamps,
        execution=execution_template(candidate["stop_pips"], candidate["reward_risk"]),
        hold_minutes=candidate["hold"],
        strategy_id=candidate["candidate_hash"],
        model_id=candidate["family"],
        timeframe=candidate["timeframe"],
        instrument=context.instrument,
        stop_prices=None if distances is None else distances[low:high],
    )


def combine_curves(curves: list, starting_ticks: int):
    """Book equity over time: starting equity plus every member's marked profit and loss at each instant any curve has a point."""
    if not curves:
        return np.asarray([], dtype=np.int64), np.asarray([], dtype=np.int64)
    grid = np.unique(np.concatenate([stamps for stamps, _ in curves]))
    total = np.full(grid.shape, int(starting_ticks), dtype=np.int64)
    for stamps, ticks in curves:
        at = np.searchsorted(stamps, grid, side="right") - 1
        total += np.where(at >= 0, ticks[np.maximum(at, 0)] - int(starting_ticks), 0)
    return grid, total


def worst_fall(equity: np.ndarray, starting_ticks: int):
    """Largest fall from the running high, and the fall at every point of the curve."""
    if equity.size == 0:
        return 0.0, None
    peak = np.maximum(np.maximum.accumulate(equity), int(starting_ticks)).astype(np.float64)
    fall = (peak - equity) / peak
    return float(fall.max()), fall


def over_cap(results: list, max_open: int) -> dict:
    """Trades that would have been opened while `max_open` positions were already open, by member."""
    events = []
    for index, result in enumerate(results):
        for trade in result.trades:
            events.append((ns(trade.entry_time), index, ns(trade.exit_time), trade.decision_time))
    events.sort(key=lambda event: (event[0], event[1]))
    open_until: list = []
    refused: dict = {}
    for entry, index, exit_, decision in events:
        while open_until and open_until[0] <= entry:
            heapq.heappop(open_until)
        if len(open_until) >= max_open:
            refused.setdefault(index, set()).add(decision)
        else:
            heapq.heappush(open_until, exit_)
    return refused


def simulate_book(contexts: dict, members: list, risk, *, max_open: int = MAX_OPEN, halt: float = HALT) -> dict:
    """Run the members together at `risk` per trade. `contexts` maps a pair to its single-window context."""
    risk = Decimal(str(risk))
    if not members:
        return {"members": 0, "risk_per_trade": float(risk), "monthly": 0.0, "total_return": 0.0, "max_drawdown": 0.0, "months": 0, "closed_trades": 0, "monthly_returns": [], "contributions": []}
    context_of = [contexts[member.get("instrument", DEFAULT_INSTRUMENT)] for member in members]
    fold = context_of[0].folds[0]
    config = replace(context_of[0].config, risk_fraction=risk)
    starting = decimal_to_ticks(config.starting_equity, MONEY_SCALE)
    intents = [member_intents(context, member) for context, member in zip(context_of, members)]
    refused = [set() for _ in members]

    def run(index: int):
        kept = [intent for intent in intents[index] if intent.decision_time not in refused[index]]
        return simulate(context_of[index].execution_tapes[0], kept, config, engine=context_of[index].engine, instrument=context_of[index].instrument)

    results = [run(index) for index in range(len(members))]
    # The cap. Refusing an order can let that member take a later one, so repeat until nothing is over.
    left_over = 0
    for _ in range(MAX_PASSES):
        extra = over_cap(results, max_open)
        left_over = sum(len(items) for items in extra.values())
        if not extra:
            break
        for index, decisions in extra.items():
            refused[index] |= decisions
            results[index] = run(index)
    else:
        left_over = sum(len(items) for items in over_cap(results, max_open).values())
    cap_refused = sum(len(items) for items in refused)

    grid, total = combine_curves([(result.curve_ns, result.curve_ticks) for result in results], starting)
    fall_max, fall = worst_fall(total, starting)
    halted_at = None
    if fall is not None and fall_max >= halt:
        # Nothing new from the first instant the book is `halt` below its high. Earlier trades are untouched.
        stop_ns = int(grid[int(np.argmax(fall >= halt))])
        halted_at = stop_ns
        for index in range(len(members)):
            late = {intent.decision_time for intent in intents[index] if ns(intent.decision_time) >= stop_ns}
            if late - refused[index]:
                refused[index] |= late
                results[index] = run(index)
        grid, total = combine_curves([(result.curve_ns, result.curve_ticks) for result in results], starting)
        fall_max, _ = worst_fall(total, starting)

    months = eligible_months(None, fold.test_start, fold.test_end)
    returns = [None if row["return"] is None else float(row["return"]) for row in eligible_month_returns(grid, total, months)]
    clean = [value for value in returns if value is not None]
    span = max(len(months), 1)
    contributions = []
    unresolved = 0
    for index, (member, result) in enumerate(zip(members, results)):
        gained = (int(result.curve_ticks[-1]) - starting) / starting
        context = context_of[index]
        if context.m1 is not None:
            unresolved += verify_stops(result.trades, *context.m1).unresolved
        contributions.append(
            {
                "candidate_hash": member["candidate_hash"],
                "instrument": member.get("instrument", DEFAULT_INSTRUMENT),
                "family": member["family"],
                "timeframe": member["timeframe"],
                "closed_trades": len(result.trades),
                "trades_per_month": len(result.trades) / span,
                "total_return": gained,
                "r_per_month": gained / float(risk) / span,
                "orders_refused": len(refused[index]),
            }
        )
    return {
        "members": len(members),
        "risk_per_trade": float(risk),
        "window_start": fold.test_start.isoformat(),
        "window_end": fold.test_end.isoformat(),
        "monthly": discovery_score(returns),
        "average_month": float(np.mean(clean)) if clean else None,
        "total_return": (int(total[-1]) - starting) / starting,
        "max_drawdown": fall_max,
        "worst_month": min(clean) if clean else None,
        "positive_months": sum(1 for value in clean if value > 0),
        "months": len(returns),
        "closed_trades": sum(len(result.trades) for result in results),
        "trades_per_month": sum(len(result.trades) for result in results) / span,
        "r_per_month": sum(item["r_per_month"] for item in contributions),
        "max_open": max_open,
        "orders_refused_by_cap": cap_refused,
        "cap_breaches_left": left_over,
        "stopped_at_halt": None if halted_at is None else datetime.fromtimestamp(halted_at / 1e9, tz=UTC).isoformat(),
        "m1_unresolved": unresolved,
        "monthly_returns": returns,
        "contributions": contributions,
    }


def size_book(contexts: dict, members: list, *, target: float = FALL_TARGET, step: Decimal = RISK_STEP, cap: Decimal = RISK_CAP, max_open: int = MAX_OPEN) -> dict:
    """Largest risk per trade, in whole steps up to the cap, at which the book's worst fall is at most `target`."""
    tried: dict = {}

    def fall(steps: int) -> float:
        if steps not in tried:
            tried[steps] = simulate_book(contexts, members, step * steps, max_open=max_open)["max_drawdown"]
        return tried[steps]

    top = int(cap / step)
    if not members:
        chosen = 0
    elif fall(top) <= target:
        chosen = top
    elif fall(1) > target:
        chosen = 1  # even the smallest step falls further than the target; reported as it is
    else:
        low, high = 1, top
        while high - low > 1:
            middle = (low + high) // 2
            if fall(middle) <= target:
                low = middle
            else:
                high = middle
        chosen = low
    return {"steps": chosen, "risk_per_trade": float(step * chosen), "worst_fall_at_that_risk": tried.get(chosen), "target_fall": target, "cap": float(cap), "simulations": len(tried)}


def correlation(first, second) -> float | None:
    """Correlation of two monthly return series of equal length. None when either does not vary."""
    a = np.asarray([np.nan if value is None else value for value in first], dtype=float)
    b = np.asarray([np.nan if value is None else value for value in second], dtype=float)
    if a.size != b.size or a.size < 3:
        return None
    good = np.isfinite(a) & np.isfinite(b)
    if good.sum() < 3 or np.std(a[good]) == 0 or np.std(b[good]) == 0:
        return None
    return float(np.corrcoef(a[good], b[good])[0, 1])


def admit(contexts: dict, candidates: list, *, max_correlation: float = MAX_CORRELATION) -> tuple:
    """Order the candidates by R per month and leave out any that moves too much with the book so far.

    Each candidate is run alone at the base risk to get its R per month and its monthly returns.
    """
    solo = []
    for candidate in candidates:
        run = simulate_book(contexts, [candidate], BASE_RISK, max_open=1, halt=1.0)
        solo.append((run["r_per_month"], candidate, run["monthly_returns"]))
    solo.sort(key=lambda item: (-item[0], item[1]["candidate_hash"]))
    members, left_out = [], []
    book_series = None
    for r_per_month, candidate, series in solo:
        values = np.asarray([0.0 if value is None else value for value in series], dtype=float)
        link = None if book_series is None else correlation(values, book_series)
        if link is not None and link > max_correlation:
            left_out.append({"candidate_hash": candidate["candidate_hash"], "correlation_with_book": link, "r_per_month": r_per_month})
            continue
        members.append({**candidate, "solo_r_per_month": r_per_month, "correlation_with_book_when_admitted": link})
        book_series = values if book_series is None else book_series + values
    return members, left_out


def passed_variants(screen_dir: Path) -> list:
    """Every variant that passed the screen, once each, from ideas run by hand and from the loop's index."""
    screen_dir = Path(screen_dir)
    paths = []
    if screen_dir.exists():
        paths.extend(path for path in sorted(screen_dir.glob("*.json")) if path.name not in {BOOK_NAME, "validated.json", "book_validation.json"} and not path.name.startswith("crosspair_"))
    index = screen_dir / "auto_index.jsonl"
    if index.exists():
        for line in index.read_text(encoding="utf-8").splitlines():
            if line.strip():
                record = json.loads(line)
                if record.get("passed"):
                    paths.append(screen_dir / record["report"])
    found: dict = {}
    for path in paths:
        try:
            body = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        if not isinstance(body, dict) or not body.get("passed"):
            continue
        for row in body.get("variants") or []:
            if row.get("passed"):
                found.setdefault(row["candidate_hash"], {**row, "idea": body.get("idea")})
    return list(found.values())


def block_scoreboard(screen_dir: Path, frequent: float = 15.0) -> list:
    """For every building block: how many judged variants used it, how many of those trade often, and how many of those pay.

    Read from every idea report on disk, earlier and archived ones included. A variant made of two blocks counts
    for both. `frequent` is trades a month. Only variants judged on every period are counted.
    """
    screen_dir = Path(screen_dir)
    paths = []
    if screen_dir.exists():
        paths.extend(path for path in screen_dir.glob("*.json") if path.name not in {BOOK_NAME, "validated.json", "book_validation.json"} and not path.name.startswith("crosspair_"))
        for folder in screen_dir.glob("auto*"):
            if folder.is_dir():
                paths.extend(folder.glob("*.json"))
    seen = set()
    stats: dict = {}
    for path in paths:
        try:
            rows = json.loads(path.read_text(encoding="utf-8")).get("variants") or []
        except (OSError, ValueError, AttributeError):
            continue
        for row in rows:
            if row.get("t") is None or row.get("score") is None or row.get("per_trade_r") is None or not row.get("months") or row["candidate_hash"] in seen:
                continue
            seen.add(row["candidate_hash"])
            per_month = row.get("closed_trades", 0) / row["months"]
            earned = row["per_trade_r"] * per_month
            for part in str(row["family"]).split("+"):
                item = stats.setdefault(part, {"block": part, "judged": 0, "frequent": 0, "frequent_and_paying": 0, "best_r_per_month_frequent": None, "best_t": None})
                item["judged"] += 1
                item["best_t"] = row["t"] if item["best_t"] is None else max(item["best_t"], row["t"])
                if per_month >= frequent:
                    item["frequent"] += 1
                    if row["per_trade_r"] > 0:
                        item["frequent_and_paying"] += 1
                    item["best_r_per_month_frequent"] = earned if item["best_r_per_month_frequent"] is None else max(item["best_r_per_month_frequent"], earned)
    return sorted(stats.values(), key=lambda item: (-item["frequent_and_paying"], -(item["best_r_per_month_frequent"] if item["best_r_per_month_frequent"] is not None else -1e9), item["block"]))


def _figure(contexts: dict, members: list) -> dict:
    """A set of variants run together: at the base risk and at the risk the fall rule allows."""
    sizing = size_book(contexts, members)
    base = simulate_book(contexts, members, BASE_RISK)
    sized = simulate_book(contexts, members, RISK_STEP * sizing["steps"]) if sizing["steps"] else base
    return {"sizing": sizing, "base_risk": base, "sized_risk": sized}


def build_book(parquet_root: Path, screen_dir: Path, *, closest: list | None = None, contexts: dict | None = None, say=None) -> dict:
    """Admit what passed, size the book, write `book.json`. `closest` are variants to show as if they were a book."""
    say = say if say is not None else (lambda line: print(line, flush=True))
    screen_dir = Path(screen_dir)
    passed = passed_variants(screen_dir)
    closest = list(closest or [])
    if contexts is None:
        contexts = {}
        for instrument in sorted({item.get("instrument", DEFAULT_INSTRUMENT) for item in passed + closest}) or [DEFAULT_INSTRUMENT]:
            timeframes = sorted({item["timeframe"] for item in passed + closest if item.get("instrument", DEFAULT_INSTRUMENT) == instrument}) or ["M5"]
            contexts[instrument] = DiscoveryContext.from_snapshot(Path(parquet_root), timeframes=timeframes, folds=(BOOK_FOLD,), instrument=instrument)
    members, left_out = admit(contexts, passed) if passed else ([], [])
    body = {
        "warning": DISCOVERY_SCORE_WARNING,
        "generated_utc": datetime.now(UTC).isoformat(),
        "rule": (
            f"Members are the variants that passed the screen. Each runs through the shared simulator, one position per member, at most {MAX_OPEN} open at once. "
            f"Risk per trade is the largest, up to {float(RISK_CAP) * 100:.0f}%, at which the worst fall on 2011-2023 is at most {FALL_TARGET * 100:.0f}%. "
            f"Nothing new is opened once the book is {HALT * 100:.0f}% below its high."
        ),
        "passed_the_screen": len(passed),
        "members": [{key: member.get(key) for key in ("candidate_hash", "idea", "instrument", "family", "timeframe", "params", "calendar", "direction", "stop_pips", "reward_risk", "hold", "solo_r_per_month", "correlation_with_book_when_admitted")} for member in members],
        "left_out_for_correlation": left_out,
        "book": _figure(contexts, members) if members else None,
        "scoreboard": block_scoreboard(screen_dir),
    }
    if closest:
        body["closest_as_if_a_book"] = {
            "note": "Not a book. None of these has passed the screen, and they were picked on the years this figure is computed on, so it overstates what they would do.",
            "variants": [{key: item.get(key) for key in ("candidate_hash", "name", "family", "timeframe", "params", "calendar", "direction", "stop_pips", "reward_risk", "hold")} for item in closest],
            **_figure(contexts, closest),
        }
    target = screen_dir / BOOK_NAME
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_name(target.name + ".tmp")
    temporary.write_text(json.dumps(body, indent=1, default=str), encoding="utf-8")
    os.replace(temporary, target)
    if members:
        sized = body["book"]["sized_risk"]
        say(f"book: {len(members)} members, risk {sized['risk_per_trade'] * 100:.2f}% a trade, {sized['monthly'] * 100:+.3f}% a month, worst fall {sized['max_drawdown'] * 100:.1f}%")
    else:
        say("book: empty. No variant has passed the screen.")
    return body


def book_monthly_returns(screen_dir: Path) -> list | None:
    """Monthly returns of the current book at the base risk, for the correlation stored with each screened variant."""
    path = Path(screen_dir) / BOOK_NAME
    if not path.exists():
        return None
    try:
        book = json.loads(path.read_text(encoding="utf-8")).get("book")
    except (OSError, ValueError):
        return None
    return None if not book else book["base_risk"]["monthly_returns"]


def monthly_rate(value: float | None, months: int = 12) -> float | None:
    """A monthly rate compounded over `months`."""
    return None if value is None else math.pow(1.0 + float(value), months) - 1.0
