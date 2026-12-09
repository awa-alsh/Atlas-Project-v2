"""Performance, qualification and uncertainty statistics.

There is one discovery score (ATLAS_MASTER_SPEC.md V1.3): the compounded net
return per eligible calendar month, pooled over the walk-forward test windows.
0.01 means the book compounded at 1% per eligible month. It is a discovery
statistic, not a realized return. A book with too few trades has no score at
all; it is never scored as zero.
"""

from __future__ import annotations

import math
from collections import Counter
from dataclasses import dataclass, field
from datetime import datetime, timezone
from decimal import Decimal

import numpy as np

from atlas.atlas_core.version import DISCOVERY_SCORE_WARNING, NO_QUALIFIED_MODEL

# Identity of the score definition. Ledgers pin it and refuse to mix another one.
OBJECTIVE_ID = "eligible_month_geometric_v1"
# The research target: 1% compounded per eligible month, and qualified.
SCORE_TARGET = 0.01
MAX_DRAWDOWN_GATE = 0.08
# V1.5.1: closed trades needed in every calendar year of a test window.
# Timeframes M5 to H4 need this many, and no timeframe needs more (V2.0.3).
MIN_TRADES_PER_YEAR = 10
# A daily model needs one trade for every this many daily bars it may decide on, up to MIN_TRADES_PER_YEAR.
DAILY_BARS_PER_TRADE = 7
MIN_DISTINCT_YEARS = 3

QUALIFIED = "QUALIFIED"
UNQUALIFIED = "UNQUALIFIED"
INSUFFICIENT_EVIDENCE = "INSUFFICIENT_EVIDENCE"


def _dec(value) -> Decimal:
    if isinstance(value, Decimal):
        return value
    return Decimal(str(value))


def trade_floor(timeframe: str, eligible_bars: int) -> int:
    """Closed trades a candidate needs in one test year (spec V1.5.1).

    `eligible_bars` is the number of bars of the strategy timeframe on which the
    candidate's calendar rule allows a decision in that year. Timeframes M5 to
    H4 need 10 whatever their bar count; a floor that grew with speed would
    force trades without a signal.

    A daily model needs one trade per seven such bars and never more than 10
    (spec V2.0.3): 3 for a month model, about 7 for a weekday model, 10 for a
    model that may trade all year. Before V2.0.3 the last was about 39, which
    no position held longer than a few days could reach.
    """
    if int(eligible_bars) <= 0:
        return 0
    if timeframe in ("D", "D1"):
        return min(MIN_TRADES_PER_YEAR, max(1, round(int(eligible_bars) / DAILY_BARS_PER_TRADE)))
    return MIN_TRADES_PER_YEAR


def monthly_returns(times, equities, starting_equity) -> list[dict]:
    """Calendar-month returns in UTC, including inactive months."""
    if len(times) == 0:
        return []
    points = sorted(zip(times, equities), key=lambda item: item[0])
    start_month = (points[0][0].year, points[0][0].month)
    end_month = (points[-1][0].year, points[-1][0].month)

    def next_month(year, month):
        if month == 12:
            return year + 1, 1
        return year, month + 1

    def month_end(year, month):
        ny, nm = next_month(year, month)
        return datetime(ny, nm, 1, tzinfo=points[0][0].tzinfo)

    months = []
    cursor = start_month
    while cursor <= end_month:
        months.append(cursor)
        cursor = next_month(*cursor)
    idx = 0
    last = _dec(starting_equity)
    prev = last
    rows = []
    for year, month in months:
        boundary = month_end(year, month)
        while idx < len(points) and points[idx][0] < boundary:
            last = _dec(points[idx][1])
            idx += 1
        if prev <= 0:
            ret = None
        else:
            ret = last / prev - 1
        rows.append({"year": year, "month": month, "equity": last, "return": ret})
        prev = last
    return rows


def geometric_monthly(returns) -> Decimal | None:
    values = []
    for ret in returns:
        if ret is None:
            return None
        number = _dec(ret)
        if number <= -1:
            return None
        values.append(number)
    if not values:
        return None
    logs = [math.log(float(1 + value)) for value in values]
    return Decimal(str(math.exp(sum(logs) / len(logs)) - 1))


def eligible_months(calendar: dict | None, test_start: datetime, test_end: datetime) -> list[tuple[int, int]]:
    """Calendar months (UTC) of a test window that the calendar rule may trade.

    A month restriction keeps only that month of each year. Weekday, hour and
    session restrictions, and no restriction, can trade in every month, so every
    month of the window is eligible. Eligibility comes from the rule, never from
    where the book happened to trade.
    """
    wanted = None if not calendar or calendar.get("month") is None else int(calendar["month"])
    months = []
    year, month = test_start.year, test_start.month
    while (year, month) <= (test_end.year, test_end.month):
        if wanted is None or month == wanted:
            months.append((year, month))
        year, month = (year + 1, 1) if month == 12 else (year, month + 1)
    return months


def _month_start_ns(year: int, month: int) -> int:
    delta = datetime(year, month, 1, tzinfo=timezone.utc) - datetime(1970, 1, 1, tzinfo=timezone.utc)
    return (delta.days * 86_400 + delta.seconds) * 1_000_000_000


def eligible_month_returns(curve_ns, curve_ticks, months: list[tuple[int, int]]) -> list[dict]:
    """Net equity return of each eligible month, from the simulator's marked curve.

    Month k runs from its first instant to the first instant of the next eligible
    month; the last one runs to the end of the curve. For a book that trades every
    month these are ordinary calendar-month returns. For a month specialist the
    block also holds the exit of any position opened on the last eligible day, and
    the months it is forbidden to trade never appear as rows. Equity at a boundary
    is the last curve point strictly before it.
    """
    times = np.asarray(curve_ns, dtype=np.int64)
    equity = np.asarray(curve_ticks, dtype=np.int64)
    if times.size == 0 or times.size != equity.size:
        raise ValueError("equity curve is empty or misaligned")
    if times.size > 1 and bool(np.any(np.diff(times) < 0)):
        raise ValueError("equity curve is not in time order")
    rows = []
    for index, (year, month) in enumerate(months):
        start_at = int(np.searchsorted(times, _month_start_ns(year, month), side="left")) - 1
        if index + 1 < len(months):
            end_at = int(np.searchsorted(times, _month_start_ns(*months[index + 1]), side="left")) - 1
        else:
            end_at = int(times.size) - 1
        start_equity = int(equity[max(start_at, 0)])
        end_equity = int(equity[max(end_at, 0)])
        ret = None if start_equity <= 0 else Decimal(end_equity) / Decimal(start_equity) - 1
        rows.append({"year": year, "month": month, "start_ticks": start_equity, "end_ticks": end_equity, "return": ret})
    return rows


def discovery_score(returns) -> float | None:
    """The one discovery score: compounded return per eligible month over every test window.

    exp(mean(ln(1 + r))) - 1 across all eligible months of all applicable folds.
    None when there is no month, or when equity was lost entirely.
    """
    geo = geometric_monthly(returns)
    return None if geo is None else float(geo)


def downside_deviation(returns) -> float | None:
    clean = [float(r) for r in returns if r is not None]
    if not clean:
        return None
    return math.sqrt(sum(min(r, 0.0) ** 2 for r in clean) / len(clean))


def profit_factor(pnls) -> float | None:
    gains = sum(p for p in pnls if p > 0)
    losses = -sum(p for p in pnls if p < 0)
    if losses == 0:
        return None if gains == 0 else None
    return float(gains / losses) if not isinstance(gains, float) else gains / float(losses)


def longest_losing_streak(pnls) -> int:
    streak = best = 0
    for pnl in pnls:
        if pnl < 0:
            streak += 1
            best = max(best, streak)
        else:
            streak = 0
    return best


def max_drawdown_from_equity(equities) -> Decimal:
    peak = None
    worst = Decimal(0)
    for raw in equities:
        equity = _dec(raw)
        if peak is None or equity > peak:
            peak = equity
        if peak and peak > 0:
            current = (peak - equity) / peak
            if current > worst:
                worst = current
    return worst


def block_bootstrap_geometric(returns, block: int = 1, draws: int = 200, seed: int = 0):
    clean = [float(r) for r in returns if r is not None]
    if len(clean) < 2 or block < 1:
        return None
    blocks = [clean[i : i + block] for i in range(0, len(clean), block)]
    rng = np.random.default_rng(seed)
    stats = []
    for _ in range(draws):
        chosen = []
        while len(chosen) < len(clean):
            pick = blocks[int(rng.integers(0, len(blocks)))]
            chosen.extend(pick)
        sample = chosen[: len(clean)]
        geo = geometric_monthly(sample)
        stats.append(np.nan if geo is None else float(geo))
    finite = [value for value in stats if value == value]
    if not finite:
        return None
    low, high = np.percentile(finite, [5, 95])
    return {"p05": float(low), "p95": float(high), "draws": draws, "block": block, "seed": seed}


def expected_max_sharpe(n_trials: int) -> float:
    """Approximate null hurdle that grows with the number of tried hypotheses."""
    if n_trials < 1:
        raise ValueError("n_trials must be positive")
    if n_trials == 1:
        return 0.0
    return math.sqrt(2.0 * math.log(n_trials))


def probabilistic_sharpe(sharpe: float, benchmark: float, n_obs: int, skew: float = 0.0, kurtosis: float = 3.0) -> float:
    if n_obs < 2:
        return float("nan")
    denominator = math.sqrt(max(1e-12, 1.0 - skew * sharpe + ((kurtosis - 1.0) / 4.0) * sharpe * sharpe))
    z = (sharpe - benchmark) * math.sqrt(n_obs - 1) / denominator
    return 0.5 * (1.0 + math.erf(z / math.sqrt(2.0)))


@dataclass
class FoldMetrics:
    """One walk-forward test window of one candidate.

    `eligible_returns` holds the net return of each eligible month of the window,
    in order. `geometric_monthly` is their compounded monthly rate and is filled
    from them when it is not given. `trades_by_year` holds the closed trades of
    every calendar year of the window, by the year the order was decided; a
    year without a trade is present with 0. `trade_floor_by_year` holds the
    trades each of those years needs (`trade_floor`); when it is absent every
    listed year needs `MIN_TRADES_PER_YEAR`.
    """

    fold_id: str
    applicable: bool
    geometric_monthly: float | None
    max_drawdown: float
    closed_trades: int
    years: set[int] = field(default_factory=set)
    ruin: bool = False
    net_return_1_5x: float | None = None
    net_return_2x: float | None = None
    raw: dict = field(default_factory=dict)
    eligible_returns: list | None = None
    trades_by_year: dict | None = None
    trade_floor_by_year: dict | None = None

    def __post_init__(self) -> None:
        if self.eligible_returns is not None:
            compounded = discovery_score(self.eligible_returns)
            if self.geometric_monthly is None:
                self.geometric_monthly = compounded
            elif compounded is None or abs(compounded - self.geometric_monthly) > 1e-12:
                raise ValueError(f"fold {self.fold_id}: geometric_monthly does not match its eligible-month returns")


@dataclass
class Qualification:
    """Outcome of the written gates. `score` is the single discovery score.

    `score` is None when the evidence floor is not met. `selection_score` is the
    same number, present only for a qualified candidate; the selector ranks on it.
    """

    status: str
    qualified: bool
    selection_score: float | None
    score: float | None
    reasons: list[str]
    eligible_months: int = 0
    fold_scores: dict = field(default_factory=dict)
    objective: str = OBJECTIVE_ID
    warning: str = DISCOVERY_SCORE_WARNING

    @property
    def meets_target(self) -> bool:
        return bool(self.qualified and self.score is not None and self.score >= SCORE_TARGET)


def below_evidence_floor(fold: FoldMetrics) -> str | None:
    """Why a fold is below the evidence floor, or None when it is not.

    The floor is per test year (spec V1.5.1). A fold with no closed trade at
    all is always below it.
    """
    if fold.closed_trades <= 0 or not fold.trades_by_year:
        return f"trade_count:{fold.fold_id}"
    missing = floor_shortfalls(fold)
    return missing[0] if missing else None


def floor_shortfalls(fold: FoldMetrics) -> list[str]:
    """Every test year of a fold that has fewer closed trades than it needs."""
    floors = fold.trade_floor_by_year
    found = []
    for year, count in sorted((fold.trades_by_year or {}).items()):
        needed = MIN_TRADES_PER_YEAR if floors is None else floors.get(year, floors.get(str(year)))
        if needed is None:
            continue  # the calendar rule allows no decision in that year
        if int(count) < int(needed):
            found.append(f"trades_per_year:{year}")
    return found


def assess_folds(
    folds: list[FoldMetrics],
    *,
    max_drawdown: float = MAX_DRAWDOWN_GATE,
    min_years: int = MIN_DISTINCT_YEARS,
    m1_unresolved: int | None = None,
) -> Qualification:
    """Apply the qualification gates and compute the discovery score.

    Gates: positive eligible-month geometric return in every applicable fold,
    path drawdown <= 8% in every fold, the trade floor in every test year,
    trades in >= 3 distinct years, and no unresolved EUR_USD M1 stop
    disagreement. `m1_unresolved=None` means the M1 check did not run, which
    cannot qualify.

    Drawdown is a gate on the recorded path. It does not change the score: a
    book that breaches 8% keeps the score of its whole path and is unqualified.

    The trade floor is the evidence floor. A book below it has no score.
    """
    applicable = [fold for fold in folds if fold.applicable]
    for fold in applicable:
        if fold.eligible_returns is None:
            raise ValueError(f"fold {fold.fold_id} has no eligible-month returns; the score cannot be computed")
        if fold.trades_by_year is None:
            raise ValueError(f"fold {fold.fold_id} has no per-year trade counts; the evidence floor cannot be checked")
    reasons: list[str] = []
    if not applicable:
        reasons.append("insufficient_evidence")
    if any(fold.ruin for fold in applicable):
        reasons.append("ruin")
    for fold in applicable:
        geo = fold.geometric_monthly
        if geo is None or geo <= 0:
            reasons.append(f"nonpositive_geo:{fold.fold_id}")
        if fold.max_drawdown > max_drawdown + 1e-12:
            reasons.append(f"drawdown:{fold.fold_id}")
        if fold.closed_trades <= 0 or not fold.trades_by_year:
            reasons.append(f"trade_count:{fold.fold_id}")
        reasons.extend(floor_shortfalls(fold))
        if fold.net_return_1_5x is not None and fold.net_return_1_5x <= 0:
            reasons.append(f"stress_1_5x:{fold.fold_id}")
    years: set[int] = set()
    for fold in applicable:
        years |= set(fold.years)
    if len(years) < min_years:
        reasons.append("insufficient_years")
    if m1_unresolved is None:
        reasons.append("m1_stop_check_not_run")
    elif m1_unresolved > 0:
        reasons.append(f"m1_stop_unresolved:{int(m1_unresolved)}")

    # Evidence floor. Below it there is no score, so an empty or rarely traded
    # book can never appear in a ranking or become a search seed.
    evidence = bool(applicable) and all(below_evidence_floor(fold) is None for fold in applicable)
    pooled = [value for fold in applicable for value in fold.eligible_returns]
    score = discovery_score(pooled) if evidence else None
    qualified = not reasons and score is not None
    if qualified:
        status = QUALIFIED
    elif not evidence:
        status = INSUFFICIENT_EVIDENCE
    else:
        status = UNQUALIFIED
    return Qualification(
        status=status,
        qualified=qualified,
        selection_score=score if qualified else None,
        score=score,
        reasons=reasons,
        eligible_months=len(pooled),
        fold_scores={fold.fold_id: fold.geometric_monthly for fold in applicable},
    )


def fold_metrics_from_result(fold_id: str, result, months: list[tuple[int, int]], floors: dict | None = None) -> FoldMetrics:
    """Score one simulated test window on its eligible months. Reads simulator output only.

    `floors` maps a test year to the closed trades it needs (`trade_floor`). A
    year that is not in it has no requirement. Without `floors` every year of
    the window needs `MIN_TRADES_PER_YEAR`.
    """
    rows = eligible_month_returns(result.curve_ns, result.curve_ticks, months)
    returns = [None if row["return"] is None else float(row["return"]) for row in rows]
    compounded = discovery_score(returns)
    trades = result.trades
    pnls = [trade.pnl for trade in trades]
    gross_win = sum((p for p in pnls if p > 0), Decimal(0))
    gross_loss = -sum((p for p in pnls if p < 0), Decimal(0))
    exits = Counter(trade.exit_reason for trade in trades)
    # Calendar eligibility is decided at the entry decision (section 7), so a
    # trade belongs to the year it was decided in. A fill can land after a
    # market close. Every year of the window is listed, with 0 when it is empty.
    decided = Counter((trade.decision_time or trade.entry_time).year for trade in trades)
    trades_by_year = {year: int(decided.get(year, 0)) for year in sorted({year for year, _ in months} | set(decided))}
    raw = {
        "trades_by_year": {str(year): count for year, count in trades_by_year.items()},
        "trade_floor_by_year": None if floors is None else {str(year): int(count) for year, count in sorted(floors.items())},
        "eligible_months": [f"{year}-{month:02d}" for year, month in months],
        "monthly_returns": returns,
        "final_equity": str(result.final_equity),
        "net_pnl": str(sum(pnls, Decimal(0))),
        "financing": str(sum((trade.financing for trade in trades), Decimal(0))),
        "fees": str(sum((trade.fees for trade in trades), Decimal(0))),
        "wins": sum(1 for p in pnls if p > 0),
        "losses": sum(1 for p in pnls if p < 0),
        "profit_factor": None if gross_loss == 0 else float(gross_win / gross_loss),
        "exits": dict(exits),
        "longs": sum(1 for trade in trades if trade.direction == 1),
        "shorts": sum(1 for trade in trades if trade.direction == -1),
        "units_traded": sum(trade.units for trade in trades),
        "open_position": bool(result.open_position),
    }
    return FoldMetrics(
        fold_id=fold_id,
        applicable=True,
        geometric_monthly=compounded,
        max_drawdown=float(result.max_drawdown),
        closed_trades=len(trades),
        years=set(decided),
        ruin=bool(result.ruin or compounded is None),
        raw=raw,
        eligible_returns=returns,
        trades_by_year=trades_by_year,
        trade_floor_by_year=None if floors is None else {int(year): int(count) for year, count in floors.items()},
    )


def distinct_years(timestamps) -> set[int]:
    return {ts.year for ts in timestamps}


def trade_expectancy(pnls) -> float | None:
    if not pnls:
        return None
    total = sum(Decimal(str(p)) for p in pnls)
    return float(total / Decimal(len(pnls)))


def annual_compounded(monthly_rows) -> dict[int, float | None]:
    by_year: dict[int, list] = {}
    for row in monthly_rows:
        by_year.setdefault(row["year"], []).append(row["return"])
    return {year: None if geometric_monthly(values) is None else float(geometric_monthly(values)) for year, values in by_year.items()}


def summarise_backtest(result, starting_equity: Decimal) -> dict:
    """Full-calendar reporting summary of one backtest, inactive months included.

    This is a report, not the discovery score. Its `geometric_monthly` covers
    every calendar month on the tape and must not be ranked against the
    eligible-month score from `assess_folds`.
    """
    equities = result.equity_curve["equity"].tolist()
    times = list(result.equity_curve["time"])
    months = monthly_returns(times[1:], equities[1:], starting_equity) if len(times) > 1 else []
    rets = [row["return"] for row in months]
    pnls = [trade.pnl for trade in result.trades]
    exits = [trade.exit_time for trade in result.trades]
    gross_win = sum((p for p in pnls if p > 0), Decimal(0))
    gross_loss = -sum((p for p in pnls if p < 0), Decimal(0))
    span_seconds = 0.0
    if len(times) >= 2:
        span_seconds = max((times[-1] - times[0]).total_seconds(), 0.0)
    in_market = 0.0
    for trade in result.trades:
        in_market += max((trade.exit_time - trade.entry_time).total_seconds(), 0.0)
    notional = sum((Decimal(trade.units) * trade.entry_price for trade in result.trades), Decimal(0))
    geo = geometric_monthly(rets)
    return {
        "closed_trades": len(result.trades),
        "geometric_monthly": None if geo is None else float(geo),
        "max_drawdown": float(result.max_drawdown),
        "final_equity": str(result.final_equity),
        "ruin": bool(result.ruin or geo is None and any(r is not None and r <= -1 for r in rets)),
        "worst_month": None if not rets or any(r is None for r in rets) else float(min(rets)),
        "downside_deviation": downside_deviation(rets),
        "profit_factor": None if gross_loss == 0 else float(gross_win / gross_loss),
        "expectancy": trade_expectancy(pnls),
        "longest_losing_streak": longest_losing_streak(pnls),
        "exposure": 0.0 if span_seconds == 0 else in_market / span_seconds,
        "turnover": float(notional / starting_equity) if starting_equity else None,
        "years": sorted(distinct_years(exits)),
        "annual": {str(k): v for k, v in annual_compounded(months).items()},
        "costs": str(sum((trade.fees + trade.financing for trade in result.trades), Decimal(0))),
        "monthly_returns": [None if row["return"] is None else float(row["return"]) for row in months],
        "warning": DISCOVERY_SCORE_WARNING,
        "no_qualified_token": NO_QUALIFIED_MODEL,
    }
