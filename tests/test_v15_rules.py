"""V1.5: the trade floor by timeframe, the validation score and the account figure.

Synthetic tapes only. Nothing here reads the data snapshot.
"""

from __future__ import annotations

import random
from datetime import datetime, timedelta, timezone
from decimal import Decimal

import numpy as np
import pandas as pd
import pytest

from atlas.atlas_core.metrics import (
    INSUFFICIENT_EVIDENCE,
    QUALIFIED,
    UNQUALIFIED,
    FoldMetrics,
    assess_folds,
    below_evidence_floor,
    trade_floor,
)
from atlas.atlas_core.splits import Fold
from atlas.atlas_core.stops import price_ticks
from atlas.atlas_core.timealign import ns
from atlas.local_research.evaluate import DiscoveryContext, make_candidate

UTC = timezone.utc
M5 = timedelta(minutes=5)


def _dt(*parts) -> datetime:
    return datetime(*parts, tzinfo=UTC)


def _tape(seed: int, bars: int, start: datetime, price: str = "1.13000") -> pd.DataFrame:
    rng = random.Random(seed)
    rows = []
    level = Decimal(price)
    tick = Decimal("0.00001")
    for index in range(bars):
        opened = level
        moves = [opened]
        for _ in range(4):
            level += tick * rng.randint(-12, 12)
            moves.append(level)
        spread = tick * rng.choice([11, 12, 13, 14, 20])
        rows.append({
            "open_time": start + index * M5, "close_time": start + (index + 1) * M5,
            "bid_o": float(opened), "bid_h": float(max(moves)), "bid_l": float(min(moves)), "bid_c": float(level),
            "ask_o": float(opened + spread), "ask_h": float(max(moves) + spread), "ask_l": float(min(moves) + spread), "ask_c": float(level + spread),
            "complete": True,
        })
    frame = pd.DataFrame(rows)
    frame["open_time"] = pd.to_datetime(frame["open_time"], utc=True)
    frame["close_time"] = pd.to_datetime(frame["close_time"], utc=True)
    return frame


def _daily(tape: pd.DataFrame) -> pd.DataFrame:
    """One candle per UTC day, built from the M5 candles of that day."""
    groups = tape.groupby(tape["open_time"].dt.floor("D"))
    return pd.DataFrame({
        "open_time": groups["open_time"].first(), "close_time": groups["close_time"].last(),
        "bid_o": groups["bid_o"].first(), "bid_h": groups["bid_h"].max(), "bid_l": groups["bid_l"].min(), "bid_c": groups["bid_c"].last(),
        "ask_o": groups["ask_o"].first(), "ask_h": groups["ask_h"].max(), "ask_l": groups["ask_l"].min(), "ask_c": groups["ask_c"].last(),
        "complete": True,
    }).reset_index(drop=True)


def _m1_of(tape: pd.DataFrame):
    opens = tape["open_time"].to_numpy(dtype="datetime64[ns]").astype(np.int64)
    minute = 60 * 10**9
    times = (opens[:, None] + minute * np.arange(5)[None, :]).reshape(-1)
    lows = np.repeat(tape["bid_o"].to_numpy(dtype=float), 5).reshape(-1, 5)
    highs = np.repeat(tape["ask_o"].to_numpy(dtype=float), 5).reshape(-1, 5)
    lows[:, 2] = tape["bid_l"].to_numpy(dtype=float)
    highs[:, 3] = tape["ask_h"].to_numpy(dtype=float)
    return times, price_ticks(lows.reshape(-1)), price_ticks(highs.reshape(-1))


# ----- trade floor -----------------------------------------------------------


def test_trade_floor_depends_on_how_often_a_model_can_trade():
    # 5-minute to 4-hour models: 10 a year, whatever the number of bars.
    for timeframe in ("M5", "M15", "M30", "H1", "H4"):
        assert trade_floor(timeframe, 6000) == 10 and trade_floor(timeframe, 126) == 10
    # Daily models: one trade for every seven bars they may decide on, and never more than the ten of the faster timeframes.
    assert [trade_floor("D", bars) for bars in (20, 21, 23)] == [3, 3, 3]  # a month model: 3 in its month
    assert trade_floor("D", 52) == 7  # a weekday model
    # V2.0.3 (owner, 9 December 2026): a daily model that may trade every day needs 10. It was 37 under V1.5.1.
    assert trade_floor("D", 260) == 10 and trade_floor("D", 274) == 10 and trade_floor("D", 70) == 10 and trade_floor("D", 63) == 9
    assert trade_floor("D", 2) == 1 and trade_floor("D1", 21) == 3
    # No bar to decide on, no requirement.
    assert trade_floor("D", 0) == 0 and trade_floor("M5", 0) == 0


def _fold(fold_id, returns, per_year, floors=None):
    return FoldMetrics(fold_id, True, None, 0.02, sum(per_year.values()), {year for year, count in per_year.items() if count}, eligible_returns=list(returns), trades_by_year=dict(per_year), trade_floor_by_year=floors)


def test_a_daily_month_model_needs_three_trades_a_year_and_a_fast_model_ten():
    counts = [("f2017_2018", [0.02, 0.01], {2017: 4, 2018: 3}), ("f2019_2020", [0.01, 0.02], {2019: 3, 2020: 5}), ("f2021_2023", [0.01, 0.01, 0.02], {2021: 3, 2022: 4, 2023: 3})]
    daily = [_fold(name, returns, per_year, {year: 3 for year in per_year}) for name, returns, per_year in counts]
    verdict = assess_folds(daily, m1_unresolved=0)
    assert verdict.status == QUALIFIED and verdict.score is not None  # 25 trades in seven years, scored
    assert all(below_evidence_floor(fold) is None for fold in daily)

    # The same trade counts on a faster timeframe are far too few.
    fast = [_fold(name, returns, per_year) for name, returns, per_year in counts]
    verdict = assess_folds(fast, m1_unresolved=0)
    assert verdict.status == INSUFFICIENT_EVIDENCE and verdict.score is None
    assert verdict.reasons == [f"trades_per_year:{year}" for year in range(2017, 2024)]

    # Two trades where three are needed: no score.
    short = [_fold("f2017_2018", [0.02, 0.01], {2017: 2, 2018: 3}, {2017: 3, 2018: 3}), daily[1], daily[2]]
    verdict = assess_folds(short, m1_unresolved=0)
    assert verdict.status == INSUFFICIENT_EVIDENCE and verdict.reasons == ["trades_per_year:2017"]
    assert below_evidence_floor(short[0]) == "trades_per_year:2017"

    # A year the calendar rule cannot trade in is not asked for anything.
    no_december = [daily[0], daily[1], _fold("f2021_2023", [0.01, 0.01], {2021: 3, 2022: 4, 2023: 0}, {2021: 3, 2022: 3})]
    assert assess_folds(no_december, m1_unresolved=0).status == QUALIFIED

    # A fold with no closed trade is always below the floor, whatever the floors say.
    silent = [daily[0], daily[1], _fold("f2021_2023", [0.0, 0.0, 0.0], {2021: 0, 2022: 0, 2023: 0}, {})]
    verdict = assess_folds(silent, m1_unresolved=0)
    assert verdict.status == INSUFFICIENT_EVIDENCE and "trade_count:f2021_2023" in verdict.reasons

    # Losing money is not the same as having no evidence.
    losing = [_fold("f2017_2018", [-0.02, -0.01], {2017: 4, 2018: 3}, {2017: 3, 2018: 3}), daily[1], daily[2]]
    verdict = assess_folds(losing, m1_unresolved=0)
    assert verdict.status == UNQUALIFIED and verdict.score is not None


@pytest.fixture(scope="module")
def february():
    """Three Februaries, each with three weeks before it and one after. M5 for fills, daily bars for signals."""
    chunks = [_tape(40 + index, 55 * 288, _dt(year, 1, 10)) for index, year in enumerate((2019, 2020, 2021))]
    tape = pd.concat(chunks, ignore_index=True)
    folds = tuple(
        Fold(f"f{year}", _dt(year, 1, 31, 23, 59, 59), _dt(year, 2, 1), _dt(year, 2, 28, 23, 59, 59))
        for year in (2019, 2020, 2021)
    )
    return DiscoveryContext({"M5": tape, "D": _daily(tape)}, tape, m1=_m1_of(tape), folds=folds)


def test_the_floor_is_applied_from_the_bars_a_candidate_may_decide_on(february):
    # Daily February model, four-day hold: about seven trades each February.
    daily = make_candidate("candle_stats", "D", {"lookback": 1}, {"month": 2}, stop_pips=120, reward_risk="1.0", hold=5760)
    payload = february.evaluate(daily)
    assert payload["status"] in (QUALIFIED, UNQUALIFIED) and payload["score"] is not None
    for fold, year in zip(payload["folds"], ("2019", "2020", "2021")):
        # 28 daily bars close inside the February window: 28 / 7 = 4 trades needed.
        assert fold["trade_floor_by_year"] == {year: 4}
        assert 4 <= fold["trades_by_year"][year] < 10
    assert payload["m1"]["unresolved"] == 0

    # A 5-minute model that trades as rarely needs ten a year and has no score.
    fast = make_candidate("time_of_day", "M5", {"hour": 3}, {"month": 2}, stop_pips=120, reward_risk="1.0", hold=5760)
    payload = february.evaluate(fast)
    assert payload["folds"][0]["trade_floor_by_year"] == {"2019": 10}
    assert 0 < payload["folds"][0]["trades_by_year"]["2019"] < 10
    assert payload["status"] == INSUFFICIENT_EVIDENCE and payload["score"] is None
    assert "trades_per_year:2019" in payload["reasons"]
    assert payload["stopped_at"] == "f2019"

# ----- validation score and account figure (V1.5.2, V1.5.3) -------------------

import ast
import json
from pathlib import Path

from atlas.local_research import dashboard
from atlas.local_research.discovery import discovery_files, load_discovery_tape
from atlas.validation import account as account_module
from atlas.validation.account import account_intents, day_table, simulate_account, size_risk
from atlas.validation.scoring import (
    FAILED,
    NOT_ENOUGH_TRADES,
    PASSED,
    ValidationScorer,
    load_validation_tape,
    validation_status,
    validation_window_end,
)


def _write_snapshot(root: Path, tape: pd.DataFrame) -> None:
    """EUR_USD M5 and M1 year folders in the snapshot layout."""
    frame = tape.rename(columns={"open_time": "open_time_utc", "close_time": "close_time_utc"})
    for year, part in frame.groupby(frame["open_time_utc"].dt.year):
        folder = root / "EUR_USD" / "M5" / str(year) / "01"
        folder.mkdir(parents=True)
        part.to_parquet(folder / "candles.parquet")
    times, lows, highs = _m1_of(tape)
    m1 = pd.DataFrame({"open_time_utc": pd.to_datetime(times, utc=True), "bid_l": lows / 1e8, "ask_h": highs / 1e8})
    for year, part in m1.groupby(m1["open_time_utc"].dt.year):
        folder = root / "EUR_USD" / "M1" / str(year) / "01"
        folder.mkdir(parents=True)
        part.to_parquet(folder / "candles.parquet")


@pytest.fixture(scope="module")
def unseen(tmp_path_factory):
    """A snapshot from 10 December 2023 to 9 March 2024 and a scorer on it."""
    from datetime import date

    from financing_fixtures import make_schedule

    root = tmp_path_factory.mktemp("snapshot")
    _write_snapshot(root, _tape(77, 90 * 288, _dt(2023, 12, 10)))
    out = root / "validation"
    # V2.0.4: a validation context is charged from a financing schedule. The test brings its own, so that it
    # does not depend on the project's data folder.
    schedule = make_schedule(tmp_path_factory.mktemp("financing"), date(2023, 11, 1), date(2024, 4, 30))
    return root, out, ValidationScorer.from_snapshot(root, ("M5",), out_dir=out, financing=schedule)


def _model(calendar, score, **exit_):
    shape = {"stop_pips": 10, "reward_risk": "1.0", "hold": 60, **exit_}
    model = make_candidate("time_of_day", "M5", {"hour": 3}, calendar, **shape)
    return {**model, "score": score, "max_drawdown": 0.02}


def test_validation_result_words():
    clean = {"status": UNQUALIFIED, "score": 0.004, "reasons": ["insufficient_years"], "m1": {"unresolved": 0}}
    assert validation_status(clean) == PASSED
    assert validation_status({**clean, "score": -0.001}) == FAILED
    assert validation_status({**clean, "score": 0.0}) == FAILED
    assert validation_status({**clean, "m1": {"unresolved": 2}}) == FAILED
    assert validation_status({**clean, "m1": None}) == FAILED  # no M1 check, no pass
    assert validation_status({**clean, "status": INSUFFICIENT_EVIDENCE, "score": None}) == NOT_ENOUGH_TRADES
    assert validation_status({**clean, "reasons": ["ruin"], "score": None}) == FAILED


def test_validation_window_ends_with_the_last_complete_month():
    frame = pd.DataFrame({"close_time": pd.to_datetime(["2026-11-30 23:55", "2026-12-08 21:00"], utc=True)})
    assert validation_window_end(frame) == _dt(2026, 11, 30, 23, 59, 59)
    with pytest.raises(ValueError):
        validation_window_end(pd.DataFrame({"close_time": pd.to_datetime(["2024-01-20"], utc=True)}))


def test_only_the_validation_loader_opens_2024_and_it_logs_it(unseen, tmp_path):
    root, _, _ = unseen
    assert all("2024" not in path.parts for path in discovery_files(root, "EUR_USD", "M5"))
    assert load_discovery_tape(root, "EUR_USD", "M5")["close_time"].max() < pd.Timestamp(_dt(2024, 1, 1))
    log = tmp_path / "access_log.jsonl"
    tape = load_validation_tape(root, "EUR_USD", "M5", start_year=2023, log_path=log)
    assert tape["close_time"].max() > pd.Timestamp(_dt(2024, 3, 1))
    lines = [json.loads(line) for line in log.read_text(encoding="utf-8").splitlines()]
    assert len(lines) == 1 and lines[0]["event"] == "open_candles" and lines[0]["years_from_2024"] == [2024]
    with pytest.raises(ValueError):
        load_validation_tape(root, "EUR_USD", "M1", start_year=2023, log_path=log)


def test_a_candidate_is_validated_once_and_every_look_is_logged(unseen, monkeypatch):
    root, out, scorer = unseen
    fold = scorer.context.folds[0]
    assert (fold.test_start, fold.test_end) == (_dt(2024, 1, 1), _dt(2024, 2, 29, 23, 59, 59))
    opened = [json.loads(line) for line in (out / "access_log.jsonl").read_text(encoding="utf-8").splitlines()]
    assert {(line["granularity"], tuple(line["years_from_2024"])) for line in opened if line["event"] == "open_candles"} == {("M5", (2024,)), ("M1", (2024,))}

    busy = _model({"month": 1}, 0.012)
    first = scorer.score(busy)
    assert first["status"] in (PASSED, FAILED) and first["validation_score"] is not None
    assert first["months"] == 1 and first["closed_trades"] >= 10 and first["m1_unresolved"] == 0
    assert first["discovery_score"] == 0.012 and first["window_end"].startswith("2024-02-29")
    assert (first["status"] == PASSED) == (first["validation_score"] > 0)

    thin = scorer.score(_model({"month": 1}, 0.02, stop_pips=120, hold=5760))
    assert thin["status"] == NOT_ENOUGH_TRADES and thin["validation_score"] is None and 0 < thin["closed_trades"] < 10
    assert scorer.validated() == 2

    # A second request returns the stored result. Nothing is simulated again.
    monkeypatch.setattr(scorer.context, "evaluate", lambda *args, **kwargs: pytest.fail("validated twice"))
    assert scorer.score(busy) == first
    again = ValidationScorer(scorer.context, out)
    assert again.validated() == 2 and again.score(busy) == first
    validations = [json.loads(line) for line in (out / "access_log.jsonl").read_text(encoding="utf-8").splitlines()]
    validations = [line for line in validations if line["event"] == "validate"]
    assert [line["candidate_hash"] for line in validations] == [busy["candidate_hash"], thin["candidate_hash"]]
    assert validations[-1]["validated_so_far"] == 2

    # A stored payload that does not rebuild to its own id is refused.
    with pytest.raises(ValueError):
        scorer.score({**busy, "candidate_hash": "0" * 16})


def test_a_scorer_refuses_discovery_years(february):
    with pytest.raises(ValueError):
        ValidationScorer(february, Path("unused"))


def test_the_search_never_imports_validation_scores():
    closed = {"atlas.validation.scoring", "atlas.validation.account", "atlas.validation.refresh"}
    package = Path(account_module.__file__).resolve().parents[1]
    for folder in ("local_research", "ml_research", "atlas_core", "execution"):
        for path in (package / folder).rglob("*.py"):
            if path.name == "dashboard.py":
                continue  # the page reads the written files; checked below
            tree = ast.parse(path.read_text(encoding="utf-8"))
            for node in ast.walk(tree):
                names = []
                if isinstance(node, ast.ImportFrom) and node.module:
                    names = [node.module] + [f"{node.module}.{alias.name}" for alias in node.names]
                elif isinstance(node, ast.Import):
                    names = [alias.name for alias in node.names]
                assert not closed & set(names), f"{path} imports validation results"
    text = Path(dashboard.__file__).read_text(encoding="utf-8")
    assert "atlas.validation" not in text


def test_the_higher_scored_model_takes_the_date():
    models = [_model({"month": 1}, 0.020), _model({"month": 2}, 0.005), _model({"weekday": 0}, 0.010), _model({"weekday": 1}, 0.030)]
    table = day_table(models)
    assert table[1, 0] == 0 and table[1, 1] == 3 and table[1, 2] == 0  # January: month model, except Tuesdays
    assert table[2, 0] == 2 and table[2, 1] == 3 and table[2, 4] == 1  # February: weekday models win their days
    assert table[3, 0] == 2 and table[3, 1] == 3 and table[3, 2] == -1  # March: only the weekday models exist
    # Forward trading: only models that passed validation may take a date.
    passed = {models[1]["candidate_hash"], models[2]["candidate_hash"]}
    table = day_table(models, allowed=passed)
    assert table[1, 0] == 2 and table[1, 1] == -1 and table[1, 2] == -1
    assert table[2, 0] == 2 and table[2, 1] == 1
    # Equal scores: the lower drawdown wins.
    tied = [_model({"month": 1}, 0.01), {**_model({"weekday": 0}, 0.01), "max_drawdown": 0.01}]
    assert day_table(tied)[1, 0] == 1
    with pytest.raises(ValueError):
        day_table([_model(None, 0.01)])


def test_the_account_runs_every_model_on_its_own_dates_and_is_sized_on_drawdown(unseen):
    _, _, scorer = unseen
    context = scorer.context
    models = [_model({"month": 1}, 0.020), _model({"month": 2}, 0.005), _model({"weekday": 0}, 0.010), _model({"weekday": 1}, 0.030)]
    table = day_table(models)
    intents = account_intents(context, models, table)
    assert intents
    owner = {model["candidate_hash"]: index for index, model in enumerate(models)}
    for intent in intents:
        when = intent.decision_time
        assert table[when.month, when.weekday()] == owner[intent.strategy_id]
        assert _dt(2024, 1, 1) <= when <= _dt(2024, 2, 29, 23, 59, 59)
    assert {intent.strategy_id for intent in intents} == set(owner)

    base = simulate_account(context, models, Decimal("0.0025"))
    assert base["closed_trades"] > 20 and base["months"] == 2 and base["m1_unresolved"] == 0
    assert sum(base["trades_by_slice"].values()) == base["closed_trades"]
    assert set(base["trades_by_slice"]) <= {"month:1", "month:2", "weekday:0", "weekday:1"}

    # More risk on the same trades: a deeper fall.
    double = simulate_account(context, models, Decimal("0.005"))
    assert double["max_drawdown"] > base["max_drawdown"]

    target = base["max_drawdown"] * 2.5
    sizing = size_risk(context, models, target=target)
    steps = sizing["steps"]
    assert 25 < steps < 200 and sizing["risk_per_trade"] == pytest.approx(steps * 0.0001)
    assert sizing["worst_fall_at_that_risk"] <= target
    assert simulate_account(context, models, Decimal("0.0001") * (steps + 1))["max_drawdown"] > target

    # The halt: at 15% below the high nothing more is opened.
    halted = simulate_account(context, models, Decimal("0.02"))
    if halted["max_drawdown"] >= 0.15:
        assert halted["stopped_at_halt"] and halted["closed_trades"] < base["closed_trades"]
    else:
        assert not halted["stopped_at_halt"]


def test_the_page_shows_validation_results_and_no_account():
    row = {"slice": "month:2", "score": 0.0187, "timeframe": "M5", "family": "time_of_day", "positive_months": "6/7", "scored_in_slice": 900,
           "validation_score": -0.004, "validation_status": "FAILED", "validation_months": "1/2", "validation_trades": 44}
    passed = {**row, "slice": "weekday:0", "validation_score": 0.002, "validation_status": "PASSED"}
    table = dashboard._shortlist_table([row, passed, {**row, "slice": "month:3", "validation_status": None}], {"window_start": "2024-01-01T00:00:00+00:00", "window_end": "2026-11-30T23:59:59+00:00", "validated_so_far": 19})
    assert "failed validation" in table and "passed" in table and "not run" in table
    assert "2024-01-01 to 2026-11-30" in table and "Models validated so far: 19" in table
    # The account figure was withdrawn: the page and the refresh do not simulate one.
    from atlas.validation import refresh

    assert "_account_block" not in Path(dashboard.__file__).read_text(encoding="utf-8") and not hasattr(dashboard, "account_path")
    assert "simulate_account" not in Path(refresh.__file__).read_text(encoding="utf-8")


def test_a_new_slice_leader_is_validated_at_once_and_its_slow_checks_wait(unseen, tmp_path):
    from atlas.validation.refresh import light_row, shortlist_rows, validate_new

    _, _, scorer = unseen
    ledger = tmp_path / "discovery_v15.sqlite"
    leader = {**scorer.context.evaluate(_model({"month": 2}, 0.0)), "score": 0.015}
    said = []
    # Not validated yet: validated now, written for the page, and said.
    before = scorer.validated()
    assert validate_new(scorer, ledger, [leader], {}, said.append) == 1
    assert scorer.validated() == before + 1 and len(said) == 1 and "month:2" in said[0]
    body = json.loads(dashboard.shortlist_path(ledger).read_text(encoding="utf-8"))
    row = body["rows"][0]
    assert row["checks_pending"] is True and row["score"] == 0.015 and row["validation_status"] in (PASSED, FAILED, NOT_ENOUGH_TRADES)
    assert body["validation"]["validated_so_far"] == scorer.validated()
    # Nothing new: nothing validated, nothing said.
    assert validate_new(scorer, ledger, [leader], {}, said.append) == 0 and len(said) == 1

    # Once the slow checks exist they replace the pending row and keep the validation result.
    full = {**light_row(leader), "score_at_1_5x_costs": 0.004, "stress_pass_1_5x": True}
    del full["checks_pending"]
    rows = shortlist_rows([leader], {leader["candidate_hash"]: full}, scorer.scores)
    assert "checks_pending" not in rows[0] and rows[0]["stress_pass_1_5x"] is True and "validation_status" in rows[0]
    # The page says the slow checks are pending and still shows the validation result.
    table = dashboard._shortlist_table([row], body["validation"])
    assert table.count("<td>pending</td>") == 3 and ("passed" in table or "failed validation" in table or "not enough trades" in table)
