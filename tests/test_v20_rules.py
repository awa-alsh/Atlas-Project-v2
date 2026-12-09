"""V2.0: the financing schedule, the daily trade floor, the pairs, the count of everything tried, protected paths.

Synthetic tapes and schedules only. Nothing here needs the data snapshot; the one test that reads the
project's own financing schedule is skipped where that file is absent.
"""

from __future__ import annotations

import json
from dataclasses import replace
from datetime import date, timedelta
from decimal import Decimal
from pathlib import Path

import pandas as pd
import pytest

from financing_fixtures import load_schedule, make_schedule, write_schedule
from test_v15_book import _clock, _dt, _hourly, _m1_of, _tape

import atlas
from atlas.atlas_core import policy
from atlas.atlas_core.accounting import (
    EXPERIMENT_LOG,
    KINDS,
    LEGACY_COST_MODEL,
    SCREEN_LOG,
    AccountingError,
    experiment_id,
    record_experiment,
    research_count,
    screened_keys,
)
from atlas.atlas_core.financing import RATE_DEN, FinancingError, annual_rate_millionths, day_number
from atlas.atlas_core.interfaces import OrderIntent
from atlas.atlas_core.metrics import trade_floor
from atlas.atlas_core.money import MONEY_SCALE, ceil_div, decimal_to_ticks
from atlas.atlas_core.policy import DISCOVERY_CONFIG, FINANCING_SCHEDULE_ID, FINANCING_SCHEDULE_PATH, cost_model_id
from atlas.atlas_core.protected import PROTECTED, REPO_ROOT, SANDBOX, ProtectedPath, assert_research_writable, is_protected
from atlas.atlas_core.splits import Fold
from atlas.atlas_core.version import EVALUATOR_VERSION, SPEC_VERSION
from atlas.execution import SimConfig, prepare_tape, simulate
from atlas.local_research.evaluate import DiscoveryContext
from atlas.local_research.screen import luck_hurdle, screen_and_record, screened_hashes, stressed_context


def test_versions():
    assert EVALUATOR_VERSION == "2.0.0" and SPEC_VERSION == "2.0" and atlas.__version__ == "2.0.0"


# ----- the schedule file (V2.0.4) ---------------------------------------------


def _rates(day: date):
    return {date(2023, 12, 27): ("-3.1234", "-0.0000"), date(2024, 1, 3): ("-4.0000", "-2.0000")}.get(day, ("-2.5000", "-1.0000"))


def test_the_schedule_is_read_exactly_and_refuses_what_is_not_a_charge(tmp_path):
    path = write_schedule(tmp_path / "s.csv", date(2023, 12, 25), date(2024, 1, 10), _rates)
    whole = load_schedule(path)
    assert (whole.first_day, whole.last_day, len(whole.days)) == (date(2023, 12, 25), date(2024, 1, 10), 17)
    long_rates, short_rates = whole.rates_at([day_number(date(2023, 12, 26)), day_number(date(2023, 12, 27)), day_number(date(2024, 1, 3))], "EUR_USD")
    # Percent a year in the file, millionths a year in the simulator: 3.1234% is 31,234.
    assert long_rates.tolist() == [25000, 31234, 40000] and short_rates.tolist() == [10000, 0, 20000]

    # Discovery loads rows up to the end of 2023 and nothing after. The identity is the same either way.
    early = load_schedule(path, through=date(2023, 12, 31))
    assert early.last_day == date(2023, 12, 31) and len(early.days) == 7 and early.identity == whole.identity
    # A date past the last loaded row uses the last row; a date before the first row is refused.
    assert early.rates_at([day_number(date(2024, 1, 3))], "EUR_USD")[0].tolist() == [25000]
    with pytest.raises(FinancingError):
        whole.rates_at([day_number(date(2023, 12, 24))], "EUR_USD")
    with pytest.raises(FinancingError):
        whole.rates_at([day_number(date(2023, 12, 27))], "GBP_USD")

    # Rows after 2023 can change without changing the identity; a row of the discovery years cannot.
    later = write_schedule(tmp_path / "later.csv", date(2023, 12, 25), date(2024, 1, 20), lambda day: ("-7.0000", "-7.0000") if day.year == 2024 else _rates(day))
    assert load_schedule(later).identity == whole.identity
    changed = write_schedule(tmp_path / "changed.csv", date(2023, 12, 25), date(2024, 1, 10), lambda day: ("-2.5001", "-1.0000") if day == date(2023, 12, 26) else _rates(day))
    assert load_schedule(changed).identity != whole.identity

    # The cost rule has charges only. A credit is refused; one in a row that discovery never parses is not reached.
    credit = write_schedule(tmp_path / "credit.csv", date(2023, 12, 25), date(2024, 1, 10), lambda day: ("-2.5000", "0.6000") if day == date(2024, 1, 5) else _rates(day))
    with pytest.raises(FinancingError):
        load_schedule(credit)
    assert load_schedule(credit, through=date(2023, 12, 31)).last_day == date(2023, 12, 31)

    # Every calendar day, in order. A rate finer than a millionth is rounded up, against the trade.
    lines = path.read_text(encoding="utf-8").splitlines()
    (tmp_path / "gap.csv").write_text("\n".join(lines[:4] + lines[5:]) + "\n", encoding="utf-8")
    with pytest.raises(FinancingError):
        load_schedule(tmp_path / "gap.csv")
    fine = write_schedule(tmp_path / "fine.csv", date(2023, 12, 25), date(2023, 12, 26), lambda day: ("-2.50001", "-1.0000"))
    assert load_schedule(fine).long_rates["EUR_USD"].tolist() == [25001, 25001]
    with pytest.raises(FinancingError):
        load_schedule(tmp_path / "missing.csv")

    assert annual_rate_millionths("0.06") == 60000 and annual_rate_millionths(Decimal("0")) == 0 and RATE_DEN == 365_000_000
    for bad in ("0.0000001", "-0.01"):
        with pytest.raises(FinancingError):
            annual_rate_millionths(bad)


# ----- what a held position is charged ----------------------------------------


def _week_rates(day: date):
    # Tuesday 2, Wednesday 3 and Thursday 4 March 2021. Any other date is far off, so a wrong date would show.
    return {date(2021, 3, 2): ("-2.5000", "-1.0000"), date(2021, 3, 3): ("-3.0000", "-0.5000"), date(2021, 3, 4): ("-2.0000", "0.0000")}.get(day, ("-9.0000", "-9.0000"))


def _held(direction: int):
    """One order decided on Tuesday 2 March 2021 at 12:00 UTC and held three days, across the Tuesday, Wednesday and Thursday rollovers."""
    return OrderIntent(_dt(2021, 3, 2, 12), "EUR_USD", direction, Decimal("0.0500"), None, timedelta(days=3), "s", "m", "M5")


def _expected(trade, rates_and_days, cost=(1, 1)) -> int:
    notional = trade.units * decimal_to_ticks(trade.entry_price)
    return sum(ceil_div(notional * rate * days * cost[0], RATE_DEN * cost[1]) for rate, days in rates_and_days)


@pytest.mark.parametrize("engine", ["reference", "numba"])
def test_financing_is_the_schedules_rate_for_each_rollover_to_the_tick(tmp_path, engine):
    frame = _tape(3, 5 * 288, _dt(2021, 3, 2))
    schedule = make_schedule(tmp_path, date(2021, 2, 20), date(2021, 3, 20), _week_rates)
    tape = prepare_tape(frame, schedule, "EUR_USD")
    assert tape.financing_id == schedule.identity and tape.roll_long is not None

    long_trade = simulate(tape, [_held(1)], SimConfig(), engine=engine).trades[0]
    assert (long_trade.entry_time, long_trade.exit_time, long_trade.exit_reason) == (_dt(2021, 3, 2, 12), _dt(2021, 3, 5, 12), "time")
    # Tuesday 2.5% for one day, Wednesday 3.0% for three, Thursday 2.0% for one; each rollover rounded up on its own.
    assert decimal_to_ticks(long_trade.financing, MONEY_SCALE) == _expected(long_trade, [(25000, 1), (30000, 3), (20000, 1)]) > 0
    short_trade = simulate(tape, [_held(-1)], SimConfig(), engine=engine).trades[0]
    # The short side has its own rates. Thursday's is zero and charges nothing.
    assert decimal_to_ticks(short_trade.financing, MONEY_SCALE) == _expected(short_trade, [(10000, 1), (5000, 3), (0, 1)]) > 0

    # With a schedule on the tape the config's constant rates are not charged, whatever they are.
    other = simulate(tape, [_held(1)], SimConfig(financing_long_annual=Decimal("0.20"), financing_short_annual=Decimal("0.20")), engine=engine).trades[0]
    assert other.financing == long_trade.financing and other.pnl == long_trade.pnl
    # Without one they are: 6% a year on a long for one, three and one days.
    plain = simulate(prepare_tape(frame), [_held(1)], SimConfig(), engine=engine).trades[0]
    assert decimal_to_ticks(plain.financing, MONEY_SCALE) == _expected(plain, [(60000, 1), (60000, 3), (60000, 1)]) != decimal_to_ticks(long_trade.financing, MONEY_SCALE)

    # The 1.5x stress scales the schedule's financing like every other cost.
    stressed = simulate(tape, [_held(1)], SimConfig(cost_multiplier=Decimal("1.5")), engine=engine).trades[0]
    assert decimal_to_ticks(stressed.financing, MONEY_SCALE) == _expected(stressed, [(25000, 1), (30000, 3), (20000, 1)], cost=(3, 2))


def test_both_kernels_charge_the_same_financing_where_the_plain_product_overflows(tmp_path):
    # About 480,000 units at 1.13 with rates of 20% to 28% a year: units x price x rate x days is above 2^63 on
    # every rollover. The numba kernel splits the product so that it never forms it; it must agree with the
    # reference kernel, which uses unbounded integers, to the tick. (Rates this high exist only to force the case.)
    frame = _tape(9, 6 * 288, _dt(2021, 3, 1))
    schedule = make_schedule(tmp_path, date(2021, 2, 20), date(2021, 3, 20), lambda day: (f"-{20 + day.day % 7}.{day.day:02d}17", f"-{25 + day.day % 3}.{day.day:02d}03"))
    tape = prepare_tape(frame, schedule, "EUR_USD")
    config = SimConfig(starting_equity=Decimal("80000"), risk_fraction=Decimal("0.06"), max_drawdown=Decimal("1"))
    intents = [
        OrderIntent(_dt(2021, 3, 1, 2) + timedelta(hours=21 * index), "EUR_USD", 1 if index % 2 == 0 else -1, Decimal("0.0100"), Decimal("0.0300"), timedelta(hours=20), "s", "m", "M5")
        for index in range(6)
    ]
    reference = simulate(tape, intents, config, engine="reference")
    fast = simulate(tape, intents, config, engine="numba")

    def facts(result):
        return [(t.direction, t.units, t.entry_price, t.exit_price, t.exit_reason, t.financing, t.pnl) for t in result.trades]

    assert len(reference.trades) >= 4 and min(trade.units for trade in reference.trades) > 400_000
    financed = [trade for trade in reference.trades if trade.financing > 0]
    assert len(financed) >= 3
    smallest_rate = 200_000
    assert all(trade.units * decimal_to_ticks(trade.entry_price) * smallest_rate > 2**63 for trade in financed)
    assert facts(reference) == facts(fast) and reference.realized_equity == fast.realized_equity and reference.final_equity == fast.final_equity


# ----- the evaluation path -----------------------------------------------------


def _periods():
    return tuple(Fold(f"s{year}", _dt(year, 1, 31, 23, 59, 59), _dt(year, 2, 1), _dt(year, 3, 28, 23, 59, 59)) for year in (2019, 2020, 2021))


@pytest.fixture(scope="module")
def market():
    chunks = [_tape(60 + index, 85 * 288, _dt(year, 1, 10), drift=1) for index, year in enumerate((2019, 2020, 2021))]
    tape = pd.concat(chunks, ignore_index=True)
    return tape, {"M5": tape, "H1": _hourly(tape)}, _m1_of(tape)


@pytest.fixture(scope="module")
def scheduled(market, tmp_path_factory):
    tape, frames, m1 = market
    schedule = make_schedule(tmp_path_factory.mktemp("financing"), date(2019, 1, 1), date(2021, 4, 30))
    return DiscoveryContext(frames, tape, m1=m1, folds=_periods(), financing=schedule), schedule


@pytest.fixture(scope="module")
def unscheduled(market):
    tape, frames, m1 = market
    return DiscoveryContext(frames, tape, m1=m1, folds=_periods())


def _financing(payload: dict) -> Decimal:
    return sum((Decimal(fold["financing"]) for fold in payload["folds"]), Decimal(0))


def test_a_context_charges_the_schedule_and_its_cost_model_says_so(scheduled, unscheduled):
    context, schedule = scheduled
    assert context.cost_model == cost_model_id(DISCOVERY_CONFIG, schedule) != cost_model_id(DISCOVERY_CONFIG) == unscheduled.cost_model
    # A context built by hand without a schedule is charged the constant rates: the cost model every result had before V2.0.
    assert unscheduled.cost_model == LEGACY_COST_MODEL
    assert all(tape.roll_long is not None and tape.financing_id == schedule.identity for tape in context.execution_tapes)

    overnight = _clock(20, 1, hold=480)   # bought in the 20:00 hour and held eight hours, across the rollover
    base = context.evaluate(overnight)
    assert base["financing_rule"] == f"schedule:{schedule.identity[:16]}" and base["cost_model"] == context.cost_model
    assert unscheduled.evaluate(overnight)["financing_rule"] == "constant_rates"
    paid = _financing(base)
    assert paid > 0 and base["closed_trades"] > 100
    # The same variant under the proxy pays 6% a year where the schedule charges 2.5%.
    proxy = _financing(context.variant(drop_financing=True).evaluate(overnight))
    assert Decimal("2.2") < proxy / paid < Decimal("2.6")
    # No financing at all: the schedule off the tapes and the constant rates at zero.
    free = context.variant(config=replace(context.config, financing_long_annual=Decimal("0"), financing_short_annual=Decimal("0")), drop_financing=True)
    assert _financing(free.evaluate(overnight)) == 0 and free.cost_model not in (context.cost_model, unscheduled.cost_model)
    # A variant that changes nothing keeps the schedule; so does the cost stress, which scales it.
    same = context.variant().evaluate(overnight)
    assert (same["score"], _financing(same)) == (base["score"], paid)
    stress = stressed_context(context)
    assert all(tape.roll_long is not None for tape in stress.execution_tapes) and stress.cost_model != context.cost_model
    assert _financing(stress.evaluate(overnight)) > paid * Decimal("1.3")


def test_the_projects_own_schedule_is_the_pinned_one(tmp_path, monkeypatch):
    other = write_schedule(tmp_path / "other.csv", date(2023, 12, 1), date(2024, 1, 31))
    # An explicit path loads whatever is there: that is how tests and audits bring their own schedule.
    assert policy.discovery_financing(other).last_day == date(2023, 12, 31) and policy.validation_financing(other).last_day == date(2024, 1, 31)
    # The project's own file is refused when it is not the table the spec pins.
    monkeypatch.setattr(policy, "FINANCING_SCHEDULE_PATH", other)
    policy._schedule.cache_clear()
    with pytest.raises(FinancingError):
        policy.discovery_financing()
    with pytest.raises(FinancingError):
        policy.validation_financing()
    monkeypatch.undo()
    policy._schedule.cache_clear()
    if not FINANCING_SCHEDULE_PATH.exists():
        pytest.skip("the project's financing schedule is not on this machine (data/ is not in git)")
    discovery, validation = policy.discovery_financing(), policy.validation_financing()
    assert discovery.identity == validation.identity == FINANCING_SCHEDULE_ID
    assert discovery.last_day == date(2023, 12, 31) and discovery.first_day <= date(2010, 1, 1) and validation.last_day > discovery.last_day
    assert set(discovery.long_rates) >= {"EUR_USD"} and int(discovery.long_rates["EUR_USD"].min()) >= 0 and int(discovery.short_rates["EUR_USD"].min()) >= 0


# ----- the daily trade floor (V2.0.3) -----------------------------------------


def test_no_timeframe_needs_more_than_ten_trades_a_year():
    for timeframe in ("M5", "M15", "M30", "H1", "H4"):
        assert trade_floor(timeframe, 100_000) == 10
    # A daily model that may trade all year: 10, as on every other timeframe. It was about 39.
    assert [trade_floor("D", bars) for bars in (70, 260, 274, 366)] == [10, 10, 10, 10]
    # A daily model limited to a month or a weekday keeps one trade per seven bars it may decide on.
    assert [trade_floor("D", bars) for bars in (21, 52, 63, 66)] == [3, 7, 9, 9]
    assert trade_floor("D", 0) == 0 and trade_floor("D", 1) == 1


# ----- the count of everything tried (V2.0.7) ---------------------------------


def test_preliminary_experiments_are_counted_once_each_and_never_removed(tmp_path):
    assert research_count(tmp_path) == 0
    look = {"statistic": "lagged_cross_correlation", "pair": "EUR_USD", "other": "GBP_USD", "timeframe": "H1", "lag_bars": 3, "years": [2011, 2023]}
    key, new = record_experiment(tmp_path, "relationship_test", look, engine="mathematical", hypothesis="H-0001", result={"value": 0.012})
    assert new and key == experiment_id("relationship_test", look) and research_count(tmp_path) == 1
    # The same look again is the same look, whatever it found this time and in whatever order its keys are written.
    again, new = record_experiment(tmp_path, "relationship_test", dict(reversed(list(look.items()))), engine="mathematical", result={"value": -0.5})
    assert again == key and not new and research_count(tmp_path) == 1
    # A different lag, or the same thing filed as another kind of look, is another try.
    assert record_experiment(tmp_path, "relationship_test", {**look, "lag_bars": 4}, engine="mathematical")[1]
    assert record_experiment(tmp_path, "threshold", look, engine="ml")[1]
    assert research_count(tmp_path) == 3
    lines = [json.loads(line) for line in (tmp_path / EXPERIMENT_LOG).read_text(encoding="utf-8").splitlines()]
    assert [line["kind"] for line in lines] == ["relationship_test", "relationship_test", "threshold"] and lines[0]["result"] == {"value": 0.012} and lines[0]["hypothesis"] == "H-0001"
    for kind, definition, engine in (("a_quick_look", look, "mathematical"), ("relationship_test", {}, "mathematical"), ("relationship_test", look, "")):
        with pytest.raises(AccountingError):
            record_experiment(tmp_path, kind, definition, engine=engine)
    assert research_count(tmp_path) == 3 and "relationship_test" in KINDS and "hyperparameter" in KINDS


def test_the_hurdle_counts_experiments_and_a_second_look_under_a_new_cost_model(scheduled, unscheduled, tmp_path):
    context, _ = scheduled
    buy, sell, later = _clock(8, 1), _clock(8, 0), _clock(11, 1)
    # Two preliminary experiments were run before any variant was screened. They are tries like any other.
    for lag in (1, 2):
        record_experiment(tmp_path, "relationship_test", {"statistic": "autocorrelation", "lag": lag}, engine="mathematical")
    first = screen_and_record(unscheduled, "morning", "Buy or sell every morning, for the test.", [buy, sell], tmp_path)
    assert first["variants_screened_so_far"] == 4 and first["luck_hurdle_t"] == pytest.approx(luck_hurdle(4))
    assert research_count(tmp_path) == 4

    # Lines written before V2.0 carry no cost model. They were all judged under the proxy.
    log = tmp_path / SCREEN_LOG
    stripped = [{key: value for key, value in json.loads(line).items() if key != "cost_model"} for line in log.read_text(encoding="utf-8").splitlines()]
    log.write_text("".join(json.dumps(line) + "\n" for line in stripped), encoding="utf-8")
    assert screened_keys(log) == {(buy["candidate_hash"], LEGACY_COST_MODEL), (sell["candidate_hash"], LEGACY_COST_MODEL)}
    # Under the proxy's cost model those two are known and screening them again adds nothing.
    assert screen_and_record(unscheduled, "morning_again", "The same two variants, for the test.", [buy, sell], tmp_path)["variants_screened_so_far"] == 4
    assert research_count(tmp_path) == 4

    # Under the schedule's cost model the buying variant has not been judged. Judging it is a new try: N grows by one for it
    # and by one for the variant that is new altogether.
    assert screened_hashes(log, context.cost_model) == set() and screened_hashes(log) == {buy["candidate_hash"], sell["candidate_hash"]}
    second = screen_and_record(context, "morning_new_costs", "The buying variant under the financing schedule, and a new one.", [buy, later], tmp_path)
    assert second["variants_screened_so_far"] == 6 and second["luck_hurdle_t"] == pytest.approx(luck_hurdle(6)) and second["cost_model"] == context.cost_model
    assert research_count(tmp_path) == 6 and (buy["candidate_hash"], context.cost_model) in screened_keys(log)
    # Once judged under it, it is known under it.
    assert screen_and_record(context, "morning_new_costs_again", "Nothing new, for the test.", [buy, later], tmp_path)["variants_screened_so_far"] == 6
    assert len(log.read_text(encoding="utf-8").splitlines()) == 4


# ----- protected infrastructure (V2.0.9) --------------------------------------


def test_protected_paths_and_the_one_place_an_autonomous_component_may_write():
    protected = [
        "ATLAS_MASTER_SPEC.md", "docs/DECISIONS.md", "AGENTS.md", "configs/v2_0.yaml",
        "atlas/atlas_core/simulator.py", "atlas/atlas_core/kernel.py", "atlas/atlas_core/policy.py", "atlas/atlas_core/metrics.py",
        "atlas/atlas_core/financing.py", "atlas/atlas_core/accounting.py", "atlas/atlas_core/protected.py", "atlas/execution/__init__.py",
        "atlas/validation/scoring.py", "atlas/local_research/screen.py", "atlas/local_research/evaluate.py", "atlas/data/oanda.py",
        "tests/test_simulator_hand.py", "scripts/rebuild_financing.py", ".env", ".env.local",
        "data/snapshot/parquet/EUR_USD/M5/2020/01/candles.parquet", "data/financing/rebuilt/financing_schedule.csv",
        "research/screen/screen_log.jsonl", "research/screen/experiments.jsonl", "research/screen/auto_archive_20261209T071637Z/00001_x.json",
        "research/validation/access_log.jsonl", "research/discovery/discovery_v15.sqlite", "research/memory/findings.sqlite",
        # V2.0.18: a bundle of trained models decides what is counted and what is judged, and the notebook decides what Colab runs.
        "research/ml_inbox/colab_run_1/manifest.json", "research/ml_inbox/colab_run_1/predictions/123.parquet", "research/ml_engine/models/123.json",
        "notebooks/colab_launcher.ipynb", "atlas/research_engine/trainer.py", "atlas/research_engine/families.py", "atlas/research_engine/bundles.py", "scripts/pack_colab.py",
        # V2.0.20 to V2.0.22: the rule that turns a forecast into a trade, and the two processes that read from the practice host and what they write.
        "atlas/research_engine/decisions.py", "scripts/log_quote_spreads.py", "scripts/probe_position_book.py", "scripts/overnight_watchdog.ps1",
        "research/audit/quotes/quote_spreads.jsonl", "research/audit/quotes/STOP", "research/audit/position_book_history.json",
    ]
    for path in protected:
        assert is_protected(path), path
        assert is_protected(REPO_ROOT / path), path
        with pytest.raises(ProtectedPath):
            assert_research_writable(path)
    # Anything outside the repository counts as protected too.
    assert is_protected(REPO_ROOT.parent / "elsewhere.txt")
    # The sandbox is the one writable place, and a path cannot climb out of it.
    assert assert_research_writable(f"{SANDBOX}/run_0001/result.json") == REPO_ROOT / SANDBOX / "run_0001" / "result.json"
    assert not is_protected(f"{SANDBOX}/run_0001/result.json")
    for path in (f"{SANDBOX}/../screen/screen_log.jsonl", f"{SANDBOX}/../../atlas/atlas_core/kernel.py", "research/notes.txt", str(REPO_ROOT.parent / "elsewhere.txt")):
        with pytest.raises(ProtectedPath):
            assert_research_writable(path)
    # Every single source file the list names is really there, so the list cannot drift from the code unnoticed.
    for pattern in PROTECTED:
        if "*" not in pattern and (pattern.startswith("atlas/") or pattern in ("ATLAS_MASTER_SPEC.md", "AGENTS.md", "CLAUDE.md", "pyproject.toml")):
            assert (REPO_ROOT / pattern).exists(), pattern
