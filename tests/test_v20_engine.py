"""V2.0.16: the expression language, relationship tests, research memory, hypothesis sources and the research loop.

Synthetic tapes only. Nothing here reads the data snapshot or the project's research folders.
"""

from __future__ import annotations

import json
from datetime import date, timedelta

import numpy as np
import pandas as pd
import pytest

from financing_fixtures import make_schedule
from test_v15_book import _clock, _dt, _hourly, _m1_of, _tape

from atlas.atlas_core.accounting import EXPERIMENT_LOG, SCREEN_LOG, research_count
from atlas.atlas_core.rewards import HOLD_MINUTES, STOP_PIPS
from atlas.atlas_core.splits import Fold
from atlas.atlas_core.timealign import ns
from atlas.local_research import autoscreen
from atlas.local_research.dsl import ALL_FAMILIES, EXPRESSION_FAMILIES, signal_directions
from atlas.local_research.evaluate import TAIL_DAYS, DiscoveryContext, make_candidate
from atlas.research_engine import engine as engine_module
from atlas.research_engine import expressions
from atlas.research_engine import hypotheses as sources
from atlas.research_engine.engine import STOPS_BY_HOLD, Engine, run_engine, strategy_variants
from atlas.research_engine.expressions import ExpressionError, ExpressionRegistry, evaluate, expression_id, normalize, parse, signal, skeleton, standardized
from atlas.research_engine.memory import Memory, definition_key, import_idea_reports
from atlas.research_engine.relationships import MIN_EVENTS_PER_PERIOD, build_move_tape, relationship_test, verdict


# ----- the expression language ------------------------------------------------


def test_only_the_language_is_accepted_and_nothing_is_executed():
    assert normalize("ret( 5 )/atr(14)") == normalize("(ret(5) / atr(14))") == "(ret(5) / atr(14))"
    assert normalize("zs(ret(4)-gret(4),100)") == "zs((ret(4) - gret(4)), 100)"
    assert normalize("-ret(1) * 2.50") == "((-ret(1)) * 2.5)" and normalize("max(ret(1), 0) > 3") == "(max(ret(1), 0) > 3)"
    assert skeleton(parse("ret(5) / atr(14)")) == skeleton(parse("ret(60) / atr(3)")) == "(ret(#) / atr(#))"
    assert skeleton(parse("ret(5) - gret(5)")) != skeleton(parse("ret(5) - xret(5)"))
    assert expression_id("ret(5)/atr(14)") == expression_id(" ( ret(5) / atr(14) ) ") < 2**40 and expression_id("ret(5)") != expression_id("ret(6)")
    refused = [
        "__import__('os').system('dir')", "open('x')", "ret(5).real", "ret", "x + 1", "ret(5)[0]", "'ret(5)'", "lambda: 1", "ret(5) if 1 else 2",
        "ret(0)", "ret(501)", "ret(5.5)", "ret(n=5)", "ret(5, 6)", "atr()", "hour(3)", "mean(ret(5))", "pow(ret(5), 2)", "ret(5) ** 2", "ret(5) % 2",
        "ret(5) and ret(6)", "1 < ret(5) < 3", "ret(5) == 1", "5", "1 + 2", "ret(5) * 100000", "", "ret(5); ret(6)", "ret(5)\nimport os",
        " + ".join(["ret(1)"] * 30), "abs(" * 9 + "ret(1)" + ")" * 9,
    ]
    for text in refused:
        with pytest.raises(ExpressionError):
            parse(text)
    # What the model is told about is exactly what the language has.
    listed = " ".join(sources.REFERENCE["features"]) + " " + " ".join(sources.REFERENCE["functions"])
    for name in list(expressions.FEATURES) + list(expressions.FUNCTIONS):
        assert f"{name}(" in listed, name


def _bars(count: int = 900, seed: int = 4) -> pd.DataFrame:
    """Hourly bars with the other two pairs attached, as a discovery frame has them."""
    rng = np.random.default_rng(seed)
    close = 1.13 + np.cumsum(rng.normal(0, 0.0004, count))
    open_ = np.concatenate([[close[0]], close[:-1]])
    stamps = pd.date_range("2021-01-04 01:00", periods=count, freq="h", tz="UTC")
    return pd.DataFrame({
        "close_time": stamps, "bid_o": open_, "bid_c": close, "bid_h": np.maximum(open_, close) + 0.0003, "bid_l": np.minimum(open_, close) - 0.0003,
        "ask_c": close + rng.choice([0.00011, 0.00013, 0.0002], count), "gu_mid": 1.38 + np.cumsum(rng.normal(0, 0.0005, count)),
        "eg_mid": 0.86 + np.cumsum(rng.normal(0, 0.0002, count)), "triangle_residual": rng.normal(0, 0.00003, count),
    })


EVERYTHING = (
    "ret(5)", "gret(3)", "xret(4)", "atr(14)", "vol(20)", "z(20)", "pos(30)", "rng()", "body()", "spread()", "tri()", "hour()", "dow()",
    "abs(ret(3))", "sign(ret(3))", "lag(ret(1), 7)", "mean(body(), 5)", "std(ret(1), 10)", "zs(ret(4) - gret(4), 100)", "max(ret(2), xret(2))", "min(z(10), 0)",
    "ret(5) / atr(14)", "sign(ret(6)) * (atr(5) / atr(50))", "ret(5) - lag(ret(5), 5)", "(pos(20) > 0.5) - (pos(20) < -0.5)", "-tri() + hour() * 0.01",
)


def test_no_expression_reads_a_later_bar():
    frame = _bars()
    for text in EVERYTHING:
        whole = evaluate(text, frame)
        assert np.isfinite(whole[-200:]).all(), text
        for cut in (301, 640, 899):
            assert np.array_equal(evaluate(text, frame.iloc[:cut].reset_index(drop=True)), whole[:cut], equal_nan=True), (text, cut)
        # Changing every later bar changes nothing earlier, in the value or in the signal taken from it.
        later = frame.copy()
        for column in ("bid_o", "bid_c", "bid_h", "bid_l", "ask_c", "gu_mid", "eg_mid", "triangle_residual"):
            later.loc[700:, column] = later.loc[700:, column] * 1.01
        assert np.array_equal(evaluate(text, later)[:700], whole[:700], equal_nan=True), text
        assert np.array_equal(signal(text, 10, 1, later)[:700], signal(text, 10, 1, frame)[:700]), text


def test_known_values_and_the_signal():
    frame = pd.DataFrame({
        "close_time": pd.date_range("2021-03-01 01:00", periods=6, freq="h", tz="UTC"),
        "bid_o": [1.2000, 1.2000, 1.2010, 1.2030, 1.2020, 1.2020], "bid_c": [1.2000, 1.2010, 1.2030, 1.2020, 1.2020, 1.2050],
        "bid_h": [1.2005, 1.2015, 1.2035, 1.2032, 1.2025, 1.2055], "bid_l": [1.1995, 1.1998, 1.2008, 1.2015, 1.2012, 1.2018], "ask_c": [1.2002, 1.2012, 1.2032, 1.2022, 1.2022, 1.2052],
    })
    assert np.allclose(evaluate("ret(1)", frame)[1:], [10, 20, -10, 0, 30]) and np.isnan(evaluate("ret(1)", frame)[0])
    assert np.allclose(evaluate("ret(2)", frame)[2:], [30, 10, -10, 30])
    assert np.allclose(evaluate("spread()", frame), 2.0) and np.allclose(evaluate("rng()", frame), [10, 17, 27, 17, 13, 37])
    assert np.allclose(evaluate("hour()", frame), [0, 1, 2, 3, 4, 5])          # a bar that closes at 01:00 belongs to the 00:00 hour
    assert np.allclose(evaluate("body()", frame)[1:3], [10 / 17, 20 / 27])
    assert np.allclose(evaluate("lag(ret(1), 1)", frame)[2:], [10, 20, -10, 0])
    assert np.allclose(evaluate("(ret(1) > 5) - (ret(1) < -5)", frame)[1:], [1, 1, -1, 0, 1])
    assert np.allclose(evaluate("ret(1) / (ret(1) - ret(1))", frame)[1:], np.nan, equal_nan=True)   # division by zero is no value, not an error
    # The signal: the value's distance from its own recent mean, in its own standard deviations.
    values = np.concatenate([np.zeros(150), [5.0, -5.0, 0.2]])
    score = standardized(values)
    assert score[150] > 2 and score[151] < -2 and abs(score[152]) < 1 and np.isnan(score[:99]).all()
    wide = _bars()
    with_it, against = signal("ret(5)", 10, 1, wide), signal("ret(5)", 10, 0, wide)
    assert set(np.unique(with_it)) == {-1, 0, 1} and np.array_equal(with_it, -against)
    assert np.count_nonzero(signal("ret(5)", 20, 1, wide)) < np.count_nonzero(with_it)
    assert not signal("gret(5)", 10, 1, wide.drop(columns=["gu_mid"])).any()                   # no pound candles, no signal


def test_a_registered_expression_is_a_signal_family_only_the_engine_proposes(tmp_path):
    registry = ExpressionRegistry(tmp_path / "expressions.jsonl")
    key, text = registry.register("ret( 5 ) / atr(14)")
    assert registry.register("(ret(5) / atr(14))") == (key, text) and len(registry) == 1
    assert ExpressionRegistry(tmp_path / "expressions.jsonl").lookup(key) == "(ret(5) / atr(14))"     # it survives a restart
    assert len((tmp_path / "expressions.jsonl").read_text(encoding="utf-8").splitlines()) == 1
    expressions.use_registry(tmp_path / "expressions.jsonl")
    frame = _bars()
    assert np.array_equal(signal_directions("expr", {"id": key, "k": 10, "follow": 1}, frame), signal(text, 10, 1, frame))
    assert not signal_directions("expr", {"id": key + 1, "k": 10, "follow": 1}, frame).any()        # an id nobody registered gives no signal
    candidate = make_candidate("expr", "H1", {"id": key, "k": 15, "follow": 0}, None, stop_pips=45, reward_risk="3.0", hold=240)
    assert candidate["family"] == "expr" and candidate["params"] == {"id": key, "k": 15, "follow": 0}
    assert set(EXPRESSION_FAMILIES) == {"expr", "pred"} and "expr" in ALL_FAMILIES and "pred" in ALL_FAMILIES
    # The stopped form-filling loop cannot propose either.
    assert "expr" not in autoscreen.BLOCKS and "pred" not in autoscreen.BLOCKS and not any("'expr'" in focus or "'pred'" in focus for focus in autoscreen.FOCI)
    reply = json.dumps({"name": "use_an_expression", "reason": "Trade a registered expression through the old form.", "variants": [
        {"family": "expr", "timeframe": "H1", "params": {"id": key, "k": 10, "follow": 1}, "calendar": {}, "direction": "both", "stop_pips": 45, "reward_risk": "3.0", "hold": 240}]})
    assert autoscreen.parse_idea(reply) is None


def test_the_grids_reach_ten_days_and_keep_every_earlier_value():
    assert STOP_PIPS[:10] == (5, 8, 10, 15, 20, 30, 45, 60, 90, 120) and STOP_PIPS[10:] == (180, 240, 360)
    assert HOLD_MINUTES[:9] == (30, 60, 120, 240, 480, 960, 1440, 2880, 5760) and HOLD_MINUTES[9:] == (7200, 14400)
    assert TAIL_DAYS * 1440 > max(HOLD_MINUTES) + 4 * 1440                       # the longest hold, two weekends, still inside the tape
    assert set(STOPS_BY_HOLD) == set(HOLD_MINUTES) and all(wide in STOP_PIPS and tight in STOP_PIPS and wide > tight for wide, tight in STOPS_BY_HOLD.values())
    for timeframe, holds in sources.HOLDS.items():
        minutes = {"M15": 15, "M30": 30, "H1": 60, "H4": 240, "D": 1440}[timeframe]
        assert all(hold in HOLD_MINUTES and hold >= minutes for hold in holds), timeframe
    assert make_candidate("clock", "H1", {"hour": 8, "side": 1}, None, stop_pips=360, reward_risk="3.0", hold=14400)["hold"] == 14400


# ----- relationship tests -----------------------------------------------------


def _ramp(tmp_path, financing: bool = True):
    """Forty M5 bars from 21:00 UTC on Tuesday 2 March 2021. The mid rises one pip a bar and the spread is one pip."""
    opens = pd.date_range("2021-03-02 21:00", periods=40, freq="5min", tz="UTC")
    mid = 1.2000 + 0.0001 * np.arange(40)
    frame = pd.DataFrame({"open_time": opens, "bid_o": mid - 0.00005, "ask_o": mid + 0.00005})
    schedule = make_schedule(tmp_path, date(2021, 2, 20), date(2021, 3, 20), lambda day: ("-3.6500", "-0.7300")) if financing else None
    stamps = opens.to_numpy(dtype="datetime64[ns]").astype(np.int64)
    return build_move_tape(frame, schedule), stamps


def test_a_relationship_test_measures_the_move_and_its_cost_by_hand(tmp_path):
    tape, stamps = _ramp(tmp_path)
    period = [("p", int(stamps[0]), int(stamps[-1]))]
    directions = np.zeros(40, dtype=int)
    directions[[2, 3, 6]] = 1          # the second comes while the first is still held and is skipped
    directions[20] = -1
    result = relationship_test(directions, stamps, tape, 10, period)
    pooled = result["pooled"]
    # Three signals are taken. Each buy gains two pips in ten minutes and the sell loses two. Spread one pip, slippage 0.2.
    assert pooled["events"] == 3 and pooled["longs"] == 2 and pooled["shorts"] == 1
    assert pooled["gross_pips"] == pytest.approx((2 + 2 - 2) / 3) and pooled["cost_pips"] == pytest.approx(1.2) and pooled["financing_pips"] == 0
    assert pooled["net_pips"] == pytest.approx(2 / 3 - 1.2) and pooled["share_right"] == pytest.approx(2 / 3)

    # A position held across the 22:00 UTC rollover (17:00 New York) pays that date's rate for its side: 3.65% a year on a
    # long is 0.01% of the price a day, 1.2011 pips at 1.2011; the short's 0.73% is a fifth of that.
    across = np.zeros(40, dtype=int)
    across[11] = 1                      # decided 21:55, held to 22:05
    long_side = relationship_test(across, stamps, tape, 10, period)["pooled"]
    assert long_side["financing_pips"] == pytest.approx(1.2011, abs=1e-6) and long_side["cost_pips"] == pytest.approx(1.2 + 1.2011, abs=1e-6)
    short_side = relationship_test(-across, stamps, tape, 10, period)["pooled"]
    assert short_side["financing_pips"] == pytest.approx(1.2011 / 5, abs=1e-6) and short_side["gross_pips"] == pytest.approx(-2.0)
    # Entered exactly at the rollover: not charged, as in the simulator (a rollover counts when it is after the entry).
    at_roll = np.zeros(40, dtype=int)
    at_roll[12] = 1
    assert relationship_test(at_roll, stamps, tape, 10, period)["pooled"]["financing_pips"] == 0
    # Without a schedule there is no financing in the estimate; a signal outside every period, or too late to exit, is not used.
    plain, _ = _ramp(tmp_path, financing=False)
    assert relationship_test(across, stamps, plain, 10, period)["pooled"]["cost_pips"] == pytest.approx(1.2)
    late = np.zeros(40, dtype=int)
    late[[1, 39]] = 1
    by_period = relationship_test(late, stamps, tape, 10, [("early", int(stamps[0]), int(stamps[5])), ("rest", int(stamps[6]), int(stamps[-1]))])
    assert by_period["periods"]["early"]["events"] == 1 and by_period["periods"]["rest"]["events"] == 0 and by_period["pooled"]["events"] == 1


def _result(per_period, cost=1.0, t_gross=3.0, t_net=3.0, events=200):
    periods = {f"p{index}": {"events": events, "gross_pips": gross, "cost_pips": cost, "net_pips": gross - cost} for index, gross in enumerate(per_period)}
    mean = sum(per_period) / len(per_period)
    return {"pooled": {"events": events * len(per_period), "gross_pips": mean, "cost_pips": cost, "net_pips": mean - cost, "gross_t": t_gross, "net_t": t_net}, "periods": periods}


def test_a_strategy_is_built_only_where_the_relationship_justifies_one():
    assert verdict(_result([3.0, 2.5, 4.0]))["promote"] is True and verdict(_result([3.0, 2.5, 4.0]))["status"] == "promoted"
    # Positive after costs everywhere, but it cannot be told from zero.
    weak = verdict(_result([1.5, 1.2, 1.4], t_net=1.4))
    assert (weak["promote"], weak["status"]) == (False, "too_uncertain")
    # One period negative after costs.
    assert verdict(_result([3.0, 0.5, 4.0]))["promote"] is False
    # A consistent move that is smaller than its cost.
    costly = verdict(_result([0.6, 0.5, 0.7], t_gross=4.0, t_net=-3.0))
    assert (costly["promote"], costly["reverse"], costly["status"]) == (False, False, "weaker_than_costs")
    # The sign differs between periods; nothing at all; too few signals.
    assert verdict(_result([0.6, -0.5, 0.7], t_gross=0.5, t_net=-2.0))["status"] == "unstable"
    assert verdict(_result([0.1, 0.05, 0.1], t_gross=0.6, t_net=-5.0))["status"] == "no_information"
    assert verdict(_result([3.0, 2.5, 4.0], events=MIN_EVENTS_PER_PERIOD - 1))["status"] == "too_little_data"
    # The move is the other way in every period and larger than the costs: the opposite claim may be opened, as a new experiment.
    wrong = verdict(_result([-3.0, -2.5, -4.0], t_gross=-4.0, t_net=-6.0))
    assert (wrong["promote"], wrong["reverse"], wrong["status"]) == (False, True, "opposite_sign")
    almost = verdict(_result([-3.0, -0.5, -4.0], t_gross=-4.0, t_net=-6.0))                      # not larger than the cost in the middle period
    assert (almost["reverse"], almost["status"]) == (False, "wrong_way")


# ----- research memory --------------------------------------------------------


def test_memory_keeps_every_hypothesis_and_survives_a_restart(tmp_path):
    memory = Memory(tmp_path)
    claim = {"kind": "expression", "expression": "ret(5)", "timeframe": "H1", "hold": 240, "k": 10, "follow": 1}
    first = memory.add_hypothesis(source="catalog", statement="Momentum over five hours.", rationale="Slow absorption of news.", definition=claim, category="intraday",
                                  skeleton="ret(#)|H1", timeframe="H1", hold_minutes=240)
    assert first == "H-000001" and memory.knows(claim) and not memory.knows({**claim, "follow": 0})
    with pytest.raises(KeyError):
        memory.add_hypothesis(source="model", statement="The same claim again.", rationale="No reason.", definition=dict(reversed(list(claim.items()))))
    second = memory.add_hypothesis(source="model", statement="Momentum over six hours.", rationale="As before.", definition={**claim, "expression": "ret(6)"},
                                   skeleton="ret(#)|H1", parent=first, relation="parameter_variation")
    memory.add_finding(first, "relationship", {"pooled": {"events": 500, "net_pips": -1.1}}, experiment_id="abc")
    memory.set_status(first, "weaker_than_costs", {"events": 500, "net_pips": -1.1, "net_t": -3.0})
    memory.close()

    again = Memory(tmp_path)
    row = again.get(first)
    assert row["status"] == "weaker_than_costs" and row["failure_kind"] == "excessive execution costs" and row["summary"]["net_pips"] == -1.1 and row["definition"] == claim
    assert [item["id"] for item in again.with_skeleton("ret(#)|H1")] == [first, second] and again.get(second)["parent"] == first
    assert again.findings(first)[0]["experiment_id"] == "abc" and again.counts() == {"weaker_than_costs": 1, "proposed": 1}
    assert again.find(definition_key(claim))["id"] == first and again.get("H-999999") is None
    # Every write is also a line in a plain file, and nothing is ever taken out.
    events = [json.loads(line)["event"] for line in (tmp_path / "memory.jsonl").read_text(encoding="utf-8").splitlines()]
    assert events == ["hypothesis", "hypothesis", "finding", "status"]
    assert not any(name.startswith(("delete", "remove", "drop", "clear", "reset")) for name in dir(Memory))

    # Ideas screened before memory existed are entered once each from the loop's indexes; the indexes stay.
    screen = tmp_path / "screen"
    screen.mkdir()
    lines = [{"utc": "t1", "seq": 0, "origin": "backlog", "instrument": "EUR_USD", "name": "month_end_flow", "reason": "Month-end hedging.", "families": ["clock+turn_of_month"], "variants": 24, "best_t": 3.05, "best_r": 0.02, "passed": 0},
             {"utc": "t2", "seq": 1, "origin": "model", "instrument": "GBP_USD", "name": "london_pullback", "reason": "A pullback.", "families": ["hours+ma_trend"], "variants": 3, "best_t": -2.0, "best_r": None, "passed": 0}]
    (screen / "auto_index.jsonl").write_text("".join(json.dumps(line) + "\n" for line in lines), encoding="utf-8")
    assert import_idea_reports(again, screen) == 2 and import_idea_reports(again, screen) == 0
    assert again.counts()["legacy"] == 2 and len(again.hypotheses()) == 2 and len(again.hypotheses(exclude_legacy=False)) == 4
    legacy = [row for row in again.hypotheses(exclude_legacy=False) if row["status"] == "legacy"][0]
    assert legacy["statement"] == "month_end_flow" and legacy["summary"]["best_t"] == 3.05 and legacy["summary"]["cost_model"] == "e4de7bde797ec698"


# ----- where hypotheses come from ---------------------------------------------


def test_the_catalog_the_sampler_and_the_models_reply():
    entries = sources.catalog()
    claims = [json.dumps(sources.definition(entry), sort_keys=True) for entry in entries]
    assert len(entries) >= 60 and len(set(claims)) == len(claims)
    assert {sources.category(entry["hold"]) for entry in entries} == {"intraday", "short_swing", "swing", "extended_swing"}
    assert all(entry["hold"] in sources.HOLDS[entry["timeframe"]] and entry["source"] == "catalog" and len(entry["rationale"]) > 40 for entry in entries)
    assert sum(1 for entry in entries if entry["hold"] >= 1440) > len(entries) / 3                      # most of the catalog is not intraday
    assert [sources.category(hold) for hold in (480, 960, 2880, 5760, 7200, 14400)] == ["intraday", "short_swing", "short_swing", "swing", "swing", "extended_swing"]
    assert sources.sampled(5) == sources.sampled(5) and sources.sampled(5)["source"] == "sampler"
    assert len({json.dumps(sources.definition(sources.sampled(seed)), sort_keys=True) for seed in range(200)}) > 120

    good = {"statement": "After the euro outruns the pound over a day it keeps rising.", "rationale": "Currency-specific news is absorbed slowly by real-money accounts.",
            "expression": "ret(24)-gret(24)", "timeframe": "H1", "hold": 1440, "direction": "follow", "k": 15}
    parsed = sources.parse_reply(json.dumps(good))
    assert parsed == {"source": "model", "statement": good["statement"], "rationale": good["rationale"], "expression": "(ret(24) - gret(24))", "timeframe": "H1", "hold": 1440, "k": 15, "follow": 1}
    assert sources.parse_reply(json.dumps({**good, "direction": "fade"}))["follow"] == 0
    bad = [
        "not json", json.dumps([good]), json.dumps({**good, "expression": "__import__('os').system('dir')"}), json.dumps({**good, "expression": "close[1] - close[0]"}),
        json.dumps({**good, "timeframe": "M1"}), json.dumps({**good, "timeframe": "M5"}), json.dumps({**good, "hold": 60}), json.dumps({**good, "hold": 1500}),
        json.dumps({**good, "direction": "long"}), json.dumps({**good, "k": 12}), json.dumps({**good, "code": "print(1)"}), json.dumps({**good, "rationale": "x"}),
        json.dumps({**good, "statement": "It worked on the validation years."}), json.dumps({**good, "rationale": "Fetch http://example.com for the answer first."}),
        json.dumps({**good, "expression": 5}), json.dumps({key: value for key, value in good.items() if key != "direction"}),
    ]
    assert all(sources.parse_reply(reply) is None for reply in bad)
    text = sources.prompt({"hypotheses_tested": 12, "everything_tried_so_far": "2,024", "already_tested": ["(ret(5)) | H1 | 240 | follow"]})
    assert "ret(n)" in text and "zs(x, n)" in text and '"H4"' in text and "2,024" in text and "(ret(5)) | H1 | 240 | follow" in text
    with pytest.raises(ValueError):
        sources.prompt({"note": "the validation score was good"})
    with pytest.raises(ValueError):
        sources.ollama_transport(url="http://example.com:11434/api/generate")


# ----- the loop ---------------------------------------------------------------


def _periods():
    return tuple(Fold(f"s{year}", _dt(year, 1, 31, 23, 59, 59), _dt(year, 2, 1), _dt(year, 3, 28, 23, 59, 59)) for year in (2019, 2020, 2021))


@pytest.fixture(scope="module")
def rising():
    """A market that drifts up, three periods. An afternoon buy makes money in it; an afternoon sell loses."""
    chunks = [_tape(60 + index, 85 * 288, _dt(year, 1, 10), drift=1) for index, year in enumerate((2019, 2020, 2021))]
    m5 = pd.concat(chunks, ignore_index=True)
    context = DiscoveryContext({"M5": m5, "H1": _hourly(m5)}, m5, m1=_m1_of(m5), folds=_periods())
    return context, build_move_tape(m5, None)


EVENING = "max(hour() - 18, 0)"   # zero until the evening, so it only ever signals one way: late in the day


def _afternoon(follow: int, source: str = "catalog", hold: int = 240) -> dict:
    side = "Buy" if follow else "Sell"
    return sources.make(source, f"{side} in the last hours of the day in the test market.", "The test market drifts up, so a buy is right and a sell is wrong.", EVENING, "H1", hold, follow, 10)


def test_one_hypothesis_goes_from_claim_to_relationship_to_strategy_and_is_counted(rising, tmp_path):
    context, tape = rising
    engine = Engine(context, tape, screen_dir=tmp_path / "screen", memory_dir=tmp_path / "memory", out_dir=tmp_path / "engine", say=lambda line: None)
    done = engine.investigate(_afternoon(1))
    identity = done["id"]
    assert done["verdict"]["promote"] and done["result"]["pooled"]["net_pips"] > 5 and all(part["net_pips"] > 0 for part in done["result"]["periods"].values())
    # One relationship test and two strategy variants: three tries, each counted where N is counted.
    assert research_count(tmp_path / "screen") == 3
    experiments = [json.loads(line) for line in (tmp_path / "screen" / EXPERIMENT_LOG).read_text(encoding="utf-8").splitlines()]
    assert len(experiments) == 1 and experiments[0]["kind"] == "relationship_test" and experiments[0]["hypothesis"] == identity and experiments[0]["engine"] == "mathematical"
    assert experiments[0]["definition"] == {"kind": "expression", "pair": "EUR_USD", "expression": "max((hour() - 18), 0)", "timeframe": "H1", "hold": 240, "k": 10, "follow": 1}
    assert done["result"]["pooled"]["shorts"] == 0 and done["result"]["pooled"]["longs"] == done["result"]["pooled"]["events"] > 150
    assert len((tmp_path / "screen" / SCREEN_LOG).read_text(encoding="utf-8").splitlines()) == 2
    # The strategy went through the idea screen, which is the simulator: real trades, the stop and target of the written table.
    rows = done["screen"]["rows"]
    assert [(row["stop_pips"], row["reward_risk"], row["hold"]) for row in rows] in ([(45, "3.0", 240), (20, "2.0", 240)], [(20, "2.0", 240), (45, "3.0", 240)])
    assert all(row["closed_trades"] > 100 and row["per_trade_r"] > 0 for row in rows) and done["screen"]["passed"] >= 1
    row = engine.memory.get(identity)
    assert row["status"] == "passed_screen" and row["failure_kind"] is None and row["category"] == "intraday" and row["relation"] == "new" and row["skeleton"] == "max((hour() - #), #)|H1"
    assert [finding["stage"] for finding in engine.memory.findings(identity)] == ["relationship", "screen", "screen"]
    assert engine.memory.findings(identity)[1]["cost_model"] == context.cost_model
    assert (tmp_path / "screen" / f"engine_{identity.replace('-', '').lower()}.json").exists()           # a pass stays where the book looks

    # The same claim again is not tested again and not counted again.
    assert engine.investigate(_afternoon(1)) is None and engine.counts["skipped_known"] == 1 and research_count(tmp_path / "screen") == 3

    # The wrong side. The data moves against it in every period, so the opposite claim is opened as a new hypothesis,
    # tested and counted as its own experiment, and only that one is built into a strategy.
    wrong = engine.investigate(_afternoon(0, hold=480))
    opened = engine.memory.get(wrong["id"])
    assert wrong["hypothesis"]["source"] == "reversal" and wrong["hypothesis"]["follow"] == 1 and opened["relation"] == "reversal" and wrong["verdict"]["promote"]
    claimed = engine.memory.get(opened["parent"])
    assert claimed["status"] == "opposite_sign" and claimed["definition"]["follow"] == 0 and claimed["summary"]["net_pips"] < 0 and claimed["relation"] == "parameter_variation"
    assert research_count(tmp_path / "screen") == 3 + 2 + 2 and engine.counts["reversal"] == 1

    engine.write_report(3)
    report = (tmp_path / "engine" / "REPORT.md").read_text(encoding="utf-8")
    assert "Everything tried so far (N): **7**" in report and "`max((hour() - 18), 0)`" in report and "**PASSED**" in report and "## By horizon" in report
    status = json.loads((tmp_path / "engine" / "status.json").read_text(encoding="utf-8"))
    assert status["everything_tried_N"] == 7 and status["by_status"]["opposite_sign"] == 1 and status["cost_model"] == context.cost_model
    engine.memory.close()


def test_a_relationship_that_does_not_pay_is_recorded_and_no_strategy_is_built(rising, tmp_path):
    context, tape = rising
    engine = Engine(context, tape, screen_dir=tmp_path / "screen", memory_dir=tmp_path / "memory", out_dir=tmp_path / "engine", say=lambda line: None)
    # One-bar reversal in a market that only drifts: nothing consistent after costs.
    done = engine.investigate(sources.make("catalog", "Fade the last bar's move.", "A fast move overshoots and part of it is given back afterwards.", "ret(1)", "H1", 240, 0, 20))
    assert done["verdict"]["promote"] is False and "screen" not in done
    assert research_count(tmp_path / "screen") == 1 and not (tmp_path / "screen" / SCREEN_LOG).exists()      # the test is counted; no variant was built
    row = engine.memory.get(done["id"])
    assert row["status"] == done["verdict"]["status"] and row["status"] not in ("promoted", "passed_screen") and row["failure_kind"]
    # More numbers on a shape that keeps failing are refused after a few, without being run or counted.
    monkey = {"count": 0}
    for n in range(2, 12):
        if engine.investigate(sources.make("sampler", f"Fade the move of the last {n} bars.", "A fast move overshoots and part of it is given back afterwards.", f"ret({n})", "H1", 240, 0, 20)) is not None:
            monkey["count"] += 1
    assert monkey["count"] == engine_module.MAX_VARIATIONS - 1 and engine.counts["skipped_variation"] == 10 - monkey["count"]
    assert engine.memory.get("H-000002")["relation"] == "parameter_variation" and engine.memory.get("H-000002")["parent"] == "H-000001"
    with pytest.raises(KeyError):
        engine.test(sources.make("catalog", "A daily idea in a context with no daily bars.", "There are no daily bars here, so it cannot be tested.", "ret(5)", "D", 1440, 1))
    engine.memory.close()


def test_the_loop_takes_the_catalog_the_model_and_the_sampler_and_stops_on_the_file(rising, tmp_path, monkeypatch):
    context, tape = rising
    monkeypatch.setattr(sources, "catalog", lambda: [_afternoon(1), _afternoon(1, hold=480), _afternoon(0, hold=960)])
    monkeypatch.setattr(sources, "sampled", lambda seed: sources.make("sampler", f"Sampled claim number {seed}.", "A sampled claim, for the test of the loop.", f"ret({1 + seed % 40})", "H1", 240, seed % 2, 20))
    prompts = []
    replies = iter([
        json.dumps({"statement": "Buy when the bar closes near its high in the test market.", "rationale": "Closes near the high show buyers in control of the bar.", "expression": "body()", "timeframe": "H1", "hold": 240, "direction": "follow", "k": 10}),
        "I think you should buy.",
        json.dumps({"statement": "Trade a five minute idea.", "rationale": "The model asks for a timeframe it may not use.", "expression": "ret(3)", "timeframe": "M5", "hold": 60, "direction": "follow", "k": 10}),
    ])

    def transport(text, seed):
        prompts.append(text)
        return next(replies)

    said = []
    kwargs = dict(screen_dir=tmp_path / "screen", memory_dir=tmp_path / "memory", out_dir=tmp_path / "engine", context=context, tape=tape, pace=0.0, import_legacy=False, say=said.append)
    summary = run_engine(None, max_turns=6, transport=transport, **kwargs)
    assert summary["stopped"] == "max_turns" and summary["turns"] == 6
    # Turns 0 and 1 are the catalog's, turn 2 the model's (a usable reply), turn 3 the catalog's last entry. Then the model
    # is asked every turn but one in four; its two unusable replies fall to the sampler.
    assert summary["this_run"]["catalog"] == 3 and summary["this_run"]["model"] == 1 and summary["this_run"]["model_unusable"] == 2 and summary["this_run"]["sampler"] >= 1
    assert len(prompts) == 3 and "strongest_after_costs" in prompts[0] and "max((hour() - 18), 0)" in prompts[0] and "already_tested" in prompts[0]
    memory = Memory(tmp_path / "memory")
    by_source = {}
    for row in memory.hypotheses():
        by_source[row["source"]] = by_source.get(row["source"], 0) + 1
    # The catalog's third entry sells into the rising market: its opposite is opened as a hypothesis of its own.
    assert by_source["catalog"] == 3 and by_source["model"] == 1 and by_source.get("reversal", 0) >= 1
    sold = [row for row in memory.hypotheses() if row["source"] == "catalog" and row["definition"]["follow"] == 0][0]
    assert sold["status"] == "opposite_sign" and any(row["parent"] == sold["id"] and row["relation"] == "reversal" for row in memory.hypotheses())
    assert summary["everything_tried_N"] == research_count(tmp_path / "screen") >= len(memory.hypotheses())
    memory.close()
    assert any("PROMOTED" in line for line in said) and (tmp_path / "engine" / "REPORT.md").exists()

    # A second run finds the catalog already in memory, and the stop file ends it before it does anything.
    (tmp_path / "engine" / "STOP").write_text("", encoding="utf-8")
    before = research_count(tmp_path / "screen")
    again = run_engine(None, max_turns=50, transport=None, **kwargs)
    assert again["stopped"] == "stop_file" and again["turns"] == 0 and research_count(tmp_path / "screen") == before
    assert "Stopped: stop_file" in (tmp_path / "engine" / "REPORT.md").read_text(encoding="utf-8")

    # With the model down the loop goes on with the sampler.
    (tmp_path / "engine" / "STOP").unlink()

    def down(text, seed):
        raise ConnectionError("no model")

    offline = run_engine(None, max_turns=4, transport=down, **kwargs)
    assert offline["stopped"] == "max_turns" and offline["this_run"]["model"] == 0 and offline["this_run"]["sampler"] + offline["this_run"]["skipped_known"] + offline["this_run"]["skipped_variation"] == 4
    assert any("model unavailable" in line for line in said)


# ----- the first machine learning branch (V2.0.17) ----------------------------


def test_labels_are_mid_moves_that_end_when_the_hold_ends(tmp_path):
    from atlas.research_engine import learning

    tape, stamps = _ramp(tmp_path, financing=False)
    # Hourly-looking bars that close on the M5 opens of the ramp, so the arithmetic can be done by hand.
    closes = pd.to_datetime(stamps[[2, 10, 30, 39]], utc=True)
    frame = pd.DataFrame({"close_time": closes, "bid_o": 1.2, "bid_c": 1.2, "bid_h": 1.2010, "bid_l": 1.2000})
    labels = learning.move_labels(frame, tape, 10)
    # The mid rises one pip a bar: two pips in ten minutes. atr(14) needs 14 bars, so there is no scale and no label here.
    assert np.isnan(labels["target"]).all() and labels["label_end_ns"].tolist() == [int(stamps[4]), int(stamps[12]), int(stamps[32]), -1]
    long_frame = pd.DataFrame({"close_time": pd.to_datetime(stamps[:30], utc=True), "bid_o": 1.2, "bid_c": 1.2, "bid_h": 1.2010, "bid_l": 1.2000})
    scaled = learning.move_labels(long_frame, tape, 10)["target"]
    assert np.isnan(scaled[:13]).all() and np.allclose(scaled[13:], 2.0 / 10.0)        # two pips against a ten pip range
    # The feature set is fixed, canonical, and the model's identity changes with anything that defines it.
    assert len(learning.FEATURE_SET) == len(set(learning.FEATURE_SET)) == 25 and all(normalize(text) == text for text in learning.FEATURE_SET)
    one = learning.model_definition("ridge", "H4", 1440, _periods())
    assert learning.model_id(one) == learning.model_id(learning.model_definition("ridge", "H4", 1440, _periods())) < 2**40
    assert len({learning.model_id(learning.model_definition(kind, timeframe, hold, _periods())) for kind in learning.MODELS for timeframe, hold in learning.PLAN}) == 2 * len(learning.PLAN)
    assert all(hold in sources.HOLDS[timeframe] for timeframe, hold in learning.PLAN)
    with pytest.raises(ValueError):
        learning.model_definition("transformer", "H4", 1440, _periods())
    # The limits on outliers are part of what a model is: the first models, trained without them, are different models.
    assert one["limits"] == {"percent": 1.0, "of": "the training rows of each step", "applied_to": ["label", "features"]}


def test_limits_come_from_the_training_rows_and_ranks_ignore_one_enormous_pair():
    from atlas.research_engine import learning

    rng = np.random.default_rng(5)
    values = rng.normal(size=(4000, 3))
    values[10, 0] = 5000.0          # among the training rows
    values[3900, 1] = -8000.0       # after them
    values[20, 2] = np.inf
    rows = np.zeros(4000, dtype=bool)
    rows[:3000] = True
    held, (low, high) = learning._limited(values, rows)
    # The limits are the 1st and 99th percentile of the training rows; a row after them does not move them.
    assert np.allclose([low[1], high[1]], np.percentile(values[:3000, 1], [1, 99]))
    assert held[10, 0] == high[0] < 4 and held[3900, 1] == low[1] > -4 and np.isnan(held[20, 2])
    inside = (values > low) & (values < high)
    assert np.array_equal(held[inside], values[inside])
    # A feature with no value in the training rows has no limit.
    late = np.full((4000, 1), np.nan)
    late[3500:] = 7.0
    assert learning._limited(late, rows)[0][3600, 0] == 7.0
    # One label, as a model's target is.
    one, (bottom, top) = learning._limited(values[:, 0], rows)
    assert one.shape == (4000,) and one[10] == top == high[0] and bottom == low[0]

    # Two unrelated series with one enormous pair: a plain correlation says they agree, ranks say they do not.
    first, second = rng.normal(size=5000), rng.normal(size=5000)
    first[0] = second[0] = 1e4
    assert np.corrcoef(first, second)[0, 1] > 0.9 and abs(learning._information(first, second)) < 0.05
    assert learning._information(first, 2 * first + 1) == pytest.approx(1.0) and learning._information(first[:50], second[:50]) is None


def test_one_bar_with_almost_no_range_does_not_decide_a_model():
    from atlas.ml_research import predictor
    from atlas.research_engine import learning

    rng = np.random.default_rng(11)
    count = 24 * 900
    closes = pd.date_range("2017-01-01", periods=count, freq="h", tz="UTC")
    decision = closes.to_numpy(dtype="datetime64[ns]").astype(np.int64)
    f0, f1 = rng.normal(size=count), rng.normal(size=count)
    target = 0.5 * f0 + rng.normal(size=count)
    # One training bar whose range was almost nothing: its label and one of its features are a million times the usual size.
    target[500], f1[500], f0[500] = 1e6, 1e6, 0.0
    features = pd.DataFrame({"close_time": closes, "f0": f0.astype(np.float32), "f1": f1.astype(np.float32)})
    labels = {"target": target, "label_end_ns": decision + 3600 * 10**9, "decision_ns": decision}
    fold = Fold("s0", _dt(2018, 12, 31, 23, 59, 59), _dt(2019, 1, 1), _dt(2019, 6, 1))
    scaled, steps = learning.walk_forward("ridge", features, labels, (fold,), train_start=_dt(2017, 1, 1))
    predicted = np.isfinite(scaled)
    assert predicted.sum() > 3000 and decision[predicted].min() >= ns(fold.test_start) and decision[predicted].max() <= ns(fold.test_end)
    # The model follows what holds on every row (f0), not what held on one (f1).
    assert np.corrcoef(scaled[predicted], f0[predicted])[0, 1] > 0.99 and abs(np.corrcoef(scaled[predicted], f1[predicted])[0, 1]) < 0.1
    assert steps[0]["information"] > 0.3 and -4 < steps[0]["label_limits"][0] < 0 < steps[0]["label_limits"][1] < 4
    # The same rows without the limits give a model of that one bar. This is the defect of the first models.
    fit, stop, predict = predictor.fold_rows(decision, labels["label_end_ns"], target, fold.train_end, fold.test_start, fold.test_end, _dt(2017, 1, 1))
    raw, _ = learning._ridge(features[["f0", "f1"]].to_numpy(dtype=np.float32), target, fit, stop, predict)
    assert np.corrcoef(raw, f1[predict])[0, 1] > 0.8
    with pytest.raises(ValueError):
        learning.walk_forward("transformer", features, labels, (fold,))


@pytest.fixture(scope="module")
def long_rising():
    """Two hundred days of a market that drifts up, as one tape, with three short test windows at its end."""
    m5 = _tape(91, 200 * 288, _dt(2019, 6, 1), drift=1)
    windows = [(_dt(2019, 10, 29), _dt(2019, 11, 13, 23, 59, 59)), (_dt(2019, 11, 14), _dt(2019, 11, 29, 23, 59, 59)), (_dt(2019, 11, 30), _dt(2019, 12, 15, 23, 59, 59))]
    folds = tuple(Fold(f"s{index}", start - timedelta(seconds=1), start, end) for index, (start, end) in enumerate(windows))
    hourly = _hourly(m5)
    context = DiscoveryContext({"M5": m5, "H1": hourly}, m5, m1=_m1_of(m5), folds=folds)
    return context, build_move_tape(m5, None), hourly


@pytest.mark.parametrize("kind", ["ridge", "xgboost"])
def test_a_model_is_trained_walk_forward_counted_and_judged_like_any_hypothesis(long_rising, tmp_path, monkeypatch, kind):
    from atlas.ml_research import predictor
    from atlas.research_engine import learning

    context, tape, hourly = long_rising
    monkeypatch.setattr(predictor, "EARLY_STOP_MONTHS", 1)      # the test has months of history, not years
    engine = Engine(context, tape, screen_dir=tmp_path / "screen", memory_dir=tmp_path / "memory", out_dir=tmp_path / "engine", say=lambda line: None)
    done = engine.learn(kind, "H1", 240, hourly, tape, device="cpu", train_start=_dt(2019, 6, 1))
    identity = done["id"]
    row = engine.memory.get(identity)
    assert row["source"] == f"ml_{kind}" and row["category"] == "intraday" and row["definition"]["model"] == kind and row["definition"]["features"] == list(learning.FEATURE_SET)

    # Out-of-sample only: a prediction exists for bars inside the three windows and for no bar before the first one.
    stamps, values = engine.predictions.load(done["expression_id"])
    first, last = ns(context.folds[0].test_start), ns(context.folds[-1].test_end)
    assert stamps.min() >= first and stamps.max() <= last and len(stamps) > 900 and np.isfinite(values).all()
    training = engine.memory.findings(identity)[0]["result"]["steps"]
    assert [step["period"] for step in training] == ["s0", "s1", "s2"] and all(step["fit_rows"] >= 1000 for step in training)
    # Every row a step was fitted on had ended before that step's window began.
    labels = learning.move_labels(hourly, tape, 240)
    for fold in context.folds:
        fit, stop, predict = predictor.fold_rows(labels["decision_ns"], labels["label_end_ns"], labels["target"], fold.train_end, fold.test_start, fold.test_end, _dt(2019, 6, 1))
        assert labels["label_end_ns"][fit | stop].max() <= ns(fold.train_end) < labels["decision_ns"][predict].min() and not (fit & predict).any() and not (stop & predict).any()

    # The market only rises, so the model predicts a rise and its signal is a buy. Judged as a relationship, then as a strategy.
    signal_now = signal_directions("pred", {"id": done["expression_id"], "k": 10, "follow": 1}, context.signals["H1"].frame)
    assert signal_now.max() == 1 and signal_now.min() == 0 and not signal_now[context.signals["H1"].stamp_ns < first].any()
    assert done["verdict"]["promote"] and done["result"]["pooled"]["shorts"] == 0 and done["result"]["pooled"]["net_pips"] > 5
    assert [(v["stop_pips"], v["reward_risk"]) for v in strategy_variants(done["hypothesis"], done["expression_id"])] == [(45, "3.0"), (20, "2.0")]
    assert all(row["closed_trades"] > 30 and row["per_trade_r"] > 0 for row in done["screen"]["rows"])
    # Four tries: training the model, testing its signal, and two strategy variants.
    assert research_count(tmp_path / "screen") == 4
    kinds = [json.loads(line)["kind"] for line in (tmp_path / "screen" / EXPERIMENT_LOG).read_text(encoding="utf-8").splitlines()]
    assert kinds == ["model_selection", "relationship_test"]
    assert [finding["stage"] for finding in engine.memory.findings(identity)] == ["training", "relationship", "screen", "screen"]
    # The same model again is not trained again and not counted again.
    assert engine.learn(kind, "H1", 240, hourly, tape, device="cpu", train_start=_dt(2019, 6, 1)) is None and research_count(tmp_path / "screen") == 4
    engine.write_report(1)
    report = (tmp_path / "engine" / "REPORT.md").read_text(encoding="utf-8")
    assert "## Machine learning" in report and f"| {kind} | H1 | 240 |" in report
    engine.memory.close()


def test_the_loop_trains_the_planned_models_after_the_catalog(long_rising, tmp_path, monkeypatch):
    from atlas.ml_research import predictor
    from atlas.research_engine import learning

    context, tape, hourly = long_rising
    monkeypatch.setattr(predictor, "EARLY_STOP_MONTHS", 1)
    monkeypatch.setattr(sources, "catalog", lambda: [])
    monkeypatch.setattr(learning, "PLAN", (("H1", 240), ("D", 7200)))        # the context has no daily bars: that part of the plan is left out
    monkeypatch.setattr(learning, "MODELS", ("ridge",))
    monkeypatch.setattr(sources, "sampled", lambda seed: sources.make("sampler", f"Sampled claim number {seed}.", "A sampled claim, for the test of the loop.", f"ret({1 + seed % 40})", "H1", 240, seed % 2, 20))
    asked = []

    def history(timeframe):
        asked.append(timeframe)
        return hourly, tape

    summary = run_engine(None, max_turns=3, transport=None, screen_dir=tmp_path / "screen", memory_dir=tmp_path / "memory", out_dir=tmp_path / "engine", context=context, tape=tape,
                         pace=0.0, import_legacy=False, history=history, device="cpu", train_start=_dt(2019, 6, 1), say=lambda line: None)
    assert asked == ["H1"] and summary["this_run"]["ml"] == 1 and summary["this_run"]["errors"] == 0 and summary["turns"] == 3
    assert summary["this_run"]["sampler"] + summary["this_run"]["skipped_known"] + summary["this_run"]["skipped_variation"] == 2


def test_strategy_variants_carry_the_hold_that_was_measured(tmp_path):
    key, _ = ExpressionRegistry(tmp_path / "e.jsonl").register("ret(20)")
    variants = strategy_variants(sources.make("catalog", "Momentum over twenty days.", "Positions are built slowly, so a trend persists for weeks.", "ret(20)", "D", 14400, 1), key)
    assert [(v["family"], v["timeframe"], v["stop_pips"], v["reward_risk"], v["hold"], v["params"]) for v in variants] == [
        ("expr", "D", 360, "3.0", 14400, {"id": key, "k": 10, "follow": 1}), ("expr", "D", 180, "2.0", 14400, {"id": key, "k": 10, "follow": 1})]
    assert len({v["candidate_hash"] for v in variants}) == 2
    assert _clock(8, 1)["candidate_hash"] == make_candidate("clock", "H1", {"hour": 8, "side": 1}, None, stop_pips=60, reward_risk="3.0", hold=240)["candidate_hash"]
