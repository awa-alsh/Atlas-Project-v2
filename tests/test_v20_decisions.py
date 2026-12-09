"""V2.0.20: the decision a script would make with a trained model. A refit every January, the forecast against the cost, liquid hours.

Synthetic rows and synthetic tapes only. Nothing here reads the data snapshot or the project's research folders.
"""

from __future__ import annotations

import json
from datetime import timedelta

import numpy as np
import pandas as pd
import pytest

from test_v15_book import _dt, _hourly, _m1_of, _tape

from atlas.atlas_core.accounting import EXPERIMENT_LOG, research_count
from atlas.atlas_core.splits import Fold
from atlas.atlas_core.timealign import ns
from atlas.local_research.dsl import signal_directions
from atlas.local_research.evaluate import DiscoveryContext
from atlas.local_research.screen import SCREEN_FOLDS
from atlas.ml_research import predictor
from atlas.research_engine import decisions, learning, trainer
from atlas.research_engine import hypotheses as sources
from atlas.research_engine.engine import STOPS_BY_HOLD, Engine, run_engine, strategy_variants
from atlas.research_engine.relationships import MIN_EVENTS_PER_PERIOD, SLIPPAGE_PIPS, build_move_tape

HOUR = 3600 * 10**9


# ----- what a decision model is ------------------------------------------------


def test_a_decision_model_is_the_model_of_v2_0_17_with_a_refit_every_january_and_a_written_rule(monkeypatch):
    refits = decisions.yearly_refits(SCREEN_FOLDS)
    assert [fold.fold_id for fold in refits] == [f"y{year}" for year in range(2011, 2024)]
    for fold in refits:
        year = int(fold.fold_id[1:])
        # Fitted on what had ended before 1 January, predicting that year and no other.
        assert (fold.train_end, fold.test_start, fold.test_end) == (_dt(year - 1, 12, 31, 23, 59, 59), _dt(year, 1, 1), _dt(year, 12, 31, 23, 59, 59))
    # Periods that are short windows are covered by the years they fall in, each once.
    windows = (Fold("a", _dt(2019, 10, 31, 23, 59, 59), _dt(2019, 11, 1), _dt(2019, 11, 30)), Fold("b", _dt(2020, 1, 31, 23, 59, 59), _dt(2020, 2, 1), _dt(2020, 2, 20)))
    assert [fold.fold_id for fold in decisions.yearly_refits(windows)] == ["y2019", "y2020"]

    one = decisions.definition("ridge", "H1", 480, SCREEN_FOLDS)
    model = learning.model_definition("ridge", "H1", 480, SCREEN_FOLDS)
    # The label, the features, the settings, the limits and the periods it is judged on are the model's of V2.0.17, unchanged.
    assert one["kind"] == decisions.KIND == "yearly_decision_model" and all(one[name] == value for name, value in model.items() if name != "kind")
    assert one["label"] == "mid move over the hold / atr(14)" and one["features"] == list(learning.FEATURE_SET) and one["settings"] == {"alpha": 100.0}
    assert len(one["refit"]["steps"]) == 13 and one["refit"]["steps"][0] == ["y2011", "2010-12-31T23:59:59+00:00", "2011-01-01T00:00:00+00:00", "2011-12-31T23:59:59+00:00"]
    assert one["cost"] == {"spread": "spread() of the bar", "slippage_pips": SLIPPAGE_PIPS} and SLIPPAGE_PIPS == 0.2
    assert one["decision_hours_utc"] == {"first_close": "06:00", "last_close": "12:59", "flat_before": "21:00"}
    assert "k = 10" in one["signal"] and "no score on any other bar" in one["score"]
    json.dumps(one)
    # It is a different model from the one of V2.0.17, from the other kind, and from itself judged on other periods.
    ids = {learning.model_id(definition) for definition in (one, model, decisions.definition("xgboost", "H1", 480, SCREEN_FOLDS), decisions.definition("ridge", "H1", 480, SCREEN_FOLDS[:2]))}
    assert len(ids) == 4 and learning.model_id(one) == learning.model_id(decisions.definition("ridge", "H1", 480, SCREEN_FOLDS)) < 2**40
    # One question, written down: hourly bars held eight hours.
    assert decisions.PLAN == (("H1", 480),) and all(hold in sources.HOLDS[timeframe] and hold in STOPS_BY_HOLD for timeframe, hold in decisions.PLAN)
    # A hold that would not be flat before the hour of the widest spread is not this claim; neither is a model that is not one of the two.
    with pytest.raises(ValueError):
        decisions.definition("ridge", "H1", 960, SCREEN_FOLDS)
    with pytest.raises(ValueError):
        decisions.definition("transformer", "H1", 480, SCREEN_FOLDS)
    # Other hours make another model: the rule is part of what is counted.
    monkeypatch.setattr(decisions, "LAST_HOUR", 11)
    assert learning.model_id(decisions.definition("ridge", "H1", 480, SCREEN_FOLDS)) not in ids
    # A bundle's numbers do not depend on this module, so adding it does not change what an earlier training run's code hash stands for.
    assert not any("decisions" in name for name in trainer._CODE)


# ----- a refit every year, and nothing from the year predicted -----------------


@pytest.fixture()
def rows():
    """Three years of hourly rows from 2017 in which the move is half of feature 0 plus noise. Feature 1 says nothing."""
    rng = np.random.default_rng(21)
    count = 24 * 1100
    closes = pd.date_range("2017-01-01 01:00", periods=count, freq="h", tz="UTC")
    decision = closes.to_numpy(dtype="datetime64[ns]").astype(np.int64)
    f0, f1 = rng.normal(size=count), rng.normal(size=count)
    target = 0.5 * f0 + rng.normal(size=count)
    features = pd.DataFrame({"close_time": closes, "f0": f0.astype(np.float32), "f1": f1.astype(np.float32)})
    labels = {"target": target, "label_end_ns": decision + HOUR, "decision_ns": decision}
    return features, labels, f0


def _year(decision: np.ndarray, year: int) -> np.ndarray:
    return (decision >= ns(_dt(year, 1, 1))) & (decision <= ns(_dt(year, 12, 31, 23, 59, 59)))


@pytest.mark.parametrize("kind", ["ridge", "xgboost"])
def test_each_year_is_forecast_by_a_model_fitted_before_it_began(rows, kind, monkeypatch):
    monkeypatch.setattr(predictor, "EARLY_STOP_MONTHS", 1)        # the rows start in 2017: one month of stopping rows, not twelve
    features, labels, f0 = rows
    decision = labels["decision_ns"]
    refits = decisions.yearly_refits((Fold("a", _dt(2017, 12, 31, 23, 59, 59), _dt(2018, 1, 1), _dt(2018, 12, 31, 23, 59, 59)), Fold("b", _dt(2018, 12, 31, 23, 59, 59), _dt(2019, 1, 1), _dt(2019, 12, 31, 23, 59, 59))))
    run = dict(device="cpu", train_start=_dt(2017, 1, 1))
    forecast, steps = decisions.forecast_walk(kind, features, labels, refits, **run)
    in_2018, in_2019 = _year(decision, 2018), _year(decision, 2019)
    # A forecast for every bar of the two years and for no other bar; two fits, the second on a year more.
    assert np.array_equal(np.isfinite(forecast), in_2018 | in_2019)
    assert [step["step"] for step in steps] == ["y2018", "y2019"] and steps[0]["trained_to"].startswith("2017-12-31") and steps[1]["trained_to"].startswith("2018-12-31")
    assert steps[1]["fit_rows"] > steps[0]["fit_rows"] + 8000 and all(step["predicted_rows"] > 8000 for step in steps)
    # Both find what is there. The forecast is in the label's own units: half of feature 0.
    assert np.corrcoef(forecast[in_2018], f0[in_2018])[0, 1] > 0.9 and np.corrcoef(forecast[in_2019], f0[in_2019])[0, 1] > 0.9
    assert 0.3 < np.polyfit(f0[in_2019], forecast[in_2019], 1)[0] < 0.7

    # Nothing of a year predicted, or of any later row, reaches its forecast: wreck every label from 2019 on and both years are forecast as before.
    wrecked = {**labels, "target": np.where(decision >= ns(_dt(2019, 1, 1)), -50.0 * labels["target"], labels["target"])}
    again, _ = decisions.forecast_walk(kind, features, wrecked, refits, **run)
    assert np.allclose(again[in_2018 | in_2019], forecast[in_2018 | in_2019], atol=1e-5)

    # The model is fitted again for the second year. Turn the relationship round in 2018 only: the forecast of 2018 is what it was, being made
    # by a model that ended in 2017, and the forecast of 2019 turns with it, being made by one that saw 2018.
    turned = {**labels, "target": np.where(in_2018, -3.0 * f0, labels["target"])}
    after, _ = decisions.forecast_walk(kind, features, turned, refits, **run)
    assert np.allclose(after[in_2018], forecast[in_2018], atol=1e-5)
    assert np.corrcoef(after[in_2019], f0[in_2019])[0, 1] < -0.5

    # A year no wanted bar falls in is not fitted at all.
    only, only_steps = decisions.forecast_walk(kind, features, labels, refits, inside=in_2019, **run)
    assert [step["step"] for step in only_steps] == ["y2019"] and np.array_equal(np.isfinite(only), in_2019) and np.allclose(only[in_2019], forecast[in_2019], atol=1e-5)
    with pytest.raises(ValueError):
        decisions.forecast_walk(kind, features, labels, refits, inside=np.zeros(len(decision), dtype=bool), **run)
    with pytest.raises(ValueError):
        decisions.forecast_walk("transformer", features, labels, refits, **run)
    # Too little history before a year is an error, not a model of nothing.
    with pytest.raises(ValueError):
        decisions.forecast_walk(kind, features, labels, decisions.yearly_refits((Fold("early", _dt(2016, 12, 31, 23, 59, 59), _dt(2017, 1, 1), _dt(2017, 6, 30)),)), **run)


# ----- the score: the forecast in pips over the cost at the bar -----------------


def _flat_bars(count: int = 72) -> pd.DataFrame:
    """Hourly bars that close on the hour from 01:00 UTC on 1 March 2021. Every bar has a range of ten pips and a spread of 1.3."""
    closes = pd.date_range("2021-03-01 01:00", periods=count, freq="h", tz="UTC")
    return pd.DataFrame({"close_time": closes, "bid_o": 1.2000, "bid_c": 1.2000, "bid_h": 1.2005, "bid_l": 1.1995, "ask_c": 1.20013})


def test_the_score_is_the_forecast_in_pips_over_the_spread_plus_slippage_in_the_decision_hours_only(tmp_path):
    frame = _flat_bars()
    hours = frame["close_time"].dt.hour.to_numpy()
    forecast = np.full(len(frame), 0.3)                 # three tenths of a ten-pip range: three pips
    forecast[30:36] = -0.3                              # the bars that close from 07:00 to 12:00 on the second day: three pips down
    forecast[54] = 0.1                                  # 07:00 on the third day: one pip, less than the cost
    forecast[55] = np.nan                               # 08:00 on the third day: no forecast
    score = decisions.scores(frame, forecast)
    inside = (hours >= 6) & (hours <= 12)
    assert np.array_equal(decisions.decision_hours(frame), inside) and inside.sum() == 21
    # No score outside 06:00 to 12:59, none before atr(14) exists, none without a forecast.
    has = np.isfinite(score)
    assert not has[~inside].any() and not has[:13].any() and not has[55] and has.sum() == 7 + 7 - 1      # the second and third day, less the bar with no forecast
    assert has[frame["close_time"] == pd.Timestamp("2021-03-02 06:00", tz="UTC")].all() and has[frame["close_time"] == pd.Timestamp("2021-03-02 12:00", tz="UTC")].all()
    assert not has[frame["close_time"] == pd.Timestamp("2021-03-02 05:00", tz="UTC")].any() and not has[frame["close_time"] == pd.Timestamp("2021-03-02 13:00", tz="UTC")].any()
    # Three pips over a cost of 1.3 + 0.2 is a score of two; one pip is two thirds; down is negative.
    assert score[29] == pytest.approx(2.0, abs=1e-6) and score[30] == pytest.approx(-2.0, abs=1e-6) and score[54] == pytest.approx(1.0 / 1.5, abs=1e-6)
    # A wider spread at the bar is a higher cost at that bar, and a wider range a larger forecast in pips.
    wide = frame.copy()
    wide.loc[29, "ask_c"] = 1.20050                     # five pips of spread on that bar alone
    assert decisions.scores(wide, forecast)[29] == pytest.approx(3.0 / 5.2, abs=1e-6) and decisions.scores(wide, forecast)[30] == pytest.approx(-2.0, abs=1e-6)
    # A score uses its own bar and earlier ones: change every later bar and it is the same.
    later = frame.copy()
    later.loc[40:, ["bid_h", "ask_c"]] = [1.2050, 1.2030]
    assert np.array_equal(decisions.scores(later, forecast)[:40], score[:40], equal_nan=True) and not np.array_equal(decisions.scores(later, forecast)[53:55], score[53:55], equal_nan=True)

    # Stored like any model's score, it is the signal `pred` at k = 10: a trade where the forecast covers the cost and nowhere else.
    store = learning.use_store(tmp_path / "predictions")
    key = store.save({"kind": decisions.KIND, "test": "by hand"}, frame["close_time"], score)
    signal = learning.prediction_signal(key, 10, 1, frame)
    assert np.array_equal(signal != 0, has & (np.abs(np.nan_to_num(score)) >= 1.0)) and signal[29] == 1 and signal[30] == -1 and signal[54] == 0 and signal[55] == 0
    assert not signal[~inside].any() and set(np.unique(signal)) == {-1, 0, 1}
    assert np.array_equal(signal_directions("pred", {"id": key, "k": 10, "follow": 1}, frame), signal)


# ----- through the engine: counted, judged, and built only if it pays ------------


def _periods():
    windows = [(_dt(2019, 10, 1), _dt(2019, 11, 14, 23, 59, 59)), (_dt(2019, 11, 15), _dt(2019, 12, 31, 23, 59, 59)), (_dt(2020, 1, 1), _dt(2020, 2, 14, 23, 59, 59))]
    return tuple(Fold(f"s{index}", start - timedelta(seconds=1), start, end) for index, (start, end) in enumerate(windows))


@pytest.fixture(scope="module")
def two_years():
    """Five hundred and forty days of a market that drifts up, from September 2018, with three test windows across the turn of 2020."""
    m5 = _tape(93, 540 * 288, _dt(2018, 9, 1), drift=1)
    hourly = _hourly(m5)
    context = DiscoveryContext({"M5": m5, "H1": hourly}, m5, m1=_m1_of(m5), folds=_periods())
    return context, build_move_tape(m5, None), hourly


@pytest.mark.parametrize("kind", ["ridge", "xgboost"])
def test_a_decision_model_is_trained_counted_and_judged_like_any_hypothesis(two_years, tmp_path, monkeypatch, kind):
    context, tape, hourly = two_years
    monkeypatch.setattr(predictor, "EARLY_STOP_MONTHS", 1)
    engine = Engine(context, tape, screen_dir=tmp_path / "screen", memory_dir=tmp_path / "memory", out_dir=tmp_path / "engine", say=lambda line: None)
    done = engine.learn_decision(kind, "H1", 480, hourly, tape, device="cpu", train_start=_dt(2018, 9, 1))
    identity = done["id"]
    row = engine.memory.get(identity)
    assert row["source"] == f"ml_{kind}" and row["category"] == "intraday" and row["skeleton"] == f"decision:{kind}|H1"
    assert row["definition"] == decisions.definition(kind, "H1", 480, context.folds) and "fitted again every January" in row["statement"] and "06:00 to 12:59 UTC" in row["statement"]

    # A score exists only for bars inside the three windows that close from 06:00 to 12:00, and each came from a model that ended before its year.
    stamps, values = engine.predictions.load(done["expression_id"])
    first, last = ns(context.folds[0].test_start), ns(context.folds[-1].test_end)
    assert stamps.min() >= first and stamps.max() <= last and np.isfinite(values).all()
    assert set(pd.to_datetime(stamps, utc=True).hour) == set(range(6, 13)) and (pd.to_datetime(stamps, utc=True).minute == 0).all()
    training = engine.memory.findings(identity)[0]["result"]
    assert [step["step"] for step in training["steps"]] == ["y2019", "y2020"] and [step["trained_to"][:10] for step in training["steps"]] == ["2018-12-31", "2019-12-31"]
    assert training["bars_with_a_score"] == len(stamps) == 7 * (45 + 47 + 45) and training["bars_forecast"] == 24 * (45 + 47 + 45)
    labels = learning.move_labels(hourly, tape, 480)
    for fold in decisions.yearly_refits(context.folds):
        fit, stop, predict = predictor.fold_rows(labels["decision_ns"], labels["label_end_ns"], labels["target"], fold.train_end, fold.test_start, fold.test_end, _dt(2018, 9, 1))
        assert labels["label_end_ns"][fit | stop].max() <= ns(fold.train_end) < labels["decision_ns"][predict].min() and not ((fit | stop) & predict).any()

    # The market only rises, far more than a round trip costs, so the forecast covers the cost on every bar it is asked about and the signal is a buy.
    assert (values > 1).all() and training["bars_where_the_forecast_covers_the_cost"] == len(stamps)
    signal_now = signal_directions("pred", {"id": done["expression_id"], "k": 10, "follow": 1}, context.signals["H1"].frame)
    hours = pd.to_datetime(context.signals["H1"].frame["close_time"], utc=True).dt.hour.to_numpy()
    assert signal_now.max() == 1 and signal_now.min() == 0 and not signal_now[(hours < 6) | (hours > 12)].any() and not signal_now[context.signals["H1"].stamp_ns < first].any()
    # One position at a time and an eight-hour hold: one trade a day, taken on the first bar of the window. Judged as a relationship, then as a strategy.
    pooled = done["result"]["pooled"]
    assert done["verdict"]["promote"] and pooled["shorts"] == 0 and pooled["net_pips"] > 5 and pooled["events"] == 45 + 47 + 45
    assert all(part["events"] >= MIN_EVENTS_PER_PERIOD and part["net_pips"] > 0 for part in done["result"]["periods"].values())
    assert [(v["stop_pips"], v["reward_risk"], v["hold"]) for v in strategy_variants(done["hypothesis"], done["expression_id"])] == [(60, "3.0", 480), (30, "2.0", 480)]
    assert all(row["closed_trades"] > 100 and row["per_trade_r"] > 0 for row in done["screen"]["rows"])
    # Four tries: training the model, testing its signal, and two strategy variants. Each is counted where N is counted.
    assert research_count(tmp_path / "screen") == 4
    experiments = [json.loads(line) for line in (tmp_path / "screen" / EXPERIMENT_LOG).read_text(encoding="utf-8").splitlines()]
    assert [item["kind"] for item in experiments] == ["model_selection", "relationship_test"] and experiments[0]["definition"]["kind"] == decisions.KIND
    assert experiments[1]["definition"] == {"kind": "model_signal", "pair": "EUR_USD", "model_id": done["expression_id"], "timeframe": "H1", "hold": 480, "k": 10, "follow": 1}
    assert [finding["stage"] for finding in engine.memory.findings(identity)] == ["training", "relationship", "screen", "screen"]
    summary = engine.memory.get(identity)["summary"]
    assert summary["decision"] == "forecast_against_cost" and summary["refits"] == 2 and set(summary["information"]) == {"s0", "s1", "s2"}
    # The same model again is not trained again and not counted again.
    assert engine.learn_decision(kind, "H1", 480, hourly, tape, device="cpu", train_start=_dt(2018, 9, 1)) is None and research_count(tmp_path / "screen") == 4
    engine.write_report(1)
    report = (tmp_path / "engine" / "REPORT.md").read_text(encoding="utf-8")
    assert "refit every January, forecast against cost" in report and f"| {kind} | H1 | 480 |" in report
    engine.memory.close()


def test_the_loop_trains_the_decision_models_after_the_planned_ones(two_years, tmp_path, monkeypatch):
    context, tape, hourly = two_years
    monkeypatch.setattr(predictor, "EARLY_STOP_MONTHS", 1)
    monkeypatch.setattr(sources, "catalog", lambda: [])
    monkeypatch.setattr(learning, "PLAN", (("H1", 240),))
    monkeypatch.setattr(learning, "MODELS", ("ridge",))
    monkeypatch.setattr(sources, "sampled", lambda seed: sources.make("sampler", f"Sampled claim number {seed}.", "A sampled claim, for the test of the loop.", f"ret({1 + seed % 40})", "H1", 240, seed % 2, 20))
    asked = []

    def history(timeframe):
        asked.append(timeframe)
        return hourly, tape

    kwargs = dict(transport=None, screen_dir=tmp_path / "screen", memory_dir=tmp_path / "memory", out_dir=tmp_path / "engine", context=context, tape=tape, pace=0.0,
                  import_legacy=False, history=history, device="cpu", train_start=_dt(2018, 9, 1), say=lambda line: None)
    # Turn 0 trains the planned model of V2.0.17, turn 5 the decision model; the turns between are the sampler's.
    summary = run_engine(None, max_turns=6, **kwargs)
    assert asked == ["H1", "H1"] and summary["this_run"]["ml"] == 2 and summary["this_run"]["errors"] == 0 and summary["turns"] == 6
    engine = Engine(context, tape, screen_dir=tmp_path / "screen", memory_dir=tmp_path / "memory", out_dir=tmp_path / "engine", say=lambda line: None)
    kinds = [row["definition"]["kind"] for row in engine.memory.hypotheses() if row["source"] == "ml_ridge"]
    assert kinds == ["walk_forward_model", decisions.KIND]
    engine.memory.close()
    # A second run knows both and trains neither.
    again = run_engine(None, max_turns=6, **kwargs)
    assert asked == ["H1", "H1"] and again["this_run"]["ml"] == 0
