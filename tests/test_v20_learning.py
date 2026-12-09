"""V2.0.18: the machine learning engine's model families, its training run, the bundle it writes and how the research engine takes one in.

Synthetic tapes and synthetic rows only. Nothing here reads the data snapshot or the project's research folders, and every network is
trained on the processor.
"""

from __future__ import annotations

import importlib.util
import json
import shutil
import zipfile
from datetime import timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from test_v15_book import _dt, _hourly, _m1_of, _tape

from atlas.atlas_core.accounting import EXPERIMENT_LOG, research_count
from atlas.atlas_core.splits import Fold
from atlas.atlas_core.timealign import ns
from atlas.hashing import sha256_bytes
from atlas.local_research.dsl import signal_directions
from atlas.local_research.evaluate import DiscoveryContext
from atlas.ml_research import predictor
from atlas.research_engine import bundles, families, learning, trainer
from atlas.research_engine import hypotheses as sources
from atlas.research_engine.bundles import BundleRefused
from atlas.research_engine.engine import STOPS_BY_HOLD, Engine, run_engine
from atlas.research_engine.relationships import build_move_tape

ROOT = Path(__file__).resolve().parents[1]
TRAIN_START = _dt(2019, 6, 1)
PLAN = (("H1", 240),)
FAMILIES = ("linear", "lightgbm", "gru")


@pytest.fixture(scope="module", autouse=True)
def short_training():
    """The tests have months of history and seconds to spend: one month of validation rows, a few boosting rounds, two passes of a network."""
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(predictor, "EARLY_STOP_MONTHS", 1)
        patch.setattr(families, "ROUNDS", 40)
        patch.setattr(families, "PATIENCE", 8)
        patch.setattr(families, "MAX_EPOCHS", 2)
        yield


# ----- settings and definitions -----------------------------------------------


def test_settings_are_written_down_reproducible_and_start_from_the_default():
    for family in families.FAMILIES:
        four = families.settings(family, 4)
        assert four == families.settings(family, 4) and four[:2] == families.settings(family, 2)                  # a larger search contains the smaller one
        assert four[0] == {name: values[0] for name, values in families.SPACES[family].items()}                   # the written default comes first
        assert len({json.dumps(setting, sort_keys=True) for setting in four}) == len(four)                        # no setting twice
        assert all(setting[name] in families.SPACES[family][name] for setting in four for name in setting)
        json.dumps(four)                                                                                          # plain numbers: a definition can be written and hashed
    assert len(families.settings("linear", 99)) == 5                                                              # never more than the list holds
    assert [families.group(name) for name in ("linear", "catboost", "transformer")] == ["linear", "trees", "nets"]
    with pytest.raises(ValueError):
        families.settings("forest", 2)
    assert trainer.SEARCH_SIZES == {"small": (2, 3, 2), "standard": (3, 6, 4), "large": (5, 12, 8)}
    assert [trainer.search_count(name, "large") for name in ("linear", "xgboost", "lstm")] == [5, 12, 8]


def _folds():
    windows = [(_dt(2019, 10, 29), _dt(2019, 11, 13, 23, 59, 59)), (_dt(2019, 11, 14), _dt(2019, 11, 29, 23, 59, 59)), (_dt(2019, 11, 30), _dt(2019, 12, 15, 23, 59, 59))]
    return tuple(Fold(f"s{index}", start - timedelta(seconds=1), start, end) for index, (start, end) in enumerate(windows))


def test_a_model_is_defined_before_it_is_trained_and_anything_that_changes_it_changes_its_id(monkeypatch):
    folds = _folds()
    one = trainer.model_definition("gru", "move", "H4", 1440, folds, "all", 4)
    assert one == trainer.model_definition("gru", "move", "H4", 1440, folds, "all", 4) and learning.model_id(one) < 2**40
    assert one["search"]["settings"] == families.settings("gru", 4) and one["features"] == list(learning.FEATURE_SET) and one["limits"]["applied_to"] == ["label", "features"]
    assert "takes no part" in one["selection"] and one["training"] == families.training_rule("gru") and one["validation_months"] == 1
    others = [
        trainer.model_definition("lstm", "move", "H4", 1440, folds, "all", 4), trainer.model_definition("gru", "direction", "H4", 1440, folds, "all", 4),
        trainer.model_definition("gru", "outcome", "H4", 1440, folds, "all", 4), trainer.model_definition("gru", "move", "H4", 2880, folds, "all", 4),
        trainer.model_definition("gru", "move", "D", 2880, folds, "all", 4), trainer.model_definition("gru", "move", "H4", 1440, folds, "own", 4),
        trainer.model_definition("gru", "move", "H4", 1440, folds, "all", 3), trainer.model_definition("gru", "move", "H4", 1440, folds[:2], "all", 4),
    ]
    monkeypatch.setattr(families, "MAX_EPOCHS", 3)
    others.append(trainer.model_definition("gru", "move", "H4", 1440, folds, "all", 4))
    assert len({learning.model_id(definition) for definition in [one, *others]}) == len(others) + 1
    # A direction has no label to limit; an outcome names the exit it is the result of, which is the wide-stop strategy of that hold.
    assert trainer.model_definition("linear", "direction", "H1", 480, folds, "all", 2)["limits"]["applied_to"] == ["features"]
    assert trainer.outcome_exit(1440) == {"stop_pips": STOPS_BY_HOLD[1440][0], "reward_risk": "3.0", "hold": 1440}
    assert "stop 120 pips, target 3.0 stops, hold 1440 minutes" in trainer.label_text("outcome", 1440)
    # The support pairs are left out of the `own` features, and of nothing else.
    own = trainer.feature_names("own")
    assert len(own) == 18 and not any(mark in text for text in own for mark in ("gret(", "xret(", "tri(")) and set(own) < set(learning.FEATURE_SET)
    for bad in (("gru", "profit", "H4", 1440), ("gru", "move", "H4", 30), ("forest", "move", "H4", 1440)):
        with pytest.raises(ValueError):
            trainer.model_definition(*bad, folds, "all", 2)
    with pytest.raises(ValueError):
        trainer.feature_names("best")


# ----- the families, on rows where the answer is known -------------------------


@pytest.fixture(scope="module")
def planted():
    """Six thousand rows of noise in which the move is half of feature 0 plus noise. Features 1 and 2 say nothing."""
    rng = np.random.default_rng(3)
    count = 6000
    x = rng.normal(size=(count, 6)).astype(np.float32)
    move = 0.5 * x[:, 0] + rng.normal(size=count)
    fit, stop, predict = (np.zeros(count, dtype=bool) for _ in range(3))
    fit[100:4000], stop[4000:5000], predict[5000:5600] = True, True, True
    return {"data": {"held": x, "standard": x}, "move": move, "fit": fit, "stop": stop, "predict": predict}


@pytest.mark.parametrize("family", families.FAMILIES)
@pytest.mark.parametrize("objective", ["move", "direction"])
def test_every_family_finds_what_is_there_and_never_reads_a_predicted_label(planted, family, objective, monkeypatch):
    target = planted["move"] if objective == "move" else (planted["move"] > 0).astype(float)
    setting = families.settings(family, 1)[0]
    if family in families.NETS:
        # Two passes over four thousand rows teach a network nothing. Eight passes, a short window and the largest listed step are enough here.
        monkeypatch.setattr(families, "MAX_EPOCHS", 8)
        setting = {**setting, "lr": 0.003, "batch": 256, **({"lookback": 8} if "lookback" in setting else {})}
    on_stop, on_predict, details = families.fit(family, setting, planted["data"], target, planted["fit"], planted["stop"], planted["predict"], objective)
    assert on_stop.shape == (1000,) and on_predict.shape == (600,) and np.isfinite(on_stop).all() and np.isfinite(on_predict).all()
    # A score is larger where the move was larger. The most a perfect model could reach on these rows is about 0.45.
    assert np.corrcoef(on_predict, planted["move"][planted["predict"]])[0, 1] > 0.25
    # The labels of the rows predicted, and of every row after the training window, are not an input: wreck them and nothing changes.
    wrecked = target.copy()
    wrecked[5000:] = 1.0 - wrecked[5000:] if objective == "direction" else -50.0 * wrecked[5000:]
    again_stop, again_predict, _ = families.fit(family, setting, planted["data"], wrecked, planted["fit"], planted["stop"], planted["predict"], objective)
    assert np.allclose(again_stop, on_stop, atol=1e-5) and np.allclose(again_predict, on_predict, atol=1e-5)
    assert details.get("device", "cpu") == "cpu"


@pytest.mark.parametrize("family", ["tcn", "gru", "lstm", "transformer"])
def test_a_window_reads_the_bar_and_the_bars_before_it_and_no_bar_after(planted, family):
    setting = {**families.settings(family, 1)[0], "lookback": 16}
    target, masks = planted["move"], (planted["fit"], planted["stop"], planted["predict"])
    _, before, _ = families.fit(family, setting, planted["data"], target, *masks, "move")
    # Change the features of bar 5300 and of every bar after it. The training rows are untouched, so the same network is fitted.
    later = planted["data"]["standard"].copy()
    later[5300:] += 7.0
    _, after, _ = families.fit(family, setting, {"held": later, "standard": later}, target, *masks, "move")
    assert np.allclose(after[:300], before[:300], atol=1e-5)            # bars 5000 to 5299 read nothing from 5300 on
    assert not np.allclose(after[300:], before[300:], atol=1e-3)        # bars from 5300 on read their own features
    # And it does read back, exactly as far as its window: bar 4999 is read by bars 5000 to 5014 and by no bar after them.
    # Bar 4999 is left out of the stop rows here, so that changing it changes no fit.
    stop = planted["stop"].copy()
    stop[4999] = False
    earlier = planted["data"]["standard"].copy()
    earlier[4999] += 7.0
    _, moved, _ = families.fit(family, setting, {"held": earlier, "standard": earlier}, target, planted["fit"], stop, planted["predict"], "move")
    _, reference, _ = families.fit(family, setting, planted["data"], target, planted["fit"], stop, planted["predict"], "move")
    assert not np.allclose(moved[:15], reference[:15], atol=1e-4) and np.allclose(moved[15:], reference[15:], atol=1e-5)


def test_a_step_takes_its_limits_and_its_scaling_from_the_training_window_and_chooses_inside_it():
    rng = np.random.default_rng(8)
    count = 24 * 700
    closes = pd.date_range("2017-01-01", periods=count, freq="h", tz="UTC")
    decision = closes.to_numpy(dtype="datetime64[ns]").astype(np.int64)
    matrix = rng.normal(size=(count, 4)).astype(np.float32)
    move = 0.6 * matrix[:, 0] + rng.normal(size=count)
    matrix[300, 1], move[300] = 1e6, 1e6                           # one training bar with almost no range
    labels = {"target": move, "label_end_ns": decision + 3600 * 10**9}
    fold = Fold("s0", _dt(2018, 8, 31, 23, 59, 59), _dt(2018, 9, 1), _dt(2018, 11, 30))
    step = trainer.prepare_step(matrix, labels, decision, "move", fold, _dt(2017, 1, 1))
    rows = step["fit"] | step["stop"]
    assert rows.sum() > 10_000 and step["predict"].sum() > 2000 and not (rows & step["predict"]).any() and not (step["fit"] & step["stop"]).any()
    assert labels["label_end_ns"][rows].max() <= ns(fold.train_end) < decision[step["predict"]].min()
    assert step["data"]["held"][300, 1] < 4 and -4 < step["label_limits"][0] < 0 < step["label_limits"][1] < 4 and step["aim"][300] == step["label_limits"][1]
    assert np.allclose(step["data"]["standard"][rows].mean(axis=0), 0, atol=1e-4) and np.allclose(step["data"]["standard"][rows].std(axis=0), 1, atol=1e-3)
    # Rows of the period predicted do not move a limit, a mean or a scale.
    changed = matrix.copy()
    changed[step["predict"]] *= 30.0
    again = trainer.prepare_step(changed, {**labels, "target": np.where(step["predict"], move * 30.0, move)}, decision, "move", fold, _dt(2017, 1, 1))
    assert np.array_equal(again["data"]["standard"][rows], step["data"]["standard"][rows]) and again["label_limits"] == step["label_limits"]
    assert np.abs(again["data"]["held"][step["predict"]]).max() < 4          # and they are held inside the training window's limits themselves
    # A direction is the sign of the move; it has no limits.
    direction = trainer.prepare_step(matrix, labels, decision, "direction", fold, _dt(2017, 1, 1))
    assert direction["label_limits"] is None and set(np.unique(direction["aim"][rows])) == {0.0, 1.0} and direction["aim"][300] == 1.0

    # The setting that is best on the validation rows is the one kept, and the period's own labels have no say in it.
    candidates = families.settings("linear", 5)
    done = trainer.train_step("linear", candidates, step, "move", move)
    losses = [trial["validation_loss"] for trial in done["tried"]]
    assert len(losses) == 5 and done["chosen"] == int(np.argmin(losses)) and done["information"] > 0.3
    spoiled = np.where(step["predict"], -move, move)
    blind = trainer.train_step("linear", candidates, step, "move", spoiled)
    assert blind["chosen"] == done["chosen"] and np.array_equal(blind["z_predict"], done["z_predict"]) and blind["information"] < -0.3
    # A score is centred and scaled on the validation rows, so a model that says the same for every bar gives no signal at all.
    assert abs(done["z_stop"].mean()) < 1e-6 and done["z_stop"].std() == pytest.approx(1.0, abs=1e-6)       # to the precision scores are stored with
    flat = {**step, "data": {name: np.zeros_like(value) for name, value in step["data"].items()}}
    constant = trainer.train_step("linear", candidates[:1], flat, "move", move)
    assert constant["typical_size"] == 0.0 and np.isnan(constant["z_predict"]).all() and constant["information"] is None
    assert trainer.validation_loss("direction", np.zeros(4), np.array([0.0, 1.0, 1.0, 0.0])) == pytest.approx(np.log(2))
    assert trainer.validation_loss("move", np.array([np.nan]), np.array([0.0])) == float("inf")
    with pytest.raises(ValueError):
        trainer.prepare_step(matrix[:2000], {"target": move[:2000], "label_end_ns": labels["label_end_ns"][:2000]}, decision[:2000], "move",
                             Fold("s0", _dt(2017, 2, 1), _dt(2017, 2, 2), _dt(2017, 3, 1)), _dt(2017, 1, 1))


# ----- a training run and its bundle ------------------------------------------


@pytest.fixture(scope="module")
def market():
    """Two hundred days of a market that drifts up, as one tape, with three short test windows at its end."""
    m5 = _tape(91, 200 * 288, _dt(2019, 6, 1), drift=1)
    hourly = _hourly(m5)
    folds = _folds()
    return {"m5": m5, "hourly": hourly, "folds": folds, "tape": build_move_tape(m5, None),
            "context": DiscoveryContext({"M5": m5, "H1": hourly}, m5, m1=_m1_of(m5), folds=folds)}


def _train(market, out, **options):
    history = trainer.History.from_frames({"H1": market["hourly"]}, market["m5"], cost_tape=market["tape"])
    said = []
    summary = trainer.run_training(history, out, plan=PLAN, family_names=options.pop("family_names", FAMILIES), search="small", folds=market["folds"], train_start=TRAIN_START,
                                   device="cpu", say=said.append, **options)
    return summary, said


@pytest.fixture(scope="module")
def trained(market, tmp_path_factory):
    """One run: three families, three objectives, one timeframe and hold. Nine models and the three ensembles of them."""
    out = tmp_path_factory.mktemp("run") / "bundle"
    summary, said = _train(market, out)
    return {"out": out, "summary": summary, "said": said}


def test_a_run_writes_a_bundle_of_out_of_sample_scores_and_goes_on_from_where_it_stopped(market, trained, tmp_path):
    out, summary = trained["out"], trained["summary"]
    assert summary["stopped"] is None and summary["models"] == 9 and summary["ensembles"] == 3 and summary["failed"] == 0 and summary["models_left"] == 0
    assert summary["trained_steps"] == 27 and not (out / "failures.jsonl").exists()
    manifest = bundles.read_manifest(out)
    assert manifest["format"] == "atlas_ml_bundle_v1" and manifest["code_hash"] == trainer.code_hash() and len(manifest["models"]) == 12 and manifest["planned_models"] == 9
    records = [bundles.read_record(out, entry) for entry in manifest["models"]]
    # Simplest family first, and the ensembles after the models they are made of.
    assert [record["family"] for record in records] == ["linear"] * 3 + ["lightgbm"] * 3 + ["gru"] * 3 + ["ensemble"] * 3
    assert {record["objective"] for record in records[:3]} == {"move", "direction", "outcome"}
    first, last = ns(market["folds"][0].test_start), ns(market["folds"][-1].test_end)
    bars = market["hourly"]["close_time"].to_numpy(dtype="datetime64[ns]").astype(np.int64)
    for record in records:
        stamps, values = bundles.read_predictions(out, record)
        # A score exists for bars inside the three windows only: months the model had not trained on.
        assert stamps.min() >= first and stamps.max() <= last and len(stamps) > 900 and np.isfinite(values).all() and np.isin(stamps, bars).all()
        bundles.check_predictions(stamps, values, bars, learning.period_bounds(market["folds"]))
        bundles.check_definition(record, market["folds"], known_members=lambda key: next((r["definition"] for r in records if r["id"] == key), None))
        assert [step["period"] for step in record["steps"]] == ["s0", "s1", "s2"] and set(record["information"]) == {"s0", "s1", "s2"}
        assert record["id"] == learning.model_id(record["definition"]) and record["preview"]["status"] and record["preview"]["pooled"]["events"] > 0
    by_family = {(record["family"], record["objective"]): record for record in records}
    # Every setting compared is listed with its validation loss in each step, to be counted; the chosen one is the lowest of its step.
    assert [len(by_family[(name, "move")]["settings"]) for name in ("linear", "lightgbm", "gru", "ensemble")] == [2, 3, 2, 0]
    for record in records[:9]:
        assert [setting["definition"]["setting"] for setting in record["settings"]] == record["definition"]["search"]["settings"]
        for step in record["steps"]:
            losses = [setting["validation_loss"][step["period"]] for setting in record["settings"]]
            assert step["chosen"] == int(np.argmin(losses)) and step["fit_rows"] >= 1000 and step["stop_rows"] >= 200
    # An ensemble is the mean of its members' scores, scaled again on the validation rows; its members are every family of the run.
    ensemble = by_family[("ensemble", "direction")]
    assert ensemble["members"] == sorted(by_family[(name, "direction")]["id"] for name in FAMILIES) and ensemble["definition"]["weights"] == "equal"
    member_scores = [bundles.read_predictions(out, by_family[(name, "direction")])[1] for name in FAMILIES]
    mean = np.mean(member_scores, axis=0)
    got = bundles.read_predictions(out, ensemble)[1]
    assert np.corrcoef(got, mean)[0, 1] > 0.99 and np.sign(got[np.abs(mean) > 0.05]).tolist() == np.sign(mean[np.abs(mean) > 0.05]).tolist()
    # The outcome label is the simulator's: buying less selling under the wide stop of this hold, and it is resolved when the trade ends.
    history = trainer.History.from_frames({"H1": market["hourly"]}, market["m5"])
    outcome = history.labels("H1", 240, "outcome")
    known = np.isfinite(outcome["target"])
    assert known.mean() > 0.95 and np.abs(outcome["target"][known]).max() <= 4.5 and (outcome["label_end_ns"][known] > history.table("H1")["decision_ns"][known]).all()
    assert history.labels("H1", 240, "direction") is history.labels("H1", 240, "move") and history.cost_tape is None
    summary_text = (out / "SUMMARY.md").read_text(encoding="utf-8")
    assert "It is not a profit" in summary_text and "research\\ml_inbox" in summary_text and "| gru | outcome | H1 | 240 | all | 2 |" in summary_text and "Finished." in summary_text

    # The same run again trains nothing. A run with one more family trains that family and nothing else, and makes new ensembles: other members, another model.
    again, _ = _train(market, out)
    assert again["trained_steps"] == 0 and again["already_done"] == 9 and again["models"] == 0 and again["ensembles"] == 0
    assert [entry["id"] for entry in bundles.read_manifest(out)["models"]] == [entry["id"] for entry in manifest["models"]]

    # A run that is cut short keeps its finished steps. Here the record of one model is lost and its steps are not: nothing is fitted again.
    copy = tmp_path / "copy"
    shutil.copytree(out, copy)
    victim = by_family[("gru", "move")]
    (copy / "models" / f"{victim['id']}.json").unlink()
    resumed, _ = _train(market, copy, ensembles=False)
    assert resumed["trained_steps"] == 0 and resumed["resumed_steps"] == 3 and resumed["models"] == 1
    assert np.array_equal(bundles.read_predictions(copy, json.loads((copy / "models" / f"{victim['id']}.json").read_text(encoding="utf-8")))[1], bundles.read_predictions(out, victim)[1])
    # The clock and the stop file end a run between steps, and what is left is said.
    fresh = tmp_path / "fresh"
    timed, _ = _train(market, fresh, minutes=0)
    assert timed["stopped"] == "deadline" and timed["models"] == 0 and timed["models_left"] == 9 and bundles.read_manifest(fresh)["models"] == []
    (fresh / "STOP").write_text("", encoding="utf-8")
    halted, _ = _train(market, fresh)
    assert halted["stopped"] == "stop_file" and halted["trained_steps"] == 0 and "9 models left" in (fresh / "SUMMARY.md").read_text(encoding="utf-8")
    for bad in ({"objectives": ("profit",)}, {"family_names": ("forest",)}, {"feature_sets": ("best",)}):
        with pytest.raises(ValueError):
            _train(market, tmp_path / "bad", **bad)


def test_a_family_that_cannot_run_is_recorded_and_the_others_go_on(market, tmp_path, monkeypatch):
    real = families.fit

    def broken(family, *args, **kwargs):
        if family == "lightgbm":
            raise ImportError("no lightgbm on this computer")
        return real(family, *args, **kwargs)

    monkeypatch.setattr(families, "fit", broken)
    summary, said = _train(market, tmp_path / "out", objectives=("move",), family_names=("linear", "lightgbm"))
    assert summary["models"] == 1 and summary["failed"] == 1 and summary["models_left"] == 1 and summary["ensembles"] == 0          # one model is no ensemble
    failure = json.loads((tmp_path / "out" / "failures.jsonl").read_text(encoding="utf-8").splitlines()[0])
    assert failure["model"] == "lightgbm" and "no lightgbm" in failure["error"] and any("FAILED" in line for line in said)
    assert [bundles.read_record(tmp_path / "out", entry)["family"] for entry in bundles.read_manifest(tmp_path / "out")["models"]] == ["linear"]
    # Nothing of a failed model is in the bundle, so nothing of it is counted; the next run tries it again.
    monkeypatch.setattr(families, "fit", real)
    retried, _ = _train(market, tmp_path / "out", objectives=("move",), family_names=("linear", "lightgbm"))
    assert retried["models"] == 1 and retried["already_done"] == 1 and retried["ensembles"] == 1 and retried["models_left"] == 0


def test_a_model_that_ends_the_process_twice_is_left_out_so_that_the_rest_of_a_run_can_finish(market, tmp_path):
    out = tmp_path / "out"
    options = dict(objectives=("move",), family_names=("linear", "lightgbm"))
    key = learning.model_id(trainer.model_definition("linear", "move", "H1", 240, market["folds"], "all", 2))
    marker = out / "units" / str(key) / "attempt.json"
    marker.parent.mkdir(parents=True)
    # A run that was cut off while this model was being trained, as a disconnect does: the next run trains it.
    marker.write_text(json.dumps({"state": "running", "deaths": 0}), encoding="utf-8")
    once, _ = _train(market, out, **options)
    assert once["models"] == 2 and once["failed"] == 0 and json.loads(marker.read_text(encoding="utf-8")) == {"state": "idle", "deaths": 1}
    # Cut off a second time at the same model, as a library that crashes the interpreter does: it is left out and said, and the others are trained.
    other = tmp_path / "other"
    marker = other / "units" / str(key) / "attempt.json"
    marker.parent.mkdir(parents=True)
    marker.write_text(json.dumps({"state": "running", "deaths": 1}), encoding="utf-8")
    twice, said = _train(market, other, **options)
    assert twice["models"] == 1 and twice["failed"] == 1 and twice["models_left"] == 1 and any("LEFT OUT" in line and "--retry" in line for line in said)
    assert "## Not trained in this run" in (other / "SUMMARY.md").read_text(encoding="utf-8") and "linear move H1 240m: the process ended 2 times" in (other / "SUMMARY.md").read_text(encoding="utf-8")
    again, _ = _train(market, other, **options)
    assert again["models"] == 0 and again["failed"] == 1                 # still left out, without being asked
    retried, _ = _train(market, other, retry=True, **options)
    assert retried["models"] == 1 and retried["failed"] == 0 and retried["ensembles"] == 1 and retried["models_left"] == 0


def test_the_smoke_test_says_only_whether_each_family_ran_and_leaves_nothing_behind(market, tmp_path):
    history = trainer.History.from_frames({"H1": market["hourly"]}, market["m5"])
    said = []
    result = trainer.smoke(history, family_names=("linear", "xgboost", "catboost", "mlp", "tcn"), objectives=("move", "outcome"), device="cpu", folds=market["folds"],
                           train_start=TRAIN_START, timeframe="H1", hold=240, say=said.append)
    assert result == {"device": "cpu", "failures": []} and said[-1] == "smoke test passed" and sum("  ok  " in line for line in said) == 10
    # No number about any month is shown: a line names the family, the objective and the seconds it took.
    assert not any(word in " ".join(said) for word in ("pips", "correlation", "loss", "+0.", "-0."))
    assert (families.ROUNDS, families.PATIENCE, families.MAX_EPOCHS) == (40, 8, 2) and not list(tmp_path.iterdir())


# ----- the research engine takes a bundle in ----------------------------------


def _engine(market, tmp_path, said=None):
    return Engine(market["context"], market["tape"], screen_dir=tmp_path / "screen", memory_dir=tmp_path / "memory", out_dir=tmp_path / "engine",
                  say=(said.append if said is not None else (lambda line: None)))


def test_the_engine_counts_everything_a_bundle_tried_and_judges_each_model_like_its_own(market, trained, tmp_path, monkeypatch):
    inbox = tmp_path / "inbox"
    shutil.copytree(trained["out"], inbox / "colab_run_1")
    monkeypatch.setattr(sources, "catalog", lambda: [])
    said = []
    kwargs = dict(screen_dir=tmp_path / "screen", memory_dir=tmp_path / "memory", out_dir=tmp_path / "engine", context=market["context"], tape=market["tape"], pace=0.0,
                  import_legacy=False, transport=None, inbox=inbox, say=said.append)
    summary = run_engine(None, max_turns=12, **kwargs)
    assert summary["this_run"]["adopted"] == 12 and summary["this_run"]["errors"] == 0 and summary["turns"] == 12 and not any("refused" in line for line in said)
    lines = [json.loads(line) for line in (tmp_path / "screen" / EXPERIMENT_LOG).read_text(encoding="utf-8").splitlines()]
    kinds = [line["kind"] for line in lines]
    # Counted: every setting compared (2 linear, 3 lightgbm and 2 gru for each of three objectives), every model, and the test of every model's signal.
    assert (kinds.count("hyperparameter"), kinds.count("model_selection"), kinds.count("relationship_test")) == (21, 12, 12) and all(line["engine"] == "ml" for line in lines)
    screened = summary["everything_tried_N"] - len(lines)
    assert screened % 2 == 0 and research_count(tmp_path / "screen") == summary["everything_tried_N"] >= 45      # plus two variants for any model that was promoted

    engine = _engine(market, tmp_path)
    rows = [row for row in engine.memory.hypotheses() if row["source"].startswith("ml_")]
    assert sorted({row["source"] for row in rows}) == ["ml_ensemble", "ml_gru", "ml_lightgbm", "ml_linear"] and len(rows) == 12
    records = {record["id"]: record for record in (bundles.read_record(trained["out"], entry) for entry in bundles.read_manifest(trained["out"])["models"])}
    for row in rows:
        key = row["summary"]["expression_id"]
        record = records[key]
        assert row["definition"] == record["definition"] and row["category"] == "intraday" and row["summary"]["bundle"] == "colab_run_1" and row["summary"]["same_code_as_this_computer"]
        # What the run showed as a preview is what the engine computed for itself, on its own candles and costs.
        for name in ("events", "gross_pips", "cost_pips", "net_pips", "net_t"):
            assert row["summary"][name] == record["preview"]["pooled"][name]
        stages = [finding["stage"] for finding in engine.memory.findings(row["id"])]
        assert stages[:2] == ["training", "relationship"] and engine.memory.findings(row["id"])[0]["result"]["settings_counted"] == len(record["settings"])
        # The stored scores are the signal family `pred`: a buy at one typical size above the validation mean, a sell at one below.
        stamps, values = bundles.read_predictions(trained["out"], record)
        signal = signal_directions("pred", {"id": key, "k": 10, "follow": 1}, market["context"].signals["H1"].frame)
        at = np.isin((market["context"].signals["H1"].stamp_ns // 1000) * 1000, (stamps // 1000) * 1000)
        assert np.array_equal(signal[at], np.where(values >= 1.0, 1, np.where(values <= -1.0, -1, 0))) and not signal[~at].any()
    report = (tmp_path / "engine" / "REPORT.md").read_text(encoding="utf-8")
    assert "12 models taken in from training runs" in report and "| gru | H1 | 240 | outcome | 2 settings compared |" in report and "| ensemble | H1 | 240 | move | 3 models averaged |" in report
    assert "provisional" in report and "Not taken in" not in report
    engine.memory.close()

    # The same bundle again, and a second copy of it under another name: nothing is taken in twice and nothing is counted twice.
    shutil.copytree(trained["out"], inbox / "colab_run_1_again")
    before = research_count(tmp_path / "screen")
    again = run_engine(None, max_turns=0, **kwargs)
    assert again["this_run"]["adopted"] == 0 and again["everything_tried_N"] == before
    quiet = run_engine(None, max_turns=1, **{**kwargs, "inbox": tmp_path / "nothing_here"})
    assert quiet["this_run"]["adopted"] == 0 and quiet["turns"] == 1


def _reseal(folder: Path, record: dict) -> None:
    """Write a changed record back and make the manifest agree with it, as someone who wanted the change to pass would."""
    path = folder / "models" / f"{record['id']}.json"
    path.write_text(json.dumps(record, sort_keys=True), encoding="utf-8")
    manifest = json.loads((folder / "manifest.json").read_text(encoding="utf-8"))
    for entry in manifest["models"]:
        if entry["id"] == record["id"]:
            entry["record_sha256"], entry["predictions_sha256"] = sha256_bytes(path.read_bytes()), record["sha256"]
    (folder / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")


def test_a_bundle_that_is_not_what_this_research_would_have_made_is_refused_and_nothing_is_counted(market, trained, tmp_path):
    def copy(name: str) -> tuple:
        folder = tmp_path / "inbox" / name
        shutil.copytree(trained["out"], folder)
        manifest = bundles.read_manifest(folder)
        return folder, manifest, bundles.read_record(folder, manifest["models"][3])      # a lightgbm model with three settings

    engine = _engine(market, tmp_path)

    def refused(folder, record, words: str) -> None:
        with pytest.raises(BundleRefused, match=words):
            engine.adopt(folder, bundles.read_manifest(folder), bundles.read_record(folder, next(entry for entry in bundles.read_manifest(folder)["models"] if entry["id"] == record["id"])))

    # The predictions file was changed after the run.
    folder, manifest, record = copy("changed_scores")
    table = pd.read_parquet(folder / record["predictions"])
    table["z"] = table["z"] * 3.0
    table.to_parquet(folder / record["predictions"], index=False)
    refused(folder, record, "not the file its record lists")

    # A score for a bar inside the training window, with every hash made to agree.
    folder, manifest, record = copy("scores_for_training_months")
    table = pd.read_parquet(folder / record["predictions"])
    early = pd.DataFrame({"close_time": [market["hourly"]["close_time"].iloc[500]], "z": [2.5]})
    pd.concat([early.astype({"close_time": table["close_time"].dtype}), table], ignore_index=True).to_parquet(folder / record["predictions"], index=False)
    record["sha256"] = sha256_bytes((folder / record["predictions"]).read_bytes())
    _reseal(folder, record)
    refused(folder, record, "outside the three periods")

    # A score for a bar that is not a bar of this computer's candles.
    folder, manifest, record = copy("other_candles")
    table = pd.read_parquet(folder / record["predictions"])
    table["close_time"] = table["close_time"] + pd.Timedelta(minutes=7)
    table.to_parquet(folder / record["predictions"], index=False)
    record["sha256"] = sha256_bytes((folder / record["predictions"]).read_bytes())
    _reseal(folder, record)
    refused(folder, record, "candles do not have")

    # Another label limit, other periods, a setting that is not on the list, a setting left out so as not to be counted: each is another definition than this code writes.
    for name, change, words in (
        ("other_limits", lambda r: r["definition"]["limits"].update(percent=5.0), "differs .* in: limits"),
        ("other_periods", lambda r: r["definition"]["periods"][0].__setitem__(1, "2019-11-20T00:00:00+00:00"), "differs .* in: periods"),
        ("other_setting", lambda r: r["definition"]["search"]["settings"][1].update(num_leaves=255), "differs .* in: search"),
        ("uncounted_settings", lambda r: r.update(settings=[]), "lists none of them to be counted"),
        ("fewer_settings_listed", lambda r: r.update(settings=r["settings"][:2]), "not the ones this definition compares"),
        ("unknown_kind", lambda r: r["definition"].update(kind="oracle"), "unknown kind of model"),
    ):
        folder, manifest, record = copy(name)
        change(record)
        _reseal(folder, record)
        refused(folder, record, words)

    # An ensemble is taken in after its members, and only of members that are in memory.
    folder, manifest, _ = copy("ensemble_first")
    ensemble = bundles.read_record(folder, manifest["models"][-1])
    refused(folder, ensemble, "is not a model in research memory")

    # Nothing was written and nothing was counted for any of them.
    assert research_count(tmp_path / "screen") == 0 and not engine.memory.hypotheses() and not list((tmp_path / "memory" / "predictions").glob("*.parquet"))
    engine.memory.close()

    # A bundle written under another spec version is refused whole, a record that is not the one listed is refused alone, and the report says why.
    shutil.rmtree(tmp_path / "inbox")
    folder, manifest, record = copy("older_spec")
    stale = json.loads((folder / "manifest.json").read_text(encoding="utf-8"))
    stale["spec_version"] = "1.5"
    (folder / "manifest.json").write_text(json.dumps(stale), encoding="utf-8")
    folder, manifest, record = copy("swapped_record")
    (folder / "models" / f"{record['id']}.json").write_text(json.dumps({**record, "information": {"s0": 0.9, "s1": 0.9, "s2": 0.9}}), encoding="utf-8")
    said = []
    summary = run_engine(None, max_turns=11, screen_dir=tmp_path / "screen2", memory_dir=tmp_path / "memory2", out_dir=tmp_path / "engine2", context=market["context"], tape=market["tape"],
                         pace=0.0, import_legacy=False, transport=None, inbox=tmp_path / "inbox", say=said.append)
    # Eleven of the twelve are taken in from the second bundle; the ensemble that had the swapped model as a member is refused with it.
    report = (tmp_path / "engine2" / "REPORT.md").read_text(encoding="utf-8")
    assert summary["this_run"]["adopted"] == 10 and "Not taken in from `research/ml_inbox`" in report
    assert "`older_spec`: the bundle was written under spec 1.5" in report and f"`swapped_record/{record['id']}`: models/{record['id']}.json is not the file the manifest lists" in report
    assert "is not a model in research memory" in report and any("refused" in line for line in said)


# ----- getting the code to Colab ----------------------------------------------


def _pack_module():
    spec = importlib.util.spec_from_file_location("pack_colab", ROOT / "scripts" / "pack_colab.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_the_zip_for_colab_holds_code_and_the_schedule_and_nothing_that_must_stay_here(tmp_path):
    pack = _pack_module()
    repo = tmp_path / "repo"
    files = {
        "atlas/__init__.py": "", "atlas/research_engine/trainer.py": "x = 1\r\n", "atlas/atlas_core/version.py": 'EVALUATOR_VERSION = "9.9.9"\nSPEC_VERSION = "9.9"\n',
        "atlas/__pycache__/x.cpython-311.py": "", "atlas/notes.txt": "not code", "requirements/colab.txt": "lightgbm\n", "notebooks/colab_launcher.ipynb": "{}",
        "notebooks/scratch.ipynb": "{}", "docs/milestones/foundation_result.json": "{}", "data/financing/rebuilt/financing_schedule.csv": "date\n",
        "data/snapshot/parquet/EUR_USD/M5/2024/01/candles.parquet": "candles", "research/memory/memory.sqlite": "memory", ".env": "OANDA_TOKEN=secret", "atlas/.env": "x",
        "docs/DECISIONS.md": "text", "atlas_colab_snapshot.zip": "big",
    }
    for name, text in files.items():
        (repo / name).parent.mkdir(parents=True, exist_ok=True)
        (repo / name).write_text(text, encoding="utf-8", newline="")
    info = pack.pack(repo, tmp_path / "dist" / "atlas_colab_code.zip")
    with zipfile.ZipFile(info["out"]) as zipped:
        names = sorted(zipped.namelist())
        version = zipped.read("VERSION.txt").decode("utf-8")
    assert names == ["VERSION.txt", "atlas/__init__.py", "atlas/atlas_core/version.py", "atlas/research_engine/trainer.py", "data/financing/rebuilt/financing_schedule.csv",
                     "docs/milestones/foundation_result.json", "notebooks/colab_launcher.ipynb", "requirements/colab.txt"]
    assert "spec 9.9, evaluator 9.9.9" in version and info["spec"] == "9.9" and info["files"] == 8
    # Without the acceptance record or the schedule there is nothing to pack: Colab would refuse to start, or show no costs.
    (repo / "docs/milestones/foundation_result.json").unlink()
    with pytest.raises(FileNotFoundError):
        pack.pack(repo, tmp_path / "dist" / "second.zip")


def test_the_notebook_runs_the_training_engine_from_the_packed_code_and_writes_only_its_bundle():
    notebook = json.loads((ROOT / "notebooks" / "colab_launcher.ipynb").read_text(encoding="utf-8"))
    cells = ["".join(cell["source"]) for cell in notebook["cells"] if cell["cell_type"] == "code"]
    code = "\n".join(cells)
    # The code that runs is the zip that was packed, unpacked on Colab's own disk each time; an older copy on Drive is not used when the zip is there.
    first = cells[0]
    assert "atlas_colab_code.zip" in first and "/content/atlas_code" in first and first.index("extractall") < first.index("os.chdir") and "VERSION.txt" in first
    # A short check of every family before the long run, then the run, into one folder on Drive, which is all Colab writes.
    smoke, run = next(cell for cell in cells if "--smoke" in cell), next(cell for cell in cells if "--minutes" in cell)
    assert cells.index(smoke) < cells.index(run) and "research learn" in smoke and "research learn" in run and "ml_engine_results" in run
    assert "research discover" not in code and "research local" not in code and "research auto" not in code and ".sqlite" not in code and "M1" not in code
    assert "pip install" not in code and "install_requirements('requirements/colab.txt')" in code
    text = " ".join("".join(cell["source"]) for cell in notebook["cells"] if cell["cell_type"] == "markdown")
    assert "ml_inbox" in text and "counted" in text


# ----- getting the candles to Colab (V2.0.19) -----------------------------------


def _pack_data_module():
    spec = importlib.util.spec_from_file_location("pack_colab_data", ROOT / "scripts" / "pack_colab_data.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _month_file(path: Path, start, count: int, step: timedelta, *, drift: float = 0.0) -> None:
    times = pd.date_range(start, periods=count, freq=step, tz="UTC")
    bid = 1.1 + drift + np.arange(count) * 1e-5
    frame = pd.DataFrame({"open_time_utc": times, "close_time_utc": times + step, "complete": True})
    for side, base in (("bid", bid), ("ask", bid + 0.0002)):
        frame[f"{side}_o"], frame[f"{side}_h"], frame[f"{side}_l"], frame[f"{side}_c"] = base, base + 0.0003, base - 0.0003, base
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(path, index=False)


def test_the_candles_for_colab_are_one_file_a_year_of_what_training_reads_and_nothing_from_2024_or_m1(tmp_path):
    from atlas.local_research.discovery import discovery_files, read_candle_files

    pack = _pack_data_module()
    source = tmp_path / "parquet"
    steps = {"M1": timedelta(minutes=1), "M5": timedelta(minutes=5), "M15": timedelta(minutes=15), "H1": timedelta(hours=1), "H4": timedelta(hours=4), "D": timedelta(days=1)}
    for pair in ("EUR_USD", "GBP_USD", "EUR_GBP"):
        for timeframe, step in steps.items():
            for year in (2022, 2023, 2024):
                for month in (1, 2):
                    _month_file(source / pair / timeframe / str(year) / f"{month:02d}" / "candles.parquet", _dt(year, month, 3), 6, step, drift=0.01 * month)
    info = pack.pack(source, tmp_path / "dist" / "atlas_colab_data.zip", say=lambda _line: None)
    with zipfile.ZipFile(info["out"]) as zipped:
        names = sorted(name for name in zipped.namelist() if name.endswith(".parquet"))
        zipped.extractall(tmp_path / "out")
        assert all(entry.compress_type == zipfile.ZIP_STORED for entry in zipped.infolist())
    expected = sorted(f"parquet/{pair}/{timeframe}/{year}/candles.parquet" for pair, timeframe in pack.SERIES for year in (2022, 2023))
    assert names == expected and info["files"] == 20
    # The packed year reads back through the discovery loader exactly as its two monthly files do.
    for pair, timeframe in pack.SERIES:
        assert read_candle_files(discovery_files(tmp_path / "out" / "parquet", pair, timeframe)).equals(read_candle_files(discovery_files(source, pair, timeframe)))
    # A name for M1 or for 2024 on is refused even if it were asked for.
    with pytest.raises(ValueError):
        pack.entry_name("EUR_USD", "M1", 2023)
    with pytest.raises(ValueError):
        pack.entry_name("EUR_USD", "H1", 2024)


def test_the_notebook_unpacks_the_small_candle_zip_straight_into_the_cache():
    notebook = json.loads((ROOT / "notebooks" / "colab_launcher.ipynb").read_text(encoding="utf-8"))
    cell = next("".join(cell["source"]) for cell in notebook["cells"] if cell["cell_type"] == "code" and "unzip_with_progress(local_zip" in "".join(cell["source"]))
    assert "atlas_colab_data.zip" in cell and "atlas_colab_snapshot.zip" not in cell
    assert "unzip_with_progress(local_zip, cache_root" in cell and "prepare_discovery_cache(cache_root / 'parquet', cache_root)" in cell and "atlas_src" not in cell
