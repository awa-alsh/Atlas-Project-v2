"""The one validation of four unqualified models (spec V2.0.23). Synthetic arrays only."""

from __future__ import annotations

from datetime import datetime, timezone

import numpy as np
import pandas as pd
import pytest

from atlas.atlas_core.splits import DISCOVERY_END, VALIDATION_START
from atlas.atlas_core.timealign import ns
from atlas.research_engine import learning, trainer
from atlas.validation import model_check
from atlas.validation.scoring import validation_fold

UTC = timezone.utc


def _fold():
    return validation_fold(datetime(2026, 11, 30, 23, 59, 59, tzinfo=UTC))


def test_a_refit_is_a_new_definition():
    definition = {"kind": "searched_walk_forward_model", "model": "gru", "periods": [["s2021_2023", "2020-12-31", "2021-01-01", "2023-12-31"]]}
    refit = model_check.refit_definition(definition, _fold())
    assert learning.model_id(refit) != learning.model_id(definition)
    assert refit["refit_of"] == definition
    assert refit["periods"][0][0] == "v2024_on"


def test_the_refit_trains_on_nothing_resolved_after_2023():
    days = pd.date_range("2005-01-03", "2026-11-30", freq="D", tz=UTC)
    decision_ns = days.to_numpy(dtype="datetime64[ns]").astype(np.int64)
    label_end_ns = decision_ns + 10 * 86_400 * 10**9
    rng = np.random.default_rng(1)
    labels = {"target": rng.normal(size=len(days)), "label_end_ns": label_end_ns}
    matrix = rng.normal(size=(len(days), 3)).astype(np.float32)
    step = trainer.prepare_step(matrix, labels, decision_ns, "move", _fold(), datetime(2005, 1, 1, tzinfo=UTC))
    trained = step["fit"] | step["stop"]
    assert trained.any() and step["predict"].any()
    assert label_end_ns[trained].max() <= ns(DISCOVERY_END)
    assert decision_ns[step["predict"]].min() >= ns(VALIDATION_START)
    assert not (trained & step["predict"]).any()


def test_it_runs_once(tmp_path):
    (tmp_path / model_check.RESULT).write_text("{}", encoding="utf-8")
    with pytest.raises(RuntimeError, match="not run again"):
        model_check.run(tmp_path / "no_data", tmp_path / "no_bundle", out_dir=tmp_path)


def test_the_four_models_are_fixed():
    assert model_check.MODELS == (("tcn", "direction", "D", 14400), ("gru", "direction", "D", 7200), ("mlp", "move", "D", 14400), ("gru", "move", "D", 7200))
