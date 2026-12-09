"""Reading a training run's bundle on this computer (spec V2.0.18).

A bundle is written by `trainer.run_training`, usually on Colab, and copied by
the owner into `research/ml_inbox/`. The research engine takes it in one model
at a time (`Engine.adopt`). This module only reads and checks; it writes
nothing and counts nothing.

What is checked before a model is taken in:

- the bundle was written under this spec and evaluator version;
- the record and the predictions file are the bytes the manifest lists;
- the model's definition is exactly what this computer's code would have
  written for that family, objective, timeframe, hold and number of settings,
  on the screen's own periods. A bundle from other periods, other features,
  another label or another list of settings is refused;
- every prediction is for a bar this computer has, inside one of the three
  periods, and is a finite number. A prediction for a month a model could
  have trained on is refused.

What cannot be checked here is that the predictions really came from the
training the record describes. That is why a strategy that passes the screen
on a bundle's model is provisional until the model has been trained again on
this computer from the same definition (spec V2.0.18).
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from atlas.atlas_core.version import EVALUATOR_VERSION, SPEC_VERSION
from atlas.hashing import sha256_bytes
from atlas.research_engine import families, trainer

DEFAULT_INBOX = Path("research") / "ml_inbox"


class BundleRefused(ValueError):
    """A bundle, or one model of it, is not something this computer's research may take in."""


def read_manifest(folder: Path) -> dict:
    path = Path(folder) / trainer.MANIFEST
    try:
        manifest = json.loads(path.read_text(encoding="utf-8"))
    except Exception as exc:
        raise BundleRefused(f"{path} cannot be read: {exc.__class__.__name__}") from exc
    if manifest.get("format") != trainer.BUNDLE_FORMAT:
        raise BundleRefused(f"{path} is not a bundle of format {trainer.BUNDLE_FORMAT}")
    if manifest.get("spec_version") != SPEC_VERSION or manifest.get("evaluator_version") != EVALUATOR_VERSION:
        raise BundleRefused(f"the bundle was written under spec {manifest.get('spec_version')} and evaluator {manifest.get('evaluator_version')}; "
                            f"this computer is at {SPEC_VERSION} and {EVALUATOR_VERSION}")
    return manifest


def read_record(folder: Path, entry: dict) -> dict:
    path = Path(folder) / entry["record"]
    if not path.exists():
        raise BundleRefused(f"{entry['record']} is listed in the manifest and is not in the folder")
    raw = path.read_bytes()
    if sha256_bytes(raw) != entry["record_sha256"]:
        raise BundleRefused(f"{entry['record']} is not the file the manifest lists")
    record = json.loads(raw.decode("utf-8"))
    if int(record["id"]) != int(entry["id"]) or record.get("sha256") != entry["predictions_sha256"]:
        raise BundleRefused(f"{entry['record']} does not describe the model the manifest lists")
    return record


def read_predictions(folder: Path, record: dict) -> tuple:
    """(bar close times in nanoseconds, scores) of a model, after the file has been checked against its hash."""
    path = Path(folder) / record["predictions"]
    if not path.exists():
        raise BundleRefused(f"{record['predictions']} is not in the folder")
    if sha256_bytes(path.read_bytes()) != record["sha256"]:
        raise BundleRefused(f"{record['predictions']} is not the file its record lists")
    table = pd.read_parquet(path).sort_values("close_time")
    stamps = pd.to_datetime(table["close_time"], utc=True).to_numpy(dtype="datetime64[ns]").astype(np.int64)
    return stamps, table["z"].to_numpy(dtype=float)


def check_definition(record: dict, folds, known_members=None) -> None:
    """Refuse a record whose definition this computer's code would not have written."""
    given = record["definition"]
    try:
        if given.get("kind") == "searched_walk_forward_model":
            expected = trainer.model_definition(given["model"], given["objective"], given["timeframe"], given["hold"], folds, given["feature_set"], len(given["search"]["settings"]))
            listed = [setting["definition"] for setting in record.get("settings", [])]
            wanted = [trainer.setting_definition(given["model"], given["objective"], given["timeframe"], given["hold"], folds, given["feature_set"], setting)
                      for setting in expected["search"]["settings"]]
            if listed and listed != wanted:
                raise BundleRefused("the settings listed are not the ones this definition compares")
            if not listed and len(wanted) > 1:
                raise BundleRefused("the model compared several settings and the record lists none of them to be counted")
        elif given.get("kind") == "model_ensemble":
            expected = trainer.ensemble_definition(given["objective"], given["timeframe"], given["hold"], folds, given["feature_set"], given["members"])
            if len(given["members"]) < 2:
                raise BundleRefused("an ensemble has at least two members")
            if known_members is not None:
                for member in given["members"]:
                    about = known_members(int(member))
                    if about is None:
                        raise BundleRefused(f"member {member} of the ensemble is not a model in research memory")
                    if (about.get("objective", "move"), about.get("timeframe"), int(about.get("hold")), about.get("feature_set", "all")) != \
                            (given["objective"], given["timeframe"], int(given["hold"]), given["feature_set"]):
                        raise BundleRefused(f"member {member} of the ensemble answers another question")
        else:
            raise BundleRefused(f"unknown kind of model {given.get('kind')!r}")
    except BundleRefused:
        raise
    except (KeyError, TypeError, ValueError) as exc:
        raise BundleRefused(f"the definition is not one this version writes: {exc}") from exc
    if given != expected:
        different = sorted(name for name in set(given) | set(expected) if given.get(name) != expected.get(name))
        raise BundleRefused(f"the definition differs from what this computer's code writes in: {', '.join(different)}")
    if record.get("family") != given["model"] or record.get("family") not in families.FAMILIES + ("ensemble",):
        raise BundleRefused("the record names another model family than its definition")


def check_predictions(stamps: np.ndarray, values: np.ndarray, bar_ns: np.ndarray, periods: list) -> None:
    """Refuse predictions that are not out-of-sample scores for this computer's bars."""
    if len(stamps) == 0:
        raise BundleRefused("the model made no prediction")
    if not np.isfinite(values).all():
        raise BundleRefused("a prediction is not a finite number")
    if len(np.unique(stamps)) != len(stamps):
        raise BundleRefused("a bar has two predictions")
    inside = np.zeros(len(stamps), dtype=bool)
    for _, first, last in periods:
        inside |= (stamps >= first) & (stamps <= last)
    if not inside.all():
        raise BundleRefused(f"{int((~inside).sum())} predictions lie outside the three periods; a model is judged only on months it had not trained on")
    known = (np.asarray(bar_ns, dtype=np.int64) // 1000) * 1000
    if not np.isin((stamps // 1000) * 1000, known).all():
        raise BundleRefused("a prediction is for a bar this computer's candles do not have")


class Inbox:
    """The bundles waiting in a folder, and the next model to take in. Reads each record once."""

    def __init__(self, folder: Path = DEFAULT_INBOX):
        self.folder = Path(folder)
        self.refused: dict = {}          # bundle or model -> why it was refused, for the report
        self._seen: set = set()          # (bundle, model id) already offered in this run
        self._manifests: dict = {}       # bundle -> (mtime, manifest or None)

    def _manifest(self, bundle: Path) -> dict | None:
        path = bundle / trainer.MANIFEST
        try:
            stamp = path.stat().st_mtime_ns
        except OSError:
            return None
        cached = self._manifests.get(bundle.name)
        if cached is None or cached[0] != stamp:
            try:
                manifest = read_manifest(bundle)
                self.refused.pop(bundle.name, None)
            except BundleRefused as exc:
                manifest = None
                self.refused[bundle.name] = str(exc)
            self._manifests[bundle.name] = (stamp, manifest)
        return self._manifests[bundle.name][1]

    def next(self, knows) -> tuple | None:
        """(bundle folder, manifest, record) of the next model that `knows(definition)` says is not in memory yet, or None."""
        if not self.folder.exists():
            return None
        for bundle in sorted(path for path in self.folder.iterdir() if path.is_dir()):
            manifest = self._manifest(bundle)
            if manifest is None:
                continue
            for entry in manifest.get("models", []):
                key = (bundle.name, int(entry["id"]))
                if key in self._seen:
                    continue
                self._seen.add(key)
                try:
                    record = read_record(bundle, entry)
                except BundleRefused as exc:
                    self.refused[f"{bundle.name}/{entry['id']}"] = str(exc)
                    continue
                if knows(record["definition"]):
                    continue
                return bundle, manifest, record
        return None

    def refuse(self, bundle: Path, record: dict, reason: str) -> None:
        self.refused[f"{Path(bundle).name}/{record['id']}"] = reason
