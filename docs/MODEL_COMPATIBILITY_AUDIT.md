# Model compatibility audit

Date of the code audit: 8 December 2026. No market-data model was trained.

## Qlib

- Repository: https://github.com/microsoft/qlib
- License: MIT (see `THIRD_PARTY_NOTICES.md`)
- Role in the Qlib benchmarks: a score per stock per day, evaluated with rank IC and a long-top-N equity portfolio on China A-share calendars (Alpha158 / Alpha360, CSI300).
- Decision: do not import Qlib and do not call `qlib.init`. The package is equity-oriented, optional GPU coverage is uneven, and its TFT entry is described by Qlib as a TensorFlow model. Atlas would have to delete cross-sectional ranking, the equity calendar, and the equity label before any Qlib object was safe, which removes the reason to take the dependency.
- `atlas.ml_research.qlib_adapter.qlib_runtime_status` records whether the import happens to succeed and always sets `adopted` to false. A multi-index label or a spec containing `Alpha158`, `Alpha360`, `CSI300`, or `cross_sectional_rank` raises.

## Adopted libraries

| Family | Implementation used | Reference | FX constraint |
| --- | --- | --- | --- |
| Ridge / logistic | NumPy closed form and IRLS | standard estimators | one target column |
| LightGBM | `lgb.train` booster, not the sklearn wrapper | Ke et al., NIPS 2017 | 1-d label, `deterministic=True`, one thread |
| XGBoost | `xgb.train` booster | Chen and Guestrin, KDD 2016 | 1-d label |
| CatBoost | `CatBoostRegressor` | Prokhorenkova et al., NeurIPS 2018 | `allow_writing_files=False` |
| DoubleEnsemble | Adapted from Qlib's MIT file, LightGBM base, `decay=0.5` | Zhang et al., ICDM 2020 | no `DatasetH`, no cross-section |
| TCN | Causal dilated Conv1d | Bai, Kolter, Koltun, 2018 | left padding only; a future mutation test covers earlier outputs |
| Attention LSTM | Dual-stage attention, stepped in time | Qin et al., IJCAI 2017 | hidden state sees only the current and past steps |
| Temporal Fusion Transformer | Compact PyTorch GRN, LSTM encoder, attention, quantile head | Lim et al., IJF 2021 | signature is `(past_market, future_calendar)` |

The sklearn wrappers of LightGBM and XGBoost were tried and rejected: LightGBM raised `scikit-learn is required` and XGBoost raised `sklearn needs to be installed`. The native booster APIs train without that dependency. That was observed in this environment, not assumed.

## Not adopted

- Qlib's Alpha158 feature set, China calendar, and rank labels.
- Qlib's TensorFlow TFT and its multi-stock benchmark configuration.
- Any claim that a bank's weights or a profitable institutional book is available.
- Market-regime classifiers.

Advanced sequence models are in the tree so the causality and export tests can run. They are not promoted over the linear and tree benchmarks. Promotion requires discovery-fold evidence that does not exist yet.

CPU reload of the ridge model matched. GPU parity was not run: the installed torch build is `2.15.0+cpu`.
