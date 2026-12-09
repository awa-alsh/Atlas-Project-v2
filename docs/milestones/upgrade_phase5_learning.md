# Upgrade phase 5: the machine learning engine, for Colab or this computer

9 December 2026, 19:00 UTC. Spec V2.0.18, evaluator 2.0.0. Reasons for each choice: `docs/DECISIONS.md`, "The machine learning engine for Colab".

No rule of qualification changed and no cost changed. No candle was downloaded and no instrument added. No code that places an order exists. One rule was added and it is stricter: a strategy on a model that came from a bundle is provisional until the model is trained again here.

## What exists now

| Part | Where |
|---|---|
| Nine model families and the settings each may be tried with: linear, XGBoost, LightGBM, CatBoost, residual network, temporal convolutions, GRU, LSTM, transformer | `atlas/research_engine/families.py` |
| Three objectives (move, direction, outcome of a fixed exit), searches inside each training window, the ensemble, the bundle, resuming, the smoke test | `atlas/research_engine/trainer.py` |
| Reading and checking a bundle; the inbox | `atlas/research_engine/bundles.py` |
| Taking a model in: the count, memory, the relationship test, the screen | `atlas/research_engine/engine.py` (`adopt`, `_judge_model`) |
| `atlas research learn`; `--inbox` on `atlas research discover` | `atlas/cli.py` |
| One zip of code for Colab; the notebook that runs it | `scripts/pack_colab.py`, `notebooks/colab_launcher.ipynb` |
| Protected: the bundle folders and the notebook | `atlas/atlas_core/protected.py` |

## What does not exist

- A run on Colab. Nothing here has been executed on a Colab machine or on any graphics card.
- Calibrated probabilities, quantiles, abstention beyond the threshold.
- A model that accepts or rejects Engine A's signals.
- The retraining check for a bundle's model that passes the screen, as a command. Nothing has passed.
- torch with CUDA on this computer.

## Verification

- `.\.venv\Scripts\python.exe -m pytest tests -v --tb=line`: 218 passed in 66.84s. Log: `docs/milestones/pytest_v2_0.txt`. 33 of them are `tests/test_v20_learning.py`.
- Under pandas 2.2.3, numpy 2.0.2, pyarrow 23.0.1 and numba 0.61.2, the versions nearest to what `requirements/colab.txt` says Colab has: the 66 tests of the four files that touch this code pass.
- `atlas research learn --smoke` on the real candles: all nine families fit for all three objectives, here and under the older libraries. It shows no result and nothing is counted for it.
- The packed zip, unpacked into a folder of its own, passes the acceptance gate, finds the financing schedule and runs.
- The same 21 models trained here and from the zip under the older libraries: identical on daily and four-hour bars; on hourly bars a largest difference of 0.018 in a score, from one feature on 122 bars of 2011 where the price had not moved.
- The whole path on real candles: 21 linear models trained in 60 seconds, copied to `research/ml_inbox/pc_linear_baselines`, taken in by the running engine in under a minute with nothing refused, and each of the 21 previews equal to the engine's own test in every number.

## Results

Research years 2011 to 2023, EUR_USD. A relationship is a mid-price move less an estimated cost. It is not a profit.

The 21 linear models (seven timeframes and holds, three objectives, three penalties compared):

- Promoted to a strategy: 0. Every one is negative after costs.
- Verdicts: unstable across periods 14, no information 5, weaker than costs 2.
- Best t after costs: -0.48 (direction, daily bars, five-day hold).
- Rank correlation between prediction and outcome in any period: -0.065 to +0.116.
- Counted: 105 experiments. N went from 4,811 to 4,916.

Nothing has passed the screen. The book is empty. No profit is claimed.

## What a run on Colab adds to N

| Search | Settings compared for the linear model, each kind of trees, each network | Added to N by the whole plan | Hurdle after it, from N of 4,811 |
|---|---|---|---|
| small | 2, 3, 2 | 861 | 4.16 |
| standard | 3, 6, 4 | 1,281 | 4.18 |
| large | 5, 12, 8 | 2,121 | 4.21 |

105 of the standard run's 1,281 are the linear models above and are not counted twice.

## For the owner

1. Upload `dist\atlas_colab_code.zip` to `MyDrive/atlas/` on Google Drive. If `atlas_colab_snapshot.zip` is not there yet, upload it too (498 MB, in the project folder).
2. Open `notebooks/colab_launcher.ipynb` in Colab with a GPU runtime and run all.
3. Copy `MyDrive/atlas/ml_engine_results` into `research\ml_inbox\`, whatever it found.

Left on this computer by the testing: a Python environment with Colab's library versions in `%TEMP%\atlas_colab_env`, about 2 GB. It can be deleted.

Open question, for the owner: `z(n)` and the other ratios to a rolling standard deviation have no stable value on bars where the price has not moved. The effect measured is 122 hourly bars of 2011. Making them stable is a change to a feature every tested hypothesis is defined by.
