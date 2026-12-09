# Upgrade phases 3 to 6, first form: the research engine

9 December 2026, 17:20 UTC. Spec V2.0.16 and V2.0.17, evaluator 2.0.0. Reasons for each choice: `docs/DECISIONS.md`, "The research engine".

No rule of qualification changed, no cost changed, nothing was downloaded, no instrument was added, and no code that places an order exists.

## What exists now

| Part | Where | Phase of the brief |
|---|---|---|
| Expression language: 13 features, 8 functions, parsed against a whitelist, never executed | `atlas/research_engine/expressions.py` | 3 |
| Relationship test: mid move over the hold, estimated cost, by period; one counted experiment each | `relationships.py` | 3 |
| Research memory: SQLite and an append-only log; 882 earlier ideas entered | `memory.py`, `research/memory/` | 3 |
| Hypothesis sources: 83 written claims, the language model, a sampler | `hypotheses.py` | 3 |
| Holds of 7,200 and 14,400 minutes, stops to 360 pips, a 16-day execution tail | `atlas_core/rewards.py`, `local_research/evaluate.py` | 4 |
| Trained models as signals: ridge and boosted trees, walk-forward, outliers limited | `learning.py` | 5 |
| The loop, its report and status, restartable | `engine.py`, `atlas research discover` | 6 |
| Signal families `expr` and `pred`, proposed by the engine only | `local_research/dsl.py` | |
| Watchdog mode for the engine | `scripts/overnight_watchdog.ps1 -Mode engine` | 6 |

## What does not exist

- Allocation of effort by evidence. The loop rotates its sources in a fixed order.
- Symbolic regression or genetic search over expressions.
- The 195,649 trials of the stopped search as findings in memory.
- Dedicated H4 and daily models, and a daily signal entered in liquid hours instead of at the daily close.
- The machine learning engine of spec V2.0.11: other objectives, LightGBM, CatBoost, calibration, abstention, ablation of the support pairs, neural networks. torch here is still the CPU build.
- The report page of spec V2.0.13. The engine writes `research/engine/REPORT.md`.
- Anything for phases 7 to 9 beyond the rules that already stand. Nothing has qualified.

## Verification

- `.\.venv\Scripts\python.exe -m pytest tests -v --tb=line`: 185 passed in 26.72s. Log: `docs/milestones/pytest_v2_0.txt`. 19 of them are `tests/test_v20_engine.py`.
- What those 19 check: the language refuses anything outside its whitelist and executes nothing; no expression reads a later bar; a relationship test's move and cost match a hand calculation; a strategy is built only when the promotion rule is met; memory survives a restart and refuses a repeat; the loop takes its sources in turn, stops on the file, and goes on with the language model down; labels end when the hold ends; a model predicts only months it had not trained on, is counted as two experiments, and is not trained twice; outlier limits come from training rows only; one extreme bar does not decide a model.
- On real candles: the engine ran from 16:59 to 17:20 UTC with no error in its log and an empty stderr, across three restarts.

## A defect found and corrected during the run

The first 14 models were trained without limits on outliers. On hourly bars a few bars with almost no range decided the ridge fit, and the report showed a correlation of +0.346 and +0.464 between prediction and outcome in 2011 to 2016 where the rank correlation is +0.026 and -0.003. Corrected at 17:12 UTC: limits at the 1st and 99th percentile of each step's training rows, rank correlation in the report, all 14 trained again and counted again, the first 14 kept and re-measured by `scripts/remeasure_first_models.py`. No verdict changed.

## Results at 17:17 UTC

Research years 2011 to 2023, EUR_USD. A relationship is a mid-price move less an estimated cost. It is not a profit.

- Everything tried (N): 4,285. Luck hurdle: 4.09.
- Hypotheses tested by the engine: 308. 82 from the written catalog, 28 trained models, the rest from the language model and the sampler.
- Promoted to a strategy: 0. Passed the screen: 0. The book is empty. No profit is claimed.

| Verdict | Hypotheses |
|---|---|
| Unstable: the sign differs between periods | 210 |
| No information | 58 |
| Too little data | 25 |
| Weaker than costs | 10 |
| Wrong way in every period | 5 |

| Horizon | Tested | Best t after costs | Largest average move before costs, pips |
|---|---|---|---|
| Intraday, to 8 hours | 72 | -1.75 | 1.7 |
| Short swing, 8 to 48 hours | 156 | +0.60 | 9.6 |
| Swing, 2 to 5 days | 49 | +0.75 | 13.3 |
| Extended swing, 5 to 10 days | 31 | +0.43 | 24.6 |

Promotion needs a t of 2 and a positive move after costs in each of the three periods. The best so far, +0.75, is `ret(6) - gret(6)` on H4 bars held five days and traded against: +12.04 pips before costs, 8.14 of cost, and not the same sign in every period.

The 14 models with limits: none promoted, every one negative after costs, best t -0.01 (ridge, daily bars, five-day hold). The largest rank correlation between prediction and outcome in any period is +0.095 and the same model's other periods are +0.024 and +0.052. Neither kind of model is better throughout: the ridge is less negative on daily bars, the trees on H4 and H1 bars.

The legacy model of V1.5.11 on H4 under the V2.0 costs: 20 variants, none positive in all three periods, best t -1.84.

## Running

The engine is running under its watchdog. It tests about nine hypotheses a minute, and each one adds to N.

- Results: `research\engine\REPORT.md`, rewritten after every hypothesis.
- Stop: create `research\engine\STOP` and `research\engine\STOP_WATCHDOG`.
- Start again: delete both, then `powershell -NoProfile -ExecutionPolicy Bypass -File scripts\overnight_watchdog.ps1 -Mode engine`.

## For the owner

- Nothing from this session is committed. The package `atlas/data` (seven files) has never been in git and should be.
- The first commit tracks `Atlas Project v2.zip` (328 MB), which blocks a push.
