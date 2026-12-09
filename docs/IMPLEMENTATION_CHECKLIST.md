# Implementation checklist

Spec: `ATLAS_MASTER_SPEC.md`, the V1.1 text with the V1.2, V1.3, V1.4, V1.5 and V2.0 amendments. Evaluator `2.0.0`.

Acceptance command:

```text
.\.venv\Scripts\python.exe -m pytest tests -v --tb=line
```

Result on this machine on 9 December 2026, 21:28 UTC (Python 3.11.9, Windows, pytest 9.2.0):

```text
232 passed in 88.48s
```

Log: `docs/milestones/pytest_v2_0.txt`. Earlier logs: `pytest_v1_1.txt` (26 passed, V1.1), `pytest_v1_3.txt` (54 passed, part-way through V1.3), `pytest_v1_4.txt` and `pytest_v1_5.txt` (155 passed, V1.5). CUDA: not installed (`torch 2.15.0+cpu`).

Sections A to G were written for V1.1 and are kept as the record of that milestone. Where they describe the discovery rank, the 8% halt during discovery or the M1 check, the V1.3 and V1.4 sections replace them; where any section describes the financing proxy, two traded pairs or a daily floor above ten, the V2.0 section at the end replaces it. Reasons and evidence are in `docs/DECISIONS.md`.

## A — repository, config, fixtures

- [x] Python 3.11 package, pinned Windows CPU requirements, Colab and CUDA notes
- [x] `.env.example` without a secret, `.gitignore` for data, ledgers, and weights
- [x] Frozen defaults in `configs/v1_1.yaml`
- [x] Hand-calculated execution fixtures in `tests/test_simulator_hand.py`

Evidence: 14 simulator tests passed inside the 26-test run, including the literal long target of 75 USD and the compounded second trade of 75.561 USD.

## B — three-instrument OANDA acquisition

- [x] Read-only client for `GET /v3/instruments/{instrument}/candles`
- [x] Page size capped at 5000; `count` is not sent with both `from` and `to`
- [x] Retry on 429/5xx/timeout, honor `Retry-After`, stop on 401/403
- [x] Duplicate boundary candles dropped; non-advancing pages raise
- [x] Independent manifests; one instrument can fail without deleting the others
- [x] Quarantine instead of repair; weekend gaps distinguished from open-market holes
- [x] Parquet partitions, checksums, freeze, resume-oriented manifest
- [ ] Live practice-host probe and real coverage report

Evidence: `test_pagination_retry_duplicates_and_three_instruments`, `test_validation_quarantine_gaps_and_roundtrip`, `test_three_instrument_download_and_aggregation` passed. No broker response was fabricated.

## C — shared simulator

- [x] Decimal-exact tick accounting at 1e-8
- [x] Bid/ask side, slippage, fees, financing proxy, gap stops, ambiguous stop/target
- [x] Sizing, margin cap, zero-size rejection, compounding, drawdown, no overlap, no martingale
- [x] Numba kernel matched the reference on a randomized 80-bar tape
- [x] Non-EUR_USD intents rejected

Evidence: `tests/test_simulator_hand.py` and `test_reference_numba_parity_and_identical_intents` passed.

## D — leakage, metrics, cross-market contract

- [x] Discovery / 2024 / 2025+ split and path firewall
- [x] Label purge at fold and year boundaries
- [x] Qualification can be unqualified with a non-zero raw rank
- [x] Causal returns, as-of higher-timeframe join, SMT, delayed pivots, triangle residual
- [x] Missing auxiliary inputs abstain; EUR_USD-only frames still build
- [x] Ablation budgets are forced to match

Evidence: feature, label, qualification, snapshot, and ablation tests passed inside `tests/test_v11_contract.py`.

## E — local engine

- [x] Bounded DSL families and one-restriction calendar gate
- [x] SQLite ledger, incompatible-resume refusal, stale RUNNING recovery
- [x] Deterministic search replay does not duplicate completed hashes
- [x] Ollama proposals are schema-checked; shell/code proposals are rejected; outage does not stop search
- [x] Untrusted code execution raises `ApprovalRequired`
- [x] Continuous search on a real pre-2024 OANDA snapshot (V1.3 and V1.4 runs, below)

Evidence: `test_local_ledger_ollama_and_search` passed on a synthetic 2019 tape.

## F — published models and ablations

- [x] Ridge, LightGBM, XGBoost, and CatBoost on a single target
- [x] DoubleEnsemble adapted from the MIT Qlib implementation, without Qlib's equity dataset
- [x] Causal TCN, dual-stage attention LSTM, and a compact TFT with calendar-only future inputs
- [x] Qlib import is not required and cross-sectional labels are rejected
- [x] Checkpoint checksum, train-only scaler, train-only threshold calibration
- [x] Ablations A–D and E on/off
- [x] `atlas research ml` trains ridge and LightGBM on pre-2024 EUR_USD M5, writes `research/ml`, and resumes from checksummed state
- [x] Colab launcher copies only pre-2024 M5 and higher, verifies the cache hash, and publishes result checksums
- [ ] GPU parity. This machine has no CUDA device, so none was reported

Evidence: `test_models_adapter_ablation_and_checkpoint` and `tests/test_ml_colab.py` passed. The notebook is `notebooks/colab_launcher.ipynb`.

## G — first discovery report

- [x] Pre-2024 EUR_USD M5 tape only. 2024 and 2025 files were not opened. 1,430,870 rows, 6 May 2002 through 29 December 2023.
- [x] Nine fixed M5 baselines. Three were rejected by the DSL bounds before any backtest (`momentum` lookback 48, `ma_trend` fast 24, `breakout` lookback 48).
- [x] The other six were scored on the 2017–2018, 2019–2020, and 2021–2023 folds with the shared simulator.
- [x] Selector result: `NO_QUALIFIED_MODEL`. Every tested baseline had a negative monthly geometric return and a drawdown above 8% in each fold. The 8% gate also stopped later entries, so those books did not stay active for the whole fold.
- [x] Validation. Replaced by the V1.5.2 validation score on 2024 to November 2026; first run 9 December 2026.
- [x] Holdout. Withdrawn by V1.5.2: 2025 and 2026 are part of the validation window. No untouched history remains.
- [ ] Deployment beyond the interface in `atlas/deployment/interface.py`.

Evidence: `research/discovery/m5_baseline_report.json`. It was produced under the retired rank and with the 8% halt on, and is kept as written. `python -m atlas research local` now runs the V1.4 search instead. This score is not a realized return.

The validate and holdout commands can record a one-shot receipt. They do not search parameters. A second receipt is rejected. That gate was tested. It is not a market evaluation.

## V1.3 — one score, seeds, M1 stop check

- [x] One discovery score, `eligible_month_geometric_v1`, read by `assess_folds`, the search, the ledger and the report page. `slice_monthly_return` and `raw_rank` are gone
- [x] Evidence floor: a fold with fewer than 21 closed trades means no score, not 0.0
- [x] Drawdown measured on the unhalted path and applied as a gate; the score is kept
- [x] M1 stop check on the stop price the kernel stored, with the windows of spec V1.3.5
- [x] Best-so-far per slice and per lineage; seeds are lineage incumbents only; a record moves only on a strictly higher score under the same objective and cost model
- [x] Stop, reward-to-risk, hold and direction searched for every family; M5 first, then M15 to D; candidate id records the timeframe; M1 refused
- [x] `time_of_day`, `smt` and `triangle` signal fixes
- [x] Simulator: stop and target on every trade, per-intent flag rebuild removed, P&L unchanged
- [x] ML: labels from the model's own stop, target and hold under the kernel's exit rules; orders checked against the labels; purge by the time the outcome resolved; one score per model
- [x] Colab: chunked copy with progress before unzip; Torch, pandas, numba, pyarrow and numpy pinned; a ledger on Google Drive is refused
- [x] V1.3 run recorded: 25,393 trials, 1,573 qualified, 95 at 0.01 or more, all month books

Evidence: `tests/test_v13_objective.py` (25 tests: score, gates, drawdown, best-so-far, seeds, adoption, M1 windows, reference and numba parity with costs) and `tests/test_v13_engines.py` (18 tests: signals, evaluation path, higher-timeframe causality, labels against `simulate`, fold purge, Colab copy and install, report page). Nine values logged by the old code reproduced to the last digit. Run facts and the checks on the shortlist are in `docs/DECISIONS.md`, "The V1.3 run" and "What the V1.3 run does and does not show".

## V1.4 — ten trades a year, combined families

- [x] At least 10 closed trades in every test year, counted by the year the order was decided, as the second part of the evidence floor
- [x] 55 two-family combinations that trade where both parts agree on the same bar
- [x] Report page says what a qualified row is, shows the months a score rests on, and shows the shortlist checks when they have been run
- [x] V1.4 run recorded: 51,959 trials in 25 minutes, 2,704 qualified, 213 at 0.01 or more, all month books; shortlist checks in `research/discovery/reports/shortlist_discovery_v14.json`
- [x] Trade floor scaled to how often a model is meant to trade (owner's request of 04:39 UTC). Done in V1.5.1, see below

Evidence: `tests/test_v14_rules.py` (8 tests).

## V1.5 (9 December 2026)

- [x] V1.5.1 trade floor: `trade_floor` in `atlas/atlas_core/metrics.py`, applied per test year in `DiscoveryContext.evaluate`. Tests: `tests/test_v15_rules.py`
- [x] V1.5.2 validation score: `atlas/validation/scoring.py`. One fold, 1 January 2024 to 30 November 2026. Each candidate validated once; results in `research/validation/validation_scores.json`; every opening in `research/validation/access_log.jsonl`
- [x] The search cannot reach it: the discovery loaders still refuse 2024, and a test scans the search, ML, core and execution packages for imports of the validation modules
- [x] V1.5.3 account figure: built, run once, then withdrawn by the owner (05:39 UTC). `atlas/validation/account.py` stays for the date rule (`day_table`); nothing runs the simulation
- [x] V1.5.5 refresh: `atlas report refresh --data data/snapshot [--once] [--every MINUTES] [--poll SECONDS]`, `atlas/validation/refresh.py`. A new slice leader is validated within 20 seconds; slow checks every 60 minutes. Stop file: `research/discovery/STOP_REFRESH`
- [x] Overnight watchdog: `scripts/overnight_watchdog.ps1` restarts the search or the refresh if its process dies, and keeps Windows awake
- [x] Report page: validation score and result beside each slice's best model, and the count of validated models. No account block
- [x] Acceptance: 155 passed in 20.92s, `docs/milestones/pytest_v1_5.txt`
- [x] First validation run recorded in `docs/DECISIONS.md`
- [x] V1.5.6 persistence test: `atlas report persistence`, `atlas/local_research/persistence.py`. Result on the V1.5 ledger: early winners do not stay ahead
- [x] V1.5.6 continuous search stopped at 107,944 trials (stop files in `research/discovery`); ledger kept
- [x] V1.5.6 idea screen: `atlas research screen --idea NAME`, `atlas/local_research/screen.py`, screen-only `clock` signal, `atlas report validate-screen`. Tests: `tests/test_v15_screen.py`
- [x] First three ideas screened (124 variants): none passed
- [x] V1.5.7 building blocks for the screen: `prev_day_break`, `session_range_break`, filters `hours` and `turn_of_month` (`atlas/local_research/dsl.py`)
- [x] V1.5.7 autonomous loop: `atlas research auto` (`atlas/local_research/autoscreen.py`): written backlog, local model through Ollama, seeded sampler
- [x] V1.5.7 validation of what passes, in a separate process: `atlas report validate-screen --watch` (`atlas/validation/screen_watch.py`)
- [x] Page section for the idea screen; watchdog `-Mode screen`
- [x] Backlog of ten written ideas screened (274 variants): none passed
- [x] Loop check of 06:23 UTC: requests to the model rotate a focus over every building block; every fourth turn the program refines the closest ideas one step at a time (`refined_idea`); 1.5x cost tapes built in whole ticks, equal to the official transform on real candles
- [x] V1.5.10 measures per variant: trades per month, R per trade, R per month, correlation with the book (`screen.summarise`)
- [x] V1.5.9 book simulator on `atlas.execution.simulate`: members added, cap of four open positions, 15% halt, risk sized to a 12% fall (`atlas/local_research/book.py`, `atlas report book`). Tests: `tests/test_v15_book.py`
- [x] Page headline: book return per month at sized risk; R columns for the closest ideas
- [x] Checkpoint A reported: the book is empty
- [x] V1.5.12 price-structure blocks: `swing_break`, `liquidity_sweep`, `fvg`, `order_block` (`atlas/local_research/structure.py`); known-answer and no-look-ahead tests (`tests/test_v15_structure.py`); four written ideas screened, none positive per trade
- [x] V1.5.8 GBP_USD in the simulator, candidates, contexts, book and validation (`tests/test_v15_pairs.py`); `atlas research crosspair`; the twelve closest EUR_USD ideas run on GBP_USD unchanged: none holds
- [ ] V1.5.8 EUR_GBP: refused by the simulator until its profit is converted from pounds. Not built
- [x] V1.5.15 the idea loop on EUR_USD and GBP_USD in turn; what passes on one is run on the other at once; M15 to D signals
- [x] V1.5.15 refinement alternates between t and R per month; the model is steered to 15+ trades a month; building-block scoreboard on the page
- [x] V1.5.13 blocks: `tight_spread`, `no_rollover`, `nth_weekday`, `turn_of_quarter`, `partner_move`, `prev_week_break`, `weekend_gap`; V1.5.14 stops sized to the recent range (`tests/test_v15_phase2.py`)
- [x] Idea list cleared at 07:16 UTC (archived); the count of variants judged kept
- [x] V1.5.11 prediction model: walk-forward gradient-boosted trees on the local graphics card (`atlas/ml_research/predictor.py`, `atlas research model`, `tests/test_v15_model.py`); 80 variants on two pairs and two timeframes screened, none passed; small edge before costs, well below the cost per trade
- [x] Checkpoint C reported
- [ ] Book validated once on 2024 onward. Not built; the book is empty
- [ ] An idea that passes the screen. None so far
- [ ] V1.5.4 practice-account order script. Not written yet. Nothing that places an order has been run
- [ ] A qualified model that also passes validation with a score of 0.01 or more. None so far

## Research architecture upgrade (`UPGRADE.md`)

The spec is V2.0 from Phase 2. The map of what exists and what is planned is `docs/ARCHITECTURE.md`.

- [x] Phase 1, audit (9 December 2026). Record: `docs/milestones/upgrade_phase1_audit.md`. Evidence: `research/audit/`. Tool: `scripts/audit_costs.py`. 155 tests passed; no rule, cost, ledger or spec text changed
- [x] Owner decision (15:30 UTC): the daily trade floor becomes 10 closed trades in every test year. Recorded in `docs/DECISIONS.md`; not in the spec or the code yet
- [x] Owner decision (15:30 UTC): look for OANDA's own historical financing rates and download them if they exist; the proxy stays until they are tested
- [x] OANDA's published financing rates saved: 364 dates, 10 December 2025 to 8 December 2026, `data/financing/oanda_published/division1_group1/` (`scripts/fetch_oanda_financing.py`). OANDA publishes the last 365 days only
- [x] Owner decision (15:45 UTC): rebuild the financing of 2011 to 2023 from OANDA's method and central-bank rates, tested against the saved year, with a safety margin
- [x] Owner's division: OANDA Europe or UK. Division 4 saved (`division4_group1`); every row equals division 1
- [x] Financing schedule rebuilt and tested (`scripts/rebuild_financing.py`, `data/financing/rebuilt/`): fee 1.00% and margin 0.75% a side, no credits; never cheaper than OANDA on EUR_USD in the saved year
- [x] Phase 2, architecture (9 December 2026). Record: `docs/milestones/upgrade_phase2_architecture.md`
  - [x] Spec V2.0.1 to V2.0.15 written; conflicting earlier sections marked; `docs/DECISIONS.md`, "Decisions for V2.0", with previous rule, new rule, reason, components and verification for each change
  - [x] V2.0.2 one traded pair: `assert_simulated_instrument` refuses GBP_USD and EUR_GBP; the loop runs on EUR_USD alone
  - [x] V2.0.3 daily trade floor capped at 10 a year (`trade_floor`)
  - [x] V2.0.4 financing schedule in both kernels, pinned by hash (`atlas_core/financing.py`, `policy.py`); cost model `4b56529961772ddb`; fixtures unchanged under the constant rates
  - [x] V2.0.4 verified on real candles: 823,194 probe trades, identity exact, `research/audit/cost_audit_v20.json`
  - [x] V2.0.7 count of everything tried: `atlas_core/accounting.py`, `research/screen/experiments.jsonl`, a second look under a new cost model counted
  - [x] V2.0.9 protected infrastructure: `atlas_core/protected.py`; `AGENTS.md`, `CLAUDE.md`, `.cursor/rules/atlas-protected-rules.mdc`
  - [x] `docs/ARCHITECTURE.md`, `configs/v2_0.yaml`, README
  - [x] The idea loop stopped by stop files in `research/screen`; its instructions to the model brought into line with V2.0
  - [x] `.gitignore` no longer hides `atlas/data`
  - [x] Acceptance: `docs/milestones/pytest_v2_0.txt`, `foundation_result.json` for spec 2.0
- [ ] Owner: commit `atlas/data` (seven files that were never in git) and decide what to do about `Atlas Project v2.zip` in the first commit, which is what makes the push fail
- [x] Phase 3, first form (9 December 2026, spec V2.0.16). Record: `docs/milestones/upgrade_phase3_engine.md`
  - [x] Expression language: whitelisted parser, causal features, standardized signal, content-addressed registry (`atlas/research_engine/expressions.py`); signal family `expr`
  - [x] Relationship test: mid move and estimated cost by period, counted as an experiment (`relationships.py`); promotion rule; the opposite claim as its own counted hypothesis
  - [x] Research memory: SQLite plus an append-only log, relations, statuses, kinds of failure; 882 earlier ideas entered (`memory.py`, `research/memory/`)
  - [x] Hypothesis sources: written catalog of 83, the language model through a parsed reply, a sampler (`hypotheses.py`)
  - [x] The loop, its report and its watchdog mode: `atlas research discover`, `research/engine/REPORT.md`, `scripts/overnight_watchdog.ps1 -Mode engine`
  - [ ] Symbolic regression or genetic search over expressions
  - [ ] The model analysing results and designing follow-ups beyond proposing with memory in view
  - [ ] The 195,649 trials of the stopped search entered into memory as findings (only the 882 ideas of the screen are)
- [x] Phase 4, in part: holds of 7,200 and 14,400 minutes, stops of 180, 240 and 360 pips, a 16-day execution tail; the catalog reaches ten days and includes multi-day claims decided in liquid hours
  - [ ] Dedicated H4 and daily models; an entry delayed from the daily close to liquid hours for daily signals
- [x] Phase 5, a first branch only (spec V2.0.17): ridge and gradient-boosted trees, walk-forward, one label, 25 fixed features, signal family `pred` (`learning.py`)
- [x] Phase 5, the engine for Colab or this computer (9 December 2026, spec V2.0.18). Record: `docs/milestones/upgrade_phase5_learning.md`
  - [x] Nine model families and their ensemble: linear, XGBoost, LightGBM, CatBoost, residual network, temporal convolutions, GRU, LSTM, transformer (`families.py`)
  - [x] Three objectives: the move, its direction, the outcome of a fixed exit by the simulator's fill rules (`trainer.py`)
  - [x] Searches over written settings, chosen inside each training window; small, standard and large
  - [x] The bundle, resumable step by step; a smoke test that shows no result; `atlas research learn`
  - [x] Taking a bundle in: checks, the count of every setting and model, the same judgement as a model trained here (`bundles.py`, `Engine.adopt`, `research/ml_inbox/`)
  - [x] Colab: `scripts/pack_colab.py` and the notebook, run from packed code
  - [x] Support-pair ablation as an option (`--feature-sets all,own`)
  - [x] A run on Colab itself: 9 December 2026, a Tesla T4, 45 minutes, 189 models and 21 ensembles, 861 settings. Taken in as `research/ml_inbox/colab_t4_20261209`: 1,176 experiments counted, N 6,760, hurdle 4.20, none promoted
  - [ ] Calibrated probabilities, quantiles, abstention beyond the threshold
  - [ ] A model that accepts or rejects Engine A's signals
  - [ ] The retraining check for a bundle's model that passes the screen, as a command
  - [ ] torch with CUDA on this computer
- [x] The review of that run and the three experiments the owner approved on it (9 December 2026, spec V2.0.20 to V2.0.22). Record: `docs/milestones/review_three_experiments.md`
  - [x] V2.0.20 the decision a script would make: the two fixed models on hourly bars held eight hours, a refit every January, the forecast in pips against the spread at the bar plus 0.2, bars that close from 06:00 to 12:59 UTC (`atlas/research_engine/decisions.py`, `Engine.learn_decision`, `tests/test_v20_decisions.py`). Run by the engine: both models miss the promotion rule (+1.45 and +1.48 pips after costs over all years, t 1.47 and 1.13, negative in 2017 to 2020). Closed
  - [x] V2.0.21 the spread the practice account is quoted: `scripts/log_quote_spreads.py`, `scripts/overnight_watchdog.ps1 -Mode quotes`, read-only, the practice host only, the spread and no price. Running; first line at the 22:00 UTC close of 9 December 2026
  - [ ] V2.0.21 read after four weeks (6 January 2027): `scripts/log_quote_spreads.py --report`. A change to what a trade costs is the owner's, by a spec version
  - [x] V2.0.22 client positioning: the gate. `scripts/probe_position_book.py`: OANDA's position book begins on 18 January 2017; the first period of the screen has none. Closed; nothing downloaded
  - [ ] Whether the owner's live account is quoted what the practice account is. Only the owner can find out
- [x] Phase 6, in part: one loop runs the catalog, the language model, the sampler and the trained models in a fixed rotation, restartable and counted
  - [ ] Evidence-driven allocation of effort, recorded with its reasons
- [ ] Phase 5, machine learning engine
- [ ] Phase 6, research scheduler
- [ ] Phase 7, qualification
- [ ] Phase 8, portfolio
- [ ] Phase 9, practice execution: not to be built or run without the owner's authorization
