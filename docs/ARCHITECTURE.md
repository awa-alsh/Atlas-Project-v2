# Project Atlas architecture

Spec V2.0, evaluator 2.0.0, 9 December 2026. `ATLAS_MASTER_SPEC.md` is the authority; this file is the map. Each part is marked **built** (in the code and tested), **built, first form** (working and tested, narrower than the design; what is missing is listed) or **planned** with the phase of `UPGRADE.md` that builds it.

## 1. One evaluation path (built)

Every number about a trade comes from one function. Nothing else computes profit.

```text
signal on completed bars (M5 to D, EUR_USD; GBP_USD and EUR_GBP as inputs only)
   -> OrderIntent: decision time, side, stop, target, hold
   -> atlas.execution.simulate on the EUR_USD M5 bid/ask tape
        fill at the next M5 open, 0.1 pip slippage a fill, financing from the dated schedule
   -> fold metrics -> trade floor, gates (assess_folds), M1 stop check
   -> idea screen: positive in 2011-2016, 2017-2020 and 2021-2023; monthly t >= sqrt(2 ln N); positive at 1.5x costs
   -> validation on 2024 onward, once, by a separate process, logged
   -> the book: passed variants only, risk sized to a 12% fall, halt at 15%
```

| Part | Where | Notes |
|---|---|---|
| Execution kernel | `atlas/atlas_core/kernel.py`, `simulator_numba.py`, `simulator.py` | Integer ticks. Reference and numba kernels agree to the tick |
| Cost model | `atlas/atlas_core/policy.py`, `financing.py` | Spread from the quotes, slippage, financing schedule pinned by hash |
| Score, gates, trade floor | `atlas/atlas_core/metrics.py` | One score, `eligible_month_geometric_v1` |
| M1 stop check | `atlas/atlas_core/stops.py` | The only use of M1 |
| Labels | `atlas/atlas_core/labels.py` | Outcomes of the simulator's own exits; no financing in a label |
| Evaluation context | `atlas/local_research/evaluate.py` | Tapes loaded once; pre-2024 only |
| Idea screen | `atlas/local_research/screen.py` | The pass rule and the luck hurdle |
| Count of everything tried | `atlas/atlas_core/accounting.py` | N for the hurdle |
| Validation | `atlas/validation/` | The only code that opens candles from 2024 on |
| Book | `atlas/local_research/book.py` | Empty until something passes |

## 2. Two research engines

Both read the same candles, export the same kind of candidate, go through the same screen and are charged the same costs. Neither is preferred.

**Engine A, mathematical and statistical.** Built: the signal library (`dsl.py`, `structure.py`: 21 directional building blocks and 6 filters), the written and sampled ideas, the idea screen; and, in a first form (V2.0.16), the hypothesis workflow, the relationship test, the expression language and research memory, in `atlas/research_engine/`. Stopped: the form-filling loop of V1.5.7 (`autoscreen.py`). Not built: symbolic regression or genetic search over expressions, dedicated H4 and daily models.

**Engine B, machine learning.** Built (V2.0.18): `families.py`, `trainer.py` and `bundles.py` in `atlas/research_engine/`. `atlas research learn` trains nine model families (a linear model, XGBoost, LightGBM, CatBoost, a residual network, temporal convolutions, GRU, LSTM, a transformer) and their ensemble for three objectives (move, direction, the outcome of a fixed exit), comparing written settings inside each training window. It runs on Colab or here and writes a bundle; the research engine takes the bundle in from `research/ml_inbox/`, counts every setting and model, and judges each model's signal like any other hypothesis. Section 12 has the path. Also built, the first branch (V2.0.17): `atlas/research_engine/learning.py` trains a ridge regression and gradient-boosted trees walk-forward on 25 fixed features to predict the move over the hold, with the label and the features held inside the 1st and 99th percentile of each step's training rows, and the predictions go through the same relationship test and screen as any expression. Also built (V2.0.20): `decisions.py` puts those two fixed models to one question, hourly bars held eight hours, the way a script would trade them: fitted again every January, a score that is the forecast in pips over the spread quoted at the bar plus slippage, and a decision only on bars that close from 06:00 to 12:59 UTC. Both models missed the promotion rule, and the question is closed. Legacy: `ml_research/predictor.py` (four fixed labels) and the Colab baseline runner; the new branch reuses its walk-forward split and its purging. Not built: calibrated probabilities and quantiles, abstention beyond the threshold, a model that accepts or rejects Engine A's signals, the command that retrains a bundle's model here.

## 3. The research pipeline (built, first form: `atlas/research_engine/engine.py`)

A strategy is built only after a relationship has been shown to exist and to be large enough to pay for a round trip.

| Part | Where |
|---|---|
| Expression language: 13 features, 8 functions, arithmetic and comparisons, parsed against a whitelist, never executed as code | `expressions.py` |
| Relationship test: mid-price move over the hold, estimated cost, by period | `relationships.py` |
| Promotion rule: 30 signals in each period, positive after costs in each, pooled t of 2 | `relationships.verdict` |
| Research memory | `memory.py` |
| Sources: a written catalog of 83 claims, the language model, a sampler | `hypotheses.py` |
| Trained models as a source of signals | `learning.py` (two fixed models), `families.py` and `trainer.py` (the engine of V2.0.18), `bundles.py` (taking a run in), `decisions.py` (a yearly refit and the forecast against the cost, V2.0.20) |
| The loop, the report, the status file | `engine.py`, `atlas research discover` |

As built, a promoted relationship becomes two strategy variants (a wide stop with a 3:1 target and a tight stop with a 2:1 target, sized to the hold), each through the idea screen. The stages as designed:

| Stage | Output | Counted in N as | To go on |
|---|---|---|---|
| 1. Hypothesis | Statement, mechanism, a prediction that can fail, pair, timeframe, horizon | Not counted: no data is read | Not a duplicate or a disproven idea in memory |
| 2. Relationship test | Effect size, uncertainty, sign and size in each of the three periods | `relationship_test`, one per definition | Same sign in every period |
| 3. Economic value | Expected move before costs against the measured cost of that hold at those hours | Recorded with the test | Expected move above cost |
| 4. Strategy | Two variants a promoted relationship (the design allows up to 8 a proposal, 60 an idea) | Each variant, when screened | |
| 5. Simulation | `simulate` on the three periods | | |
| 6. Screen | Pass or the reasons it did not | | The pass rule, unchanged |
| 7. Memory | The finding, and which kind of failure it was | | |

Stages 2 and 3 never stand in for stages 5 and 6. A relationship is not a profit.

The kinds of failure memory tells apart: no predictive information; information too weak to trade; costs larger than the edge; poor strategy construction; too little data; an implementation defect; selection luck. The verdicts the relationship test gives today: `promoted`, `too_uncertain`, `opposite_sign`, `unstable` (the sign differs between periods), `wrong_way` (the move is against the claim in every period), `weaker_than_costs`, `no_information`, `too_little_data`.

The relationship test's cost is an estimate (half the spread at each end, 0.2 pips of slippage, the schedule's financing for the nights held). It decides only whether a strategy is built. Profit is still computed by `simulate` alone.

## 4. Experiment accounting (built)

N is `research_count(research/screen)`:

- every (variant, cost model) in `screen_log.jsonl`. Lines from before V2.0 have no cost model and were all judged under the financing proxy;
- every line of `experiments.jsonl`, written by `record_experiment(directory, kind, definition, engine=...)`.

Kinds: `relationship_test`, `expression`, `feature_selection`, `model_selection`, `hyperparameter`, `threshold`, `horizon`, `allocation`. Both files are append-only. A repeated definition is not counted twice; a failed experiment counts like any other. N at the end of Phase 2: 3,929, all of them screened variants. The research engine adds one for every relationship test and every trained model; `research/engine/status.json` holds the current figure.

## 5. Research memory (built, first form: `atlas/research_engine/memory.py`)

`research/memory/`, a SQLite file written by one process plus an append-only JSONL copy, the registry of expressions (`expressions.jsonl`) and the stored predictions of trained models (`predictions/`). One record per hypothesis:

- identity: id, parent hypothesis, relation to earlier ones (new, extension, parameter variation, disproven, duplicate);
- definition: the mathematical statement, the rationale, pairs, timeframes, periods, parameters and variants tried;
- evidence: effect size, uncertainty, per-period values, gross and net value, cost sensitivity, the experiment ids and variant ids behind it, the cost model they ran under;
- judgement: status (open, promising, exhausted, disproven, abandoned), failed assumptions, known limits, the kind of failure, whether more work is justified and why not.

Retrieval comes before proposal: a new hypothesis is checked against memory, and the engine is told what is already known about its neighbours. The 882 idea reports of the screen are entered as findings with status `legacy`; nothing in them is deleted. Not yet entered: the 195,649 trials in the ledgers of the stopped search.

As built, the record is narrower than the list above. A hypothesis holds its statement, rationale, definition, source, parent and relation, category, status, kind of failure and the per-period summary of its test; each finding under it holds the stage, the experiment id, the variant's hash, the cost model and the result. Failed assumptions, known limits and whether more work is justified are not separate fields: the status and the kind of failure stand in for them.

## 6. The language model (built, first form: `atlas/research_engine/hypotheses.py`)

In the stopped loop it filled in a form (`autoscreen.parse_variant`). In the research engine it proposes hypotheses as expressions, with memory's summary in front of it, and its reply is parsed and validated before anything runs. The interface it is held to:

- it may propose a hypothesis, a relationship test from a fixed list, an expression in a validated expression language, a follow-up, or the abandonment of a hypothesis, and it may read memory and results of pre-2024 experiments;
- it never computes a number that is recorded. Deterministic code runs every test and writes every result;
- generated code, if any is ever allowed, runs in an isolated worker with a time and memory limit, no network, no credentials, read-only pre-2024 data and write access to `research/sandbox/` only;
- it is reached on 127.0.0.1 only, and the loop continues without it when it is down.

No generated code runs today: an expression is parsed into a whitelisted tree and evaluated by fixed functions, so there is no sandbox worker yet and none is needed for what exists.

## 7. Protected infrastructure (built)

`atlas/atlas_core/protected.py` lists what no autonomous component may write: the spec and decision log, configs, `atlas_core`, `execution`, `validation`, the screen and evaluation path, the book, data acquisition, tests, scripts, `data/`, and the records under `research/`. `assert_research_writable` allows `research/sandbox/` and nothing else. `AGENTS.md` gives coding agents the same list and the procedure for an owner-approved change.

## 8. Data and the firewall (built)

- `data/snapshot/parquet/<pair>/<timeframe>/<year>/<month>/candles.parquet`, OANDA bid, ask and mid, May 2002 onward, three pairs, M1 to D.
- Discovery loaders list only year folders up to 2023. `atlas/validation/scoring.py` alone opens later files and logs each opening to `research/validation/access_log.jsonl`.
- `data/financing/`: OANDA's published rates for the last year (`oanda_published/`), central-bank overnight rates (`central_bank/`), and the rebuilt schedule (`rebuilt/financing_schedule.csv`). Discovery parses schedule rows up to 31 December 2023.
- M1 is read as bid lows and ask highs for stop verification and for nothing else.
- Three reads from the practice host and no other (`atlas/data/oanda.py`, V2.0.21 and V2.0.22): the ids of the token's accounts, an account's current quote, and whether a position book snapshot exists at a time before 2024. `scripts/log_quote_spreads.py` keeps the spread of a quote and no price. `scripts/probe_position_book.py` keeps yes or no. The client has no order, trade or position endpoint.

## 9. Where results live

| Path | What |
|---|---|
| `research/screen/screen_log.jsonl`, `experiments.jsonl` | The count of everything tried |
| `research/screen/auto/`, `auto_archive_*/`, `*.json` | Idea reports |
| `research/screen/book.json` | The book |
| `research/discovery/*.sqlite` | Ledgers of the stopped search, V1.2 to V1.5 |
| `research/validation/` | Validation scores and the access log |
| `research/models/` | Predictions and reports of the legacy model |
| `research/audit/` | Cost audits; `quotes/`, the log of the spread the practice account is quoted (V2.0.21); `position_book_history.json`, how far back OANDA's position book goes (V2.0.22) |
| `research/memory/` | Research memory, the expression registry, stored predictions |
| `research/engine/` | The research engine's report (`REPORT.md`), status, logs and stop files |
| `research/ml_inbox/` | Bundles of training runs, copied here by the owner; the research engine takes each model in and counts it |
| `research/ml_engine/` | The bundle of a training run made on this computer |
| `research/screen/engine/` | Idea reports of relationships the engine promoted |
| `research/sandbox/` | The only place an autonomous component writes |

## 10. Keep, extend, replace

- Keep: simulator, cost model, score and gates, M1 check, labels, loaders and firewall, evaluation context, screen pass rule, book, validation, tests.
- Extend: the signal library into a library of measurable relationships; the screen log into the full experiment count (done); the report page.
- Replace: the model's fixed form, the idea index as memory, the legacy prediction model as the ML engine.

## 11. Phases

| Phase | Content | State |
|---|---|---|
| 1 | Audit | Done, `docs/milestones/upgrade_phase1_audit.md` |
| 2 | Architecture, spec V2.0, three rule changes, accounting, protected list | Done, `docs/milestones/upgrade_phase2_architecture.md` |
| 3 | Hypothesis workflow, relationship tests, expression language, research memory | First form built and running, `docs/milestones/upgrade_phase3_engine.md`. Not built: symbolic or genetic search, the stopped search's ledgers in memory |
| 4 | Dedicated H1, H4 and daily research; holds to ten days | Holds to ten days, wider stops, a 16-day tail, multi-day claims in the catalog. Not built: dedicated models |
| 5 | Machine learning engine | Built for Colab or this computer (V2.0.18): nine families and an ensemble, three objectives, searches, bundles. The first full run, 210 models, is taken in: none promoted. One question put again as a script would trade it (V2.0.20): missed. Not built: calibration, quantiles, a filter on Engine A's signals |
| 6 | Research scheduler, both engines | One loop in a fixed rotation. Not built: allocation by evidence |
| 7 | Qualification, unchanged rules | |
| 8 | Portfolio, only if something qualifies | |
| 9 | Practice execution: not built or run without the owner's authorization | No order code exists. A read-only log of the practice account's quoted spread runs for four weeks from 9 December 2026 (V2.0.21) |

## 12. A training run, from Colab to the count (built, V2.0.18)

```text
PC:     scripts/pack_colab.py -> dist/atlas_colab_code.zip        code, acceptance record, financing schedule; no candles, no .env
PC:     scripts/pack_colab_data.py -> dist/atlas_colab_data.zip   H1, H4, D of three pairs, M5 of EUR_USD, to 2023, one file a year (V2.0.19)
Drive:  MyDrive/atlas/atlas_colab_code.zip, atlas_colab_data.zip
Colab:  notebooks/colab_launcher.ipynb
          unpack the code on Colab's disk -> smoke test -> atlas research learn -> MyDrive/atlas/ml_engine_results
            for each family, question and walk-forward step:
              limits and scaling from the training window -> every setting fitted on it, compared on its last twelve months
              -> the best one scores the period -> score centred and scaled on those twelve months
            the bundle: definition, settings and losses, steps, out-of-sample scores, hashes
PC:     copy ml_engine_results into research/ml_inbox/<any name>
        the research engine, one model a turn (Engine.adopt):
          refuse unless version, hashes, definition and out-of-sample bars all check
          count: each setting (hyperparameter), the model (model_selection), its signal's test (relationship_test)
          relationship test on this computer's candles and costs -> strategy and screen only if it pays in every period
```

| Part | Where |
|---|---|
| Families, their settings, how each is fitted | `atlas/research_engine/families.py` |
| Questions, definitions, one step, the run, the bundle, the smoke test | `trainer.py` |
| Reading and checking a bundle, the inbox | `bundles.py` |
| Taking a model in, counting it, judging it | `engine.py` (`Engine.adopt`, `_judge_model`) |
| Packing for Colab | `scripts/pack_colab.py`, `notebooks/colab_launcher.ipynb` |

What keeps it honest: nothing of a predicted period reaches a fit, a limit, a scale or the choice of a setting (tested by wrecking those labels and features and getting the same model); a network's window reads back and never forward; every setting compared is listed and counted; a model that predicts the same for every bar gives no signal; a bundle from other code, other periods or other candles is refused; a pass on a model trained elsewhere is provisional until it is trained again here.

