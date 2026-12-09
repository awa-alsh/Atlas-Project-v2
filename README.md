# Project Atlas

Research platform for EUR_USD, with GBP_USD and EUR_GBP as support pairs: their candles feed signals, and only EUR_USD is simulated. The package does not place orders and does not classify market regimes.

`ATLAS_MASTER_SPEC.md` is the authority. It is the V1.1 text with the V1.2, V1.3, V1.4, V1.5 and V2.0 amendments at the top; a later version wins over an earlier one. Evaluator `2.0.0`.

## Where things stand (V2.0, 9 December 2026)

Nothing has passed the screen, the book is empty, and no profit is claimed. The project is being rebuilt from a strategy generator into a research platform, in the phases of `UPGRADE.md`. Phases 1 and 2 are done; phases 3 to 6 exist in a first form (the research engine below); the machine learning engine can be run on Colab or here (V2.0.18, below); evidence-driven scheduling and the new report page are not built.

The first full training run (210 models) was taken in on 9 December 2026: none was promoted. Three experiments followed it, each written down before its result (V2.0.20 to V2.0.22, below): the decision a script would make with a model missed its rule; OANDA's position book does not reach back far enough to be researched; a read-only log of the spread the practice account is quoted is running until 6 January 2027.

- `docs/ARCHITECTURE.md`: what exists and what is planned.
- `docs/DECISIONS.md`: why each rule is what it is, with the evidence.
- `docs/IMPLEMENTATION_CHECKLIST.md`: the current phase.
- `AGENTS.md`: instructions for coding agents, and what needs the owner's approval.

## The research engine (V2.0.16, V2.0.17)

This is the unattended process now. It takes one hypothesis at a time, tests whether the relationship exists and is larger than its costs, and builds a strategy only when it is; the strategy then goes through the idea screen like any other.

```powershell
# start it, with a watchdog that restarts it if it dies and keeps Windows awake
powershell -NoProfile -ExecutionPolicy Bypass -File scripts\overnight_watchdog.ps1 -Mode engine

# or run it in the foreground
.\.venv\Scripts\python.exe -m atlas research discover --data data\snapshot

# what it has found so far
notepad research\engine\REPORT.md

# stop it: the engine finishes the hypothesis in hand; the watchdog needs its own file
New-Item research\engine\STOP -ItemType File
New-Item research\engine\STOP_WATCHDOG -ItemType File
```

Delete both stop files before starting it again. It is safe to stop and restart: research memory (`research\memory\`) knows what was tested and nothing is tested twice. Every test it runs counts toward the luck hurdle, so it is paced on purpose once the written catalog is done.

It needs Ollama running for the language model's hypotheses (`ollama serve`, model `qwen3.5:9b`); without it the engine goes on with its sampler. `--no-model` and `--no-ml` switch the language model and the trained models off.

What V2.0 changed in evaluation: only EUR_USD is simulated (V2.0.2); a daily model that may trade all year needs 10 trades a year, not about 39 (V2.0.3); financing is charged from a dated schedule rebuilt from OANDA's method, in place of a constant 6% and 2% (V2.0.4); every preliminary experiment counts toward the luck hurdle (V2.0.7). The idea loop and the continuous search are both stopped.

The financing schedule is a data file, not in git. To rebuild it:

```powershell
.\.venv\Scripts\python.exe scripts\fetch_oanda_financing.py --division 4   # OANDA's own rates, last 365 days only; needs no token
.\.venv\Scripts\python.exe scripts\rebuild_financing.py                    # central-bank rates, the schedule, and its test against OANDA's year
.\.venv\Scripts\python.exe scripts\audit_costs.py --data data\snapshot     # what a round trip costs under it, from the simulator
```

Research refuses to run when `data/financing/rebuilt/financing_schedule.csv` is missing or does not match the hash pinned in `atlas/atlas_core/policy.py`.

## Setup (Windows PowerShell)

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r requirements\windows-cpu.txt
.\.venv\Scripts\python.exe -m pip install torch==2.15.0+cpu --index-url https://download.pytorch.org/whl/cpu
copy .env.example .env
```

Put the OANDA practice token in `.env` or the process environment as `OANDA_API_TOKEN`. The token is not printed. CUDA wheels are documented in `requirements/windows-cuda.txt` and were not installed here.

## Checks

```powershell
.\.venv\Scripts\python.exe -m pytest tests -v --tb=line
```

The acceptance run on 9 December 2026 is recorded in `docs/milestones/pytest_v2_0.txt`: **220 passed in 68.67s** on Python 3.11.9. `research` refuses to start until `docs/milestones/foundation_result.json` records a passing run for the current spec version. The tests use synthetic candles and their own small financing schedules; none reads `data/` or `research/`.

## The discovery score

There is one score (spec V1.3.1). It is the compounded net return per eligible month over the test windows, from `atlas.execution.simulate` on OANDA bid/ask candles after the spread, 0.1 pip slippage and financing from the schedule of V2.0.4. 0.01 is 1% a month. A month book is scored on its month only (seven months); a weekday book on every month (84). A book with fewer than 10 closed trades in any test year has no score; a daily model limited to a month or a weekday needs one trade per seven days it may trade.

A qualified candidate is a shortlist entry for the single 2024 validation. It is not evidence of a profit. Read `docs/DECISIONS.md`, "What the V1.3 run does and does not show", before reading anything into the report page.

## Commands

```powershell
# local search: 12 months and 5 weekdays, single families and pairs, M5 first then M15 to D
.\.venv\Scripts\python.exe -m atlas research local --resume --data data\snapshot --workers 5 --minutes 60

# report page, and the same as JSON
.\.venv\Scripts\python.exe -m atlas report discovery --serve --port 8765
.\.venv\Scripts\python.exe -m atlas report discovery

# best qualified book of every slice: replay, 1.5x and 2x cost stress, 2011-2016 replay, luck benchmark
.\.venv\Scripts\python.exe -m atlas report shortlist --data data\snapshot

# everything the simulator says about one candidate (default: the best qualified one)
.\.venv\Scripts\python.exe -m atlas report candidate --data data\snapshot --qualified
.\.venv\Scripts\python.exe -m atlas report candidate --data data\snapshot --id 2d6c90b4

# ML baselines, scored with the same score and gates
.\.venv\Scripts\python.exe -m atlas research ml --resume --minutes 30 --data data\snapshot

.\.venv\Scripts\python.exe -m atlas data probe
.\.venv\Scripts\python.exe -m atlas validate --year 2024 --frozen-manifest manifest.json --receipt research\validation_receipt.json
.\.venv\Scripts\python.exe -m atlas holdout --frozen-manifest manifest.json --explicit-unlock --root data\holdout --receipt research\holdout_receipt.json --access-log research\holdout_access.jsonl
```

The local search is stopped (V1.5.6) and is resumed only by an owner decision. Its last ledger is `research\discovery\discovery_v15.sqlite`, which the report commands read; under evaluator 2.0.0 a new run would write `discovery_v20.sqlite`. Without `--minutes` it runs until stopped. To stop it after the batch in flight, create an empty file `research\discovery\STOP`; delete that file before the next start. Everything completed is already in the ledger, and the next start continues from it. Ledgers from earlier versions (`continuous_v12.sqlite`, `discovery_v13.sqlite`, `discovery_v14.sqlite`) stay on disk; they are not read and cannot be resumed.

`research` refuses any path that names 2024, 2025, validation, or holdout. Discovery loaders list only year folders up to 2023. Validation and holdout receipts can be written once; a second write is rejected. Holdout without `--explicit-unlock` does not open files.

## Layout

`atlas/atlas_core` is the shared clock, the feature library, the only P&L evaluator (`simulator.py`, `kernel.py`), the score and gates (`metrics.py`), the M1 stop check (`stops.py`), the discovery cost model (`policy.py`, `financing.py`), the count of everything tried (`accounting.py`), the list of protected infrastructure (`protected.py`) and the ML labels (`labels.py`). `atlas/data` acquires OANDA candles, and reads the practice account's quote and whether a position book exists; it has no order endpoint. `atlas/local_research` is the strategy DSL, the search, the ledger, the evaluation path and the reports. `atlas/research_engine` is the research loop, its memory, the expression language, the relationship test, the machine learning engine (`families.py`, `trainer.py`, `bundles.py`) and the decision a script would make with a model (`decisions.py`). `atlas/ml_research` is the older tabular models and the Colab file helpers. `notebooks/colab_launcher.ipynb` only calls the package.

## The machine learning engine, on Colab or here (V2.0.18)

`atlas research learn` trains prediction models walk-forward: a linear model, three kinds of boosted trees (XGBoost, LightGBM, CatBoost) and five neural networks (a residual network, temporal convolutions, GRU, LSTM, a small transformer), for seven pairs of timeframe and hold and three objectives (the size of the move, its direction, the result of a fixed exit). It compares a written list of settings for each inside every training window. It reads candles of 2023 and earlier, M5 and longer, and writes one folder, the bundle. It computes no profit and counts nothing; the research engine does both when it takes the bundle in.

On Colab:

```powershell
# 1. On the PC, after any change to the code: pack it. One small zip, no candles, no .env.
.\.venv\Scripts\python.exe scripts\pack_colab.py
# Once: pack the candles training reads (H1, H4, D of three pairs, M5 of EUR_USD, 2023 and earlier). About 90 MB.
.\.venv\Scripts\python.exe scripts\pack_colab_data.py
```

2. Upload `dist\atlas_colab_code.zip` to `MyDrive/atlas/` on Google Drive, replacing the old one, and `dist\atlas_colab_data.zip` once (spec V2.0.19). The older `atlas_colab_snapshot.zip` is no longer read.
3. Open `notebooks/colab_launcher.ipynb` in Colab, pick a GPU runtime, Run all. It unpacks the code on Colab's own disk, checks that every model family runs, trains for the minutes set in the run cell, and shows a summary. If the session disconnects, run it again: it goes on from the last finished step.
4. Copy the folder `MyDrive/atlas/ml_engine_results` into `research\ml_inbox\` on the PC, under any name. The running research engine takes it in within a minute: every setting and every model is counted in N, each model's signal is tested against its costs, and a strategy is built and screened only where the relationship pays in every period. The results appear in `research\engine\REPORT.md` under "Machine learning". **Copy it over whatever it found: a run that is not taken in is a look that was not counted.**

On the PC, the same command works (networks are slow here: torch is the processor build):

```powershell
.\.venv\Scripts\python.exe -m atlas research learn --data data\snapshot --smoke                          # does every family run? shows no result
.\.venv\Scripts\python.exe -m atlas research learn --data data\snapshot --families linear,xgboost       # writes research\ml_engine
.\.venv\Scripts\python.exe -m atlas research learn --data data\snapshot --search large --minutes 120     # more settings, two hours, then stop
```

`--search small`, `standard` or `large` compares 2, 3 or 5 settings of the linear model, 3, 6 or 12 of each kind of trees, and 2, 4 or 8 of each network. A run of the whole plan adds 861, 1,281 or 2,121 to N. `--plan D:7200,H4:5760`, `--objectives move,direction,outcome` and `--families` narrow a run; `--feature-sets all,own` also trains every model on EUR_USD's own features, to see whether the other two pairs help.

A model trained on another computer is judged here, but its numbers cannot be checked here. A strategy on such a model that passes the screen is provisional until the model has been trained again on this PC.

Colab has no M1 and no ledger, and nothing is marked qualified there. The notebook no longer starts the older baseline runner (`atlas research ml`), which is still in the code.

## After the first full run: three experiments (V2.0.20 to V2.0.22)

The run of 9 December 2026 (189 models and 21 ensembles) is in `research\ml_inbox\colab_t4_20261209` and was counted: N 6,760, hurdle 4.20, nothing promoted. On one question, hourly bars held eight hours, every model moved the right way before costs: the best made about 2.2 pips a signal and paid about 2.4. `docs/DECISIONS.md`, "The review of the training run, and three experiments", has the review and the reasons.

**The decision a script would make (V2.0.20).** The two fixed models, fitted again every January, traded only on bars that close from 06:00 to 12:59 UTC and only where the forecast in pips is at least the spread quoted at the bar plus 0.2. The research engine trains them by itself (`atlas/research_engine/decisions.py`). Result: 2,473 and 1,545 signals, +1.45 and +1.48 pips after costs over all years (t 1.47 and 1.13), positive in 2011 to 2016 and not after. The rule asked for every period and a t of 2, so nothing was built. It was one test; no other hours, margin or refit schedule is to be run on its result.

**The spread the practice account is quoted (V2.0.21).** Read-only, the practice host only, one line an hour, the spread and no price:

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File scripts\overnight_watchdog.ps1 -Mode quotes   # keeps it running; it ends itself after four weeks
.\.venv\Scripts\python.exe scripts\log_quote_spreads.py --report                                  # what has been logged, against the candles' spread
New-Item research\audit\quotes\STOP -ItemType File                                                # stop it (STOP_WATCHDOG stops the watchdog)
```

It writes `research\audit\quotes\quote_spreads.jsonl`. How it is read was written first: on weekday closes from 06:00 to 20:00 UTC, the mean logged spread less the candles' mean at the same hour. Within 0.2 pip the simulator's spread stands; lower by a pip or more is a decision for the owner; nothing changes what a trade costs without a spec version. It needs `OANDA_API_TOKEN` in `.env` and, if the token reads more than one practice account, `OANDA_ACCOUNT_ID`. The watchdog has to be started again after a reboot.

**Client positioning (V2.0.22).** `scripts\probe_position_book.py` asked how far back OANDA serves its position book: the first snapshot is on 18 January 2017. The first period of the screen starts in 2011, so it cannot be researched under the screen's rules, and nothing of it was downloaded.

Data, `.env`, SQLite ledgers, and model weights stay out of Git. Do not put a SQLite ledger on Google Drive; `Ledger` refuses such a path.

## Limits

No profitability is claimed. A discovery score is not a realized return. The local search picks parameters on the test windows, so its score is in-sample until validation, and the 2024 to 2026 window has already been opened for 43 candidates. Financing is rebuilt from OANDA's stated method and central-bank rates; it is not OANDA's own record of 2011 to 2023, which OANDA does not publish. See `docs/DECISIONS.md` and `docs/IMPLEMENTATION_CHECKLIST.md`.

## Validation scores (V1.5)

```text
.\.venv\Scripts\python.exe -m atlas report refresh --data data/snapshot --once
.\.venv\Scripts\python.exe -m atlas report refresh --data data/snapshot --every 60
```

For the best qualified model of each slice this runs the discovery checks, and the validation score on 1 January 2024 to the last complete month, and writes `research\discovery\reports\shortlist_discovery_v15.json` for the report page. No account is simulated. It is the only command that opens candles from 2024 on, and it logs each opening and each model validated to `research\validation\access_log.jsonl`. A model is validated once. The repeating form looks at the ledger every 20 seconds (`--poll`) and validates a model as soon as it becomes the best of its slice; the slower checks run every `--every` minutes. To stop the repeating form, create an empty file `research\discovery\STOP_REFRESH`.

A model that did not pass validation is shown as failed and may not trade. No order-placing code exists yet.

## Leaving the old search overnight (stopped by V1.5.6)

```text
powershell -NoProfile -ExecutionPolicy Bypass -File scripts\overnight_watchdog.ps1 -Mode search
```

Once a minute this checks that the local search and the report refresh are running and starts either one again if its process has gone. It starts nothing that is already running, keeps Windows awake while it runs, and places no orders. It leaves a job alone when its stop file exists: `research\discovery\STOP` (search), `STOP_REFRESH` (refresh), `STOP_WATCHDOG` (the watchdog itself). Restarted jobs log to `research\discovery\logs`.


## Idea screen (V1.5.6)

The unattended loop below is stopped from V2.0 (stop files are in `research\screen`). It runs on EUR_USD only and stays as the baseline until the research engine of spec V2.0.6 replaces it. Screening a written idea by hand still works, and every variant it judges counts toward the luck hurdle.

The continuous search is stopped: its early winners did not stay ahead later (`python -m atlas report persistence`). A new idea is judged first:

```text
.\.venv\Scripts\python.exe -m atlas research screen --list
.\.venv\Scripts\python.exe -m atlas research screen --idea intraday_seasonality
.\.venv\Scripts\python.exe -m atlas research auto
.\.venv\Scripts\python.exe -m atlas report validate-screen --data data/snapshot --watch
powershell -NoProfile -ExecutionPolicy Bypass -File scripts\overnight_watchdog.ps1 -Mode screen
```

An idea is a short list of variants written in `atlas/local_research/screen.py` with the reason it might work. Each variant is simulated on 2011-2016, 2017-2020 and 2021-2023 and passes only if it makes money in each, clears the gates, beats the luck hurdle for everything screened so far, and survives 1.5x costs. One idea takes under a minute. Reports go to `research\screen`. Only a variant that passed may be validated on 2024 onward.

`research auto` is the unattended form (V1.5.7): it runs the written ideas, then asks the language model installed on this PC (Ollama) for the next idea, and uses a seeded sampler when the model gives nothing usable. The model only fills in a form; it cannot run code, see 2024 onward or reach an order. `validate-screen --watch` is a separate process that validates what passes. The watchdog line starts both and restarts either if it dies. To stop: create `research\screen\STOP_WATCHDOG`, `STOP` and `STOP_VALIDATE`. The report page shows the latest ideas and anything that passed.

To resume the old search anyway, delete `research\discovery\STOP`, `STOP_REFRESH` and `STOP_WATCHDOG` and start the watchdog.

## The book (V1.5.9)

```text
.\.venv\Scripts\python.exe -m atlas report book --data data/snapshot
```

Runs every variant that passed the screen together on 2011-2023 through the shared simulator, at most four positions open at once, and sizes risk per trade so that the worst fall is at most 12% (nothing new is opened at 15%). Writes `research\screen\book.json`; the page leads with its return per month. With `--every 20` it repeats; the watchdog starts it that way. An empty book is reported as empty. The figure for the closest ideas is marked as not a book.

## A second pair (V1.5.8, withdrawn by V2.0.2)

`atlas research crosspair` ran the closest EUR_USD variants on GBP_USD unchanged. GBP_USD is a support pair from V2.0, so the command now refuses. The run of 9 December 2026 is kept in `research\screen\crosspair_gbp_usd.json`: none of the twelve variants held on the second pair.

## Prediction model (V1.5.11)

```text
.\.venv\Scripts\python.exe -m atlas research model --data data/snapshot --instrument EUR_USD --timeframe M15
```

Trains gradient-boosted trees walk-forward on the graphics card (`--device cpu` otherwise), so that every month judged is one the model had not trained on, writes the predictions to `research\models`, and puts the model's signals through the idea screen. It prints, for each period, the correlation between the prediction and what happened. No package beyond `requirements` is needed.
