# Project Atlas

Research platform for EUR_USD, GBP_USD, and EUR_GBP. Only EUR_USD can be simulated as an execution instrument. The package does not place orders and does not classify market regimes.

`ATLAS_MASTER_SPEC.md` is the authority. It is the V1.1 text with the V1.2, V1.3, V1.4 and V1.5 amendments at the top; a later version wins over an earlier one. Evaluator `1.5.0`.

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

The acceptance run on 9 December 2026 is recorded in `docs/milestones/pytest_v1_5.txt`: **155 passed in 20.92s** on Python 3.11.9. `research` refuses to start until `docs/milestones/foundation_result.json` records a passing run for the current spec version.

## The discovery score

There is one score (spec V1.3.1). It is the compounded net return per eligible month over the 2017-2023 test windows, from `atlas.execution.simulate` on OANDA bid/ask candles after the spread, 0.1 pip slippage and the financing proxy. 0.01 is 1% a month. A month book is scored on its month only (seven months); a weekday book on every month (84). A book with fewer than 21 closed trades in a fold, or fewer than 10 in any test year, has no score.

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

The local search writes `research\discovery\discovery_v15.sqlite`. Without `--minutes` it runs until stopped. To stop it after the batch in flight, create an empty file `research\discovery\STOP`; delete that file before the next start. Everything completed is already in the ledger, and the next start continues from it. Ledgers from earlier versions (`continuous_v12.sqlite`, `discovery_v13.sqlite`, `discovery_v14.sqlite`) stay on disk; they are not read and cannot be resumed.

`research` refuses any path that names 2024, 2025, validation, or holdout. Discovery loaders list only year folders up to 2023. Validation and holdout receipts can be written once; a second write is rejected. Holdout without `--explicit-unlock` does not open files.

## Layout

`atlas/atlas_core` is the shared clock, the feature library, the only P&L evaluator (`simulator.py`, `kernel.py`), the score and gates (`metrics.py`), the M1 stop check (`stops.py`), the discovery cost model (`policy.py`) and the ML labels (`labels.py`). `atlas/data` acquires OANDA candles. `atlas/local_research` is the strategy DSL, the search, the ledger, the evaluation path and the reports. `atlas/ml_research` trains tabular models on labels built from each model's own exit. `notebooks/colab_launcher.ipynb` only calls that package.

## Colab

Copy `atlas`, `requirements`, `notebooks/colab_launcher.ipynb` and `docs/milestones/foundation_result.json` to `MyDrive/atlas`, plus the single file `atlas_colab_snapshot.zip`. After any change to the code or the spec version, copy `atlas` and `foundation_result.json` again; the Drive copy is what Colab runs. Open the notebook in Colab and run the cells from the top.

The notebook mounts Drive, installs only the boosters in `requirements/colab.txt` with Colab's own Torch, pandas, numba, pyarrow and numpy pinned to the versions already there, copies the zip from Drive to local disk with a progress line about once a second, unpacks it, copies only 2023-and-earlier M5 and higher candles, runs `atlas research ml`, and writes checksums back to `MyDrive/atlas/ml_results`. It does not open the local SQLite ledger, M1, 2024, or 2025. A checkpoint written by an earlier evaluator is renamed and kept, not resumed.

The zip has no M1, so the stop check cannot run on Colab and no model is marked qualified there. A model that scores well is re-run on the PC, where M1 is available.

Data, `.env`, SQLite ledgers, and model weights stay out of Git. Do not put a SQLite ledger on Google Drive; `Ledger` refuses such a path.

## Limits

No profitability is claimed. A discovery score is not a realized return. The local search picks parameters on the test windows, so its score is in-sample until the 2024 validation. Financing is a documented proxy, not an OANDA schedule. See `docs/DECISIONS.md` and `docs/IMPLEMENTATION_CHECKLIST.md`.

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

## A second pair (V1.5.8)

```text
.\.venv\Scripts\python.exe -m atlas research crosspair --data data/snapshot --instrument GBP_USD --count 12
```

Runs the closest and passed EUR_USD variants on GBP_USD with every setting unchanged and writes `research\screen\crosspair_gbp_usd.json`. A real effect has a fair chance of showing on both pairs; a lucky fit has none. EUR_GBP is not simulated yet: its profit is in pounds and the conversion is not built.

## Prediction model (V1.5.11)

```text
.\.venv\Scripts\python.exe -m atlas research model --data data/snapshot --instrument EUR_USD --timeframe M15
```

Trains gradient-boosted trees walk-forward on the graphics card (`--device cpu` otherwise), so that every month judged is one the model had not trained on, writes the predictions to `research\models`, and puts the model's signals through the idea screen. It prints, for each period, the correlation between the prediction and what happened. No package beyond `requirements` is needed.
