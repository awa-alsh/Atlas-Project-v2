# The review of the first full training run, and three experiments

9 December 2026, 22:05 UTC. Spec V2.0.20 to V2.0.22, evaluator 2.0.0. Reasons for each choice: `docs/DECISIONS.md`, "The review of the training run, and three experiments".

No rule of qualification changed and no cost changed. No candle was downloaded and no instrument was added. No order was placed, and no code that places one exists. The owner approved the three experiments at 20:56 UTC; each was written down before its result.

## What exists now

| Part | Where |
|---|---|
| The first full training run, counted: 189 models, 21 ensembles, 861 settings | `research/ml_inbox/colab_t4_20261209`, research memory |
| The decision a script would make with a model: a refit every January, the forecast against the cost, liquid hours | `atlas/research_engine/decisions.py`, `Engine.learn_decision` |
| Three reads from the practice host: the token's accounts, an account's quote, whether a position book exists before 2024 | `atlas/data/oanda.py` |
| The log of the spread the practice account is quoted, one line an hour for four weeks | `scripts/log_quote_spreads.py`, `research/audit/quotes/` |
| A watchdog mode for it | `scripts/overnight_watchdog.ps1 -Mode quotes` |
| The probe of the position book's history, and its answer | `scripts/probe_position_book.py`, `research/audit/position_book_history.json` |

## What does not exist

- A model, a rule or a strategy that passes. Nothing was promoted and the book is empty.
- Anything that places an order, and any read from a live trading host.
- A position book on disk. None was downloaded.
- A reading of the quote log. It needs four weeks.

## Verification

- `.\.venv\Scripts\python.exe -m pytest tests -v --tb=line`: 232 passed in 88.48s. Log: `docs/milestones/pytest_v2_0.txt`. Seven are `tests/test_v20_decisions.py` and five `tests/test_v20_practice_reads.py`.
- The bundle before it was taken in: every record and predictions file equal to its hash in the manifest, every row of its summary equal to its record, its code hash equal to this repository's. Taken in with nothing refused.
- The engine's own test of the one model looked up equals the run's preview in every number.
- The decision models were trained by the research engine itself, on its candles and costs, after the suite had passed. Their four experiments are in `research/screen/experiments.jsonl`.
- One read of the practice account's quote before the logger was started: the request and the parsing work.
- `scripts/pack_colab.py` was run again: `dist/atlas_colab_code.zip`, hash 7580674143828e74. The code hash a bundle carries is unchanged (90a3c3d79ec9f75c), because none of the files it is taken from was touched.

## Results

Research years 2011 to 2023, EUR_USD. A relationship is a mid-price move less an estimated cost. It is not a profit.

**The training run.** 1,176 experiments counted, N 6,760, hurdle 4.20. Of the 189 taken in: unstable 111, no information 50, weaker than costs 27, too uncertain 1, promoted 0. Five of the 210 are positive after costs over all years, none with a t above +0.63. On hourly bars held eight hours all 27 single models are positive before costs; the best four make +2.06 to +2.29 pips a signal (t 3.9 to 5.4) and pay 2.39 to 2.65.

**The decision a script would make (V2.0.20).** Both models miss the rule written beforehand: positive after costs in every period, and a pooled t of 2.

| Model | Signals | Before costs (t) | Cost | After costs (t) | After costs in 2011-2016, 2017-2020, 2021-2023 |
|---|---|---|---|---|---|
| ridge | 2,473 | +3.12 (+3.16) | 1.67 | +1.45 (+1.47) | +3.53, -0.49, -1.50 |
| trees | 1,545 | +3.20 (+2.44) | 1.72 | +1.48 (+1.13) | +2.07, -0.13, +2.69 |

A signal is cheaper (1.7 pips against 2.4 to 2.65, no financing) and moves further before costs (3.1 to 3.2 against about 2.2). The move is in 2011 to 2016: the ridge's signals made +5.22, +1.12 and +0.18 pips before costs in the three periods, with a model fitted again every January. Four experiments counted; N 6,764. Closed: no other version of it is run on this result.

**Client positioning (V2.0.22).** OANDA's position book for EUR_USD begins on 18 January 2017. The first period of the screen has none. Closed at its gate; nothing counted.

**The quoted spread (V2.0.21).** Running since the 22:00 UTC close of 9 December 2026. Nothing to report until 6 January 2027. Its first line is a quote that could not be traded on: 22:00 UTC is 17:00 New York, where OANDA's quote is not tradeable for some minutes. Such lines are logged and left out of the comparison.

## For the owner

1. `dist\atlas_colab_code.zip` was packed again. The copy on Google Drive is older than the code; upload the new one before the next Colab run.
2. The quote log ends itself on 6 January 2027. If the computer is restarted before then, start its watchdog again: `powershell -NoProfile -ExecutionPolicy Bypass -File scripts\overnight_watchdog.ps1 -Mode quotes`. Then `.\.venv\Scripts\python.exe scripts\log_quote_spreads.py --report`.
3. It logs the practice account. Whether the live account is quoted the same spread is something only that account can show.
4. Ollama is not running, so the research engine has only its sampler, and the sampler's shapes are nearly all tested: the engine is running and finding almost nothing new to test. `ollama serve` gives it the language model back.
