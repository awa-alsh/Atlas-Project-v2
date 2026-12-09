# Research architecture upgrade: Phase 1 audit

9 December 2026. Brief: `UPGRADE.md`, sections 3, 12 and 20. Spec in force: V1.5 (V1.5.1 to V1.5.15), evaluator 1.5.0.

Nothing was changed in this phase: no rule, cost assumption, ledger, spec text or test. One file was added, `scripts/audit_costs.py`. Its output is in `research/audit/` (`cost_audit.json`, `move_vs_cost.json`). Only pre-2024 candles were read and M1 was not read. No strategy was selected or tuned, and the audit output holds costs only, not average price moves.

## State of the project

| Item | Found |
|---|---|
| Tests | 155 passed in 25.8 s (`.venv\Scripts\python.exe -m pytest tests`) |
| Running processes | None. No Python job; Ollama is installed and not running |
| Continuous search | Stopped by its stop files in `research/discovery` |
| Idea loop | Not running; last write 07:38:02 UTC. `research/screen` holds no stop file, so starting the watchdog would resume it |
| Data before 2024 | EUR_USD, GBP_USD and EUR_GBP on M1, M5, M15, M30, H1, H4 and D, from May 2002. EUR_USD M5 has 1,430,870 bars, 972,017 of them in 2011 to 2023 |
| Data from 2024 | 36 monthly folders per pair and timeframe. Not opened by this audit |
| Snapshot manifest | `frozen: false` |
| Graphics card | RTX 5060 Ti, 16,311 MiB reported by the driver |
| Libraries | xgboost 3.2.0 (trains on the card), lightgbm 4.7.0, catboost 1.2.10, torch 2.15.0+cpu (no CUDA) |

## Research record

| Record | Count |
|---|---|
| Continuous search trials, four ledgers | 195,649 (V1.2 556, V1.3 25,393, V1.4 51,959, V1.5 117,741) |
| Slice leaders validated on 2024 to November 2026 | 43: 36 failed, 6 passed, 1 short of trades |
| Openings of 2024-or-later candle files | 58, all logged |
| Screen variants counted in N | 3,929, so the luck hurdle is 4.07 |
| Judged on all three periods | 3,279. The other 650 were below the trade floor |
| Passed the screen | 0 |
| Highest t of a judged variant | 3.60 |
| Positive in all three periods | 359, all on H1 signals |
| Ideas screened | 881: 601 from the language model, 148 refinements, 86 sampled, 37 written, 8 model runs, 1 cross-pair |

Screen results by signal timeframe, from the idea reports (3,917 of the 3,929 variants):

| Signal timeframe | Variants | Judged | Positive per trade | Positive in all three periods | Mean R per trade |
|---|---|---|---|---|---|
| M5 | 61 | 55 | 2 | 0 | -0.081 |
| M15 | 655 | 563 | 3 | 0 | -0.077 |
| M30 | 694 | 630 | 24 | 0 | -0.079 |
| H1 | 2,269 | 1,844 | 727 | 359 | -0.023 |
| H4 | 232 | 174 | 1 | 0 | -0.090 |
| D | 6 | 2 | 0 | 0 | -0.089 |

The H1 figures are inflated by refinement: the program's own turns stepped around the closest H1 ideas. Of the 359, 306 are fixed-hour (`clock`) trades on either pair, alone or joined to a calendar filter or an indicator, and 53 are fades around midnight UTC on EUR_USD (`hours` with `vol_bands` or `mean_reversion`).

## The diagnoses of UPGRADE.md section 3

| Diagnosis | Verdict | Evidence |
|---|---|---|
| About 108,000 earlier models found selection luck | Confirmed. The count is low | The V1.5 ledger holds 117,741 trials; 107,944 was the count four minutes before the stop. Best 1% by 2017-2020 result before costs (+0.26R a trade) made -0.06R in 2021-2023. 36 of 43 validated leaders failed |
| Thousands of screened variants failed | Confirmed | 3,929 screened, none passed |
| The families show little or no persistent net edge | Confirmed | Mean result per trade is negative on every timeframe. The best judged variant has t 3.60 against 4.07 and was reached by refinement |
| The model has weak information and too little edge before costs | Confirmed by running its stored signals again | Correlation between prediction and outcome +0.007 to +0.04 in 24 of 24 measurements for the two short labels. EUR_USD trades made -0.1 to +1.5 pips before costs and paid 2.2 to 3.0 |
| The language model is limited to predefined blocks | Confirmed | Every reply is rebuilt through `make_candidate` in `autoscreen.parse_variant`. Code execution is disabled |
| The system behaves like a parameter optimizer | Confirmed | Three turns in eight are one-step refinement or random sampling. The model's turns fill in a fixed form |
| Research memory is inadequate | Confirmed | Memory is `screen_log.jsonl` (id, t, score, passed) and `auto_index.jsonl` (name, reason, families, best t). The model is shown the last 25 ideas and the three closest. There is no hypothesis record, effect size or reason for abandonment, and duplicates are found by exact id only |
| Short-term costs consume the edge | Confirmed | A round trip costs 23% of the average move at one hour and 13% at four hours (table below) |
| Too much weight on trade frequency | Confirmed | The model is asked for fifteen trades a month, refinement alternates on R per month, and only 232 H4 and 6 D variants were screened |

## Cost audit

### Each cost is charged once

`scripts/audit_costs.py` sent 1,646,081 probe trades through `atlas.execution.simulate` on EUR_USD and GBP_USD M5 candles of 2011 to 2023: one order per weekday at each UTC hour, eight holds from one hour to ten days, both sides, a stop too far away to be reached and no target. For every trade that left on time:

gross mid move - (half the spread at entry + half the spread at exit) - 0.2 pips slippage - financing = simulator profit per unit

The largest difference was 4.4e-12 pips. Entry and exit fills equal the ask or bid at the bar open plus 0.1 pip against the trade. Spread is not counted twice. At 1.5x costs the spread, the slippage and the financing are each exactly 1.5 times the base.

### What a round trip costs

EUR_USD, pips, averaged over all 24 entry hours on weekdays:

| Hold | Spread | Slippage | Financing | Total | Long | Short |
|---|---|---|---|---|---|---|
| 1 hour | 1.64 | 0.20 | 0.08 | 1.91 | 1.95 | 1.88 |
| 4 hours | 1.72 | 0.20 | 0.31 | 2.23 | 2.39 | 2.07 |
| 8 hours | 1.83 | 0.20 | 0.63 | 2.65 | 2.96 | 2.34 |
| 1 day | 2.25 | 0.20 | 1.85 | 4.29 | 5.22 | 3.37 |
| 2 days | 2.68 | 0.20 | 3.12 | 6.00 | 7.56 | 4.44 |
| 4 days | 2.73 | 0.20 | 6.22 | 9.15 | 12.26 | 6.04 |
| 5 days | 4.69 | 0.20 | 8.97 | 13.85 | 18.34 | 9.37 |
| 10 days | 3.08 | 0.20 | 13.61 | 16.89 | 23.70 | 10.09 |

GBP_USD totals for the same holds: 2.77, 3.17, 3.72, 5.83, 8.01, 11.76, 18.12 and 21.18.

- Quoted spread at the M5 open, 2011 to 2023: EUR_USD median 1.4 and mean 1.54; GBP_USD 2.0 and 2.34; EUR_GBP 1.6 and 1.90. The EUR_USD yearly median stays between 1.2 and 1.5.
- Hour of day, EUR_USD: mean spread 1.30 to 1.42 from 06:00 to 17:59 UTC, 3.16 in the 21:00 hour and 2.51 in the 22:00 hour. A four-hour trade costs 1.5 to 1.8 pips entered between 00:00 and 16:59 UTC, and 3.6 to 5.0 entered between 17:00 and 21:59, when it crosses the rollover.
- Day of week, EUR_USD, one-day hold: 3.2 to 3.5 entered Monday, Tuesday or Thursday; 5.5 on Wednesday (three days of financing); 6.1 on Friday (the exit is the Sunday open, spread 4.6).
- The five-day row has a wide spread because a fixed 7,200-minute hold from Monday or Tuesday ends at the weekend open.

### The recorded 2.4 to 3.0 pips

Correct. The stored model signals were run with all costs and with none (mid quotes, no slippage, no financing). For the EUR_USD variants judged on all three periods the difference is 2.2 to 2.7 pips for the four-hour label and 2.6 to 3.0 for the eight-hour label. GBP_USD is 3.4 to 4.2, as recorded.

At the loosest threshold on M15:

| Label | Spread | Slippage | Financing | Sum | Measured |
|---|---|---|---|---|---|
| 30 pip stop, 4 hours | 1.87 | 0.20 | 0.33 | 2.39 | 2.44 |
| 45 pip stop, 8 hours | 2.08 | 0.20 | 0.74 | 3.02 | 3.00 |

The model trades at every hour: 14% to 30% of its trades cross the rollover, where they pay financing and the wider evening spread. A four-hour probe trade entered between 00:00 and 16:59 UTC costs 1.5 to 1.8 pips.

### The financing proxy decides what longer holds cost

The proxy charges 6% a year on a long and 2% a year on a short, on every weekday rollover, three times on Wednesday. Neither side is ever credited. On EUR_USD that is 1.97 pips a rollover for a long and 0.66 for a short, or 13.8 and 4.6 pips a week. The spec calls it a proxy and not a broker schedule.

Cost against the average absolute mid move over the same hold, EUR_USD:

| Hold | Average move, pips | Cost as share of the move | The same without financing |
|---|---|---|---|
| 1 hour | 8.2 | 23% | 22% |
| 4 hours | 16.9 | 13% | 11% |
| 8 hours | 24.6 | 11% | 8% |
| 1 day | 43.9 | 10% | 5.6% |
| 2 days | 59.7 | 10% | 4.8% |
| 4 days | 79.8 | 11.5% | 3.7% |
| 10 days | 125.2 | 13.5% | 2.6% |

Under the proxy a longer hold is not cheaper relative to the move: the move grows with the square root of time and the financing grows with time. For a long, cost is 12% of the move at one day and 19% at ten. Whether larger moves can carry their costs therefore rests on an uncalibrated assumption.

### Cheaper hours

Avoiding entries from 17:00 to 22:59 UTC and holds across the rollover cuts the average four-hour cost from 2.23 to about 1.65 pips. That rule comes from the clock alone. The ideas already screened with the `tight_spread` and `no_rollover` filters all lost (`cheap_hours_only`: best t -2.28 on EUR_USD), because the signals under them had no edge before costs. Applying the rule to the model's signals is an experiment that counts toward N, so it was not run in the audit.

## Conflicts that need the owner

1. Financing proxy. It is a protected cost assumption and it dominates every hold longer than a day. Calibrating it needs OANDA's own historical financing rates, which is new data.
2. Trade floor on daily signals. V1.5.1 asks a daily model for one trade per seven daily bars it may decide on. It was written for month and weekday slices. For a daily model that trades all year it means about 39 trades a year (274 daily bars a year), against 10 for M5 to H4. One position held five trading days can make about 52 trades a year at most, and ten days about 26. The hold grid also ends at four days. Extended swing research on D cannot be scored under the present rule.

The brief's own rule change, GBP_USD from traded to support-only, also touches the record: 926 of the 3,929 counted variants are GBP_USD. They stay in N.

## Owner decisions after the audit (15:30 UTC)

Both are recorded in `docs/DECISIONS.md` and are not in the spec or the code yet.

1. Financing: look for OANDA's own historical rates, download them if they exist, keep the proxy until they are tested.
2. Daily trade floor: 10 closed trades in every test year, the same as M5 to H4.

What the search for OANDA's rates found:

- OANDA publishes daily long and short rates, but only for the last 365 days. The v20 API gives the current rates only. Nothing for 2011 to 2023 can be had from OANDA.
- The available year was saved: 364 dates, 10 December 2025 to 8 December 2026, US division, in `data/financing/oanda_published/division1_group1/` (`scripts/fetch_oanda_financing.py`). No research or evaluation code reads it.
- In that year the two sides together cost 2% a year on each pair, against the proxy's 8%. EUR_USD: long -2.62%, short +0.59%, a credit. GBP_USD: -1.02% each side. In pips a week on EUR_USD: OANDA -5.79 long and +1.33 short; the proxy -13.26 and -4.42.

Two further decisions (15:45 UTC): the owner's account is with OANDA Europe or UK, and the financing of 2011 to 2023 is to be rebuilt from OANDA's stated method and central-bank rates, tested against the saved year, with a safety margin.

- The UK division's year was saved too (`division4_group1`). Every row equals the US division's.
- `scripts/rebuild_financing.py` downloaded the overnight rates (federal funds, SONIA, EONIA and the euro short-term rate) and rebuilt the rates as the overnight-rate difference less a 1% fee a side. Against OANDA's own EUR_USD rates the mean absolute error is 0.05 percentage points.
- With a margin of 0.75% a side the rebuild was never cheaper than OANDA on EUR_USD in the saved year. Credits are removed as well.
- Result for 2011 to 2023, `data/financing/rebuilt/financing_schedule.csv`: a EUR_USD long averages -2.62% a year (44% of the proxy), a short -1.02% (51%). In 2011 a short costs more than under the proxy.
- The simulator is unchanged. The schedule becomes the cost rule only when the next spec version, its tests and a new cost-model identity are written. The full record, with what the rebuild rests on, is in `docs/DECISIONS.md`.

## Defects found

1. `.gitignore` line `data/` also ignores the package `atlas/data/`. Its seven source files are not in git.
2. The only commit tracks `Atlas Project v2.zip` (328 MB, research ledgers inside, no `.env`). The push to GitHub fails on it. `.env` is ignored and not tracked.
3. Documents out of step with the repository: 107,944 trials in the spec, config and checklist against 117,741 in the ledger; the README says only EUR_USD is simulated; `pyproject.toml` says spec V1.3; the checklist header says 80 tests passed.
4. `screen_log.jsonl` keeps 225 early lines with a t and no score, the artefact corrected at 06:52 UTC. A reader has to filter on the score.
5. The idea loop was not stopped by a stop file (see the state table).
6. Labels leave out financing (stated in `labels.py`), so a label for a multi-day hold is better than the simulated trade.
7. `cost_model_id` names the EUR_USD tape whatever pair the context holds.
8. torch has no CUDA build, so sequence models cannot use the card as installed.
9. Already recorded in `docs/DECISIONS.md` and left alone: an order can fill at the open of the bar in which the previous position exits.

## What can be reused

Keep as they are: the simulator and kernel, the discovery cost model, the M1 stop check, the labels from simulator exits, the data loaders and the 2024 firewall, `DiscoveryContext`, the screen pass rule and its count, the book, the validation scorer and access log, the tests.

Extend: the DSL blocks and `structure.py` as a signal library; `screen_log.jsonl` as the base of the experiment count; the report page.

Replace: the model's fixed form in `autoscreen.py`, the idea index as memory, and `predictor.py` as the ML engine (its features, walk-forward split and purge are worth keeping).
