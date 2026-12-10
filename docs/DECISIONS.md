# Decisions for V1.1

These are provisional engineering choices. Changing evaluation policy needs a new spec version before research results are compared.

## Repository

The workspace contained only `ATLAS_MASTER_SPEC.md`. Nothing from an earlier implementation or from FXCM was imported. Experiment IDs are tied to evaluator `1.1.0`, the config hash, and the dataset hash. A mismatch refuses resume.

Tabular storage is pandas plus PyArrow. Polars is allowed by the spec and was not needed for the tested path.

## OANDA

The public instrument page `developer.oanda.com/rest-live-v20/instrument-ep/` returned 404 when checked. The current pricing page documents the account-scoped twin `GET /v3/accounts/{accountID}/instruments/{instrument}/candles`. The v20 OpenAPI and the official Python client still define `GET /v3/instruments/{instrument}/candles` with the same candle query. Atlas calls that instrument route, as the spec requires.

Verified query rules used in code:

- `price=MBA`, `smooth=false`
- `count` maximum 5000, default would be 500 if omitted
- do not send `count` together with both `from` and `to`
- `includeFirst=false` after the first page so the boundary candle is not repeated
- `dailyAlignment=17`, `alignmentTimezone=America/New_York`, `weeklyAlignment=Friday`
- returned timestamps stay UTC

There is no order, trade, or position method. A path containing those segments raises before any request.

Earliest history is probed by binary search. The code does not assume a 2002 or pre-2012 start. No probe has been run, because `OANDA_API_TOKEN` was not set.

Pip sizes for the three pairs are provisional `0.0001` until an account instrument payload supplies `pipLocation`. EUR_GBP is not executable. A non-USD quote raises instead of inventing a conversion.

Higher-timeframe research defaults to native candles. M1 aggregation is only a reconciliation report. Bid and ask are aggregated separately.

Prices that are not exact multiples of `1e-8` are rejected. Money uses the same scale, so EUR_USD unit P&L is exact integer arithmetic. Financing and other non-terminating charges round up. Sizing rounds units down.

## Execution

Default account: 10,000 USD, risk 0.25% per trade, max drawdown gate 8%, margin rate 2% (50:1), max margin use 100% of equity. These live in `configs/v1_1.yaml`.

Slippage default is 0.1 pip. The adverse sizing allowance defaults to entry slippage plus exit slippage. Spread is widened inside the quotes for stress and is not subtracted a second time.

Stops use the executable side. Long exits on bid, short exits on ask. If stop and target are both touched, the stop fills. A gap through the stop fills at the open, then slippage. A gap through the target fills at the target, which discards a better open. Time exits and drawdown liquidations use the next bar open. Liquidation is scheduled at the close that breaches the mark-to-market drawdown and fills on the following open, so a gap can exceed 8%.

Financing proxy, not a broker file: long pays 6% annual of entry notional, short pays 2% annual. Each weekday 17:00 America/New_York that is strictly after entry and at or before the exit is charged. Wednesday is 3x. Saturday and Sunday are not separate charges. Range exits, whose intra-bar time is unknown, accrue through that bar's close.

One position. Extra intents on an occupied bar are overlaps. Units are never negative and never increase because the previous trade lost.

## Features and labels

A higher-timeframe bar is joined backward on its close time. Auxiliary M1 values use the same rule plus a freshness bound (default two minutes). A missing required input sets `abstain` and does not zero-fill. EUR_USD-only frames do not require GBP_USD or EUR_GBP.

SMT compares the current completed high or low with the previous N bars, excluding the current bar. Equality is not a break. A pivot that needs `k` bars on the right is stored at bar `i+k`.

`log(EUR_USD) - log(GBP_USD) - log(EUR_GBP)` is a diagnostic. It is not a quote and not an arbitrage signal. The identity is zero only when the three completed mids are consistent.

Labels are per-notional outcomes of an independent long and an independent short, produced by the shared simulator. Outcomes that cross a fold boundary, 2024-01-01, or 2025-01-01 are purged.

Ablations A–D and E (explicit SMT and triangle off versus on) share one budget, one capacity, and one fold count. The runner records matched timestamps separately from each arm's full history.

## Models

Qlib is not a dependency. Its licence is MIT and its benchmarks are cross-sectional equity scores on Alpha158/Alpha360. That label shape is rejected.

LightGBM and XGBoost are trained through their native boosters because the sklearn wrappers import scikit-learn, which this environment does not have and which the spec does not require. CatBoost is the official `CatBoostRegressor` with file logging disabled.

DoubleEnsemble follows Zhang et al. and the Qlib reference, with LightGBM as the base, `decay=0.5` (the published Qlib benchmark value; the upstream constructor default `None` would throw), a seeded shuffle, and a 1-d target.

TCN is a causal dilated network after Bai, Kolter, and Koltun (2018). ALSTM is a compact dual-stage attention LSTM after Qin et al. (IJCAI 2017). TFT is a small PyTorch module after Lim et al. (2021) whose forward signature accepts past market data and known future calendar values only. Qlib's listed TFT is a TensorFlow equity benchmark and was not ported. Future market inputs are not accepted.

Thresholds and scalers fit on training rows only.

## Search and operations

Ollama is optional. A connection error returns no proposals and deterministic search continues. Proposals must match the DSL schema. Shell, imports, evaluator edits, and holdout language are rejected. Code execution is disabled.

Calendar search allows one restriction. Combinations raise until a config flag is deliberately turned on. That flag is false in `configs/v1_1.yaml`.

The local and ML engines both import `atlas.execution.simulate`. A test asserts those references are the same function, and the Numba engine matches its P&L on identical intents.

Sessions, in local clock time, are provisional: Sydney 07–16, Tokyo 09–18, London 07–16, New York 08–17. Month, weekday, and hour use the UTC decision timestamp.


# Decisions for V1.3 (9 December 2026)

Spec `ATLAS_MASTER_SPEC.md` V1.3.1 to V1.3.10. Evaluator 1.3.0. The V1.1 sections above still describe how a trade is filled and what it costs. This section records why discovery is now scored, gated and searched differently, and the evidence for each choice. This directory is not a git repository, so "the same change" means the same working tree: code, spec and these notes were edited together.

## What was measured before anything was changed

`research/discovery/continuous_v12.sqlite`, read without write access at the start of the work: 273 completed trials, 0 qualified, 0 with a positive rank. 190 ranks sat between -0.0025 and -0.0045 a month, median -0.00296. 29 ranks were exactly 0.0, each from a book with too few trades. 243 of the 273 carried an M1 stop "disagreement". That search kept running under the old rules until it was stopped at 551 completed trials. The file is still on disk, untouched, and nothing reads it.

## One discovery score

The score is the compounded net return per eligible month, pooled over the three test windows (spec V1.3.1). It replaces both the provisional rank (median fold value minus half the dispersion, full calendar) and the `slice_monthly` number the page and the seed picker had been climbing. `slice_monthly_return` and `Qualification.raw_rank` were removed, so there is no second number left to rank on.

Eligibility comes from the calendar rule. The earlier slice number scored a weekday book only on months that contained one of its trades, which lets a book choose its own denominator. A weekday book is now scored on all 84 months and a month it does not trade is 0%.

An eligible month runs to the start of the next eligible month. Without that, a January position that closes on 2 February would lose its exit from the January score.

Pooling was chosen over the median-minus-dispersion rank because the target is stated as a monthly return. The per-fold values are still gated (each must be positive) and stored.

## Evidence floor

Fewer than 21 closed trades in a fold means no score (`INSUFFICIENT_EVIDENCE`). Evaluation stops at the first such fold. This is what keeps the 0.0 rows of the old ledger out of every table and out of the seed set.

## Drawdown

Discovery runs with the 8% entry halt off and gates on the recorded drawdown of the whole path. The -0.3% a month cluster was the halt: a book that stops after losing 8% and is then flat for the rest of a two-year window compounds to about -0.3% a month whatever it trades. `tests/test_v13_objective.py::test_drawdown_is_recorded_and_does_not_freeze_the_book` works one case by hand: with the halt, two stops leave 9,025 USD and the third order is refused; without it the third order wins 1,353.75 USD and the book ends at 10,378.75 with a recorded drawdown of 10.65%.

## M1 stop check

The old check looked at M1 bars from the entry to the exit bar's open plus its first minute. A stop touched in minutes two to five of the exit bar was therefore a "disagreement", and so was a dip inside the bar after a time exit. The check now uses `Trade.stop_price`, which the kernel writes from the position it held, and the windows in spec V1.3.5. Prices are compared as integer ticks.

Evidence that the old disagreements were not real: on the saved pre-2024 candles the native M5 bid low, ask high, bid high and ask low equal the M1 aggregate on all 595,191 M5 bars from 2016 to 2023, with no M5 bar missing its M1 bars and no M1 bucket missing its M5 bar. In the V1.3 run the check ran on every one of 25,393 trials and 13,814,652 trades: 3,789,223 stops confirmed, 10,025,429 non-stop exits confirmed clear, 0 unconfirmed, 0 missed, 0 unverified.

Since M5 is an exact aggregate of M1 here, the check cannot fail on this data for M5-executed trades. It remains a guard against a candle file that disagrees with its own M1.

An unconfirmed stop (booked by the simulator, not shown by M1) is counted and not disqualifying, because the loss is already in the P&L. A missed stop or an unverifiable non-stop exit is unresolved and disqualifies. In both cases the score is kept.

## Seeds and best-so-far

`Ledger.offer_best` is the only way a best-so-far record moves, and it moves only on a strictly higher score under the ledger's own objective and cost model. The search takes its parents from `Ledger.seeds`, which returns lineage incumbents only. A lineage is (slice, timeframe, family), so a strong family cannot crowd the others out of a slice. In the V1.3 run 8,385 refinement children were simulated and 717 were adopted.

The new ledger is a new file. The old raw ranks are not migrated, not read and not compared.

## Search space, timeframes and the execution tape

Stop distance, reward-to-risk, hold and direction are now searched for every family (spec V1.3.7). Direction was already a search dimension in section 7 and had no implementation.

Higher timeframes use native candles for signals and the M5 tape for fills. Checked on the saved data from 2016: M15 198,913 bars, M30 99,471, H1 49,741, H4 12,441 and D 2,076 all have bid and ask highs and lows equal to the M5 aggregate inside the bar, and no M5 bar inside a higher-timeframe bar closes after that bar's `close_time`. So deciding at `close_time` uses nothing later than the decision.

Signals are computed once on a contiguous tape that starts 3,000 completed bars before 2017, then cut into folds. The execution tape of a fold runs 8 days past the window so that a four-day hold opened on the last day can reach its own exit. Fold three cannot run past 29 December 2023.

## Signal fixes

- `time_of_day` read a `decision_time` column that discovery frames do not have, so the family returned no signal and every one of its trials was an empty book. It now uses the bar close. Most of the 29 zero ranks were this family.
- `smt` ignored its `lookback` parameter; the divergence was computed once with a fixed window of 5. It is now computed per candidate. `range_break_smt_fast` is tested equal to the loop version bar for bar.
- `triangle` used GBP_USD and EUR_GBP bid closes where section 9.2 says mid closes. That left a spread-sized positive bias, larger than the family's largest threshold, so the family was close to a constant short. It now uses (bid + ask) / 2.
- `wilder_rsi` runs the same recursion through numba. Tested equal to the Python recursion.

## Simulator speed, P&L unchanged

`simulate()` rebuilt the `complete` flag list for the whole tape once per intent. One fold with 2,368 intents took 29 to 50 seconds inside `simulate`. The flags are now built once, the tape can be prepared once per fold (`prepare_tape`), the equity curve stays in integer arrays, and drawdown is found with numpy and reported as the exact Decimal. A full three-fold trial takes 0.1 to 0.8 seconds. The V1.3 run did 25,393 trials in 687 seconds on five workers.

The kernels gained two outputs, the stop and the target of the position, and nothing else. Evidence that P&L did not move: nine values logged by the old code (rank and slice number for rsi May, candle_stats June, mtf August at two exits, triangle October, ma_trend November, breakout December, rsi April, and an all-hours momentum book with 3,989 trades) were recomputed with the new simulator and the old metric code and matched to the last printed digit. The 14 hand-calculated fixtures still pass, and reference and numba kernels agree trade for trade with slippage and financing on a 2,600-bar tape.

One behaviour of the kernel was noticed and left alone because changing it would change P&L: a position that exits inside a bar and a new order filled at that same bar's open are both accepted, although the exit happened after that open. It needs an order whose fill bar is exactly the exit bar.

## ML labels and the ML score

The label loop in `runner.py` was replaced by `atlas_core.labels.template_outcomes`, which calls the numba kernel's own `_range_exit` and `_open_exit`. Tested equal to single-order `simulate()` runs on 70 sampled bars, both sides.

The old training target was `max(long outcome, short outcome)`. That has no direction in it. The target is now long outcome minus short outcome in multiples of the stop, and the threshold is calibrated on the outcome of the side actually taken.

The old purge kept a row when decision time plus one hour was before the train end. The outcome loop counted bars, not minutes, so a Friday evening row was labelled with Monday's prices. Rows are now purged by the time the outcome actually resolved.

One model is one candidate scored over the three folds by `assess_folds`. Before, each (model, fold) was assessed alone, and the three-year fold could have qualified by itself.

## Colab

The copy from Drive is a chunked read in the notebook's own process with a line after the first chunk and about one a second after that. `install_requirements` pins the installed Torch, pandas, numba, pyarrow and numpy in a pip constraints file and raises if any of them changed. A SQLite ledger on a Google Drive path is refused by `Ledger`.

The Colab run in the owner's screenshot (`hypotheses: 0`) was the old code on Drive resuming an old checkpoint that listed every trial as done. It is not a result of the new runner. With the new code on Drive, the old checkpoint is renamed `state.before_<version>_<time>.json` and the four models are scored under the current rules.

## Tests

`test_three_instrument_download_and_aggregation` was already failing before this work: its stub returned the same candle on every page, which the pager, since it was changed to keep going after a short page, correctly reports as a stall. The stub now honours `includeFirst=false`, and the assertion accepts the fuller error text. The downloader was not changed.

## The V1.3 run

`research/discovery/discovery_v13.sqlite`, 11.5 minutes, stopped by the stop file: 25,393 trials, 20,032 scored, 5,361 with no score, 0 failed. 1,573 qualified. 95 qualified at 0.01 or more, all of them month books, in eight months (1, 2, 3, 7, 8, 9, 10, 12). The best qualified weekday book scored +0.00151.

Best qualified candidate by score: February, M5, `time_of_day` hour 12, short only, 15 pip stop, 3:1, 960 minute hold. Replayed by `atlas report candidate`, identical to the ledger row:

- score +0.018741; fold values +0.03150, +0.01232, +0.01459; six of seven Februaries up (2021 was -1.06%)
- maximum drawdown 2.18%; 140 closed trades (40, 40, 60), 20 each February, 2017 to 2023
- M1: 74 stops confirmed, 66 exits confirmed clear, 0 unresolved
- costs: financing 58.02 USD, slippage 46.88 USD on 2,343,897 units; score +0.01973 without slippage, +0.01957 without financing, +0.02199 at mid quotes
- with the 8% entry halt on: the same book
- 1.5x costs: +0.00937, every fold positive. 2x costs: +0.00406, third fold negative

## What the V1.3 run does and does not show

It shows the pipeline produces positive, costed, M1-checked books. It does not show an edge.

- A month book is judged on seven months. February had 1,224 scored hypotheses. The expected best monthly Sharpe ratio of that many books with no edge is 1.43; this candidate's is 0.90.
- The same book on 2011 to 2016, which the search never scored: -0.0082 a February, two of three windows down, 6.4% drawdown. Spreads in those years were 1.2 to 1.5 pips at the median against 1.3 to 1.6 in 2017 to 2023, so the cost is comparable.
- Over the best qualified candidate of all 17 slices (`research/discovery/reports/shortlist_discovery_v13.json`): 17 of 17 replay to their ledger values; 16 of 17 lose money on 2011 to 2016; 8 of 17 fail the 1.5x stress; 3 of 17 are above the luck benchmark, and those three all lose on 2011 to 2016. Of the eight at 0.01 or more, none passes all three checks.
- For scale: 23% of all scored trials have a positive score on 2017 to 2023. One in seventeen of the selected best is positive on the years they were not selected on.

The local search chooses parameters on the test windows. Nothing inside discovery is out of sample for it except the 2011 to 2016 replay, which is reported and is not a gate. The written protection against this is the single 2024 validation. Spending it on any of these candidates is not recommended.

## Known limits

- The gates do not control false discoveries on a seven-month sample. See above.
- Financing is a proxy. Labels do not include financing.
- The all-hours board is not searched.
- The 1.5x stress is run on reports, not on every trial, so the ledger's qualified count includes candidates that fail it.


# Decisions for V1.4 (9 December 2026)

Spec V1.4.1 and V1.4.2. Evaluator 1.4.0. Both changes were requested by the owner after the V1.3 run.

## Ten closed trades in every test year

"Fewer than 10 a year" is read as: every calendar year of every test window, 2017 to 2023, needs at least 10 closed trades, counted by the year the order was decided. The average reading would have changed almost nothing, since 21 per fold already means 10.5 a year in the two-year folds; only 40 of the 1,573 V1.3 qualified candidates had a fold averaging under 10 a year. It is part of the evidence floor, not a gate on a scored book: below it there is no score, as the request was not to have such models at all. Stored V1.3 rows carry no per-year counts, so the rule could not be applied to the old ledger; V1.4 has its own.

## Combined families

A pair trades where both parts point the same way on the same bar. The pair is a family of its own for lineages, so a pair is refined against itself and not against its parts. Either spelling of a pair hashes to the same candidate.

The example in the request, RSI with breakout, rarely trades under this rule: in this DSL the RSI family fades an extreme and the breakout family follows one, so they seldom agree. Pairs of the same kind (breakout with momentum, RSI with volatility bands) or a trigger with a trend state (mean reversion with moving-average trend) do trade.

Cost, stated in the spec: 66 families instead of 11 means about six times the hypotheses per slice. The luck benchmark sqrt(2 ln N) / sqrt(months) rises with N. Combining does not by itself make a result more believable; a confirmed pair has to clear a higher bar than a single family did.

## The V1.4 run

`research/discovery/discovery_v14.sqlite`, 25 minutes, stopped on its time limit: 51,959 trials (7,994 single families, 43,965 pairs), 27,417 scored, 24,542 below the evidence floor, 0 failed. 2,704 qualified. 213 qualified at 0.01 or more, all of them month books, 186 of them pairs. Every month has a qualified candidate at 0.0099 or more. The best qualified weekday book scored +0.0020. The M1 check left nothing unresolved in any trial.

Checks on the best qualified candidate of each of the 17 slices (`research/discovery/reports/shortlist_discovery_v14.json`): 17 of 17 replay to their ledger values; 15 of 17 lose money on 2011 to 2016; 5 of 17 fail the 1.5x stress; 1 of 17 is above the luck benchmark (December, 1.54 against 1.45, and it loses on 2011 to 2016). Of the 11 at 0.01 or more, 9 pass the stress, 1 is positive on 2011 to 2016 (March: +0.0019 there against +0.0176 on the test windows), and none passes all three.

Against V1.3: six times the families doubled the trials and more than doubled the count at 0.01 or more (95 to 213), and filled in the four months that had none. The best weekday book, which is judged on 84 months, moved from +0.0015 to +0.0020. More hypotheses raised the best month scores. They did not make them hold on other years.

## Owner decisions of 9 December 2026, 04:39 to 04:55 UTC (not yet implemented)

Recorded here so they are not lost. None of them is in the code or the spec yet; each needs a spec version before it is relied on.

- Risk per trade may rise. The account must not fall more than 15% from its high.
- Orders are planned on the OANDA practice account. Nothing that places an order is to be run until the owner says so.
- A validation score on 2024 to 2026 is wanted beside the discovery score. A model that fails it is shown marked as failed and is never traded. This replaces "2024 once, 2025 onward locked", and leaves no untouched data except what has not happened yet.
- Keep the 17 slices. On a date, the higher rated of the month model and the weekday model trades.
- A daily model needs about 3 trades a month. The floor for faster models was left to a recommendation. No weekly models.
- The search may run all night on this PC.

## Decisions for V1.5

The owner decisions listed above are now in the spec (V1.5.1 to V1.5.5) and in the code, except the order script, which is not written.

Trade floor. A daily model needs one trade per seven daily bars it may decide on in a test year: 3 for a month model, about 7 for a weekday model. M5 to H4 keep 10 a year. The floor is not raised with speed, because a floor that grows with the bar count forces a fast model to trade without a signal. The 21-per-fold rule is withdrawn. Weekly bars are not a strategy timeframe and are not read.

Validation. The window is 1 January 2024 to 30 November 2026, 35 months, fixed by the newest bar in the snapshot. It is one fold run by the same `DiscoveryContext.evaluate` as discovery, so the score, costs, floor and M1 check are the same code. Only `atlas/validation/scoring.py` opens those years. A result is stored by candidate id and never recomputed; a change of window, cost model or evaluator archives the old file and starts a new one.

The cost of validating every hour, stated plainly: each pass validates whichever candidates newly lead their slices. By morning dozens will have been validated, and picking the ones that passed is itself a selection. The page shows the count for that reason.

Account. Higher discovery score takes the date. Because a month score is per month traded and a weekday score is per calendar month, the month model wins every date it is eligible for; per day in charge that is also the right order (about 1% over 21 days against about 0.1% over 4 days). The weekday models matter only where a month has no model, or in forward trading where the month model has not passed.

Month against weekday (V1.4 ledger, owner's question of 05:12 UTC). Best month models: mean +1.34% over 7 months each, luck benchmark about +2.2%, 2011-2016 mean -0.81%, 1 of 12 up. Best weekday models: mean +0.15% over 84 months each, luck benchmark about +0.25%, 2011-2016 mean -0.03%, 1 of 5 up. Weekdays take 29% of the search. Kept, pending validation scores.

## First validation run, 9 December 2026, 05:31 UTC

Ledger `discovery_v15.sqlite` about twenty minutes into the overnight run. The best qualified model of each of the 17 slices was validated; 17 validated in all. Files: `research/discovery/reports/shortlist_discovery_v15.json`, `account_discovery_v15.json`, `research/validation/validation_scores.json`.

- 4 of 17 passed: June (+0.0004), October (+0.0045), Tuesday (+0.0003), Thursday (+0.0014). 13 failed. None was short of trades. The M1 check left nothing unresolved.
- 10 of 12 month models lost on 2024-2026. Their discovery scores were +0.0069 to +0.0167; their validation scores were -0.0205 to +0.0045.
- None of the 17 is above the luck benchmark. 2 of 17 are positive on 2011-2016.
- Account, 2017-2023: +1.00% a month at 0.25% risk (worst fall 5.5%); sized to 0.45% risk, +1.79% a month (worst fall 9.8%), 1,924 trades.
- Account, same models, 2024 to November 2026: at 0.25% risk -13.2% in all, at 0.45% risk -11.7% in all. Both runs reached the 15% halt, the first in 2025 and the second in 2024, and did not trade after it. 4 of 35 months up.

Reading: the models the search finds make money on the years they were picked on and lose on the years after. That is what selection from thousands of tries with no real edge looks like. Four passes in seventeen, three of them barely above zero, is not evidence of an edge. Nothing here is fit to trade.

## Validation at once instead of hourly (owner, 9 December 2026, 05:37 UTC)

The owner asked for the validation score of a new best model immediately. The refresh process now keeps the validation tapes of every research timeframe in memory, looks at the ledger every 20 seconds, and validates any slice leader it has not validated. The slow checks (cost stress, 2011-2016, luck benchmark) and the account figure stay hourly because they rebuild 2 GB of stressed tapes; a new leader shows them as pending.

It is still a separate process, still only the best qualified candidate of a slice, still once per candidate, and the search still cannot read the result. What changes is the number of candidates tested on 2024-2026: in a refinement phase a slice's leader can change many times an hour. The owner was told that this spends the validation years faster. The count of validated candidates is on the page and in `research/validation/access_log.jsonl`.

The owner was also offered a stricter pick (highest scorer that is also positive on 2011-2016 and passes 1.5x costs). Not decided; not built.

Also added: `scripts/overnight_watchdog.ps1`. A search worker that dies stops the search by design, and nothing restarted it. The watchdog restarts the search or the refresh when its process is gone, unless its stop file exists.

## Account figure withdrawn (owner, 9 December 2026, 05:39 UTC)

The owner does not want a simulated account: the best model of each month and weekday with its validation result is enough. The refresh no longer runs the account step and the page has no account block. `atlas/validation/account.py` and its tests stay, because the date rule in it (`day_table`) is what an order script would use; nothing calls the simulation. The two figures already computed are in the entry "First validation run" above and in `research/discovery/reports/account_discovery_v15.json`, which is left on disk and no longer updated.

Open as a result: risk per trade and the 15% stop for the practice script have no written rule now. They must be written into the spec before an order script relies on them.

## Search stopped, idea screen built (owner, 9 December 2026, 06:00 UTC)

By 05:57 UTC the search had tried 107,944 models; 39 slice leaders had been validated on 2024-2026 and 32 had failed. The owner asked for the cause to be fixed so that compute is not wasted.

Test, on the ledger's own untuned trials (coverage and exploration, 40,131 with at least 40 earlier and 30 later trades; now `atlas report persistence`). Result per trade in multiples of the amount risked (R), with an estimated 1.5 pip round-trip cost added back:

- Month models: the best 1% in 2017-2020 averaged +0.26R then, and -0.07R in 2021-2023. The best 10%: +0.11R then -0.04R. The middle 80%: -0.03R then -0.04R.
- Weekday models: best 1% +0.21R then -0.05R; best 10% +0.09R then -0.04R; middle 80% -0.04R then -0.04R.
- After costs every group loses 0.13R to 0.20R a trade later. 8% to 14% of trials are profitable later.
- Cost per trade is 0.30R at a 5 pip stop (0.5% of those trials profitable later) and 0.01R to 0.05R at 30 to 120 pips (12% to 14%).

Reading: early winners do not stay ahead, so the 66 families hold no edge on these slices that selection could find. Before costs they are about break-even; what lasts is the cost. A stricter pick, a trend filter or more hours would not change that. The rank correlation between the two periods is +0.2, and it comes from the losers staying losers.

Decision: the continuous search is stopped (stop files are in `research/discovery`; the ledger is kept). Spec V1.5.6 replaces it with the idea screen: a short written list of variants, three separate periods over 2011-2023, all days of the year, pass only if positive in each period, above the luck hurdle for everything screened so far, and positive at 1.5x costs.

First three ideas, screened the same morning, about one minute of compute in all (`research/screen/*.json`):

- intraday_seasonality (24 variants: sell at 06-08 UTC or buy at 14-16 UTC every day, hold 4 or 8 hours): 0 passed, 0 positive in all three periods. Best t +0.82 against a hurdle of 2.52: selling at 08:00 for four hours earned +0.006R a trade, which is the published effect at about the size of the costs. Buying in the US afternoon and holding eight hours crosses the 22:00 rollover and pays the financing proxy: t about -8.
- asian_range_reversion (56 variants: fade extremes in Tokyo hours): 0 passed, 0 positive in all three periods. Best t -0.46. Six variants had too few trades.
- liquid_hours_trend (44 variants: momentum, breakout and moving-average trend in London or New York hours): 0 passed, 0 positive in all three periods. Best t -1.15.

124 variants screened; hurdle now 3.10. Nothing passed, so nothing was validated. The simple technical signals in this project do not make money on EUR_USD at these costs in any form tried so far. The target of a qualified model at 0.01 is not met, and no profit is claimed.

## Autonomous idea loop (owner, 9 December 2026, 06:10 UTC)

The owner wants the system to produce its own ideas. Chosen: the language model already installed on this PC proposes ideas all night, after new building blocks are added (spec V1.5.7).

What was built: four screen-only building blocks (`prev_day_break`, `session_range_break`, and the filters `hours` and `turn_of_month`); a written backlog of seven more ideas; `atlas research auto`, which runs the backlog, then asks the model (Ollama, `qwen3.5:9b`, about 57 tokens a second on this GPU, 5 to 10 seconds an idea), then falls back to a seeded sampler when the model gives nothing usable; `atlas report validate-screen --watch`, a separate process that validates what passes; a page section; the watchdog in screen mode.

Why a model and not only a sampler: it is slow, and that is useful. Every variant raises the luck hurdle for all the others, so a few hundred considered proposals an hour leave more room for a real result than tens of thousands of blind ones. Its limits are stated in the spec: it can only fill in the form. In a first probe about two replies in three were usable; the rest named a family that does not exist or left a parameter out, and were dropped.

The existing `atlas/local_research/ollama.py` guard is reused for the prompt (it refuses anything from the closed years). The count of screened variants is written with a thousands separator so that a count such as 2,024 cannot be mistaken for a year by that guard.

First run, 06:12 UTC, the seven backlog ideas and two model ideas (159 variants, 283 screened in all, hurdle 3.36): nothing passed.

- asian_range_breakout: best t +0.01. previous_day_levels: best -3.24. london_open_momentum: -0.94. new_york_reversal: -0.17. pound_lead: -2.33.
- month_end_flow: selling at 15:00 UTC on the last weekday of the month and holding four hours made money in all three periods, +0.07R a trade on 156 trades, t 2.15. The hurdle was 3.25. It is the closest result so far and month-end hedging flows around the London fix are a plausible mechanism, but it is inside what the best of 283 tries reaches by luck. Not a pass.
- weekday_drift: best t +1.28; one variant up in every period at t 0.76.
- The two model ideas (a London pullback and a London breakout) lost in every period.

The loop was then left running under the watchdog.

## December has two validation months (owner's question, 06:15 UTC)

The owner asked whether December could be validated one year earlier so that it has three months like the other month models. Not done. December 2023 is inside the third test window and is one of the seven Decembers every December model was chosen on, so counting it as validation would add a month the model has already been selected to do well in. December keeps December 2024 and December 2025. The 2011-2016 replay gives it six Decembers the search never scored. Its third validation month arrives when December 2026 is complete and the snapshot is refreshed; the window end is the last complete month by rule (V1.5.2). No rule was changed.

## Loop check before leaving it overnight (9 December 2026, 06:23 UTC)

The owner asked whether the loop was fit to leave. State at 06:23: 74 ideas by the loop (7 written, 66 from the model, 1 from the sampler), 482 variants, hurdle 3.52, none passed. Two weaknesses were found and fixed; the loop was restarted at 06:30.

1. The model kept to one corner. Building blocks in its 66 ideas: hours filter 176 uses, ma_trend 42, mean_reversion 37, momentum 30, vol_bands 25, rsi 23, breakout 20, session_range_break 14, smt 7, triangle 2, turn_of_month 2, candle_stats 1, clock 1, prev_day_break 0. Two of the 66 had a variant with a positive t (best +0.32). That corner is the one the stopped search already covered. Fix: each request now names a focus in rotation, so every block, filter, calendar key and slow timeframe gets its turn, and every fourth request asks for a refinement of one of the three closest ideas (the closest is month_end_flow at t 2.15). The focus is recorded with each idea. The request also sets the model's context to 8,192 tokens; it was running at 4,096, which a long list of earlier ideas could have filled.

2. The cost-stress step could have failed at the one moment it matters. It runs only when a variant has cleared every other check, and it rebuilt 13 years of quotes as Decimal objects, about 1.5 GB, with 1.7 GB of memory available (the language model's server holds 4.9 GB). A failure there would have dropped the idea. Fix: the 1.5x tapes are built in whole price ticks from the prepared tapes. Checked on the real pre-2024 candles: no bar of 1,048,620 has an extra that is not a whole tick, and on 12,114 bars of February to April 2020 every array equals the official transform. A test also runs both through the simulator and compares final equity.

Not changed: the pass rule, the hurdle, the periods, what the model may do. The "Earlier search" section stays on the page as a record of the stopped search; it uses no compute.

## Refinement moved from the model to the program (9 December 2026, 06:40 UTC)

After the 06:30 restart the focus rotation worked: in 27 model ideas the clock signal was used 10 times (once before), and the previous-day break, the month-end filter, mtf, smt and triangle each appeared. Three ideas had a positive best t (+1.52, +1.29, +1.17) against two in the 66 before.

The refinement requests did not work. In all seven (ideas 119, 123, 127, 131, 135, 139, 143) the model ignored the ideas it was shown and returned London moving-average or momentum ideas, best t -0.42 to -8.07. A quarter of the loop was going to that.

Change: the model is no longer asked to refine. Every fourth turn the program takes one of the three closest ideas in rotation and screens up to eight variants one step from its best variant. It never flips a two-valued switch (that is the opposite trade) and never drops a side of a clock signal (that leaves the same trades or none). When an idea's neighbours are used up, the turn passes to the next idea, then to the model. At the change the three closest were month_end_flow (t 2.15), a sampler idea that fades breaks of the 19:00-22:00 UTC range (2.05) and a midnight mean-reversion idea from the model (1.52).

This is hill climbing on results from 2011-2023, the thing the stopped search did at scale. The differences: 156 months of evidence instead of 7, three periods that must each be positive, every variant counted toward the hurdle, and a neighbourhood of about 15 variants that runs out. Whatever passes is still checked once on years it was not picked on.

Also fixed: idea numbers are now one past the highest used, so a number cannot be given to two ideas after a restart.

## Page shows the idea screen alone (owner, 9 December 2026, 06:41 UTC)

The owner asked for statistics that no longer apply to be hidden. The page at / now shows only the idea screen: what is judged, what passed, the five closest ideas and the latest ideas. The stopped month-and-weekday search, with its best-so-far tables and validation column, is kept at /earlier. The idea screen has no model per month or per weekday; every idea trades all year, and may be limited to one session, weekday or hour.


## Stop refining what does not improve; random exploration (owner, 9 December 2026, 06:46 UTC)

The owner asked for two things familiar from reinforcement learning: stop refining ideas that are not improving, and sprinkle in ideas from nowhere.

Refinement already stopped by itself for one idea, since neighbours are taken around its best variant and run out when none does better. What was missing: the turn then went to the model instead of to the next idea, and an idea with a negative t could be refined. Now refinement looks down the ten closest ideas with a positive t and gives the turns to the first three that still have an untried neighbour.

Exploration: the sampler only ran when the model failed (4 of 279 ideas), yet one of those four is the closest idea so far (fading breaks of the 19:00-22:00 UTC range, t 3.12). One turn in eight is now a random sample regardless of the model. The split of turns is 5 in 8 the model with a rotating focus, 2 in 8 refinement, 1 in 8 random.

## Correction: versions with too few trades were listed as an idea's best (9 December 2026, 06:52 UTC)

Found while adding returns to the page at the owner's request. A variant below the trade floor is stopped at the first period it fails and has no score. Its monthly t was still computed from the period or two it did run, and the screen sorted by t, so such a variant could sit at the top of an idea's report. It could never pass (the pass rule requires a score in every period), so no pass was ever wrong. But 61 of the first 361 ideas listed such a variant as their best, the index recorded its t, the page's closest list showed it, and the refinement step spent turns stepping around it.

Numbers reported to the owner between 06:40 and 06:50 that were this artefact and are withdrawn: the evening range fade at t 3.12, and the "night mean-reversion" climb of 2.55, 3.39, 3.60. The month-end idea at t 3.05 is real (156 trades, a score in every period).

Fix: a variant without a score has no t. The closest list, the refinement step and the page take an idea's best version only from variants judged on every period. Old index lines keep their recorded t; readers re-derive the best version from the report.

Closest ideas after the fix (hurdle 3.79): month_end_flow t 3.05, +0.015% a month at 0.25% risk; then a midnight sell with a mean-reversion condition at 1.54, +0.054% a month; nothing else above 1.3.

The page now shows, for the closest ideas and the latest ideas, the best version's average return per month and per year on 2011-2023, the return in each period, its worst fall, its trades and its exact settings.

## Objective of 3% a month: Phase 1 and checkpoint A (owner's prompt, 9 December 2026, 06:57 UTC)

The owner set the objective at a book earning 3% a month or more with a worst fall of 15% or less, holding on years it was not built on, and authorised four changes: research and simulated execution on GBP_USD and EUR_GBP; a book of many strategies at once with a cap on open risk; risk sized to a 12% worst fall with a halt at 15%; a prediction model trained on the local graphics card. They are written into the spec as V1.5.8 to V1.5.11. The pass rule and the luck hurdle are unchanged.

Phase 1, built:

- Per variant (V1.5.10): trades per month, R per trade, R per month and correlation with the book are stored with every judged variant and shown on the page.
- The book (V1.5.9), `atlas/local_research/book.py`, `atlas report book`. Each member goes through `atlas.execution.simulate` on 2011-2023 as one period. The simulator holds one position at a time, so members are simulated separately and their marked profit is added; that fixes the sizing rule as "each member sizes from the starting equity plus its own closed profit and loss", which a live script can follow. The cap of four open positions is enforced by refusing the order that would be the fifth and simulating that member again without it, repeated until nothing is over. The halt removes every order decided after the book is first 15% below its high.
- The page leads with one number, the book's return per month at sized risk.

Checkpoint A, 07:00 UTC:

- The book is empty. Nothing has passed the screen (about 1,400 variants, hurdle 3.8), so the book figure is 0% and nothing may be traded.
- For scale only, and not a book: the five closest ideas run together on 2011-2023 made +0.17% a month at 0.25% risk (worst fall 3.5%), and +0.50% a month at the sized risk of 0.90% a trade (worst fall 11.5%, worst month -4.7%), on 13.4 trades a month and about 0.8R a month. None has passed, and they were chosen on those same years, so this overstates them.
- Against the budget: 3% a month at about 1% risk needs about 3R a month. The five closest supply 0.8R a month before any discount for having been picked. The gap is R per month, that is, more independent edges that trade more often; risk is already near what the fall rule allows.

Not built yet: the other two pairs (the simulator rejects any pair but EUR_USD, and EUR_GBP profit needs converting from pounds), ranking and refinement on R per month, the cost-cutting blocks, the prediction model, and the book's run on 2024 onward.

## Phase 2, first part: price-structure blocks and GBP_USD (9 December 2026, 07:03 to 07:12 UTC)

The owner said to continue, and asked for swing highs and lows, liquidity sweeps, fair value gaps, order blocks and retests of those zones, kept simple.

Price structure (spec V1.5.12, `atlas/local_research/structure.py`). Four blocks: `swing_break`, `liquidity_sweep`, `fvg`, `order_block`. A swing is used only `width` bars after it happened. A gap or a block is entered once, on a later bar than the one that made it, and is dropped when a bar closes through it. Each has a test with hand-built bars and a known answer, and a test that the signal at a bar is the same whether or not later bars exist. The language model is told what each does and each takes its turn as a request's focus.

Result of the four written structure ideas on EUR_USD, 84 variants on M15, M30 and H1: none of the 84 made money per trade. Average result per trade -0.036R (sweeps in London and New York hours), -0.074R (break of structure), -0.076R (fair value gaps), -0.084R (order block retests), on 13 to 45 trades a month. At a 30 pip stop the cost of a trade is about 0.05R, so before costs these are about break-even: they trade as often as the objective needs and have no edge. The nearest was a sweep of an 8-bar swing on H1 between 07:00 and 11:00 UTC, -0.007R a trade.

GBP_USD (spec V1.5.8). `simulate` takes the pair of its candles and rejects orders for any other; a candidate carries its pair and its id records it for any pair but EUR_USD, so every earlier id is unchanged (checked: the ten closest variants rebuild to ids already in the screen log). A context holds one pair's candles; for GBP_USD the cross-market columns hold EUR_USD and the triangle residual has the pound's sign. Validation and the book are pair-aware. EUR_GBP is refused by the simulator until its profit can be converted from pounds; that is not built.

Cross-pair check, `atlas research crosspair`: the twelve closest EUR_USD ideas run on GBP_USD with every setting unchanged. None made money in all three periods; eleven of twelve had a negative t; the best was +0.45. The month-end idea (t 3.05 on EUR_USD) scored -0.63 on GBP_USD. Read with the fact that those twelve were the best of about 2,000 variants on EUR_USD, this says they are fits to EUR_USD, not effects. It does not help the book.

Where the objective stands after this: the book is still empty; the closest ideas do not carry to a second pair; the new blocks supply trade frequency but no edge per trade. The limit is result per trade, not risk and not frequency.

## Phase 2, second part, and the idea list cleared (owner, 9 December 2026, 07:11 UTC)

The owner said to carry on with everything, then restart and clear the current AI ideas.

Built (spec V1.5.13 to V1.5.15):

- Cost blocks: `tight_spread`, `no_rollover` (filters). Information blocks: `partner_move`, `prev_week_break`, `weekend_gap`, and the filters `nth_weekday` and `turn_of_quarter`. Each has a known-answer test and a test that it uses no later bar. Six written ideas use them (first Friday of the month, quarter end, the other pair leading, last week's levels, weekend gap, cheap hours only).
- Stops sized to the recent range: `range_stop` of 1.0, 1.5, 2.0 or 3.0 times the 14-bar average true range, between 5 and 120 pips, with the target the same multiple of that stop as before. Tested against the stop each simulated trade actually carried.
- The loop on EUR_USD and GBP_USD in blocks of eight turns; what passes on one pair is run on the other at once. Signals from M15 to D; M5 signals left out, for memory and because M5 was the worst timeframe after costs.
- Refinement alternates between the ideas with the highest t and those with the highest R per month. The model is shown both and asked for ideas that trade fifteen times a month or more.
- A scoreboard of building blocks, on the page.

Scoreboard at 07:15 UTC, every variant judged on EUR_USD so far (about 2,400): of the variants that trade fifteen times a month or more, a handful made money per trade on 2011-2023, all built on the `clock`, `hours`, `mean_reversion` or `vol_bands` blocks, and the most any of them earned was +0.13R a month. Every other block had no frequent variant that paid. The objective needs about 3R a month.

Cleared, as asked: the list of 639 ideas and their reports was moved aside (`auto_index.before_20261209T071637Z.jsonl`, `auto_archive_20261209T071637Z/`). The page's idea tables, the refinement step and what the model is told about earlier ideas all start empty.

Not cleared, on purpose: `screen_log.jsonl`, the record of the 2,431 variants already judged. The luck hurdle is computed from it (spec V1.5.6, and the owner's own rule that the hurdle is not loosened). Clearing it would drop the hurdle from 3.95 to about 2.5 and let known near-misses pass without being any better. A variant already judged is also not judged again. The scoreboard still reads the archived reports.

Not built: EUR_GBP in the simulator; the prediction model (V1.5.11); the book's run on 2024 onward (the book is empty).

## Phase 3: the prediction model, and checkpoint C (9 December 2026, 07:21 to 07:32 UTC)

Built (spec V1.5.11): `atlas/ml_research/predictor.py`, `atlas research model`. Gradient-boosted trees (XGBoost 3.2, already installed) trained on the local graphics card; no package was installed or changed. About 45 features from completed bars: moves over 1 to 96 bars in units of the recent range, position in recent ranges, candle shape, spread, time of day and week, distance to yesterday's range and to the last swings, the other dollar pair, EUR_GBP, the triangle residual, and H4 and daily context joined only once those bars had closed. The label is the simulator's own outcome of buying minus selling under one exit. Tests: the feature row at a bar is the same whether or not later bars exist; a daily bar counts only after it closes; labels equal the simulator's outcomes; the rows trained on never reach the months predicted; a planted pattern is found.

Rule changed before building, and written in the spec with the reason: walk-forward training (2005-2010 predicts 2011-2016, 2005-2016 predicts 2017-2020, 2005-2020 predicts 2021-2023) in place of the prompt's "train to 2016, choose on 2017-2020, test on 2021-2023". With the prompt's wording the screen would have judged the model on 2011-2016, months it had trained on.

Run on EUR_USD and GBP_USD, M15 and H1, four labels, 80 variants in all. None passed; none made money in all three periods after costs. Hurdle 4.05, 3,656 variants judged.

What the model found, for the two short labels (30 pip stop held four hours; 45 pip stop held eight hours):

- The correlation between its prediction and what happened was positive in all 24 measurements (two pairs, two timeframes, two labels, three periods), from +0.007 to +0.042. That is small and it is consistent: on months it had never seen, the model was right slightly more often than wrong.
- Before costs (quotes at the mid, no slippage, no financing) its trades made about +0.5 pips each at the loosest threshold, positive in all three periods on both pairs and both timeframes, and up to +1.7 pips each at a tighter one (GBP_USD M15, +1.83, +1.26, +1.43 by period).
- The cost of one of those trades, measured the same way, was 2.4 to 3.0 pips on EUR_USD and 3.4 to 4.2 pips on GBP_USD. So after costs every variant lost 1 to 4 pips a trade.

The two longer labels (90 pip stop held one day, 120 pip stop held two days), added to see whether the gain grows with the hold: the model barely fitted (one to three trees in most windows), the correlation changed sign between periods on EUR_USD, and every variant lost 0.05R to 0.11R a trade. The signal is short-lived; holding longer adds financing and no gain.

Checkpoint C. Did the model add anything the rules had not? Yes, one thing: a real, small edge before costs that holds across three periods and two pairs, which none of the hand-written blocks showed. It does not help the book: the edge is between a fifth and a half of the cost of taking it.

Where the objective stands (this is also the substance of checkpoint D, since the book is empty): nothing has passed in 3,656 variants across rules, structure blocks, two pairs and the model. The highest honest book return is 0%. The limit is result per trade after costs. Trade frequency is available (the model trades 50 to 100 times a month; the structure blocks 13 to 45), and risk is available (the fall rule allows about 0.9% a trade). For the model's edge to pay, a round trip would have to cost under about half a pip on EUR_USD, against the 2.4 to 3.0 pips measured on these candles; and even at zero cost its 0.5 pips a trade on about 86 trades a month with a 30 pip stop is about 1.4R a month, under the 3R the objective needs at 1% risk.


# Research architecture upgrade (owner's brief `UPGRADE.md`, 9 December 2026)

## Phase 1 audit, and two owner decisions (15:30 UTC; in force from V2.0)

The audit is recorded in `docs/milestones/upgrade_phase1_audit.md`, with its evidence in `research/audit/`. It changed nothing in the spec or the code. The owner took two decisions on its findings. They were recorded here first so that they were not lost; both are in the spec and the code from V2.0, set out under "Decisions for V2.0" below.

Trade floor on daily signals. Old rule (V1.5.1): one closed trade for every seven daily bars the candidate may decide on in a test year, which is about 39 a year for a daily model that trades all year. New rule, decided: 10 closed trades in every test year, the same as M5 to H4. Why: the old rule was written for month and weekday slices, which the idea screen does not use. Applied to an all-year daily model it is four times the floor of every other timeframe, and one position held ten trading days can make about 26 trades a year at most, so longer holds on daily signals could not be scored. Consequence: a score is easier to obtain on daily signals. The luck hurdle, the three periods, the gates and the cost stress are unchanged.

Financing. Decided: look for OANDA's own historical financing rates, download them if they exist, and keep the proxy (6% a year on a long, 2% on a short, never a credit) until they are tested. The proxy stayed in force until V2.0.

## OANDA's published financing rates (downloaded 15:35 UTC)

What exists. OANDA publishes the annual long and short rate of every instrument for each New York date in the "Daily financing cost" table of its financing page. The endpoint behind that table serves the last 365 days only; an older date is refused. The v20 API gives the current rates only. So OANDA's own rates for 2011 to 2023 cannot be had from OANDA.

What was saved. 364 dates, 10 December 2025 to 8 December 2026, for the division of the US page (division 1), by `scripts/fetch_oanda_financing.py` into `data/financing/oanda_published/division1_group1/`: the raw reply of every date, a table of the three pairs and a manifest with checksums. No token is used. Nothing in research or evaluation reads these files. The window moves a day forward every day, so a later run adds new dates and cannot recover older ones. The owner's own division has not been confirmed; the admin fee differs between divisions.

What the year shows, annual rates, negative a charge and positive a credit:

| Pair | Long, mean (range) | Short, mean (range) | Both sides together |
|---|---|---|---|
| EUR_USD | -2.62% (-3.21 to -2.24) | +0.59% (+0.22 to +1.17) | -2.02% |
| GBP_USD | -1.02% (-1.73 to -0.71) | -1.02% (-1.34 to -0.31) | -2.04% |
| EUR_GBP | -2.65% (-3.35 to -2.23) | +0.55% (+0.15 to +1.24) | -2.10% |

Pips a week, same dates:

| Pair | OANDA long | OANDA short | Proxy long | Proxy short |
|---|---|---|---|---|
| EUR_USD | -5.79 | +1.33 | -13.26 | -4.42 |
| GBP_USD | -2.62 | -2.62 | -15.43 | -5.14 |

- The two sides together cost 2% a year on every pair. That is OANDA's stated method: the liquidity providers' tom-next swap rate, adjusted by an admin fee that averages 1% a side for these pairs in this division. The interest difference between the two currencies moves cost from one side to the other and cancels in the sum.
- The proxy charges 8% a year for the two sides together, four times that. On EUR_USD it charged a long 2.3 times what OANDA did and charged a short where OANDA paid one. On GBP_USD it charged a long 5.9 times and a short twice what OANDA did.
- Days charged: 364 over the 364 calendar days. Wednesday carries three days in 42 weeks of 52; holidays move the extra days to other weekdays (twelve dates carried two, four or five). The proxy's rule of three on Wednesday matches the usual week.

What this does and does not settle. It settles that the proxy is far above OANDA's charges in the one year OANDA publishes, and that a short can be credited. It does not give the rates of 2011 to 2023: the interest difference in those years was different, and whether the admin fee was 1% then is not known from this source. Open, for the owner: keep the proxy for all research, or rebuild the earlier years from OANDA's stated method and published central-bank rates, tested against this downloaded year. The second needs data from outside OANDA and changes what a trade costs, so it needs approval and a spec version.

## Financing rebuilt for the earlier years (owner, 15:45 UTC; schedule built and tested 15:50 UTC; in the simulator from V2.0)

The owner decided: rebuild the financing of 2011 to 2023 from OANDA's stated method and published central-bank rates, test it against the saved year, add a safety margin; the download of the rate history is approved. The owner's account is with OANDA Europe or UK.

Division. The UK page (OANDA Europe Limited) is division 4. Its 364 dates were saved to `data/financing/oanda_published/division4_group1/`. All 1,092 rows equal the US division's: same long rate, short rate and days on every date. Its published admin fee is also 1.00% for these pairs. The EU page has no rate table.

Data downloaded, by `scripts/rebuild_financing.py` into `data/financing/central_bank/`, with checksums: the effective federal funds rate (FRED series DFF), SONIA (FRED series IUDSOIA), EONIA to its end in 2021 and the euro short-term rate (ECB Data Portal). The euro rate is EONIA to 30 September 2019 and the euro short-term rate after. A date uses the last rate published before it.

Method, for a pair BASE_QUOTE, in percent a year, negative a charge:

- long rate = -(quote overnight rate - base overnight rate) - fee - margin
- short rate = +(quote overnight rate - base overnight rate) - fee - margin

Test against OANDA's own rates, 246 charged dates of EUR_USD, fee 1.00%, no margin:

| Pair | Side | OANDA mean | Rebuilt mean | Mean absolute error | OANDA dearer by at most |
|---|---|---|---|---|---|
| EUR_USD | long | -2.62 | -2.58 | 0.05 | 0.64 |
| EUR_USD | short | +0.59 | +0.58 | 0.05 | 0.24 |
| GBP_USD | long | -1.02 | -0.93 | 0.10 | 0.83 |
| GBP_USD | short | -1.02 | -1.07 | 0.06 | 0.20 |
| EUR_GBP | long | -2.65 | -2.65 | 0.05 | 0.65 |
| EUR_GBP | short | +0.55 | +0.65 | 0.11 | 0.35 |

The fee OANDA's rates imply is 1.01% a side on EUR_USD. The method reproduces OANDA's rates to about a tenth of a percentage point.

Margin. Share of charged dates on which the rebuild is at least as dear as OANDA, EUR_USD: no margin 22% of long dates and 42% of short; 0.25% margin 96% and 100%; 0.50% 98.4% and 100%; 0.75% 100% and 100%. Chosen: 0.75% a side, the smallest value tried at which the rebuild was never cheaper than OANDA on the traded pair. Credits are also removed: a positive rate is set to zero, because whether OANDA paid credits in 2011 to 2023 cannot be checked. Over the test year the schedule then charges a EUR_USD long 3.32% against OANDA's 2.61%, and a short 0.17% where OANDA paid 0.60%.

The schedule, `data/financing/rebuilt/financing_schedule.csv` (with `report.json`), mean annual rate by year:

| Year | EUR_USD long | EUR_USD short | GBP_USD long | GBP_USD short |
|---|---|---|---|---|
| 2011 | -0.98 | -2.52 | -1.33 | -2.17 |
| 2012 | -1.66 | -1.84 | -1.42 | -2.08 |
| 2013 | -1.77 | -1.73 | -1.43 | -2.07 |
| 2014 | -1.74 | -1.76 | -1.41 | -2.09 |
| 2015 | -1.99 | -1.51 | -1.43 | -2.07 |
| 2016 | -2.46 | -1.04 | -1.78 | -1.72 |
| 2017 | -3.11 | -0.40 | -2.50 | -1.00 |
| 2018 | -3.94 | 0.00 | -3.02 | -0.48 |
| 2019 | -4.32 | 0.00 | -3.20 | -0.30 |
| 2020 | -2.67 | -0.89 | -1.94 | -1.56 |
| 2021 | -2.40 | -1.10 | -1.77 | -1.73 |
| 2022 | -3.44 | -0.38 | -2.03 | -1.47 |
| 2023 | -3.57 | -0.11 | -2.17 | -1.33 |

Against the proxy's -6.00 and -2.00. Over 2011 to 2023 a EUR_USD long averages -2.62%, 44% of the proxy, about 6.0 pips a week against 13.8. A short averages -1.02%, 51% of the proxy, about 2.4 pips a week against 4.6. It is not cheaper everywhere: in 2011, when euro rates were above dollar rates, a short costs more than under the proxy. A credit was removed on 1,170 of the 4,748 days.

What it rests on, stated plainly:

- The fee and the margin were set on OANDA's rates of December 2025 to December 2026, the only year OANDA publishes. That is broker cost data. No candle from 2024 on was read, and no strategy result was involved.
- That the admin fee was 1% a side in 2011 to 2023 is an assumption. OANDA's method in those years is not documented in this source. The margin and the removal of credits are what stand against that.
- A tom-next rate can move away from the overnight-rate difference, most of all at quarter and year ends and in the dollar shortages of 2011-2012 and 2015-2017. The test year cannot measure those. The worst single date in the test year was 0.64 dearer than the rebuild without margin.

The rule, in force from V2.0 (spec V2.0.4): financing is charged on each weekday 17:00 New York rollover, three days on Wednesday, at the schedule's rate for that date and side, on units times the entry price, as before. The 1.5x stress scales it as before. Old rule: 6% a year on a long and 2% on a short, every year. Why: the proxy charged four times OANDA's cost for the two sides together in the one year that can be checked, and it decides whether any hold longer than a day can pay. Every result stored before V2.0 stays under the proxy's cost-model identity. Discovery reads schedule rows up to 2023 only.


# Decisions for V2.0 (9 December 2026, 15:55 to 16:30 UTC)

Spec V2.0.1 to V2.0.15. Evaluator 2.0.0. Phase 2 of the owner's brief `UPGRADE.md`: the architecture, and the rule changes the owner had decided. Spec, code, tests and these notes were changed together. Each rule change below gives the previous rule, the new rule, the reason, the components it touches and what was done to verify it.

## Rule changes

### One traded pair (spec V2.0.2)

- Previous rule (V1.5.8, V1.5.15): the screen may simulate execution on EUR_USD and GBP_USD; the loop takes them in turn and carries what passes on one to the other.
- New rule: EUR_USD is the only pair simulated, screened, validated or put in the book. GBP_USD and EUR_GBP are support pairs.
- Reason: the owner's instruction in the brief, section 11.
- Affected: `atlas_core/instruments.py` (`TRADED_INSTRUMENTS`, `assert_simulated_instrument`), `local_research/autoscreen.py` (`LOOP_INSTRUMENTS`), `local_research/crosspair.py` and `atlas research crosspair` (refused), `ml_research/predictor.py` through `make_candidate`, `scripts/audit_costs.py`.
- Verification: `tests/test_v15_pairs.py` rewritten for the new rule: an order, a candidate, a context and a carried idea on GBP_USD or EUR_GBP are each refused, and EUR_USD ids are unchanged. `tests/test_v15_phase2.py`: every turn of the loop is the euro's. `tests/test_v15_model.py`: the model's variants cannot be built for a support pair.
- Not changed: the 926 GBP_USD variants stay in N and their reports stay on disk. The simulator still takes the pair of its candles as an argument; it is the list of traded pairs that has one entry.

### Trade floor on daily signals (spec V2.0.3)

- Previous rule (V1.5.1): a daily model needs one closed trade per seven daily bars it may decide on in a test year; about 39 for a model that may trade all year.
- New rule: the same, and never more than 10.
- Reason: the owner's decision of 15:30 UTC. The old rule was written for calendar slices and, applied to an all-year daily model, could not be met by a position held more than a few days.
- Reading of the decision: the owner chose "10 trades a year on daily signals, the same as M5 to H4". That is implemented as a cap. A daily model limited to a month still needs 3 and one limited to a weekday still needs 7, as under V1.5.1. Raising those to 10 would have made a daily month model impossible to score, which the owner did not ask for. No floor rises; one falls.
- Affected: `atlas_core/metrics.py` (`trade_floor`), the report page text.
- Verification: `tests/test_v15_rules.py` (the all-year value, 37 before, is 10; the slice values are unchanged) and `tests/test_v20_rules.py::test_no_timeframe_needs_more_than_ten_trades_a_year`.

### Financing schedule (spec V2.0.4)

- Previous rule (V1.1): two constant rates, 6% a year on a long and 2% on a short.
- New rule: the dated schedule described above (fee 1.00% and margin 0.75% a side, no credits), pinned by hash.
- Reason: the owner's decisions of 15:30 and 15:45 UTC, and the evidence under "OANDA's published financing rates" and "Financing rebuilt for the earlier years".
- The margin and the removal of credits were chosen by the implementer inside the "safety margin" the owner approved, on the evidence recorded above, and were reported to the owner at 15:50 UTC, who then said to continue.
- Affected: `atlas_core/financing.py` (new), `kernel.py`, `simulator_numba.py`, `simulator.py` (`ExecutionTape`, `prepare_tape`, `simulate`), `policy.py` (`discovery_financing`, `validation_financing`, `cost_model_id`, the pinned hash), `local_research/evaluate.py` (`DiscoveryContext`), `local_research/report.py`, `local_research/service.py`, `validation/scoring.py`, `ml_research/runner.py`.
- How it is built. Each rollover on a tape carries its own long and short rate in millionths a year. The reference kernel computes ceil(units x entry price x rate x days x cost multiplier / (365,000,000 x cost divisor)) for each rollover. The numba kernel computes the same value without forming the product, which would not fit in 64 bits: it splits the notional into whole multiples of the denominator and a remainder. With the two constant rates the new arithmetic gives the same ticks as the old, so every hand-calculated fixture passes unchanged.
- Verification:
  - The 14 hand-calculated fixtures and the reference-against-numba parity tests pass unchanged under the constant rates.
  - `tests/test_v20_rules.py`: a position held across a Tuesday, a Wednesday and a Thursday rollover is charged each date's rate for one, three and one days, to the tick, on both kernels and both sides; the config's constant rates are not charged when a schedule is attached; the 1.5x stress scales it; the two kernels agree where the plain product exceeds 2^63; a credit, a gap in the dates and a missing file are refused; rows after 2023 are not parsed by discovery and do not change the identity; the project's schedule is refused when it does not match the pinned hash.
  - On real candles: `scripts/audit_costs.py` re-run under the schedule, 823,194 EUR_USD probe trades of 2011 to 2023 (`research/audit/cost_audit_v20.json`). Mid move less spread, slippage and financing equals the simulator's profit to within 4.4e-12 pips on every trade, and at 1.5x costs the financing of the probe is 1.7526 pips against 1.1684, exactly 1.5 times.
- What a round trip costs now, EUR_USD, pips, all 24 entry hours on weekdays, with the proxy's figure in brackets:

| Hold | Financing | Total | Long | Short | Share of the average move |
|---|---|---|---|---|---|
| 1 hour | 0.04 (0.08) | 1.87 (1.91) | 1.89 | 1.86 | 23% (23%) |
| 4 hours | 0.14 (0.31) | 2.06 (2.23) | 2.12 | 2.00 | 12% (13%) |
| 8 hours | 0.28 (0.62) | 2.31 (2.65) | 2.42 | 2.20 | 9% (11%) |
| 1 day | 0.84 (1.84) | 3.29 (4.29) | 3.62 | 2.95 | 7.5% (10%) |
| 2 days | 1.42 (3.12) | 4.30 (6.00) | 4.87 | 3.72 | 7.2% (10%) |
| 4 days | 2.83 (6.22) | 5.76 (9.15) | 6.90 | 4.62 | 7.2% (11.5%) |
| 10 days | 6.18 (13.61) | 9.46 (16.89) | 11.96 | 6.96 | 7.6% (13.5%) |

  Under the schedule a hold of a day or more costs about half as much of its move as a four-hour hold. Under the proxy it cost about the same. The legacy model's EUR_USD variants now cost 2.1 to 2.6 pips a trade against 2.2 to 3.0; they still lose 0.9 to 2.5 pips a trade.
- Consequences:
  - The cost-model identity of discovery is `4b56529961772ddb`. Every result stored before V2.0 carries `e4de7bde797ec698`, the proxy's. They are not mixed: a ledger or a validation file written under one refuses the other.
  - A hold longer than a day is cheaper to qualify than before. That is the point of the change and it is an easing; it rests on the assumptions listed above.
  - Colab: `data/financing/rebuilt/financing_schedule.csv` has to be copied beside the package for `atlas research ml` to run there.

### The count of everything tried (spec V2.0.7)

- Previous rule (V1.5.6): N is the number of distinct variants screened; a variant already judged is not judged again.
- New rule: N also counts every recorded preliminary experiment, and a variant judged under an earlier cost model may be judged once under the current one, counted again.
- Reason: the brief, sections 5 and 14: a preliminary search that is not counted goes round the hurdle. And without the second part, the 238 H4 and daily variants judged under the proxy could never be judged under the costs that replaced it, or would be judged without being counted.
- Affected: `atlas_core/accounting.py` (new), `local_research/screen.py` (`screen_idea`, `screen_and_record`, `screened_hashes`), `local_research/autoscreen.py`. New lines of `screen_log.jsonl` carry their cost model; lines without one are the proxy's.
- Verification: `tests/test_v20_rules.py`: an experiment is counted once however often it is recorded and whatever it found; the hurdle of an idea is computed from variants plus experiments; a variant known under the proxy is new under the schedule and adds one to N; under the same cost model it adds nothing. The existing screen tests pass unchanged, since without experiments and with one cost model the count is what it was.
- This raises the hurdle. It never lowers it. N stays 3,929 until something new is run.

## Architecture

Recorded in the spec (V2.0.5 to V2.0.13) and mapped in `docs/ARCHITECTURE.md`. What was built now and what was only specified:

- Built: the count (`accounting.py`); the list of protected infrastructure and the write check for autonomous components (`protected.py`); instructions for coding agents (`AGENTS.md`, `CLAUDE.md`, `.cursor/rules/atlas-protected-rules.mdc`); the research configuration `configs/v2_0.yaml`.
- Specified, to be built in Phase 3: the hypothesis workflow, the relationship tests, the expression language, research memory and the model's research interface. Phase 4: H4 and daily research and holds of five and ten days. Phase 5: the machine learning engine. Phase 6: the scheduler.

Choices made and why:

- The spec version is 2.0 and not 1.6: the brief calls this a fundamental amendment, and what a trade costs changed, so the evaluator's output is not comparable with 1.5.0.
- The experiment log sits beside the screen log in `research/screen`, so that one folder holds everything N is computed from and a test can point the screen at an empty folder.
- An experiment's identity is its kind and its definition, not its result. A second run of the same look is not a second try; a different lag, feature set or threshold is.
- A schedule's identity is the hash of its rows up to the end of 2023. A discovery run and its validation run then carry one cost model, and adding new dates does not change it.
- The loop's instructions to the model were changed as little as the new rules require (one pair, the measured costs, no trades-a-month target). Its role is replaced in Phase 3, not patched further.

## The idea loop

Stop files `STOP`, `STOP_VALIDATE`, `STOP_BOOK` and `STOP_WATCHDOG` were created in `research/screen` at 16:15 UTC. No process was running; the loop had ended at 07:38 UTC without a stop file, so the watchdog would have restarted it under rules that no longer hold.

## Repository

`.gitignore` had `data/` and `research/`, which also matched the package `atlas/data`. They are now `/data/` and `/research/`. The seven files of `atlas/data` show as untracked and are to be committed.

## Known limits, added by this work

- The numba kernel sizes a position with `equity x 1,000,000` in 64-bit integers, which overflows above about 92,000 USD of equity. Research runs from 10,000 USD, so it is not reached; an account simulated above that size would need the reference kernel. Found while writing the large-position test; not changed, since it is execution code and nothing depends on it today.
- The schedule covers 3 January 2009 onward. A tape that starts earlier cannot carry it.
- Old results and new results sit in the same idea reports under different cost models. A reader has to look at the `cost_model` of a report before comparing two numbers.

## Tests

At the end of Phase 2, 166 passed (`docs/milestones/pytest_v2_0.txt`, since overwritten by the run recorded under "The research engine" below): the 155 of V1.5, of which seven depended on the old rules and were rewritten for the new ones, and 11 new in `tests/test_v20_rules.py`. `tests/test_v15_rules.py` now gives the validation scorer a schedule of its own, so that no test reads `data/`.

# The research engine (9 December 2026, to 17:15 UTC)

The owner, after Phase 2: do the next steps, finish up, and leave the local experiment running. Spec V2.0.16 and V2.0.17. No rule of qualification changed. What a trade costs did not change. Nothing was downloaded.

## The legacy model on H4 under the V2.0 costs

Before anything new was built, the one model that existed was judged on the timeframe V1.5.11 had left out. `atlas research ml` on EUR_USD H4: 20 variants screened, none positive in all three periods, best monthly t -1.84. N went from 3,929 to 3,949. The legacy model is not part of the engine.

## What was built, and the choices in it

The pipeline of spec V2.0.6 as one loop, `atlas research discover`, in `atlas/research_engine/`. Choices made by the implementer, each written into the code before the first test was run:

- A hypothesis is an expression, a timeframe, a hold, a threshold and a side. The expression language is parsed into whitelisted nodes and evaluated by fixed functions; no text from the language model is executed. This is why there is no sandbox worker yet: nothing generated runs.
- The relationship test measures the mid-price move over the hold and estimates the cost (half the spread at each end, 0.2 pips, the schedule's financing). It is not a second profit calculation: it has no stop, target or sizing, its figures are never called profit, and it decides one thing only, whether a strategy is built. Profit still comes from `atlas.execution.simulate` alone.
- Promotion needs 30 signals in each period, a positive move after costs in each period, and a pooled t of 2. These are low bars set on purpose: the screen judges, with its hurdle near 4.1. They were not tuned and nothing has reached them.
- A claim that is wrong the other way in every period, by more than the costs, is opened as a new hypothesis for the opposite side and counted as its own experiment. A trained model that points the wrong way is recorded as having found nothing and is not reversed.
- A promoted relationship becomes two variants, a wide stop with a 3:1 target and half that stop with a 2:1 target, sized to the hold (`STOPS_BY_HOLD`). Two, so that N grows slowly.
- After six hypotheses of one expression shape on one timeframe have come to nothing, further variations are refused without being run.
- Past the written catalog a turn takes at least six seconds. Every test raises the hurdle for every later strategy, so speed is not a virtue here.
- Statuses of a tested relationship: promoted, too uncertain, opposite sign, unstable, wrong way, weaker than costs, no information, too little data. `wrong_way` was added during the first run, when a consistently negative move was being filed under "weaker than costs", which it is not.

## Grids and the execution tail (spec V2.0.16)

- Previous: holds up to 5,760 minutes, stops up to 120 pips, 8 days of execution tape kept after a test window.
- New: holds of 7,200 and 14,400 minutes and stops of 180, 240 and 360 pips are added; the tail is 16 days.
- Reason: the owner's brief, sections 9 and 10 (holds of five to ten days), and the cost audit: a ten-day move averages about 125 pips, so a 120-pip stop was not a stop for that hold; and a hold of 14,400 minutes opened on a window's last day did not fit in 8 days of tape.
- Affected: `atlas/atlas_core/rewards.py`, `atlas/local_research/evaluate.py`. Every earlier value is kept, so every earlier candidate has the same id and the same result. The tail only lets a trade opened inside a window run to its own exit; no decision is taken in it.
- Verification: `tests/test_v20_engine.py::test_the_grids_reach_ten_days_and_keep_every_earlier_value`; the whole suite.

## The catalog

69 claims were written first. After they had run, 14 more were added from the cost audit: multi-day holds decided on H1 and H4 bars inside liquid hours, where the audit found the cost share lowest. This is recorded because it is a choice made after seeing results, though the results it followed were the audit's costs and not any return. All 14 were negative after costs.

## The first machine learning branch (spec V2.0.17)

Ridge and gradient-boosted trees, walk-forward, on 25 fixed features, one label (the mid move over the hold in units of atr(14)), seven pairs of timeframe and hold. Reuses the split and the purging of V1.5.11. Each trained model is one experiment and the test of its signal another.

### A defect found in it, and the correction (17:05 to 17:15 UTC)

- What was wrong. The label and most features are ratios to atr(14). On an hourly bar with almost no range the ratio was up to 1,654 against a usual size near 3. A least-squares fit is decided by such rows, and so is a plain correlation. The first report showed a correlation between prediction and outcome of +0.346 for the ridge model on H1 with a one-day hold in 2011 to 2016, and +0.464 for the eight-hour hold. By rank they are +0.026 and -0.003. The figure was an artefact of a few bars, in a column the owner would read as "the model found something".
- How it was found. The number was too large to be true of an hourly EUR_USD model, and it appeared in one period only.
- Previous form: no limits on the label or the features; a plain correlation reported.
- New form: the label and every feature are held inside the 1st and 99th percentile of the training rows of each walk-forward step, the limits taken from those rows alone; the report gives the rank correlation against the label as it was.
- The 1% is a conventional choice made once. It was not compared with any other value.
- Consequences for the count. A model with limits is a different model. All 14 were trained again as new experiments: 28 more in N. For the daily models the limits change little, so those are near-repeats counted twice. That only raises the hurdle.
- The first 14 stay in memory with their verdicts. `scripts/remeasure_first_models.py`, run with the engine stopped, added a finding of stage "diagnosis" to each with the rank correlation, put the rank figure in the summary with the plain one beside it, and marked the two ridge models on hourly bars as an implementation defect. It retrained nothing and counted nothing. The lines already in `experiments.jsonl` keep the plain figure they were written with; that file is append-only.
- No verdict changed and none could have: a verdict comes from the relationship test, which is in pips and has no ratio in it. Both defective models were negative after costs there (t -3.70 and -4.58).
- The 14 trained again, 17:13 to 17:17 UTC: none promoted, every one negative after costs, best t after costs -0.01. The largest rank correlation between prediction and outcome in any period is +0.095. N after them: 4,285.
- Affected: `atlas/research_engine/learning.py` (`LIMIT_PERCENT`, `_limits`, `_limited`, `_information`, `walk_forward`, `model_definition`), `engine.py` (the report's table), the spec.
- Verification: two new tests. One bar with a label and a feature a million times the usual size no longer decides a ridge fit, and the same rows without limits do give a model of that one bar; the limits are the training rows' percentiles and a later row does not move them; two unrelated series with one enormous pair have a plain correlation above 0.9 and a rank correlation under 0.05.

## The report

A hypothesis with too few signals to judge is no longer listed among the strongest relationships or counted in a horizon's best t. A sampled claim with six signals had been at the top of the list with a t of +1.01.

## Results when this was written (17:10 UTC)

- N: 4,224. Luck hurdle: 4.09.
- 261 hypotheses tested by the engine: unstable across periods 181, no information 50, too little data 19, weaker than costs 8, wrong way 3.
- Promoted to a strategy: none. Passed the screen: none. The book is empty.
- The largest t after costs among hypotheses with enough signals: +0.75 (`ret(6) - gret(6)` on H4, held five days, traded against). Promotion needs 2 and a positive move in every period; this one has neither.
- What the numbers say so far: on holds of eight hours or less the largest average move before costs is 1.1 pips, against a cost near 2. On longer holds the average move is sometimes several pips in the claimed direction, but its sign changes between the three periods, which is what "unstable" means.

## Not built

Evidence-driven allocation of effort; symbolic regression or genetic search; the 195,649 trials of the stopped search entered into memory; dedicated H4 and daily models; the machine learning engine of spec V2.0.11 beyond this branch; the report page of V2.0.13. Phases 7 to 9 have nothing to act on.

## Tests

185 passed (`docs/milestones/pytest_v2_0.txt`, 17:12 UTC): the 166 of Phase 2 and 19 in `tests/test_v20_engine.py`.

# The machine learning engine for Colab (9 December 2026, 18:10 to 19:00 UTC)

The owner, 18:06 UTC: the models were meant to run on a notebook with a powerful graphics card. 18:08 UTC: build the full machine learning engine (neural networks, more kinds of model, larger searches) so that it can be run on Colab now. Spec V2.0.18. No rule of qualification changed, no cost changed, nothing was downloaded as data. Libraries were installed into a throwaway environment outside the repository to test under Colab's versions.

## What was built, and the choices in it

`atlas research learn` (`atlas/research_engine/families.py`, `trainer.py`), the bundle and its checks (`bundles.py`), `Engine.adopt` and the inbox in the research loop, `scripts/pack_colab.py`, the notebook. Choices made by the implementer, written into the code before the first model of this engine was trained:

- The training run counts nothing and the research engine counts everything. Colab cannot see N and must not hold the ledgers (V1.3.9). So a run lists every setting it compared and every model, and the one process that writes research memory counts them when it takes the bundle in. The weak point is a bundle that is run and never copied over: that is a look that is not counted, and nothing in the code can prevent it. It is stated in the spec, the README, the notebook and the run's own summary.
- Settings are compared inside the training window, on its last twelve months, never on the period predicted. A search can then be made larger without the three periods being used to pick a winner. Every setting compared is still counted, which is the stricter reading of V2.0.7: the validation months of the second and third step are research years.
- A setting list is fixed text and a draw from it is a hash, not a library's random number, so that Colab and this computer write the same definition for the same search.
- Scores are centred and scaled on the validation months. Without the centring a model that has learned only the drift of its training years gives one signal, always the same way, and a model that says the same for every bar is turned into signals by dividing by rounding error; a test caught the second while this was being written.
- Three objectives. `outcome` is the label spec V2.0.11 asks for, from the simulator's exits; its exit is the wide-stop strategy the engine would build, so the label is the result of something that would be screened.
- The ensemble is every family with equal weight. Picking members by their results would be a selection on the test periods.
- A model whose predictions point the wrong way is recorded as having found nothing, as in V2.0.17. It is not reversed.
- A bundle is refused unless its definitions are exactly what this computer's code writes. A bundle cannot bring in another label, other periods, another list of settings, or a model whose settings are left out so as not to be counted.
- A pass on a bundle's model is provisional until the model is trained again here. This is stricter than what stood, and it is the only answer to the one thing that cannot be checked: that the scores came from the training described.
- Networks are small (a few thousand to a few tens of thousands of weights), 32-bit, without mixed precision: the rows are tens of thousands, and code that cannot be tested on Colab from here should have as few moving parts as it can.
- The order of work of V2.0.11 is kept in the order of training, not in a refusal to train: the owner has asked for the networks. The evidence so far does not support expecting more from them than from the linear model, and the report shows them side by side.

## Protected list (spec V2.0.9, V2.0.18)

- Previous: `research/ml_engine/`, `research/ml_inbox/` and `notebooks/` were not listed.
- New: all three are protected.
- Reason: what lies in the inbox is counted and judged, and the notebook decides what Colab runs.
- Affected: `atlas/atlas_core/protected.py`; `tests/test_v20_rules.py` names paths in each.

## The notebook's test (tests/test_v13_engines.py)

- Previous assertion: the notebook starts `atlas research ml` and no local search.
- New assertion: it starts `atlas research learn`, and neither the local search nor the research engine.
- Reason: spec V2.0.18 replaces what the notebook launches. The rest of that test is unchanged and still passes: no pip install in the notebook, the copy before the unzip, no SQLite.

## Tested under Colab's versions, and what that found

This computer has pandas 3.1.2, numpy 2.4.6 and pyarrow 26. `requirements/colab.txt` records that Colab's stack needs pandas 2.2.x and pyarrow below 24. The engine cannot be run on Colab from here, so an environment with pandas 2.2.3, numpy 2.0.2, numba 0.61.2 and the pinned boosters was built in a temporary folder.

- With pyarrow 18.1 in that environment LightGBM 4.7.0 ended every fit with an access violation once pandas had been loaded; the legacy runner's own test failed the same way. With pyarrow 23.0.1 it works. The first was my guess at a version and is not Colab's, but it showed what a library mismatch does. On Linux the same fault ends the interpreter, and a run that goes on from where it stopped would then stop at the same model for ever. Hence: a model during whose training the process has ended twice is left out and listed (`MAX_DEATHS`), `--retry` tries it again, and `faulthandler` prints where the interpreter was. A disconnect in the middle of a model counts as one such end, so it takes two at the same model to leave it out.
- With pyarrow 23.0.1: the 66 tests of `test_v20_learning.py`, `test_v20_engine.py`, `test_ml_colab.py` and `test_v20_rules.py` pass, the smoke test passes on the real candles, and the packed zip, unpacked in a folder of its own, runs there.

## The same run on two sets of libraries

The 21 linear models were trained twice from the same definitions: here, and from the packed zip under the older libraries. 649,866 scores were compared.

- Daily and four-hour bars, 15 models: identical to the last digit.
- Hourly bars, 6 models: the largest difference in a score is 0.018. In the four `move` and `direction` models about 110 scores of 82,121 differ by more than a millionth; in the two `outcome` models about a quarter do, by small amounts, because the bars in question are among their training rows. The same setting was chosen in every step, and one signal of 7,357 differs in one model.
- The cause is one feature, `z(20)`, on 122 of the 82,121 hourly bars of the test periods, all in 2011, where the quote had not moved for twenty hours or had only just moved. The rolling standard deviation is then zero or close to it. On 106 of those bars pandas 2.2 returns exactly zero and the feature has no value, while pandas 3.1 returns a tiny remainder and the feature is 0; on the other 16 the two differ in the third decimal. `vol(20) / vol(100)` differs by less than 2e-7 on 29 bars for the same reason. The labels are identical.
- This is a property of the expression language of V2.0.16 on bars with no movement, not of this engine, and it is small. It is not changed here: `z(n)` is part of the definition of every hypothesis already tested, and changing how it is computed makes them new definitions (AGENTS.md). It is put to the owner as a known limit.
- What follows from it: a model trained on Colab is the same model as one trained here on daily and four-hour bars, and almost the same on hourly bars. Networks trained on a graphics card will differ more. The rule that a pass on a bundle's model is provisional covers both.

## The first run of the engine: the linear baselines (18:48 UTC)

To check the whole path on the real candles, the linear family was trained for every question with the standard search, on this computer, and its bundle taken in by the research engine. These are models a standard run on Colab contains anyway; when that bundle is taken in they are recognised and not counted again.

- 21 models, 63 steps, 60 seconds. Counted: 63 settings, 21 models, 21 signal tests. N from 4,811 to 4,916.
- None promoted. Every one is negative after costs. Unstable across periods 14, no information 5, weaker than costs 2.
- Best t after costs: -0.48 (direction, daily bars, five-day hold: +6.28 pips before costs, 9.56 of cost).
- Rank correlation between prediction and outcome, over all models and periods: -0.065 to +0.116.
- The preview each model's run showed and the test the engine made for itself agree in every number.
- Next to the two fixed models of V2.0.17 the linear family is no better: comparing three penalties and centring the score found nothing those had missed.

## Known limits, added by this work

- Not run on Colab. Every part has been run here: on the processor, under Colab's older pandas, from the packed zip. The graphics card path of the networks (`device cuda`) has not been executed at all, since torch here is the processor build.
- A network's training time on Colab is an estimate. On the processor the smoke test's single pass over four-hour bars took 0.3 to 4 seconds a network.
- The engine reads a bundle's records one at a time and writes the report after each model. A bundle of 210 models takes a few minutes to take in.
- `research/ml_inbox/` keeps every bundle. Nothing removes them.
- If the owner never copies a bundle over, its looks are not counted.

## The candles for Colab, packed small (spec V2.0.19, 19:30 UTC)

- Previous rule: the notebook read `atlas_colab_snapshot.zip`, 498 MB in 5,460 monthly files of three pairs and seven timeframes, extracted every file to `/content/atlas_src` and copied the pre-2024 ones again into `/content/atlas_ssd`.
- New rule: `scripts/pack_colab_data.py` writes `dist/atlas_colab_data.zip` with only the series `atlas research learn` reads (H1, H4 and D of EUR_USD, GBP_USD and EUR_GBP; M5 of EUR_USD), years up to 2023, one file a year, stored. The notebook extracts it into `/content/atlas_ssd` and lists it in place with `prepare_discovery_cache`.
- Reason: the owner said the unzip takes too long. The run reads 154 MB of the 498 MB; the rest, and the thousands of small files, were time spent for nothing.
- Affected: `scripts/pack_colab_data.py` (new), `notebooks/colab_launcher.ipynb` (the data cell and the first text cell), `tests/test_v20_learning.py` (two tests added; none changed), README, `docs/ARCHITECTURE.md`.
- Verification: on the real snapshot the packer joined 2,600 files into 220 (89.5 MB) in 24 s and read all ten series back through the discovery loader identical to the originals. Unzip and cache listing of the package took 0.5 s here, and `History.from_snapshot` loaded it: 6,447 daily, 31,444 four-hour and 121,492 hourly bars, 1,430,339 M5 bars. The time on Colab was not measured. 220 passed in 68.67s (`docs/milestones/pytest_v2_0.txt`).

## Tests

220 passed in 68.67s after V2.0.19: the 218 below, and two for the candle package (it holds one file a year of exactly the series training reads, reads back as the monthly files do, and nothing from 2024 or M1; the notebook unpacks it straight into the cache).

218 passed in 66.84s (`docs/milestones/pytest_v2_0.txt`, 18:56 UTC): the 185 before, and 33 in `tests/test_v20_learning.py`. What the 33 check: settings are reproducible and a larger search contains the smaller; a definition changes with anything that defines the model; every family finds a planted relationship and gives the same model when the labels of the predicted rows are wrecked; a network's window reads back exactly as far as its lookback and never forward; limits, scaling and the choice of a setting come from the training window alone; a constant model gives no signal; a run writes out-of-sample scores only, goes on from its finished steps, stops on the clock and the stop file, and survives a family that fails or ends the process; the smoke test shows no number and leaves nothing behind; the engine counts every setting, model and signal test of a bundle once, reproduces the run's preview, and refuses a bundle with changed scores, scores for training months, scores for other candles, another limit, other periods, an unlisted setting, uncounted settings, an unknown kind, an ensemble before its members, or another spec version, writing and counting nothing for it; the zip for Colab holds code and the schedule and nothing that must stay here; the notebook runs the packed code and writes only the bundle.

# The review of the training run, and three experiments (9 December 2026, 20:27 to 22:05 UTC)

The owner asked for the training run of V2.0.18 to be reviewed as a critic would, against the goal of an automated script on the OANDA API, and at 20:56 UTC approved the three experiments the review ended with. Spec V2.0.20 to V2.0.22. No rule of qualification changed. What a trade costs did not change. No candle was downloaded and no instrument was added. No order was placed, and no code that places one exists.

## The bundle, taken in before anything was changed (21:01 to 21:04 UTC)

The run (Colab, a Tesla T4, 19:39 to 20:25 UTC: 189 models, 21 ensembles, 861 settings) had been downloaded and not yet copied over. It was moved into `research/ml_inbox/colab_t4_20261209` before any code was changed, so that the engine took it in under the code it had been trained with.

- Checked first: every record and every predictions file equals the hash in the manifest, every row of the run's summary equals its record, and the bundle's code hash is this repository's.
- The folder was moved in whole, by a rename on the same disk. A folder that is still being copied when the engine looks is refused model by model for the rest of that run of the engine.
- Taken in by the running engine in under three minutes, with nothing refused: 168 models and 21 ensembles were new; the 21 linear models were already in memory. Counted: 798 settings, 189 models and 189 signal tests, 1,176 in all. N went to 6,760 and the hurdle to 4.20.
- Verdicts of the 189: unstable 111, no information 50, weaker than costs 27, too uncertain 1. None was promoted. The engine's own test of the one model looked up, the network below, equals the run's preview in every number.
- The engine was then stopped with its stop file, and started again at 21:30 UTC when the suite had passed.

## What the review found (20:27 to 20:55 UTC)

It read the bundle alone: its records and its out-of-sample scores. No candle or price was opened, nothing from 2024 on, and no result was computed by hour, month, threshold or exit. Where a figure below is about when signals fall, it was rebuilt from the scores' timestamps by the relationship test's own rule, and the rebuilt counts are within 1.3% of the records'.

- The owner's summary of the first 79 models holds. None is positive after costs and none is positive in all three periods. The best is LightGBM on the move, hourly bars held eight hours: +2.25 pips before costs (t +4.30), a cost of 2.41 of which financing is 0.20, -0.16 after (t -0.30).
- The finished run does not change it. Five of the 210 are positive after costs over all years, none with a t above +0.63. One is positive in every period: a temporal convolution network on the direction, daily bars held ten days, 238 signals, +19.32 before costs (t +1.72), a cost of 12.27 of which financing is 6.25, +7.05 after (t +0.63); by period +5.67, +2.71 and +16.47. It is not a finding. With the spread of results its own t implies, a model with no edge at all is positive in all three periods about 1.9% of the time on that question; 81 daily models were tried, so 0.76 such results were to be expected and one was found. The same network on the same bars with the other two labels made -12.70 and -15.85. 232 of its 239 entries are at 21:00 or 22:00 UTC and a third at the weekend open.
- What is there: hourly bars held eight hours. All 27 single models are positive before costs and have a positive rank correlation in every period. The best four make +2.06 to +2.29 before costs (t 3.9 to 5.4) against a cost of 2.39 to 2.65.
- The objective was never the owner's. The fits minimise squared error, Huber loss or cross-entropy on the mid-price move, the settings are chosen by the same loss, and the cost appears only in the test afterwards. The `outcome` label is the buy result less the sell result. Each side is net of spread and slippage and the subtraction cancels them, so wherever no stop or target is touched it is twice the mid move over the stop. The three objectives are one.
- One threshold. A score of one typical size is the only signal measured, in the run's preview and in the engine. For the network above it meant a claimed 65% chance of a rise in 2011 to 2016 and 59% in 2017 to 2020; its signals were right 55% of the time.
- The same forecast many times. The mean rank correlation between two families' scores on one question is +0.44 (trees with trees +0.67), which makes nine members worth about two. The ensemble is the best of its ten on 1 question of 21. On hourly bars the networks stopped improving at a median of the second pass of 30; the trees kept a median of 12 to 52 of 600; the best and the second-best setting differed by a median of 0.07% to 0.34% of the validation loss, and 175 of the 189 models chose different settings in different steps. One feature set was trained; the ablation of the support pairs was not run.
- Signals at any hour, charged as a script would not be. On hourly bars held eight hours the models are in a position 62% of the time (43% to 71%). 12.8% of entries are at 21:00 to 23:59 UTC, against 12.5% of the bars. On 23% of trades (15% to 30%) the next trade opens the same side at the instant the last one closed, which the test charges a spread and 0.2 pips for and a script holding its position would not pay. On daily bars 29% of trades are decided on Friday's close and 5.6% on a weekend stub bar (198 of the 3,568 daily bars close on a Saturday or a Sunday), and a round trip pays about 6 pips of spread and slippage.
- Three fits in thirteen years is not what a script would do, and it is not shown to be why the models fail. Rank correlation is highest in the block frozen longest (2011 to 2016: mean +0.023, 84% of models positive) and lowest in the one frozen shortest (2021 to 2023: -0.003, 46%).

What did not survive the numbers:

- That it is a tuned backtest. No period took part in any choice, and 205 of the 210 lose.
- That nothing is there. Hourly bars held eight hours are a real move, smaller than its cost.
- That a score of one loses its meaning out of sample. Its standard deviation stayed between 0.78 and 1.12 for 90% of the models and periods.
- That trees only copy the linear model. On hourly bars held eight hours the linear model made +0.30 to +1.10 before costs and the trees +1.67 to +2.29.
- That the same-side reopening hides a profit. Taken out by arithmetic, it lifts the best four hourly models to between 0 and +0.3 pips over all years (t under 1) and leaves 2017 to 2020 at -0.5 to -1.5. That is arithmetic on the records, not a simulated result.

## The decision a script would make (spec V2.0.20)

- Previous rule (V2.0.17, V2.0.18): a model is fitted once for each period of the screen; its signal is a score one typical size from zero or from its validation mean; every bar may be decided on.
- New rule, for these models only: the two models of V2.0.17 on hourly bars held eight hours; a refit every January; the score is the forecast in pips over the spread quoted at the bar plus 0.2; a score only on bars that close from 06:00 to 12:59 UTC; the signal is `pred` at k = 10 on that score; the relationship test, the promotion rule and the screen as they stand.
- Reason: the four findings above. It is the same forecast, traded the way a script would trade it, tested once.
- Written before the run: the definition (the spec section and `decisions.definition`), what a pass is, and what a miss means.
- Choices made by the implementer, each in the code before the first of these models was trained:
  - A module of its own, `decisions.py`, and not a change to `learning.py`. `learning.py` is one of the files a bundle's code hash is taken from; changing it would have made the hash of every earlier training run stand for other code though nothing a bundle computes had changed.
  - The models are trained on every hourly bar, as in V2.0.17, and decided on the bars of the window. Training on the window's bars alone would have been a second change and a quarter of the rows.
  - The stored score is the forecast over the cost, so that the existing signal `pred` at k = 10 is the rule. No new signal family and nothing new in the evaluation path.
  - The cost in the score is the bar's own spread at its close plus 0.2 pips: what a script knows when it decides. The test charges what it always charges.
  - The hours. The cost audit measured a mean spread of 1.30 to 1.42 pips from 06:00 to 17:59 UTC and 3.16 in the 21:00 hour. With an eight-hour hold the last close that is flat before 21:00 is 12:00. No return was looked at to set them.
  - One refit schedule, a year, not compared with another.
  - A forecast is made only for bars inside the three periods, and the hypothesis is written into memory before the model is trained, as `learn` does.
- Affected: `atlas/research_engine/decisions.py` (new), `atlas/research_engine/engine.py` (`learn_decision`, the loop's list of models to train, a line of the report), `tests/test_v20_decisions.py` (new), `AGENTS.md`.
- Verification: seven tests. The definition is the model of V2.0.17 with a refit and a rule added, and anything that changes the rule changes its id. Each year is forecast by a model fitted before it began: wrecking every label from the second year on changes nothing, and turning the relationship round in the first year changes the second year's forecast and not the first's. The score is the forecast in pips over the spread plus slippage, by hand, exists only in the decision hours, and reads no later bar. Through the engine on a synthetic rising market: two refits, a score on exactly the window's bars, one trade a day, four tries counted, and the same model not trained twice. The loop trains it after the planned models.

Result (21:32 UTC, the engine's own run; research memory H-002593 and H-002594):

| Model | Bars with a score | Where the forecast covers the cost | Signals | Before costs (t) | Cost | After costs (t) |
|---|---|---|---|---|---|---|
| ridge | 23,844 | 7,390 | 2,473 (697 long, 1,776 short) | +3.12 (+3.16) | 1.67 | +1.45 (+1.47) |
| trees | 23,844 | 5,286 | 1,545 (388 long, 1,157 short) | +3.20 (+2.44) | 1.72 | +1.48 (+1.13) |

| Model | Period | Signals | Before costs (t) | Cost | After costs (t) | Rank correlation |
|---|---|---|---|---|---|---|
| ridge | 2011-2016 | 1,291 | +5.22 (+3.31) | 1.69 | +3.53 (+2.24) | +0.048 |
| ridge | 2017-2020 | 799 | +1.12 (+0.87) | 1.61 | -0.49 (-0.38) | +0.003 |
| ridge | 2021-2023 | 383 | +0.18 (+0.08) | 1.69 | -1.50 (-0.68) | +0.017 |
| trees | 2011-2016 | 991 | +3.84 (+2.10) | 1.77 | +2.07 (+1.13) | +0.072 |
| trees | 2017-2020 | 446 | +1.48 (+0.83) | 1.61 | -0.13 (-0.07) | -0.013 |
| trees | 2021-2023 | 108 | +4.46 (+1.07) | 1.77 | +2.69 (+0.65) | -0.006 |

- Both miss the rule written beforehand: neither is positive after costs in every period, and neither has a pooled t of 2. Nothing was promoted and no strategy was built. The engine files both as "weaker than costs", its name for a move of one sign in every period that does not pay in each.
- What the three changes did. A signal costs 1.67 to 1.72 pips, with no financing, where the fixed rule's cost 2.39 to 2.65. It moves 3.1 to 3.2 pips before costs where the fixed rule's moved about 2.2. Over all years that is about +1.5 pips a signal after costs, at a t of 1.1 to 1.5: not distinguishable from zero.
- What they did not do. The move is in 2011 to 2016 and fades after it: the ridge's +5.22, +1.12, +0.18 before costs. The models were fitted again every January, so this is not a model grown old. The trees' +2.69 after costs in 2021 to 2023 rests on 108 signals and a t of 0.65; in three of its thirteen years the trees kept 1, 4 and 9 trees.
- Not measured: why the models are short 2.5 and 3 times as often as long. It is the side the intraday drift of V1.5.6 would take in the European morning. Measuring it would be a further look on this result, which the rule forbids.
- Counted: two models and two signal tests. N 6,764, hurdle 4.20.
- Closed, as written: no other hours, margin over the cost, refit schedule or model family is run on this result.

## The spread the practice account is quoted (spec V2.0.21)

- Previous rule: the spread a trade pays is the bid and ask of the stored candles; no process reads a quote.
- New rule: `scripts/log_quote_spreads.py` reads the practice account's EUR_USD quote two seconds after every whole hour for four weeks and keeps the spread, the time and whether the quote could be traded on.
- Reason: every verdict rests on that spread, and nothing has ever set it beside a quote.
- How it is read was written first: weekday closes from 06:00 to 20:00 UTC, the mean logged spread less the candles' mean at the same hour of day from the cost audit. Within 0.2 pip the simulator stands; lower by a pip or more is a cost decision for the owner; lower by less is reported; higher means the results on the candles are optimistic.
- Choices made by the implementer:
  - No price is kept, only the spread. The quotes are from 2026 on. A log of bids and asks would be prices of the closed years lying under `research/`.
  - No candle from 2024 on is opened to compare with. The comparison is with the candles of 2011 to 2023, by hour, from the audit that already exists. It therefore says what is quoted now against what the candles held then.
  - The three reads added to the client refuse any host but the practice host before a request is sent. The token's own `OANDA_API_HOST` is not used for them.
  - One line an hour, as approved, and not one every five minutes. That is about 300 quotes in the hours compared, enough for a line drawn at 0.2 pip.
  - The logger writes its own stop file when its four weeks are done, and when the practice host refuses the token, so that the watchdog does not start it again.
- Affected: `atlas/data/oanda.py` (`get_accounts`, `get_pricing`, `NotFound`, the practice-only guard), `scripts/log_quote_spreads.py` (new), `scripts/overnight_watchdog.ps1` (`-Mode quotes`), `tests/test_v20_practice_reads.py` (new), `tests/test_v20_rules.py` (paths added to the protected list it checks; nothing removed), `AGENTS.md`.
- Verification: tests with a made-up transport and a made-up clock. The reads are GETs to the practice host; another host is refused with nothing sent; an order, trade or position path is still refused. A line holds a spread and times and no price, token or account. The logger asks two seconds after each hour, writes an error line and goes on when the host is down, stops on its file, and ends itself four weeks after its first line. The report applies the written lines. One read of the real practice host before it was started: the request and the parsing work.
- Started at 21:30 UTC under `scripts/overnight_watchdog.ps1 -Mode quotes`; it ends itself on 6 January 2027. `research/audit/quotes/STOP` stops it.
- Its first line, the 22:00 UTC close: a spread of 1.6 pips on a quote that could not be traded on. 22:00 UTC is 17:00 New York in winter, and OANDA's quote is not tradeable for some minutes there. Such lines are logged and left out of the comparison. A daily bar closes at that same instant, and the simulator fills an order decided on it at the first M5 open at or after it.
- The one read made before the start, at 21:30 UTC, was a spread of 0.6 pips on a tradeable quote. One quote is not a reading; it is written here because it was seen.

## Client positioning as an input (spec V2.0.22)

- The hypothesis, from outside the training run: the net positioning of OANDA's clients leans against the next day's move. Its gate, written first: OANDA's position book has to reach back to January 2011, where the first period of the screen begins.
- `scripts/probe_position_book.py` asked the practice host whether a snapshot exists at noon UTC on 31 days between 2005 and 2023. It read yes or no and kept nothing a snapshot holds. A week is asked for on its Wednesday and then on the Tuesday and Thursday, so that a holiday is not taken for the start of the history.
- Result (21:20 UTC, `research/audit/position_book_history.json`): the first snapshot is on 18 January 2017. One was found in the middle of every year from 2018 to 2023. The first period has none.
- The gate is not passed. Nothing was downloaded, no model was trained and nothing about positioning was looked at; nothing is counted. The item is closed.
- Affected: `atlas/data/oanda.py` (`get_position_book`, `probe_earliest_book`), `scripts/probe_position_book.py` (new), `tests/test_v20_practice_reads.py`.
- `get_position_book` refuses a time from 2024 on and refuses to be asked for the latest snapshot.

## Four unqualified models on the validation window, once (spec V2.0.23)

- Previous rule: only the best qualified candidate of a slice is validated (V1.5.2). New rule: once, the four models of the December 2026 training run that were positive after costs on 2011-2023 (tcn direction D 14,400; gru direction D 7,200; mlp move D 14,400; gru move D 7,200) are refit through 2023 and traded on the validation window by the engine's rule for a model. Asked for by the owner at 22:45 UTC and approved at 22:47, after being told why it is outside the rule.
- Reason: the owner wants their monthly return on years they were not picked on.
- The second Colab run of the same day (`research/ml_inbox/colab_l4_20261209_rerun`, an NVIDIA L4) is the same 210 definitions as the first; its after-cost results correlate 0.98 with the first's. It adds nothing to the count. The four were read from the first bundle.
- Affected: `atlas/validation/model_check.py` (new), `scripts/validate_bundle_models.py` (new), `tests/test_v20_model_check.py` (new), `research/validation/` (four more validated candidates, the access log, `model_predictions/`, `model_check_v2_0_23.json`), `research/screen/experiments.jsonl` (four `model_selection` experiments).
- Verification: the tests check that a refit is a new definition, that its step trains on nothing resolved after 2023, and that the check refuses to run a second time. The result is below, as computed.

## Known limits, added by this work

- The quotes are the practice host's. Whether a live account is quoted the same cannot be found out by an agent.
- The hours of V2.0.20 are fixed in UTC. The rollover is at 21:00 UTC in summer and 22:00 in winter; a trade of this section ends by 20:00 in both.
- The decision models are trained on the graphics card, and a boosted model trained there is not reproduced to the last digit on the processor.
- A model whose training raises an error after its hypothesis is written stays in memory as proposed and is not tried again by the loop. That is how `learn` already behaved; neither of these two failed.
- The language model was not running when the engine was restarted. The engine goes on with its sampler, as it had since before this work.

## Tests

232 passed in 88.48s (`docs/milestones/pytest_v2_0.txt`, 21:28 UTC): the 220 before, seven in `tests/test_v20_decisions.py` and five in `tests/test_v20_practice_reads.py`.

# Direct barrier research (owner, 10 December 2026, 00:40 UTC; spec V2.0.24)

The owner's brief: an independent review said the relationship test gated every strategy, that the engine's two exits confounded the stop with the reward-to-risk, and that the engine waited on purpose. Each was to be checked against the code, and the owner's hypothesis (larger ranges and asymmetric targets lower the cost relative to what a trade can make) was to be tested with real stops and targets in the simulator, before anything larger was built. No rule of qualification was to be eased.

## What was checked (00:40 to 00:50 UTC)

- The gate is real. `relationships.verdict` promotes only a fixed-hold mid move positive after costs in every period with a pooled t of 2; `Engine.investigate` builds a strategy only on a promotion. Research memory: of 1,771 hypotheses tested since V2.0, one reached the screen. 155 more were refused for fewer than 30 signals in a period, 137 of them on daily bars.
- The confound is real. `strategy_variants` gives (wide stop, 3:1) and (half that stop, 2:1). Higher ratio and larger stop always came together.
- The wait is real and was not where the time went. The engine's last run (21:31 to 22:57 UTC on 9 December): 0.6 s of relationship tests, 10.9 s of training, 4,513 s waiting for the language model (2,156 unusable replies), 40,096 variations refused by memory.
- Simulator audit, by reading `kernel.py` and `simulator_numba.py`. A long buys the ask plus 0.1 pip and sells the bid less 0.1 pip; a short the reverse. The stop and the target are on the executable side, measured from the fill. When a bar touches both, the stop is booked. A gap through the stop fills at the open; a gap through the target fills at the target. Sizing divides the risk by the stop plus both slippages. The P&L of a trade is its price change times its units less financing and fees, and the spread enters only through the bid and the ask: it is not subtracted again. Financing is charged once per rollover held. Nothing is counted twice. The 1.5x stress widens each bar's quotes by half its open spread on each side and multiplies the slippage and the financing.
- Speed. Profiling one H4 variant on the three periods (0.57 s): 80% in the compiled kernel, and in it the mark of an open position, which summed all of the fold's rollovers at every bar.

## Previous rule, new rule, reason

- Previous: a strategy only on a promoted relationship, as two variants with the stop tied to the ratio; the grids of V1.3.7 and V2.0.16; a turn of at least six seconds past the catalog.
- New: spec V2.0.24. A second path judges a signal directly as trades, with the stop, the ratio and the hold set independently, and reports what each trade earned before and after each cost, beside randomized entries with the same exit. The screen judges, unchanged.
- Reason: the owner's instruction, and the check above.

## Choices made by the implementer, each before the pilot was run

- A module beside the engine, not a change to the engine. The engine's two exits also define the `outcome` label of the training run (V2.0.18) and the strategy validated by V2.0.23; changing them would change what earlier records mean.
- Values added to what `make_candidate` accepts, and the search's own grids left alone. Inserting values into those grids would have changed what the stopped search and the stopped loop treat as a one-step neighbour, and how their samplers draw.
- Gross is a simulation, not a subtraction. The entries and exits are run again on a tape whose bid and ask are both the mid, with no slippage and no financing. A gross figure got by adding the costs back would keep the stops the spread triggered.
- The cost split is arithmetic on the real run's trades: the entry bar's half-spread, the exit bar's opening half-spread, 0.2 pip, and the financing booked. The exit half-spread is exact for time exits and gaps and an estimate inside a bar, and the gross figure reported is the mid run, not this split.
- Random entries are matched on period, year, weekday and hour, without replacement, with the signal's own sides and number and the same exit. Ten seeds, so that the spread of their means can be compared with the signal. For a signal that is a time of day, the match on the hour returns the signal itself (found by the test, not by a result); such a signal's baseline is matched on the year.
- A target cap of 200 pips times the square root of the hold in days, from an average daily range of about 80 pips. It keeps out targets that a move of that length cannot reach. No result was used to set it.
- The holds of 5 and 10 trading days are one and two calendar weeks, which hold exactly that much market time. 72 hours is reported as 72 hours.
- Each variant's baselines and its cost attribution are one experiment each. Both are looks at the research years whose results could steer what is tried next.
- A check that the run taken apart is the run the screen judged: each period's monthly return must equal the screen's to 1e-12, or the variant is an implementation defect.

## Affected

`atlas/research_engine/barriers.py` (new), `scripts/barrier_research.py` (new), `atlas/atlas_core/rewards.py` (`BARRIER_*`, `ALLOWED_*`), `atlas/local_research/evaluate.py` (`make_candidate` accepts the allowed values; `TAIL_DAYS` 20), `atlas/atlas_core/simulator_numba.py` (`_accrue` by bisection), `atlas/atlas_core/accounting.py` (kinds `baseline`, `cost_attribution`), `atlas/atlas_core/protected.py` (`research/barriers/**`, `research/screen/barriers/**`), `atlas/research_engine/engine.py` (`MIN_SECONDS_PER_TURN` 0), `tests/test_v20_barriers.py` (new), `ATLAS_MASTER_SPEC.md`, `AGENTS.md`.

## Verification

- `tests/test_v20_barriers.py`, on synthetic tapes. The bisected financing equals the reference kernel's on 500 random intervals. A 75 pip stop takes targets of 75 to 375 pips with the stop unchanged, and every plan crosses its ratios at a fixed stop. On a market with only time exits, the costs split exactly into entry spread, exit spread, slippage and financing; the mid run pays none of them; its trades equal the real trades before costs; the P&L identity holds on every trade. Random entries keep each fold's number, each (year, weekday, hour) and the sides, never share a bar, and repeat for a seed. A block is screened, its baselines and cost attributions are counted once each, the same block again counts nothing, and a report with no pass is filed away. The verdict order is fixed.
- The whole suite: 244 passed in 100.13 s (`docs/milestones/pytest_v2_0_24.txt`, 01:00 UTC): the 236 before and eight in `tests/test_v20_barriers.py`.

## Pilot, breadth and rejected stages — results (10 December 2026, 01:02 to 03:06 UTC)

Ran as written in V2.0.24. Nothing of qualification was changed. No Colab run. No order.

- Pilot (H4, four entries × 51 exits): 204 variants, 0 passed. N 6,827 → 7,439 (+612 = 204 screen + 204 baseline + 204 cost attribution).
- Breadth (twelve entries on H1/H4/D): 593 variants, 0 passed. N → 9,219.
- Rejected sample (24 hypotheses × barrier exits): 346 variants, 0 passed. N → 10,257. Hurdle 4.30.
- Allocation experiment for choosing breadth and rejected after the pilot: one look, recorded before those stages ran.
- Integrity: no P&L identity mismatch; no unresolved M1 check.
- Geometry: cost/R falls with stop size; raising reward-to-risk alone did not produce a pass; random entries with the same exits lose on average.
- Closest lead: month-end London-fix sell (156 trades), best screen t ≈ 1.77 against 4.25+, often loses 2017–2020. Several previously rejected relationship signals show positive mid barrier expectancy and beat random entries; none qualify.
- Full write-up: `research/barriers/CONSOLIDATED_REPORT.md`. Per-stage reports under `research/barriers/{pilot,breadth,rejected}/`.
- Next batch: proposed only; not started. Owner approval required (section 9 of that report).

# Barrier Batch A (owner, 10 December 2026; spec V2.0.25)

Owner: "Approve Batch A: month-end displacement + H4 mean-reversion |z| bands only; small fixed exits; stop and report; no B/C yet."

## Previous rule, new rule, reason

- Previous: barrier stages stop at pilot, breadth and rejected (V2.0.24); month-end and H4 mean reversion were single textbook settings.
- New: stage `batch_a` with screen families `month_end_displace` and `z_fade`, displacement / |z| bands written before the run, exits fixed at 20/30 pips × RR 2/4 × holds 4h/8h. FVG, Batch B and Batch C stay out.
- Reason: owner approval of the continuous-strength tests on the two leads in `research/barriers/CONSOLIDATED_REPORT.md` section 9, excluding the FVG arm of that table.

## Affected

`atlas/local_research/dsl.py` (`month_end_displace`, `z_fade`), `atlas/research_engine/barriers.py` (`BATCH_A`, `batch_a_blocks`, `record_batch_a_allocation`), `scripts/barrier_research.py` (stage `batch_a`), `tests/test_v15_screen.py`, `tests/test_v20_barriers.py`, `ATLAS_MASTER_SPEC.md`.

## Verification

- Synthetic: `z_fade` at 20 tenths matches `mean_reversion` at z=2; a tighter band fires no more often; month-end control fires once on a flat March tape and a 1.0 ATR band fires none; a +100 pip day-31 move keeps the 2.0 ATR band.
- Batch A block list: 7 signals × 8 exits = 56 variants; calendar month-end matched on year; z_fade on weekday_hour.
- Whole suite: 246 passed in 70.27 s (`docs/milestones/pytest_v2_0_25.txt`): the 244 before plus `test_month_end_displace_and_z_fade` and `test_batch_a_is_written_down_with_small_exits_only`.

## Batch A results (10 December 2026, 03:19–03:21 UTC)

56 variants, 0 passed. N 10,257 → 10,426 (+1 allocation + 56×3). Hurdle 4.30. Full tables: `research/barriers/batch_a/REPORT.md`.

| Verdict | Count |
|---|---:|
| insufficient sample size | 28 |
| no gross trading edge | 20 |
| positive net, insufficient evidence | 8 |

- Month-end displacement: control (0 band) repeats the breadth lead (best t +1.77, still loses 2017–2020). Bands 1.0 / 1.5 / 2.0 cut trades to 114 / 95 / 83 and fail the trade floor on every exit; net R looks a little higher on some neighbours but is not a scored result. Falsifier stands: no band beats the flat signal with three periods and a score.
- H4 `|z|` fade: every band 2.0 / 2.5 / 3.0 has gross R ≤ 0 on the scored exits (or too few trades). No monotonic improvement. Falsifier stands.
- B and C not run.
