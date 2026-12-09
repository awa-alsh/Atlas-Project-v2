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
