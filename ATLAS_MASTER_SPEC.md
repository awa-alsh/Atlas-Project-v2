# PROJECT ATLAS — Master engineering specification
Versions 1.2, 1.3, 1.4, 1.5 and 2.0 are in force. Where earlier text conflicts with a later version, the later version wins.

### V2.0.25 Barrier Batch A (10 December 2026) [built]
Owner approval: "Approve Batch A: month-end displacement + H4 mean-reversion |z| bands only; small fixed exits; stop and report; no B/C yet." This section adds one barrier stage and two screen families. No gate, cost, fill, period, floor or hurdle changes.

Old rule (V2.0.24): barrier stages are the pilot, the owner's breadth list and the rejected relationship sample. New rule: beside those, stage `batch_a` (`scripts/barrier_research.py --stage batch_a`) runs only:

- `month_end_displace` on H1: sell at 14:00 UTC on the last weekday of the month, with displacement from the prior trading day's mid in units of atr(14) at predetermined bands 0 (control), 1.0, 1.5 and 2.0 (`displace_tenths` 0, 10, 15, 20);
- `z_fade` on H4: fade a close whose 30-bar z-score has absolute value at least 2.0, 2.5 or 3.0 (`z_tenths` 20, 25, 30).

Exits for every signal in the stage, written before it ran: stops 20 and 30 pips; reward-to-risk 2 and 4; holds 240 and 480 minutes (eight combinations). FVG gap sizing, Batch B and Batch C are not run. Choosing this stage from the consolidated barrier report is one `allocation` experiment. Why: the consolidated report's strongest neighbor-stable leads were the month-end sell and the H4 mean-reversion pilot; the owner limited the next work to those two continuous-strength tests.

V2.0, applied 9 December 2026. Evaluator 2.0.0. It follows the owner's brief `UPGRADE.md` of the same day: Atlas is to find out where predictive information exists, what it is worth and whether it survives costs, before it builds a strategy on it. This version changes three rules of evaluation, each decided by the owner (V2.0.2 to V2.0.4), extends what is counted as a try (V2.0.7), and sets out the architecture that the later phases build. A section marked [built] is in the code and tested. A section marked [design] binds what is built next; nothing in the code relies on it yet.

Unchanged by V2.0: the pass rule of the screen and the luck hurdle (V1.5.6), the score (V1.3.1), the gates (V1.3.3), fills, spread and slippage, the M1 check (V1.3.5), the years that may be read (V1.5.2), the book's risk rules (V1.5.9), and the ban on any order without the owner's authorization. `docs/ARCHITECTURE.md` is the map of what exists; `docs/DECISIONS.md` has the evidence for each change.

### V2.0.1 Objective and what stays fixed
The objective is the highest sustainable compounded monthly return, net of realistic OANDA costs, on data the strategy was not built on, with an account fall of at most 15%. About 3% a month is an aspiration. It is not a gate, and nothing is qualified or disqualified by it. The aim is not an attractive backtest, a large number of experiments, or a case for any method.

If the data, the pair and the costs do not support the objective, that is to be shown by evidence and reported. No rule is moved to produce a pass. An empty book is an acceptable result; a falsely profitable one is not.

Rules that only the owner changes, by a new spec version: what a trade costs; how it is filled; the score and the gates; the trade floor; the luck hurdle and the count behind it; drawdown and risk limits; which years may be read and by what; the M1 restriction; the instruments; anything that places an order.

### V2.0.2 One traded pair [built]
Old rule (V1.5.8, V1.5.15): the screen may simulate execution on EUR_USD and GBP_USD, and the loop takes the two in turn. New rule: EUR_USD is the only pair that is simulated, screened, validated or put in the book. GBP_USD and EUR_GBP are support pairs: their completed candles feed signals and features, and nothing is simulated on them. Why: the owner's instruction. EUR_GBP was never simulated, since its profit is in pounds and no conversion is built; it stays a support pair until its execution and conversion are specified and approved.

`assert_simulated_instrument` refuses any other pair, so no order, candidate, context, book member or validation run can be built on one. The 926 GBP_USD variants screened under V1.5.8 stay in the count of everything tried, and their reports stay on disk. The three pairs are algebraically tied to one another; a signal on a support pair is not independent information, and whether it adds anything is settled by an ablation, not assumed.

### V2.0.3 Trade floor on daily signals [built]
Old rule (V1.5.1): a daily model needs one closed trade for every seven daily bars it may decide on in a test year. For a daily model that may trade all year that is about 39. New rule: the same, and never more than 10. A daily model that may trade all year needs 10 closed trades in every test year, as M5 to H4 do. A daily model limited to one month still needs 3 and one limited to one weekday still needs 7.

Why: the old rule was written for month and weekday slices, which the screen does not use. Applied to an all-year daily model it was four times the floor of every other timeframe, and one position held ten trading days can make about 26 trades a year at most, so longer holds on daily signals could not be scored at all. Consequence, accepted by the owner: a score is easier to obtain on daily signals. A daily variant near the floor has about 130 trades over 2011 to 2023; its monthly t says how little that is. No floor rises.

### V2.0.4 Financing [built]
Old rule (V1.1, `docs/DECISIONS.md`): a long pays 6% a year of its entry notional and a short pays 2%, every year, on each weekday 17:00 New York rollover, three times on Wednesday. New rule: the same rollovers and the same day counts, charged at the rate of a dated schedule for that New York date and that side.

- The schedule. OANDA's stated method is the liquidity providers' tom-next swap rate adjusted by an admin fee that averages 1.00% a year a side for these pairs. A tom-next rate follows the difference between the two currencies' overnight rates. For a pair BASE_QUOTE, in percent a year, negative a charge: long = -(quote overnight rate - base overnight rate) - 1.00 - 0.75, and short = +(quote overnight rate - base overnight rate) - 1.00 - 0.75. The 0.75 is a safety margin. A positive result, a credit, is set to zero.
- Overnight rates: the effective federal funds rate for USD, SONIA for GBP, and for EUR EONIA to 30 September 2019 and the euro short-term rate after. A date uses the last rate published before it.
- The file is `data/financing/rebuilt/financing_schedule.csv`, built by `scripts/rebuild_financing.py`. The hash of its rows from 3 January 2009 to 31 December 2023 is pinned in `atlas/atlas_core/policy.py`; the project's schedule is refused when it does not match. Discovery parses rows up to 31 December 2023 and no later. The validation process loads the later rows; both carry the same cost-model identity.
- A charge is units times entry price times the rate times the days, divided by 365, rounded up to a tick for each rollover. The 1.5x stress multiplies it like every other cost.
- A tape with no schedule is charged the two constant rates of `SimConfig`, 6% and 2%. That form exists for hand-calculated fixtures. A context loaded from a snapshot always carries the schedule and says so in its cost-model identity and in every result.
- Labels still leave financing out (V1.3.8). A model for a hold longer than a day is judged by the simulator, which charges it.

Why: OANDA publishes its rates for the last 365 days only. In that year, 10 December 2025 to 8 December 2026, the two sides together cost 2.0% a year on each of the three pairs, against the proxy's 8%; a EUR_USD long was charged 2.62% and a short was paid 0.59%. With the fee and without the margin, the rebuild is within 0.05 percentage points of OANDA's EUR_USD rates on average. With the margin it was never cheaper than OANDA on EUR_USD, on either side, on any date of that year.

Effect on EUR_USD, 2011 to 2023: a long averages 2.62% a year where the proxy charged 6%, and a short 1.02% where it charged 2%. In 2011 a short costs more than under the proxy. A one-day round trip averages 3.3 pips, from 4.3; a ten-day one 9.5, from 16.9. Against the average move over the same hold, a round trip costs 23% at one hour, 12% at four hours, and 7% to 8% at one, two, four and ten days.

What it rests on: the fee and the margin were set on OANDA's rates of 2025 and 2026, which is broker cost data and not a candle or a strategy result. That the fee was 1.00% a side in 2011 to 2023 is an assumption; the margin and the absence of credits stand against it. A tom-next rate can leave the overnight-rate difference at quarter and year ends and in dollar shortages, which the one published year cannot measure. Every result stored before V2.0 was produced under the proxy and keeps the proxy's cost-model identity.

### V2.0.5 Two engines, one evaluation path [evaluation path built; engines design]
Engine A is mathematical and statistical research. Engine B is machine learning. Both:

- read the same pre-2024 candles and the same financing schedule;
- export a candidate, or orders with a stop, a target and a hold, and never a profit figure;
- are simulated by `atlas.execution.simulate` under the discovery cost model;
- pass or fail by the screen of V1.5.6, with the count of V2.0.7;
- record every attempt, and write what passes to the same registry.

Neither is preferred. A complex model is compared with a simpler one on the same periods before it is believed.

### V2.0.6 The research pipeline [design]
A strategy is built only after a relationship has been shown to exist and to be large enough to pay for a round trip. [V2.0.24: beside this pipeline, a signal may be judged directly as trades with independent stops, targets and holds; steps 4 to 7 are then a diagnostic and gate nothing.]

1. A hypothesis: a statement about the market that can be measured and can fail, with the reason it might hold, the pair, the timeframe and the horizon.
2. The mathematical definition of the relationship.
3. The prediction: which way, how large, over what horizon.
4. A test of whether the relationship exists at all.
5. Its size, its uncertainty and its stability.
6. Whether it holds in each of 2011 to 2016, 2017 to 2020 and 2021 to 2023.
7. Whether the move it predicts is larger than the measured cost of a round trip of that hold at those hours.
8. A strategy, only where 4 to 7 justify one.
9. Simulation by `atlas.execution.simulate`.
10. The screen of V1.5.6.
11. A record in research memory, whatever the outcome.

Steps 4 to 7 never stand in for steps 9 and 10: a relationship is not a profit, and a result before costs is not a result. Every step that reads data is counted (V2.0.7). No step may be run as an uncounted preliminary search.

A failure is recorded as one of: no predictive information; information too weak to trade; costs larger than the edge; poor strategy construction; too little data; an implementation defect; selection luck. A hypothesis is abandoned when the evidence says it has too little value, and is not abandoned merely because its first implementation failed.

Methods the engines may draw on, as justified by the hypothesis and by what earlier findings showed: lagged and rolling cross-correlation, lead and lag between the pairs, relative currency strength, triangle residuals, conditional distributions and conditional forward returns, mean reversion, persistence and decay of momentum, autocorrelation and partial correlation, mutual information and entropy, asymmetry of distributions, moves in units of volatility, relationships across timeframes, robust estimators, frequency-domain and causal wavelet features, symbolic regression and genetic programming over a validated expression language, displacement followed by continuation or reversal, multi-day and weekly structure, and calendar effects. This is a list of permitted tools, not a list of things to build. Classifying the market into regimes, by labels, clusters or a hidden state, stays forbidden; a continuous measured quantity such as volatility or momentum is allowed.

### V2.0.7 The count of everything tried [built]
Old rule (V1.5.6): N is the number of distinct variants screened. A variant already judged is not judged again. New rule: N is every look at the research years that depended on the data:

- every variant the screen has judged, once for each cost model it was judged under (`research/screen/screen_log.jsonl`);
- every preliminary experiment (`research/screen/experiments.jsonl`): a test of whether a relationship exists, an expression evaluated, a feature kept or dropped because of a result, a model architecture or a hyperparameter setting fitted and compared, a threshold or a horizon chosen by a result, research effort moved because of results.

An experiment is recorded when it is run, whatever it finds, by `atlas.atlas_core.accounting.record_experiment`. Both files are append-only. Nothing is removed, N never falls and is never reset, and the same definition recorded twice is one try. A variant judged under an earlier cost model may be judged once under the current one; that second look adds one to N. On 9 December 2026 N is 3,929 and the hurdle is 4.07.

Why: a search for relationships, features or settings that is not counted is a search the hurdle cannot see. Every change here raises the hurdle; none lowers it.

What the hurdle does not do. sqrt(2 ln N) is the size the best of N independent tries with no edge is expected to reach. The tries are not independent, a research process that chooses its next try from its last results is adaptive, and the 195,649 trials of the stopped search shaped which building blocks exist without being in N. The hurdle is a floor on scepticism. It is not a significance level, and passing it does not establish a profit.

Reported beside any result that comes near the hurdle, and not as gates: a block bootstrap interval of the monthly returns; their serial dependence and the effective number of independent months; the result of each one-step neighbour; the share of the profit that comes from the best month and the best ten trades; the result in each period; the result at 1.5x and 2x costs. A diagnostic never replaces or loosens a gate.

### V2.0.8 Research memory [design]
Research memory is the permanent record of what has been learned, kept under `research/memory/`. It replaces the list of recent ideas as what a proposer is shown. One record for each hypothesis:

- its id, the hypothesis it came from, and what it is relative to earlier ones: new, a meaningful extension, a parameter variation, already disproven, or a duplicate, exact or economically the same;
- the mathematical definition, the reason it might hold, the pairs, timeframes and years, the parameters and variants tried;
- the size of the effect and its uncertainty, in each period; the value before and after costs; how the value moves with costs; the experiments and variants behind those numbers and the cost model they ran under;
- the assumptions that failed, the known limits, the kind of failure, whether more work is justified, and the reason for abandoning it if it was abandoned.

Memory is read before anything is proposed. It survives a restart and is the same across sessions. Nothing is deleted from it. Every earlier ledger, log, report and archive is kept as it is; their findings are entered into memory, and the originals stay.

### V2.0.9 The language model, and what no autonomous component may touch [protected list built; interface design]
The local model becomes a research orchestrator. It may propose a hypothesis and the reason for it, a measurable prediction, a causal indicator, a statistical test from the tests the platform offers, an expression in a validated expression language, a follow-up experiment, or the abandonment of a hypothesis; and it may read research memory and the results of experiments on the research years.

It proposes and analyses. Deterministic code computes every number that is recorded, and no numerical claim of the model is recorded or acted on without being computed. It has no authority over the repository. If code it writes is ever run, it runs in an isolated worker with a time and a memory limit, no network, no credentials, read-only candles of the research years, and write access to `research/sandbox/` and nothing else. It is reached on 127.0.0.1 only, and research continues without it.

No autonomous component, the model, code it proposes, an engine or a scheduler, may change: the simulator's rules, transaction costs, the statistical thresholds, drawdown limits, the experiment count, validation access, historical data, the tests, this specification, or anything that places an order. The list of files is `PROTECTED` in `atlas/atlas_core/protected.py`, and `assert_research_writable` is the check a sandbox makes before it writes. `AGENTS.md` gives the same list to coding agents, with the procedure for a change the owner has approved.

### V2.0.10 Horizons and frequency [design; the loop's wording built]
Research categories, as starting points and not as limits:

| Category | Signals | Hold |
|---|---|---|
| Intraday | M5 to H1 | minutes to 8 hours |
| Short swing | H1 to H4 | 8 to 48 hours |
| Swing | H4 to D | 2 to 5 trading days |
| Extended swing | D | 5 to 10 trading days, longer where justified |

A model for H4 or daily signals is built for that horizon; it is not an intraday model held longer. The hold grid ends at 5,760 minutes today. When longer-horizon research is built, 7,200 and 14,400 minutes are added and the execution tape kept after a test window grows to cover them. A larger target does not by itself make an edge. For each horizon the things measured are the expected net result of a trade, the probability of reaching the target before the stop, the adverse move on the way, the holding cost and how often the opportunity occurs.

Old rule (V1.5.15): the model is asked for ideas that trade fifteen times a month or more, and refinement alternates between t and R per month. New rule: no idea is asked to trade any number of times beyond the trade floor, and nothing is ranked on how often it trades. Trades per month and R per month are still reported. Why: a rare trade with a larger result per trade pays less of its result in costs, and the pressure to trade often worked against finding one.

### V2.0.11 Machine learning engine [design; built in part as V2.0.17 and V2.0.18]
A separate branch, built from the lessons of V1.5.11, whose model is now legacy.

- Order of work: regularized linear and logistic models as baselines; then XGBoost, LightGBM and CatBoost; residual networks, temporal convolutions, GRU, LSTM, transformers and ensembles only where the evidence from the simpler models justifies the compute.
- Objectives, each a separate question: the expected net result of a long and of a short, with abstention when neither is worth a trade; the size and distribution of the move over a horizon; the probability of reaching a target before a stop within a hold; whether to accept or reject a signal produced by Engine A; whether the support pairs improve a prediction; calibrated probabilities, quantiles and uncertainty, so that a weak prediction can be refused.
- A label is the outcome of the simulator's own exits (V1.3.8). No profit is computed outside the simulator, and a cost is never taken from a label and then again from the simulated trade.
- Training is walk-forward, so that every month judged is a month the model had not seen. A label that is not resolved inside its training window is purged, and an embargo of the longest hold separates training from the months predicted. Scaling, feature selection and fitting use the training window only.
- Every architecture, hyperparameter setting, feature set, label and threshold that is fitted and compared is an experiment of V2.0.7.
- The support-pair question is answered by ablation on matched timestamps and budgets (section 9.2).
- Training on the graphics card must not exhaust its memory while the language model is loaded. The memory actually free is measured, not assumed.

### V2.0.12 Research scheduler [design]
One scheduler runs both engines. It divides compute among new hypotheses, relationship tests, longer horizons, cross-market work, refinement of findings that are promising, machine learning experiments, hybrids of the two engines, and exploration of methods not yet tried. It has no fixed shares. Every allocation is recorded with the results it was made on, and where it follows results it is an experiment of V2.0.7. Work on a hypothesis stops when memory says its value is too small. Every experiment can be resumed after a restart, is run once, is counted, and reads nothing from 2024 on.

### V2.0.13 Reporting [design]
The report page is to show what has been learned and not only how much has been run: hypotheses investigated; N and the hurdle; throughput; the split between the engines and where effort went; for each finding the size of the effect, pips and R per trade before and after costs, the costs, trades per month, hold, monthly return at 0.25% risk and at sized risk, worst fall, the result in each period, the stress result, its status and why it was rejected; the findings that are promising and those that are disproven; the current bottleneck.

It separates a predictive finding from an executable strategy and both from a qualified strategy. A strategy with no trades is not ranked above one that was judged. A validation result that was selected, or that comes from years already looked at, is not presented as independent evidence; the 2024 to 2026 window has been opened for 43 candidates and is not an untouched test. The only independent test left is forward trading on the practice account.

### V2.0.14 The idea loop of V1.5.7 [built]
The loop is stopped by stop files in `research/screen`. It is kept as the baseline proposer and is replaced when the research engine of V2.0.6 to V2.0.9 exists. As amended here it runs on EUR_USD alone, its notes to the model give the measured costs, and it does not ask for a number of trades a month. The continuous search of V1.3.7 stays stopped as V1.5.6 left it; if the owner ever resumes it under this evaluator it writes `research/discovery/discovery_v20.sqlite`.

### V2.0.15 Phases
1. Audit. Done: `docs/milestones/upgrade_phase1_audit.md`.
2. Architecture, this version, the three rule changes, the count and the protected list. Done: `docs/milestones/upgrade_phase2_architecture.md`.
3. The hypothesis workflow, the relationship tests, the expression language, research memory. Built in a first form: V2.0.16.
4. Dedicated H1, H4 and daily research. The grids and the catalog reach ten days (V2.0.16); dedicated models are not built.
5. The machine learning engine. A first branch is built inside the research loop (V2.0.17), and the training run for Colab or this computer with nine model families, three objectives and searches (V2.0.18). One question of that run is put again as the decision a script would make: a refit every January, the forecast against the cost, liquid hours (V2.0.20). Calibration, quantiles and a filter on Engine A's signals are not built.
6. The scheduler. A fixed rotation inside the research loop (V2.0.16); evidence-driven allocation is not built.
7. Qualification, by the rules as they stand.
8. A portfolio, only if something qualifies.
9. Practice execution. Not built and not run without the owner's authorization. No order is placed without the owner's explicit approval. What exists is a read-only log of the spread the practice account is quoted (V2.0.21); it has no order endpoint.

Large-scale autonomous research does not start until the phase it depends on is built and the whole test suite passes.

### V2.0.16 The research engine as built (9 December 2026, 17:00 UTC) [built]
`atlas research discover` runs the pipeline of V2.0.6 for Engine A, one hypothesis at a time, on EUR_USD and the research years. The code is `atlas/research_engine/`. It replaces the idea loop of V1.5.7 as the unattended process. It changes no rule of evaluation: a strategy still passes or fails by the screen of V1.5.6 with the count of V2.0.7.

- A hypothesis is a claim that can fail: a mathematical expression on completed bars of M15, M30, H1, H4 or D, a hold from the grid that is at least one bar, a threshold, and a side, with or against the expression's sign, together with the reason it might hold.
- The expression language (`expressions.py`). Features: moves of the three pairs over n bars, average true range, volatility, distance from the mean, position in the range, bar shape, spread, the triangle residual, hour and weekday. Functions: abs, sign, lag, rolling mean, standard deviation and z-score, max, min, arithmetic and comparison. Text is parsed into a tree of whitelisted nodes and evaluated with numpy; it is never executed, and anything else is refused. Windows are 1 to 500 bars and a tree has at most 40 parts. Every feature at a bar uses that bar and earlier ones. A signal is given where the expression is at least k tenths of a standard deviation from its mean over the last 500 bars, k being 10, 15 or 20.
- The relationship test (`relationships.py`). For every signal, taken one at a time, the mid price move in the signal's direction from the first M5 open at or after the signal bar's close to the first M5 open after the hold; and an estimate of the cost of that round trip: half the quoted spread at each end, 0.2 pips of slippage and the financing schedule's charge. It reports the number of signals, the move before and after costs and their t, in each of the three periods and together. It is a measurement of a relationship and not a profit: there is no stop, no target and no sizing. Each test is one experiment of V2.0.7, counted when it is run.
- Promotion. A strategy is built only when every period has at least 30 signals, the move after costs is positive in every period, and its t over all periods is at least 2. These bars are low on purpose; the screen is the judge. When the move is the other way in every period and larger than the costs, the opposite claim is opened as a new hypothesis and tested and counted as its own experiment before anything is built on it.
- The strategy. Two variants of a promoted relationship, both with the hold that was measured: a wide stop at about two and a half times the average move of that hold with a 3:1 target, and half that stop with a 2:1 target (`STOPS_BY_HOLD` in `engine.py`, written before any was run). They are candidates of the signal family `expr`, whose id is the first forty bits of the hash of the expression's canonical text. They go through `screen_and_record`: simulated on the three periods, counted, and passed or failed by V1.5.6.
- Grids, for the longer horizons of V2.0.10: holds of 7,200 and 14,400 minutes and stops of 180, 240 and 360 pips are added, and the execution tape kept after a test window is 16 days. Every earlier value is kept, so every earlier candidate keeps its id and its result.
- Sources of hypotheses, in a fixed rotation: a written catalog of 83 claims from one hour to ten days, 59 of them held longer than eight hours, each with its reason, written before it was tested (14 of them, multi-day claims decided in liquid hours on H1 and H4 bars, were added from the cost audit after the first 69 had run); the language model on this computer, which is shown the language, the measured costs and research memory and replies with one hypothesis as data; and a seeded sampler over the catalog's shapes. While the catalog lasts the model has one turn in three; after it, three in four. The model computes nothing and no reply is executed. When it is unreachable the loop goes on without it. Past the catalog a turn takes at least six seconds: every test raises the hurdle for all the others. [V2.0.24: no minimum.]
- Research memory (`memory.py`, `research/memory/`). One record for each hypothesis: source, statement, reason, definition, category, its relation to earlier ones (new, extension to another timeframe, parameter variation, reversal), status, kind of failure, and its numbers; and one finding for each relationship test and each screened variant. An exact repeat is not tested again. Once six hypotheses of one expression shape on one timeframe have been tested and none came to anything, further variations of it are refused without being run. Every write is also a line of `memory.jsonl`. Nothing is deleted. The 882 ideas screened before memory existed (the 881 of V1.5 and the legacy model on H4 under V2.0) are entered from the loop's indexes, which stay as they are.
- What it writes: `research/engine/REPORT.md` and `status.json` after every hypothesis; strategy reports under `research/screen/engine/`, or in `research/screen` itself when a variant passed, where the book and the validation watcher look. It stops when `research/engine/STOP` exists.

Not built, and not to be read into this section: evidence-driven allocation of effort; symbolic regression or genetic search over expressions; the model analysing results beyond what it is shown when it proposes; a sandbox for generated code, since none is generated; dedicated H4 and daily models; the machine learning engine of V2.0.11 beyond V2.0.17; the report page of V2.0.13.

### V2.0.17 A first machine learning branch in the research loop (9 December 2026, 17:00 UTC) [built]
Once the written catalog is done, one turn in five of the research loop trains a model, until a written plan is finished: seven pairs of timeframe and hold from H1 with eight hours to D with ten days, the longer horizons first, and for each a ridge regression and then gradient-boosted trees. The code is `atlas/research_engine/learning.py`.

- What is predicted: the mid-price move over the hold, in units of the 14-bar average true range, from the first M5 open at or after the bar's close. No cost is in the label. Costs are charged where they always are: in the relationship test's estimate and in the simulator.
- From what: 25 features written in the expression language, fixed in advance and the same for every model. Settings are fixed in advance too: the trees use those of V1.5.11, the ridge a penalty of 100. Nothing is searched.
- Training is walk-forward as in V1.5.11: rows from 2005 on whose move had ended before a period begins predict that period; scaling and early stopping use those rows only. A prediction exists only for a month the model had not seen.
- A trained model is one experiment of V2.0.7 (`model_selection`). Its predictions, in units of their own typical size, are stored under `research/memory/predictions/` and become the signal family `pred`: a buy where the prediction is at least one typical size above zero, a sell where below. That signal is tested as a relationship, which is a second experiment, and is promoted and screened by the rules of V2.0.16. A model whose predictions point the wrong way out of sample is recorded as having found nothing; it is not traded in reverse.
- The simple model is trained before the complex one on the same rows, and both are reported with the rank correlation between prediction and outcome in each period.
- Limits on outliers (added 17:15 UTC the same day, after the first 14 models had run). The label and every feature are held inside the 1st and 99th percentile of the training rows of each step; the limits are taken from those rows alone and applied to the rows predicted as well. The percentile was chosen once and is not searched. Previous form: no limits, and a plain correlation in the report. Reason: the label and most features are ratios to a recent range, and on an hourly bar with almost no range they were up to 1,654 times the range against a usual size of about 3; the ridge models on hourly bars were fitted to a handful of such bars, and the plain correlation of one read +0.346 in 2011 to 2016 where the rank correlation is +0.026. A model with limits is a different model from one without: all 14 are trained again as new experiments and counted again. The first 14 stay in memory with their verdicts; the two ridge models on hourly bars among them are marked as an implementation defect, and all 14 were measured again by rank from their stored predictions (`scripts/remeasure_first_models.py`), with the plain figure kept beside it. No verdict changed: a verdict comes from the relationship test in pips, which has no ratio in it.

This is not the engine of V2.0.11. There is one label and one feature set; no logistic or classification objective, no barrier probabilities, no calibration or abstention beyond the threshold, no LightGBM or CatBoost, no neural network, no ablation of the support pairs, no search over anything. A variant of a model that passes the screen cannot be validated on 2024 onward until a model trained to the end of 2023 is built for it, as V1.5.11 said of its own.

### V2.0.18 The machine learning engine's training run, on Colab or here (9 December 2026, 18:57 UTC) [built]
The owner, 18:08 UTC: the machine learning engine, with neural networks, more kinds of model and larger searches, is to be runnable on Colab now. This builds the larger part of V2.0.11. It changes no rule of evaluation, no cost and no gate; where it adds a rule, the rule is stricter.

Where it runs. `atlas research learn` runs wherever the pre-2024 candles are: on a Colab graphics card or on this computer. It reads M5 and longer bars of 2023 and earlier through the discovery loader. It opens no ledger, no research memory, no M1 candle and nothing from 2024 on, and it computes no profit. It writes one folder, the bundle. The code is `atlas/research_engine/families.py` and `trainer.py`.

What is trained.

- Questions: the seven pairs of timeframe and hold of V2.0.17, each with three objectives. `move`: the mid-price move over the hold in units of the 14-bar range, as in V2.0.17. `direction`: whether that move is up. `outcome`: the buy result less the sell result, in multiples of the stop, of one fixed exit by the simulator's own fill rules (V1.3.8); the exit is the wide-stop strategy the engine builds on a promoted relationship of that hold, so the label is the result of a strategy that would be screened. No financing is in a label.
- Families, in the order of work of V2.0.11: a regularized linear model (ridge, or logistic regression for a direction); gradient-boosted trees from XGBoost, LightGBM and CatBoost; a residual network on the bar's own features; and four networks that read the features of the last 16, 32 or 64 bars: temporal convolutions, GRU, LSTM and a small transformer. A window reads the bar and the bars before it and none after. Last, the ensemble: the mean of the scores of every family trained on a question, with equal weight; no member is picked by its result.
- Features: the 25 of V2.0.17. On request also the 18 of them that read EUR_USD alone, on the same rows and with the same settings, which is the ablation of the support pairs of V2.0.11.
- Limits on outliers as in V2.0.17. A direction has no label to limit.

Searches. Each family has a written list of settings (`families.SPACES`), written before any model of this engine was trained. A run compares the first few of them: two, three or five for the linear model, three, six or twelve for each kind of trees, two, four or eight for each network (`--search small`, `standard`, `large`). The first is always the written default and a larger search contains the smaller one. Within a walk-forward step every setting is fitted on the training window and compared on its last twelve months; the best there predicts the period. The period itself takes no part in the choice.

Score and signal. A model's score for a bar is its prediction less the mean of its predictions, divided by their standard deviation, both measured on those last twelve months. The signal is the family `pred` of V2.0.17: a buy where the score is at least 1, a sell where it is at most -1. A model that says the same for every bar gives no signal. This differs from V2.0.17, whose two models are not centred; they stay as they are.

Counting (V2.0.7). Every setting that was fitted and compared is one `hyperparameter` experiment, every model one `model_selection` experiment, and the test of its signal one `relationship_test`. A family tried with a single setting has nothing compared, so the setting is not counted apart from the model. A fit that crashed produced no result and is not counted; it is listed in the bundle. A model during whose training the process itself has ended twice, as a library that crashes the interpreter makes it do, is left out of later runs and listed, until the run is started with `--retry`; otherwise every run would end at the same model. The training run cannot see the count, so nothing is counted where it runs: the research engine counts all of it when it takes the bundle in. **A bundle that was run is taken in, whatever it found.** A run of the whole plan adds to N: 861 with the small search, 1,281 with the standard one, 2,121 with the large one. From N of 4,811 that moves the hurdle from 4.12 to 4.16, 4.18 or 4.21.

The bundle and how it is taken in. A bundle holds, for each finished model, its definition, every setting compared with its loss, what each step did, and its out-of-sample scores, with a hash of each file. The owner copies the folder into `research/ml_inbox/`. The research engine, which is the one writer of research memory, takes in one model a turn (`Engine.adopt`, `bundles.py`) and refuses a model unless: the bundle was written under this spec and evaluator version; the files are the ones the manifest lists; the definition is exactly the one this computer's code writes for that family, objective, timeframe, hold and number of settings on the screen's own periods; and every score is a finite number for a bar this computer has, inside one of the three periods. For a refused model nothing is written and nothing is counted, and the report says why. A model taken in is judged exactly as one trained here: its signal is tested as a relationship on this computer's candles and costs, and a strategy is built and screened only by the rules of V2.0.16.

Where the financing schedule is beside the package, the training run also shows the relationship test of each model. That is a preview for the reader. The engine computes the test again and only that one is recorded.

A stricter rule for what was trained elsewhere. This computer cannot check that a bundle's scores came from the training its record describes. A strategy built on a bundle's model that passes the screen is therefore provisional: it does not enter the book and is not validated on 2024 onward until the model has been trained again on this computer from the same definition and its strategy has passed again. A network trained on a graphics card is not reproduced to the last digit, and neither is every feature on every version of pandas (decision log, "The same run on two sets of libraries"), so "again" means the same definition and a pass, not the same numbers.

Order of work. V2.0.11 says networks come only where the simpler models justify the compute. They do not yet: the 28 models of V2.0.17 found nothing. The owner has asked for every family to be available now. A run therefore trains the simplest family first for every question, so that a run cut short has its baselines, and a network is always reported beside the linear model and the trees on the same question.

A check that is not a look. `atlas research learn --smoke` fits every family once, briefly, on real rows and says only whether it ran. It writes nothing and neither computes nor shows any number about a month a model had not trained on. Nothing is counted for it.

Colab. `scripts/pack_colab.py` packs the code, the acceptance record and the financing schedule, and nothing else, into one zip. `notebooks/colab_launcher.ipynb` unpacks it on Colab's own disk each time, so that an older copy on Drive is never the code that runs (decision log, "Colab", for the time it was), checks every family with the smoke test, runs `atlas research learn` into `MyDrive/atlas/ml_engine_results`, and shows the summary. A run goes on from its last finished step after a disconnect. As V1.3.9 says, Colab has no M1 and no ledger and marks nothing qualified. The notebook no longer starts the baseline runner of section 9 (`atlas research ml`), which stays in the code.

Protected (V2.0.9). `research/ml_engine/`, where a run on this computer writes its bundle, `research/ml_inbox/`, where bundles wait to be taken in, and `notebooks/` are added to the list: what is in them decides what is counted, what is judged and what Colab runs.

Not built: calibrated probabilities, quantiles and abstention beyond the threshold; a model that accepts or rejects Engine A's signals; a command for the retraining check above; allocation of effort by evidence; a daily signal entered in liquid hours. Torch on this computer is still the processor build, so networks train here slowly.

### V2.0.19 The candles for Colab, packed small (9 December 2026, 19:30 UTC) [built]
The owner: Colab takes too long to unzip the data. Old rule (V2.0.18): the notebook copied `atlas_colab_snapshot.zip` (498 MB, 5,460 monthly files: three pairs, M5 to weekly, 2002 to 2023) from Drive, extracted all of it, then copied the pre-2024 files a second time into the cache. New rule: `scripts/pack_colab_data.py` packs, on this computer, only what `atlas research learn` reads with its plan: the H1, H4 and daily bars of the three pairs and the M5 bars of EUR_USD, the years up to 2023 that the discovery loader lists, one file a year, stored without recompression, into `dist/atlas_colab_data.zip` (89.5 MB, 220 files). The packer reads every series back through the discovery loader and refuses to finish unless the candles are identical to those of the original files; it refuses any name for M1 or for 2024 on. The notebook unpacks it straight into the cache and lists it in place; nothing is copied twice. Why: the run reads 154 MB of the 498 MB, and thousands of small files are what made the step slow. Nothing about what a run reads, trains or counts changes. A run with a `--plan` that names M15 or M30 finds no candles for it on Colab and stops with an error; packing those is a change to this rule.

### V2.0.20 The decision a script would make with a trained model (9 December 2026, 21:30 UTC) [built]
The owner, 20:56 UTC, on a review of the training run of V2.0.18: three experiments are approved, each written down before its result. They are this section, V2.0.21 and V2.0.22. None changes a rule of evaluation, a cost or a gate.

What the review found. The run's bundle (`research/ml_inbox/colab_t4_20261209`: 189 models, 21 ensembles, 861 settings) was taken in at 21:01 UTC. 1,176 experiments that had not been counted were counted; N is 6,760 and the hurdle 4.20. No model was promoted. The files show four things about how the models were trained and judged that a trading script would not share:

- No fit and no choice of a setting ever saw a cost. The three objectives are one: the mid-price move, its sign, and the buy result less the sell result, in which the spread and the slippage that each side pays cancel.
- The signal is a score one typical size from its mean. That is never compared with what a round trip costs, and no other size was measured.
- A model is fitted three times in thirteen years.
- A signal is taken at any hour. On hourly bars held eight hours the models are in a position 62% of the time, enter from 21:00 to 23:59 UTC as often as the clock has those hours, and on 23% of trades reopen the same side at the instant the last trade closed. They pay about 2.0 pips of spread where the candles average 1.30 to 1.42 between 06:00 and 17:59 UTC.

On that one question, hourly bars held eight hours, every one of the 27 single models moved the right way before costs and had a positive rank correlation in all three periods. The best four made +2.06 to +2.29 pips a signal before costs (t 3.9 to 5.4), paid 2.39 to 2.65, and lost 0.16 to 0.36.

Old rule (V2.0.17, V2.0.18): a model is fitted once for each period of the screen; its signal is given where its score is one typical size from zero (V2.0.17) or from its mean on the validation months (V2.0.18); every bar may be decided on. New rule, for the models of this section and no others. Every earlier model stays what it was.

- The question is hourly bars held 480 minutes (`decisions.PLAN`). It was picked from the run above, because it is the only one with a consistent move before costs. Its result carries that selection.
- The models are the two of V2.0.17: a ridge regression with a penalty of 100, and gradient-boosted trees with the settings of V1.5.11. The label (the mid move over the hold in units of atr(14)), the 25 features and the limits on outliers are those of V2.0.17. They are trained on every hourly bar, as there. Nothing is searched.
- A refit every January. One step for each calendar year from 2011 to 2023: fitted on every row from 2005 whose label had ended before 1 January, the trees stopping on the last twelve months of that window, and predicting that year. The three periods of the screen are still what the result is judged on.
- The forecast against the cost. A prediction times the bar's atr(14) is a forecast in pips. The cost at the bar is its quoted spread at the close plus 0.2 pips, the slippage the relationship test charges. The score is the forecast divided by the cost. It is not centred or scaled on anything, and there is no threshold to choose.
- Liquid hours. Only a bar that closes from 06:00 to 12:59 UTC has a score. A hold of eight hours from the last of them ends at 20:00 UTC, before the hour in which the quoted spread is widest and before the rollover, so no financing is paid. The hours are taken from the cost audit and the clock, not from a return. A definition whose hold would not be flat before 21:00 UTC is refused.
- The signal is the family `pred` at k = 10 on that score: a buy where the forecast is at least the cost, a sell where it is at most its negative, one position at a time. With an eight-hour hold and a seven-hour window that is at most one trade a day.
- It is judged as any model is, by `Engine._judge_model`, unchanged: the relationship test on this computer's candles and costs; promoted only with 30 signals in each period, a move after costs above zero in each, and a pooled t of 2; a model that points the wrong way is recorded as having found nothing and is not reversed; a promoted one becomes the two strategy variants of `STOPS_BY_HOLD` for 480 minutes and goes through the screen, unchanged.

Counting (V2.0.7). Each model is one `model_selection` experiment and the test of its signal one `relationship_test`: four in all, and two screened variants for a model that is promoted.

What a miss means, written before the result. If a model has too few signals, loses in a period or has a pooled t under 2, it is recorded as that and nothing is built on it. No variation of this section is then run on its result: other hours, a margin over the cost, another refit schedule, another model family. Each would be one more try at the same question, and trying until one passes is the search that V1.5.6 stopped. Forecasting the hourly move from these features, traded at the market at these costs, is then closed, until there is an input that is not a price or a cost that has been measured to be lower (V2.0.21).

What it does not show. Passing the promotion rule is not a strategy and not a profit; the screen judges that, at a hurdle of 4.20. The cost in the score is the spread at the close of the bar. The trade itself pays half the spread at the next M5 open and half at its exit eight hours later, as every trade does.

Result, added after the run of 21:32 UTC (research memory, H-002593 and H-002594). Both models miss, and nothing is built.

| Model | Signals | Pips before costs (t) | Cost | After costs (t) | After costs in 2011-2016, 2017-2020, 2021-2023 | Signals in each | Rank correlation in each |
|---|---|---|---|---|---|---|---|
| ridge | 2,473 | +3.12 (+3.16) | 1.67 | +1.45 (+1.47) | +3.53, -0.49, -1.50 | 1,291, 799, 383 | +0.048, +0.003, +0.017 |
| trees | 1,545 | +3.20 (+2.44) | 1.72 | +1.48 (+1.13) | +2.07, -0.13, +2.69 | 991, 446, 108 | +0.072, -0.013, -0.006 |

- The rule asked for a move after costs above zero in every period and a pooled t of 2. Neither model has either: both lose in 2017 to 2020, the ridge loses in 2021 to 2023 as well, and the t after costs is 1.47 and 1.13.
- What the three changes did: a signal costs 1.67 to 1.72 pips where it cost 2.39 to 2.65, with no financing, and moves 3.1 to 3.2 pips before costs where it moved about 2.2. Over all years that leaves about +1.5 pips a signal, which cannot be told from zero.
- What they did not do: the move is in 2011 to 2016. Before costs the ridge's signals made +5.22 pips there (t +3.31), +1.12 in 2017 to 2020 (t +0.87) and +0.18 in 2021 to 2023 (t +0.08). A model fitted again every January does not find after 2016 what one finds before it. Short signals outnumber long ones by about 2.5 and 3 to 1. That is the side the intraday drift of V1.5.6 would take on bars of the European morning; whether that drift is what the models found was not measured.
- Counted: four experiments. N is 6,764 and the hurdle 4.20. By the rule written above the question is closed: no other hours, margin, refit schedule or model family is run on this result.

The code is `atlas/research_engine/decisions.py` and `Engine.learn_decision`. The research loop trains the two models after those of V2.0.17, one every fifth turn. `decisions.py` is not one of the files a bundle's code hash is taken from, so the hash of an earlier training run still stands for the same code.

### V2.0.21 The spread the practice account is quoted, logged for four weeks (9 December 2026, 21:30 UTC) [built]
Old rule: what a trade costs in spread is the bid and ask of the stored OANDA candles at the M5 open. No process reads a quote, and nothing has compared the candles' spread with what an account is quoted. New rule: one process may read the practice account's quote, once an hour for four weeks, and keep its spread. Approved by the owner at 20:56 UTC.

- What it does. `scripts/log_quote_spreads.py` waits for each whole hour, UTC, and two seconds after it asks the practice host for the account's EUR_USD quote. It writes one line to `research/audit/quotes/quote_spreads.jsonl`: the hour, when it asked, the time of the quote, whether the quote could be traded on, and the spread in pips. Four weeks after its first line it writes its own stop file and ends. `scripts/overnight_watchdog.ps1 -Mode quotes` starts it again if it dies. `research/audit/quotes/STOP` stops it.
- What it is held to. GET requests only: the list of the token's accounts, once, and the account's quote. The practice host and no other: the three reads this version adds to the client (`get_accounts`, `get_pricing`, `get_position_book`) refuse any other host before a request is sent. The client still has no order, trade or position endpoint and still refuses a path that names one. The logger keeps no bid, no ask and no price: the quotes are from 2026 on, and no price from those years is to lie where research could read it (V1.5.2). It does not print or write the token or the account id.
- How it is read, written before the first quote. On weekday closes from 06:00 to 20:00 UTC: the mean logged spread, less the mean spread of the candles of 2011 to 2023 at the M5 open in the same hour of day (`research/audit/cost_audit_v20.json`). Within 0.2 pip either way, the simulator's spread stands. Lower by a pip or more, it is a cost decision for the owner. Lower by less, it is reported; by itself it does not reverse the result on the question of V2.0.20, which needed the cost about halved. Higher by more than 0.2, results measured on the candles are optimistic by about that much. Fewer than 100 such quotes are not read. `scripts/log_quote_spreads.py --report` prints it.
- What it may change: nothing by itself. What a trade costs is changed only by the owner, by a spec version, in either direction (V2.0.1). A quote of 2026 may inform a cost and nothing else, as OANDA's published financing rates of 2025 and 2026 did (V2.0.4): no hypothesis, feature, model, threshold or selection.

Why: every verdict in this project rests on a spread that has not been checked against a quote. The best hourly models missed their cost by 0.16 to 0.36 pips, and the cost they paid was 2.39 to 2.65.

What it cannot show. It is the practice host. Whether the owner's live account is quoted the same is something only that account can show, and no agent contacts a live trading host. It also sets quotes of December 2026 and January 2027 beside candles of 2011 to 2023: it says what is quoted now, not what was quoted then. The candles' yearly median spread stayed between 1.2 and 1.5 pips over those years.

### V2.0.22 Client positioning as an input: the gate and its result (9 December 2026, 21:30 UTC) [probe built and run; closed]
The review behind V2.0.20 found that every input of every model is a transform of two price series (EUR_GBP is the ratio of the other two), the quoted spread and the clock. OANDA's position book, the share of its own clients who are long and short an instrument at a moment, is the one input within reach of the same API that is none of these. The hypothesis, which comes from outside the training run: the net positioning of OANDA's clients leans against the next day's move. The test the owner approved: a ridge model with and without it, on the same rows and refits, passing only if the rank correlation rises in each of the three periods and the signal clears the promotion rule.

The gate, written before anything was downloaded: the history has to reach back to the start of the first period of the screen, January 2011. The screen judges three periods (V1.5.6), and that rule is not moved to fit a source of data.

- `scripts/probe_position_book.py` asks the practice host whether a snapshot exists, at noon UTC on a few dozen days between 2005 and 2023, and writes the answers to `research/audit/position_book_history.json`. It reads only whether a snapshot exists and keeps nothing a snapshot holds. It asks for no time after 2023 and never for the latest snapshot; `OandaClient.get_position_book` refuses both.
- Result, 21:20 UTC, 31 requests: the first snapshot OANDA serves for EUR_USD is on 18 January 2017. One was found in the middle of every later year to 2023. The first period, 2011 to 2016, has no position book at all.
- The gate is not passed and the item is closed. No position book was downloaded, no model was trained and nothing about positioning was looked at, so nothing is counted.

Not to be read into this: a test on 2017 to 2023 alone. Two periods are not three, and passing two would not pass the screen.

### V2.0.23 One validation of four trained models that did not qualify (9 December 2026, 22:50 UTC) [run once]
Old rule (V1.5.2): a validation score is computed only for the best qualified candidate of a slice. New rule: once, and for these four only, the owner has the models of the December 2026 training run that were positive after costs on 2011-2023 traded on the validation window: tcn direction D 14,400 minutes, gru direction D 7,200, mlp move D 14,400 and gru move D 7,200, all features. None passed the promotion rule (best pooled t 0.68). Approved by the owner at 22:47 UTC, after being told the four were picked by their research results, that a pass would not make them tradeable, and that these years are spent for them.

- The bundle holds predictions, not weights. Each model is refit once in one more walk-forward step: rows resolved by 31 December 2023, its setting chosen on the last twelve months of that as in every step, predicting 1 January 2024 to the end of the last complete month. Its definition is otherwise unchanged. The refit ran on this computer's processor; the networks were trained on a graphics card, so their numbers differ a little.
- The strategy is the engine's own for a model: the signal at one typical size (k 10), its hold, the wide stop of `STOPS_BY_HOLD` at 3:1. `ValidationScorer` runs it with the same simulator, costs, 0.25% risk per trade and trade floor, stores it and logs it. The four are counted among the validated candidates.
- Each refit's setting choice uses 2023 rows and is counted as a `model_selection` experiment.
- The code is `atlas/validation/model_check.py`, `scripts/validate_bundle_models.py`. It refuses to run once its result file exists. Its predictions are under `research/validation/model_predictions/`, never in research memory.

Why: the owner asked for a monthly return of these models on years they were not picked on. What it cannot show: whether they work. Four models chosen by their 2011-2023 results and then looked at once on 2024 on give a selected number; a positive one does not make any of them tradeable (V1.5.2), and nothing found here is run again with another stop, threshold or hold.

### V2.0.24 Direct barrier research (10 December 2026, 01:00 UTC) [built]
The owner, 10 December 2026, 00:40 UTC ("research methodology correction"): signals are to be judged as the trades they would be, with a stop, a target and a hold that are each set on their own, without the relationship test in front of them; costs are to be taken apart and shown; the minimum time a turn takes is to go. Qualification is not to be made easier. This section changes what is investigated and how it is reported. No gate, no cost, no fill rule, no period, no floor and no hurdle changes.

What was verified first, in the code as it stood:

- The relationship test of V2.0.16 gated every strategy: one was built only on a fixed-hold mid move that was positive after costs in every period with a pooled t of 2. Of the 1,771 hypotheses the engine tested from V2.0 to the stop of 9 December, one was screened.
- A promoted relationship became two variants, a wide stop at 3:1 and half that stop at 2:1, so a higher ratio always came with a larger stop and the two could not be told apart.
- A turn took at least six seconds once the catalog was done. The engine's own clock: 0.6 s of relationship tests and 4,513 s waiting for the language model in its last run. The simulator spent most of each run marking an open position to market, where it summed the financing of every rollover of the fold at every bar.

Old rule (V2.0.6 step 8, V2.0.16): a strategy is built only where a relationship test justifies one, as the two variants above. New rule: beside the engine, a second path judges a signal directly as trades (`atlas/research_engine/barriers.py`, `scripts/barrier_research.py`). The relationship test is kept, unchanged, as a diagnostic; on this path it gates nothing and is not run unless asked for. The judge is still the screen of V1.5.6 with the count of V2.0.7, unchanged. Why: a mean move over a fixed time is not a necessary condition for a stop-and-target trade to pay. A stop and a target change the shape of what a trade earns, and that shape is what the owner's hypothesis is about: that larger ranges and asymmetric targets lower the cost relative to what a trade can make.

The exits.

- Values a variant may also take: stops of 50, 75, 100, 150 and 200 pips; reward-to-risk of 2.5, 4 and 5; holds of 4,320, 10,080 and 20,160 minutes; a stop of half the 14-bar average true range (`range_stop` 5). The search's own grids (V1.3.7, V2.0.16) and the samplers of the stopped loops are unchanged, so every earlier variant keeps its id and its exit. The execution tape kept after a test window goes from 16 to 20 days; no order is decided in it, so no earlier result changes.
- 10,080 and 20,160 minutes are one and two calendar weeks: exactly 5 and 10 trading days. 4,320 minutes is 72 hours of clock time; across a weekend it is fewer than three trading days. A hold is clock time in the simulator, as it always was.
- A stop sized to the range keeps the clip of V1.5.14, 5 to 120 pips. On daily bars it binds at about 1.5 times the range; the fixed stops of 100 to 200 pips cover that ground.
- Each signal timeframe has a written plan (`barriers.PLANS`): for each hold, the stops a move of that length can reach, and at each stop every ratio from 1 to 5 whose target is at most 200 pips times the square root of the hold in days (about two and a half average daily ranges, grown with the square root of time). The stop never changes with the ratio. H1: holds of 1, 4, 8 and 24 hours. H4: 24 hours, 72 hours and 5 trading days. D: 24 hours, 72 hours, 5 and 10 trading days. Each plan adds stops of one or two ranges (half and one on daily bars) at one hold, at ratios of 1, 2 and 3. A plan is at most 60 variants, one idea of the screen.

What is measured for every variant, besides the screen's verdict, written before any was run:

- From the trades of the run the screen judged: how each ended (target, stop, time), the win rate, the hold, the maximum favourable and adverse excursion, and its result in pips and in multiples of its stop. Its cost, split into the half-spread at the entry, the half-spread at the exit, the slippage and the financing. The split is arithmetic on the simulator's own trades and tape. The exit half-spread is the exit bar's opening spread: exact for a time exit and a gap, an estimate for a fill inside a bar. Each trade is checked: its P&L must equal its price change times its units less its financing and fees, to the cent. A trade that fails is an implementation defect.
- The same entries and exits simulated at the mid price, with no spread, no slippage and no financing: the gross result of the trade, computed by `simulate`, with the stop and the target on the mid.
- The same at 1.5 times costs, in every period.
- Random entries: the signal's own orders moved to bars of the same period, year, weekday and hour, without replacement, keeping their sides, their number and the exit; ten seeds. A signal that is itself a time of day is its own match on the hour; its baseline is matched on the year alone. Reported: their net and gross R, and the signal's net R less theirs in standard deviations of the ten.
- A failure is named, in this order: an implementation defect; passed the screen; too few trades; no gross edge (gross R at the mid at or below zero, or its t under 2); a gross edge destroyed by costs (net R at or below zero); a net edge with an unacceptable drawdown (the drawdown gate failed and no period lost); a net edge with insufficient evidence (a period lost, the t below the hurdle, or a loss at 1.5x costs).

None of these measurements is an input to a signal. The excursions use the path after the entry and are diagnostics only.

Counting (V2.0.7). Every variant is screened by `screen_and_record` and counted there. For every variant, one `cost_attribution` experiment (the mid run and the 1.5x run) and one `baseline` experiment (its random entries) are recorded: two new kinds, so that neither is filed under a name that hides it. A choice of what to run next that is made on these results is an `allocation` experiment, recorded with the results it was made on. Nothing is reset, and nothing from 2024 on is read.

The pilot, written before it was run (`barriers.PILOT`): four entries on H4 bars, each with the whole H4 plan of 51 exits: momentum over one day (six bars, 20 pips), mean reversion from a five-day mean (30 bars, two standard deviations), a breakout of the five-day closing range (30 bars), and a liquidity sweep of a swing of three bars. 204 variants. What is done after it depends on what it shows and is recorded before it is run.

Speed. `MIN_SECONDS_PER_TURN` goes from 6 to 0: what is tried is limited by memory's refusal of repeated shapes and by the count, not by waiting. The simulator's financing charge for an open position finds the rollovers between the entry and the instant by bisection instead of reading all of them; the charge is the same to the tick (a test compares it with the reference kernel on random rollovers), and a variant on the three periods takes 0.17 s where it took 0.57 s.

Protected (V2.0.9): `research/barriers/`, where the measurements are written, and `research/screen/barriers/`, where a screen report with no pass is filed.

Not changed and not to be read into this: the engine's own two variants (`strategy_variants`, `STOPS_BY_HOLD`), which also define the exit of the `outcome` label of V2.0.18 and the strategy validated by V2.0.23; the engine is not restarted by this section. Results of this path are not written to research memory; they are in `research/barriers/` and in the screen log.

V1.5, applied 9 December 2026. Evaluator 1.5.0. Decided by the owner after the V1.4 run. The score formula, the discovery cost model at 0.25% risk per trade, the M1 check and the search space are unchanged. The V1.5 search writes `research/discovery/discovery_v15.sqlite`. Earlier ledgers are kept on disk and are refused on resume.

### V1.5.1 Trade floor by how often a model can trade
This replaces the evidence floor of V1.3.2 and V1.4.1. For every calendar year of a test window a candidate needs a minimum number of closed trades, counted by the year in which the order was decided:

- strategy timeframes M5 to H4: 10;
- strategy timeframe D: one trade for every seven daily bars on which the candidate's calendar rule allows a decision in that year, rounded to the nearest whole number and at least 1. A daily month model has about 21 such bars, so 3 trades in its month. A daily weekday model has about 52 a year, so 7. [V2.0.3: and never more than 10. A daily model that may trade all year needs 10, not about 39.]

A year in which the rule allows no decision has no requirement. A candidate with no closed trade in a fold, or below the minimum in any year, has no score. Its reason is `trade_count:<fold>` or `trades_per_year:<year>`. The rule of 21 closed trades per fold is withdrawn.

Old rule: 21 per fold and 10 in every test year, on every timeframe. New rule: above. Why: a daily model is not meant to trade most days, and ten trades in a month of about 21 daily bars forced it to. The minimum for the faster timeframes is not raised with speed. A floor that grows with the number of bars forces a fast model to trade without a signal, and each forced trade pays the spread. Ten a year is seventy trades over the test years on any timeframe. Consequence: a daily month model can be scored on about 21 trades in all. Its score and its validation score are that much noisier, and reports show the trade counts beside them.

### V1.5.2 Validation score on 2024 to 2026
This replaces "validation is calendar 2024, once; the holdout is 2025 onward, locked" in sections 4 and 13.

- The validation window runs from 1 January 2024 to the end of the last complete calendar month in the snapshot.
- A validation score is the score of V1.3.1, computed by the same simulator with the same cost model, eligible-month rule and trade floor, on the validation window as one continuous run from 10,000 USD.
- It is computed only for the best qualified candidate of each slice, by a process separate from the search. The search never opens a candle file from 2024 on. No validation number is ever used to rank, seed, adopt or select a candidate in the search.
- A candidate is validated once and the result is stored. Every opening of a 2024-or-later file and every candidate validated is appended to `research/validation/access_log.jsonl`. Reports state how many candidates have been validated.
- Result: `PASSED` when the validation score is positive, the trade floor is met in the validation years and the M1 check leaves nothing unresolved. `NOT_ENOUGH_TRADES` when the floor is not met. `FAILED` otherwise. A candidate that has not passed is shown with its result and is never allowed to trade.

Consequence, accepted by the owner: no untouched historical data remains. The validation score of a candidate is a clean number when it is first computed. Choosing among validated candidates by that number makes it a selected number in turn, which is why the count of validated candidates is reported. After this the only clean test is forward trading on the practice account.

Old rule: 2024 opened once for a frozen shortlist, 2025 onward opened once after that. New rule: above. Why: the owner wants every reported score to stand beside a number from years the search did not pick on.

Recorded at the first opening, 9 December 2026, 05:31 UTC: the snapshot's newest bar is in December 2026, so the window is 1 January 2024 to 30 November 2026, 35 months. A month model has three eligible months in it, and December has two. The command is `atlas report refresh`; the code is `atlas/validation/scoring.py`.

### V1.5.3 Risk per trade and the account figure (account figure withdrawn 9 December 2026, 05:39 UTC)
Withdrawn by the owner the same day it was written: no account is simulated, sized or reported. What remains of this section is the date rule and the pass rule for forward trading: on each UTC date the higher discovery score of that month's model and that weekday's model takes the date (then the lower drawdown, then the id), and only a `PASSED` model may trade. Risk per trade and the 15% stop for the practice script are not set by this section any more; they are to be written when that script is specified, before it is relied on. Old rule: the text below. New rule: this paragraph. Why: the owner wants the best model of each month and weekday with its validation result and considers a simulated account unnecessary overhead. What is lost: no figure shows how the models do together, and nothing sizes risk against a drawdown. The first and only account figures are recorded in `docs/DECISIONS.md`. The code stays in `atlas/validation/account.py` and is not run.

The withdrawn text:

Scores and qualification stay at 0.25% risk per trade and the 8% drawdown gate, so that they remain comparable. The account is sized separately.

- The account figure is one simulation of the selected candidates run as the script would run them. On each UTC date the eligible candidates are the month model of that month and the weekday model of that weekday. The one with the higher discovery score makes that date's decisions. One position at a time.
- Risk per trade for the account is the largest value, in steps of 0.01% and at most 2%, at which the account's maximum drawdown over 2017-2023, simulated as one continuous run, is at most 10%.
- The account simulation and the script stop opening trades, and close an open one, when equity is 15% below its high. This is the simulator's existing entry halt set to 15%.
- The account figure is reported for 2017-2023, the years the candidates were picked on, and for the validation window with the same candidates and the same risk. In the validation figure every slice's best qualified candidate takes part whether or not it passed validation, because filtering by validation and then measuring on the same years would be circular.
- For forward trading only `PASSED` candidates are eligible. On a date where neither eligible candidate has passed, there is no trade.
- Equal scores are settled by the lower discovery drawdown, then the candidate id.

In practice a month model outscores every weekday model, because its score is per month it trades and theirs is per calendar month. While every month has a qualified model the weekday models take no date in the account figure. In forward trading they take the dates of months whose model has not passed.

Old rule: 0.25% risk per trade, an 8% drawdown gate per candidate, and no account-level figure. New rule: above. Why: the owner accepts a fall of up to 15% from the high and wants one number for what the account would have done. The 10% target leaves room because the worst fall ahead is usually deeper than the worst one behind. Raising risk multiplies a lucky result exactly as it multiplies a real one; only the validation figure says which it is.

### V1.5.4 Orders
Old rule (sections 1, 12 and 13 J): no order placement. New rule: a script that places orders on the OANDA practice host may be written. It refuses any other host, sends nothing without an explicit flag, and is not run until the owner says so. Live accounts remain forbidden. Why: the owner's stated end state is a script that polls completed candles every five minutes and takes the selected model's trade on the practice account.

### V1.5.5 Unattended operation
The search may run without a time limit. A separate process keeps the validation scores and the shortlist checks current and writes them for the report page. The search does not read what that process writes.

- Validation: the process looks at the ledger every 20 seconds and validates a candidate as soon as it is the best qualified candidate of its slice. A candidate that led for less than one look is not validated.
- Shortlist checks: every 60 minutes. Until its checks have run, a new leader is shown with its validation result and its checks marked pending.

Old rule (first written 9 December 2026, 05:00 UTC): all three refreshed once an hour. New rule (05:37 UTC): above. Why: the owner wants the validation score of a new best model at once, not up to an hour later. Consequence: every model that leads its slice for 20 seconds is validated, so many more candidates are tested on 2024-2026 than once an hour would test. Each extra one makes a pass mean less (V1.5.2). The count is on the page.

### V1.5.6 Idea screen (9 December 2026, 06:00 UTC)
The continuous search of V1.3.7 is stopped. Its ledger is kept and can be resumed only by an owner decision. In its place a new hypothesis is judged by a screen before any compute is spent tuning it.

- An idea is a list of at most 60 variants, written in `atlas/local_research/screen.py` together with the reason it might work, before it is run. A variant is an ordinary candidate (family, timeframe, parameters, stop, reward-to-risk, hold, direction). It trades on all days of the year; it may be limited to one trading session. Month and weekday slices are not used.
- Every variant is simulated by `atlas.execution.simulate` under the discovery cost model on three periods that share no month: 2011-2016, 2017-2020 and 2021-2023, each from 10,000 USD. Only pre-2024 candles are read.
- A variant passes when all of these hold: (1) its eligible-month geometric return is positive in each of the three periods; (2) it clears the gates of V1.3.3 on those periods (8% drawdown, the trade floor, the M1 check); (3) its monthly t, the mean of its monthly returns over all three periods divided by their standard error, is at least the luck hurdle sqrt(2 ln N), where N is the number of distinct variants screened so far in all ideas, this one included (`research/screen/screen_log.jsonl`) [V2.0.7: N also counts every recorded preliminary experiment, and a variant judged again under a new cost model]; (4) its return is positive in each period at 1.5x costs.
- A variant that passes may be given a validation score once (V1.5.2) with `atlas report validate-screen`. The screen never reads a validation result.
- One signal exists only for the screen: `clock`, the same side on every bar that closes in a given UTC hour. The continuous search does not propose it and its ledger identity is unchanged.
- `atlas report persistence` reads a discovery ledger and reports whether the early winners among its untuned trials stayed ahead later.

Old rule: propose thousands of variations per slice, keep the highest scorer, validate it. New rule: above. Why: on the 40,131 untuned trials of the V1.5 ledger with enough trades, the 1% with the best result per trade in 2017-2020 (+0.26R before costs for month models, +0.21R for weekday models) earned -0.07R and -0.05R before costs in 2021-2023, the same as the middle 80% (-0.04R). The early winners did not stay ahead, so the space holds no edge that selection could find, and 32 of the 39 slice leaders validated on 2024-2026 failed. A month model has 7 months of evidence and was chosen from thousands; a screen variant has 156 months and is chosen from a few dozen. The screen can also say no in minutes.

### V1.5.7 Autonomous idea loop (9 December 2026, 06:30 UTC)
[V2.0.14: this loop is stopped. It is kept as the baseline proposer until the research engine of V2.0.6 to V2.0.9 replaces it. V2.0.2: it runs on EUR_USD alone. V2.0.10: the model is not asked for a number of trades a month.]

The owner wants ideas produced and judged without supervision. `atlas research auto` runs a loop that takes the next idea, screens it by V1.5.6 and goes on, until `research/screen/STOP` exists.

- Sources, in this order: (1) the written ideas in `atlas/local_research/screen.py` and `autoscreen.py`; (2) a language model running on this computer through Ollama (`qwen3.5:9b` unless another is named), which is shown the building blocks, their bounds and the name and best t of recent ideas, and replies with one idea; (3) a seeded sampler, which takes a turn when the model is unreachable or has given nothing usable twice in a row.
- Each request to the model names a focus, taken in rotation from a fixed list: each directional building block in turn, then each filter, a single weekday, a single UTC hour, the H4 and D timeframes, and wide stops with long holds. The model is also shown the three ideas with the highest t so far. Added 9 December 2026, 06:30 UTC. Old rule: the model chose freely. Why: in its first 66 ideas it joined the hours filter to a standard indicator almost every time, used the month-end filter twice and the previous-day break never, and only 2 of the 66 had a variant with a positive t.
- Every fourth turn belongs to the program, not the model. The three ideas with the highest t so far take turns (an idea and its refinements count as one), and up to eight variants one step from that idea's best variant are screened: one parameter, the stop, the reward-to-risk, the hold or a calendar hour moved one step, or one side dropped. A two-valued switch is never flipped, since that is the opposite trade. An idea is refined only while that keeps paying: when no neighbour of its best variant does better, its neighbours run out, it is dropped from refinement, and the next closest idea (of the ten closest, with a positive t) takes its place. When no idea has anything left the turn goes to the model. One turn in eight is a seeded random sample of the building blocks, whatever the model is doing (added 06:50 UTC, at the owner's request for exploration). Added 9 December 2026, 06:40 UTC. Why: asked to refine, the model returned to its usual London moving-average ideas in all seven requests. A real effect should hold one step away; a lucky one scatters. A refinement uses results from 2011-2023 only, and every refined variant counts toward N like any other.
- The 1.5x cost tapes of the pass rule are section 6's widened quotes (each bar's spread 1.5 times its open spread, the same extra on open, high, low and close), built on the prepared integer tapes. That is identical to the frame transform whenever a bar's extra is a whole number of price ticks, which holds on all 1,048,620 EUR_USD M5 bars from 2010 to 2023; where it does not hold, the frame transform is used. Nothing is rounded.
- The model fills in a form and nothing else. Its reply is read as data. A variant is rebuilt through `make_candidate`, so families, parameter names, timeframe and direction must be exact and every bound is enforced; a number is rounded, held inside its bounds, or moved to the nearest value of the stop, reward-to-risk and hold grids. A reply that is not the form, or that contains anything resembling code, a network address, a credential or a reference to the closed years, is dropped whole. The model cannot run code, change a rule, read a candle or a result from 2024 on, or reach an order. It is addressed on 127.0.0.1 only.
- A proposed idea has at most 8 variants. A written idea has at most 60.
- Building blocks added for the screen only (the continuous search and its ledger identity are unchanged): `prev_day_break` (a close beyond the previous trading day's bid high or low, traded with it or against it); `session_range_break` (a close beyond the bid high or low of a window of UTC hours, on later bars of the same day); and two filters, `hours` (a window of UTC hours) and `turn_of_month` (the last and first weekdays of a calendar month, from the calendar alone). A filter has no direction: joined to one directional family it lets that family's signal through while it is on. Alone, or with another filter, it gives no orders. All are built from completed bars of the strategy timeframe. None reads M1, and none classifies a market regime.
- A variant may be limited to one trading session, one weekday or one UTC hour; each of those is still judged on all 156 months. Month slices are not allowed. This replaces the sentence "Month and weekday slices are not used" in V1.5.6. Why: a fixed weekday or hour is a legitimate hypothesis and loses no evidence; a month slice leaves 13 months, too few to judge.
- The pass rule of V1.5.6 is unchanged. Every variant from every source counts toward N. The hurdle is t 3.72 at 1,000 variants and 4.29 at 10,000, so the longer the loop runs, the stronger a result has to be.
- A separate process, `atlas report validate-screen --watch`, gives each variant that passes its validation score once (V1.5.2). It loads the validation tapes only when a variant has passed. The loop does not import it and does not read what it writes.
- `scripts/overnight_watchdog.ps1` restarts either process if it dies. Stop files: `research/screen/STOP`, `STOP_VALIDATE`, `STOP_WATCHDOG`.

Old rule (V1.5.6): an idea is written by hand before it is run. New rule: above. Why: the owner asked for an unattended system. What does not change: a passing variant must hold in three separate periods, beat the luck hurdle for everything tried, survive 1.5x costs, and is only then checked once on years never used to pick. Most ideas are expected to fail, and that is the screen working.

### V1.5.8 Objective and three pairs (owner, 9 December 2026, 06:57 UTC)
The owner's objective is a book of strategies earning 3% a month or more, net of spread, 0.1 pip slippage and financing, with a worst fall of 15% or less, that holds on years it was not built on. It is a target, not a gate. If it cannot be reached honestly the highest number that can is reported, with what limits it.

Return per month = trades per month x average result per trade in R (the amount risked) x risk per trade. The work is budgeted in R per month.

[V2.0.2 withdraws the rest of this section: EUR_USD is again the only pair that is simulated. GBP_USD and EUR_GBP are support pairs. The objective in the paragraphs above stands.]

Old rule (sections 1 and 5, V1.2): EUR_USD is the only pair researched and executed; GBP_USD and EUR_GBP are read as signals only; M1 is read for EUR_USD stops only. New rule: the idea screen may research and simulate execution on GBP_USD and EUR_GBP as well, on the candles already in the snapshot. Their saved M1 files may be read for stop verification only. Nothing is downloaded. A variant carries its pair, and its id records it. Profit is in US dollars; EUR_GBP profit is in pounds and is converted at GBP_USD, and until that conversion is in the simulator and tested no EUR_GBP result is reported. Every variant on every pair counts toward N of V1.5.6. An idea that passes on one pair is screened on the others unchanged. Why: the owner authorises it; 3% needs several independent edges, and one pair has not supplied them.

### V1.5.9 The book, its risk and its halt (owner, 9 December 2026, 06:57 UTC)
This replaces the account figure of V1.5.3, which the owner withdrew at 05:39 UTC and now asks for again in this form.

- Members. Variants that passed the screen of V1.5.6, and no others. They are admitted in order of R per month. A variant whose monthly returns correlate above 0.6 with the book so far is left out.
- Simulation. Each member is run by `atlas.execution.simulate` on its own pair's M5 tape under the discovery cost model, one position per member, every member at the same risk per trade, over 2011-2023 as one continuous period. A member sizes each trade from 10,000 USD plus its own closed profit and loss. Book equity is 10,000 USD plus the sum of the members' marked profit and loss.
- Open-risk cap. At most four positions are open at once, so open risk is at most four times the risk per trade. An order that would be the fifth is not taken. Earlier decisions come first; at the same instant, the member admitted earlier.
- Risk. The largest risk per trade, in steps of 0.05% and at most 2%, at which the book's worst fall over 2011-2023 is at most 12%.
- Halt. Once book equity is 15% below its high no new order is taken. Open positions run to their own exits.
- Reported: return per month at 0.25% risk and at the sized risk, worst fall, worst month, and each member's share.
- Validation. A book, meaning one membership at one risk, is run once on the validation window of V1.5.2 by the separate validation process. That number, not the 2011-2023 number, is what the book is said to do.
- An empty book earns nothing and is reported as empty. The page may also show what the closest ideas would do if they were run together, marked as not a book: none of them has passed, and they were picked on the years the figure is computed on.

Old rule: 0.25% risk per trade, one model at a time, no book. New rule: above. Why: the owner accepts a fall of up to 15% and wants one number for the whole. The 12% target leaves room under 15% because the worst fall ahead is usually deeper than the worst one behind. Raising risk multiplies a lucky result exactly as it multiplies a real one.

### V1.5.10 Measures stored for every screened variant
Trades per month: closed trades over the months of the three periods. R per trade: the sum of the monthly returns divided by the trades and by the risk per trade; it ignores compounding, which at 0.25% risk is small. R per month: the two multiplied. Correlation with the book: the correlation of its monthly returns with the current book's. A variant with too few trades to be judged has none of these.

### V1.5.11 Prediction model (owner, 9 December 2026, 06:57 UTC; built 07:25 UTC)
[V2.0.11: this model is legacy. Its rules for labels, walk-forward training and purging carry over to the machine learning engine; its fixed labels, features and thresholds do not bind that engine. V2.0.2: it is built for EUR_USD only.]

A model trained on this computer's graphics card may supply signals. It is judged by the screen of V1.5.6 like any other idea.

- Features come from completed bars only: the signal timeframe's own bars, the H4 and D bars that had closed by the decision, and the same for the other dollar pair and EUR_GBP. No M1. No label for a market regime is made or used.
- Label: the result, in multiples of the stop, of buying and of selling at the decision under one fixed stop, target and hold, by the simulator's own fill rules (`atlas.atlas_core.labels.template_outcomes`). The model predicts the buy result minus the sell result. An order from the model carries that same stop, target and hold.
- Training is walk-forward, so that every month the screen judges is a month the model had not trained on: trained on 2005-2010 to predict 2011-2016; on 2005-2016 to predict 2017-2020; on 2005-2020 to predict 2021-2023. A label that was not resolved by the end of its training window is purged. Nothing from 2024 on is read.
- Settings are fixed in advance. The number of trees is chosen by early stopping on the last twelve months of each training window, which lie before the months predicted.
- A signal is given where the prediction is at least a threshold away from zero. The thresholds are a short list written before the run. Every (pair, timeframe, label, threshold) is a variant and counts toward N.
- Reported with the screen result: for each predicted period, the correlation between the prediction and what happened. Near zero means the model found nothing.
- Added 9 December 2026, 07:28 UTC, after the first two labels (30 pip stop held four hours; 45 pip stop held eight hours) were screened: their trades made +0.2 to +1.7 pips each before costs and paid 2.4 to 4.2 pips in costs. Two labels with a longer hold are added to see whether the gain per trade grows with the hold while the cost does not: a 90 pip stop held one day, and a 120 pip stop held two days, both with a target equal to the stop. For these the threshold is in units of the prediction's own typical size (its standard deviation on the twelve stopping months of each training window, which lie before the months predicted): 1.0, 1.5, 2.0, 2.5 and 3.0. Why a different threshold: a longer label's predictions are smaller in R, and a fixed threshold in R left the first labels with no trades at most levels. These variants count toward N like any other.
- If a model variant passes, its run on 2024 onward needs a model trained on 2005-2023 and features from 2024 on, made by the validation process. That step is built only when a variant passes.

Old rule (the owner's prompt of 06:57 UTC): train on years up to 2016, choose settings on 2017-2020, test once on 2021-2023. New rule: the walk-forward above. Why: the screen requires money in each of 2011-2016, 2017-2020 and 2021-2023. A model trained on all of 2011-2016 would be judged there on months it had already seen, would look best exactly there, and the screen's t would be inflated by it. Walk-forward keeps the owner's intent, a result on years the model was not built on, in all three periods.

### V1.5.12 Price-structure building blocks (owner, 9 December 2026, 07:03 UTC)
The owner asked for swing highs and lows, liquidity sweeps, fair value gaps, order blocks and retests of those zones. Four building blocks are added for the screen only, in `atlas/local_research/structure.py`. All read completed bid bars of the strategy timeframe and decide at a bar from that bar and earlier ones. None reads M1 and none classifies a market regime.

- A swing high is a bar whose high is above the highs of the `width` bars before it and not below the highs of the `width` bars after it. It is known, and first used, `width` bars later. A swing low is the mirror image.
- `swing_break` (break of structure): the close crosses beyond the last confirmed swing high or low. `follow` 1 trades with the break, 0 against it.
- `liquidity_sweep`: a bar trades beyond the last confirmed swing high and closes back below it, a sell; or beyond the last swing low and closes back above it, a buy.
- `fvg` (fair value gap): three bars in which the third does not overlap the first, by at least `min_gap_pips`. `retest` 0 trades with the gap on the bar that completes it. `retest` 1 trades with the gap the first time a later bar comes back into it, within `max_age` bars.
- `order_block`: when the close breaks the last confirmed swing high, the last down candle before that bar becomes a buy zone, from its low to its high. The first later bar that trades back into the zone, within `max_age` bars, is a buy. Sell zones are the mirror image.
- A zone (a gap or a block) is used once, can only be entered on a bar after the one that made it, is dropped when a bar closes through it, and only the latest zone of each side is kept.

They can be joined to the `hours` and `turn_of_month` filters and to other families like any block. The language model is told what each one does, and each takes its turn as the focus of a request. They pass or fail by V1.5.6 like everything else; that these patterns are widely taught is not evidence that they pay.

### V1.5.13 Cost and information building blocks (owner's prompt of 06:57 UTC; built 9 December 2026, 07:15 UTC)
Added for the screen only. All read completed bars of the strategy timeframe; none reads M1 and none classifies a market regime.

Filters (no direction of their own; joined to one directional block they let its signal through while on):
- `tight_spread`: on when the signal bar's quoted spread at its close is at most `max_tenths` tenths of a pip.
- `no_rollover`: off from 21:00 to 23:00 UTC, widened by `margin` hours on each side; on otherwise.
- `nth_weekday`: on during the `nth` occurrence of a weekday in its calendar month, for example the first Friday. With `clock` it gives a fixed scheduled time that is known from the calendar alone.
- `turn_of_quarter`: the last and first weekdays of a calendar quarter, as `turn_of_month` does for a month.

Directional:
- `partner_move`: the other dollar pair (GBP_USD for EUR_USD, EUR_USD for GBP_USD) has moved more than `threshold_pips` over `lookback` bars. `follow` 1 trades this pair the same way, 0 the other way.
- `prev_week_break`: a close beyond the previous trading week's bid high or low. `follow` as elsewhere.
- `weekend_gap`: the first bar of a trading week opens at least `min_gap_pips` away from the last close of the week before. `follow` 1 trades with the gap, 0 toward closing it.

### V1.5.14 Stops sized to the recent range (built 9 December 2026, 07:15 UTC)
A variant may set `range_stop` to 10, 15, 20 or 30. Its stop distance is then that many tenths of the average true range of the last 14 completed bars of its timeframe at the signal bar, not less than 5 pips and not more than 120, and its target is the reward-to-risk multiple of that stop. 0, the default, is the fixed stop in pips. This sizes an order; it does not sort the market into states. With a range stop the fixed stop is not used and is recorded as 30 so that one variant has one id. Old rule: stops come from a grid of fixed pips. New rule: either. Why: a fixed stop is too tight on a busy day and too wide on a quiet one, and a tight stop is where costs bite hardest.

### V1.5.15 The loop on two pairs, and R per month (built 9 December 2026, 07:15 UTC)
[V2.0.2: the loop runs on EUR_USD alone and nothing is carried to another pair. V2.0.10: the model is not asked for fifteen trades a month, and the scoreboard's "frequent" column is a description, not a target.]

- The loop takes EUR_USD and GBP_USD in turn, one idea each. A variant that passes on one pair is at once run on the other unchanged. Refinement stays within a pair.
- Signal timeframes in the loop are M15, M30, H1, H4 and D. M5 signals are left out. Old rule: M5 to D. Why: both pairs have to be held in memory, and M5 was the worst timeframe of the stopped search after costs (-0.165R a trade against -0.125R to -0.140R on the others). Orders are still filled on the M5 tape.
- Refinement alternates between the ideas with the highest t and the ideas with the highest R per month. The model is shown both figures for what was tried and is asked for ideas that trade fifteen times a month or more, with stops of 20 pips or more.
- A scoreboard is kept of every building block: how many of its judged variants trade fifteen times a month or more, how many of those make money per trade, and its best R per month. It is shown on the page.
- EUR_GBP is still not simulated (V1.5.8).

V1.4, applied 9 December 2026. Evaluator 1.4.0. Two changes to V1.3, both requested by the owner. The score formula, the cost model, the other gates and the M1 check are unchanged. The V1.4 search writes `research/discovery/discovery_v14.sqlite`. The V1.3 ledger is kept on disk and is refused on resume.

### V1.4.1 Ten closed trades in every test year
The evidence floor of V1.3.2 has a second part. A candidate needs at least 21 closed trades in every applicable fold, and at least 10 closed trades in every calendar year of every fold's test window, 2017 to 2023. A trade belongs to the year in which its order was decided. A candidate below either part has no score, is not ranked, is not listed and is never a seed. Its reason is `trade_count:<fold>` or `trades_per_year:<year>`. For a month book the ten trades of a year all fall in its month.

Old rule: 21 closed trades per fold. A three-year fold passed with seven trades a year, and any fold passed with all of its trades in one year. New rule: above. Why: a book that trades fewer than ten times a year is too infrequent to judge, and one year can carry its whole result.

### V1.4.2 Combined families
A candidate's family is one of the 11 single families or two different ones joined by "+", written in alphabetical order, for example `breakout+rsi`. There are 55 pairs. A combined family trades only when both signals point the same way on the same completed bar of the strategy timeframe. Its parameters are the parameters of both parts, each inside its own declared bounds. Everything else is as for a single family: one calendar slice at a time, the same stop, reward-to-risk, hold and direction grids, six coverage candidates per (slice, timeframe, family), one-knob refinement, the lineage rule of V1.3.6 with the pair as the family, the same score and the same gates.

Two families that fire on opposite conditions rarely agree. Such a pair has few trades, falls below the evidence floor, and is stored without a score.

Old rule: one family per candidate. New rule: above. Why: to test whether one signal confirmed by another does better than either alone. Cost: the number of hypotheses per slice rises about sixfold, and the best result that luck alone produces rises with it (V1.3.10). Every report states that number.

V1.3, applied 9 December 2026. Evaluator 1.3.0. It changes how discovery is scored, gated and searched. It does not change how a trade is filled or what it costs. Ledgers written by evaluator 1.1.0 are kept on disk, are never read for seeds, and are refused on resume.

### V1.3.1 The discovery score
There is one discovery score, id `eligible_month_geometric_v1`. The search, the ledger, the report page, the selector and `assess_folds` all read this number and no other.

- Each fold's test window is simulated on its own by `atlas.execution.simulate`, from 10,000 USD, on EUR_USD M5 OANDA bid/ask candles, with the quoted spread, 0.1 pip adverse slippage on every fill, the financing proxy [V2.0.4: the dated financing schedule in place of the proxy], and 0.25% risk per trade. This is the discovery cost model. Its hash is stored in the ledger and in every best-so-far record. A result produced under any other cost setting cannot enter that ledger.
- A calendar month (UTC) of a test window is eligible for a candidate when its calendar rule allows an entry decision in that month. A month restriction makes only that month eligible: a January book has January 2017 to January 2023, seven months. A weekday, hour or session restriction, or no restriction, makes every month eligible: 84 months. Eligibility comes from the rule, never from where the book happened to trade.
- The return of an eligible month is the marked equity at the start of the next eligible month (for the last one, at the end of the fold's tape) divided by the marked equity at the start of the month, minus 1. An eligible month therefore includes the exit of a position opened on its last day. A month the book is forbidden to trade is never scored. A month it may trade and does not is 0%.
- Score = exp(mean(ln(1 + r))) - 1 over the eligible months of all applicable folds together. A fold's own value is the same formula over that fold's months.
- 0.01 means the book compounded at 1% per eligible month over the 2017-2023 test windows, net of spread, slippage and financing. For a month book that is 1% in each of its seven months, not 1% in every calendar month. It is a discovery statistic. It is not a realized return and not a forecast.
- The research target is a qualified candidate with a score of at least 0.01. 0.01 is a target. It is not a gate.

Old rule (section 6): rank = median fold geometric monthly return minus 0.5 times fold dispersion, on every calendar month including inactive ones. The code also carried a second number, `slice_monthly`, which the page and the seed picker climbed while qualification read the first. New rule: the single score above. Why: two numbers were live at once; inactive months scored as 0% hid a month book inside eleven flat months; and the rank was not a monthly return, so 0.01 meant nothing.

### V1.3.2 Evidence floor
A candidate with fewer than 21 closed trades in any applicable fold has no score. Its status is `INSUFFICIENT_EVIDENCE`. It is stored with its raw fold metrics, it is not ranked, it is not shown in a best-of table, and it is never a search seed. Evaluation stops at the first fold that is below the floor.

Old rule: such a book was scored, usually as 0.0, and could rank above every losing book. New rule: no score. Why: 0.0 from a book that did not trade is an absence of evidence, not a flat strategy.

### V1.3.3 Qualification gates
The thresholds are unchanged. A candidate is `QUALIFIED` when all of these hold:

1. The eligible-month geometric return of every applicable fold is positive.
2. Maximum drawdown is at most 8% in every fold (V1.3.4).
3. Every fold has at least 21 closed trades. [V1.4.1 adds: and every test year has at least 10.]
4. Orders were decided in at least three distinct years.
5. The EUR_USD M1 stop check ran and left no unresolved disagreement (V1.3.5).

What changed is how two inputs are measured. Gate 1 used the full-calendar geometric return; it now uses eligible months. Gate 4 counted the years in which trades closed; it now counts the years in which orders were decided, because section 7 defines calendar eligibility on the decision. A candidate for which the M1 check did not run is not qualified.

Section 6's cost stress stays as written: positive net return in every fold at 1.5x costs is the pass criterion and 2x is reported. It is run by `atlas report candidate` and `atlas report shortlist` on candidates that passed the gates, and a candidate must pass it before it is frozen for the 2024 validation. The continuous search does not run it on every trial.

### V1.3.4 Drawdown
Discovery simulates the whole path. The 8% limit does not stop entries and does not liquidate (`SimConfig.max_drawdown = 1`, entry policy `full_path`). Maximum drawdown is measured on the marked equity of that whole path and recorded for every fold. A fold above 8% makes the candidate unqualified with reason `drawdown:<fold>`. Its score is still the score of its whole path.

Old rule (section 5): stop new entries and liquidate at 8%, and score the halted book. New rule: record the drawdown, gate on it, never halt. Why: a halted book stops at about -8% and is then flat, which over a two-year window reads as about -0.3% a month whatever the strategy does. That number was the halt, not the strategy. A qualified candidate stays inside 8% on every fold, so with the halt switched on its discovery path is the same; `atlas report candidate` re-simulates it with the halt on and says whether it is.

### V1.3.5 M1 stop check
The check reads the stop price the simulator stored on the position (`Trade.stop_price`: the entry fill, slippage included, plus or minus the stop distance, in exact price ticks). It does not rebuild a stop. Long stops are compared with EUR_USD M1 bid lows and short stops with M1 ask highs, as V1.2 requires. A touch at exactly the stop price counts.

M1 bars examined for one trade, by M1 open time t:

- stop, gap stop and target exits happen inside the exit bar: entry time <= t < close of the exit bar;
- time exits and liquidations fill at the open of the exit bar, when the position ceases to exist: entry time <= t < exit time.

Outcomes, all counted and stored:

- confirmed stop: the simulator booked a stop and M1 touches the stop price;
- confirmed clear: the simulator booked no stop and M1 never touches it;
- unconfirmed stop: the simulator booked a stop that M1 does not show. The loss is already in the P&L. Counted, reported, not disqualifying;
- missed stop: the simulator booked a target or time exit while M1 shows the stop price was touched in the window. The booked result is too good. Unresolved;
- unverified: a target or time exit whose window holds no M1 bar. Unresolved.

Gate 5 fails when missed stops plus unverified exits is above zero. The candidate keeps its score and is unqualified with reason `m1_stop_unresolved:<count>`.

Old rule: the stop was rebuilt as entry price plus or minus the distance, and the window ran from the entry to the exit bar's open and its first minute only. New rule: above. Why: a stop touched in minutes two to five of the exit bar was reported as a disagreement, and a dip inside the bar after a time exit was reported as a missed stop. 243 of the first 273 V1.2 trials were disqualified this way. On the saved data the native M5 bid low and ask high equal the M1 aggregate on all 595,191 bars from 2016 to 2023, so none of those was a real disagreement.

### V1.3.6 Best-so-far records and seeds
The ledger keeps a best-so-far record per calendar slice (twelve months, five weekdays) and per lineage, each in two forms: any scored candidate, and qualified candidates only. A lineage is (slice, timeframe, family). A record moves only when a later trial scores strictly higher under the same objective and the same cost model. Every move is appended to a history table.

The only parents the search may mutate are lineage incumbents. A child is adopted only when its score beats the incumbent of its own lineage, on the same slice and the same cost model. A trial with no score, an empty book, or a row from an older objective can never be a seed.

### V1.3.7 Search policy
One calendar slice at a time: the twelve months, then the five weekdays. The all-hours general board is not searched in this version. [V1.4.2 adds pairs of families to the families below.]

- Timeframes: M5 first, then M15, M30, H1, H4 and D. The candidate id records the timeframe. M1 is refused.
- Execution tape: signals are formed on completed native bars of the strategy timeframe. Orders of every timeframe are filled and managed on the EUR_USD M5 tape, at the first M5 open at or after the signal bar's close. This is the V1.2 form of section 5's "M1 execution even for higher timeframe signals", since V1.2 removed M1 execution.
- Searched per candidate: the family's signal parameters within their declared bounds; stop of 5, 8, 10, 15, 20, 30, 45, 60, 90 or 120 pips; reward-to-risk of 1.0, 1.5, 2.0 or 3.0; hold of 30, 60, 120, 240, 480, 960, 1440, 2880 or 5760 minutes, never shorter than one bar; direction both, long only or short only (direction is a search dimension in section 7).
- Coverage: six seeded candidates for every (slice, timeframe, family), so every family is tried with several exits instead of one 10/15 pip, four hour shape.
- Refinement: for the best lineages of a slice, every one-knob neighbour of the incumbent is simulated. Each signal parameter moves a small and a large step both ways; the stop, the reward-to-risk and the hold move one grid place both ways; the direction takes its other values. The incumbent moves only by the adoption rule of V1.3.6.
- Exploration: seeded random candidates when the best lineages of a slice have no untried neighbour.
- Order: M5 coverage, three rounds of M5 refinement, coverage of the other timeframes, then refinement and exploration on all of them.

Old rule: random sampling with one fixed exit per family, then one random knob of a seed chosen by the retired numbers. New rule: above. Why: a loss never changed the next trial, and stop, target and hold were hardly searched.

### V1.3.8 Labels
An ML label is the outcome of one execution template: stop, target and hold. It is computed with the simulator's own fill and exit rules. The orders a model sends must carry the same stop, target and hold; they are checked against the label definition before they are simulated and a difference is an error. A training row is kept only when it was decided and fully resolved at or before the fold's train end, using the time the outcome was actually resolved. A one hour hold that runs across a weekend ends after the weekend. One model is one candidate: it is trained once per fold and gets one score from the three test windows through `assess_folds`.

### V1.3.9 Ledgers and Colab
The local search writes `research/discovery/discovery_v13.sqlite` [V1.4: `discovery_v14.sqlite`]. A SQLite ledger on Google Drive is refused. Colab writes JSON results of its own and never opens the local ledger. The Colab snapshot has no M1, so the stop check cannot run there and no model is marked qualified on Colab. The launcher installs only the boosters in `requirements/colab.txt`, with Colab's own Torch, pandas, numba, pyarrow and numpy pinned to the versions already installed.

### V1.3.10 What a qualified candidate is
Qualification is a discovery result. A month slice has seven eligible months. With hundreds of scored hypotheses per slice, some pass every gate by luck. Each candidate report therefore states the number of scored hypotheses in its slice and the expected best monthly Sharpe ratio of that many books with no edge, sqrt(2 ln N) / sqrt(months), next to the candidate's own. A report also replays the candidate on 2011-2016, which the local search never scored. These two are reporting. They are not gates, and a new gate needs a new spec version. A qualified candidate is a shortlist entry for the one 2024 validation. It is not evidence of a profit.

V1.2, applied 8 December 2026:

- Minimum strategy timeframe is M5. Research timeframes are M5, M15, M30, H1, H4, and D1 (OANDA granularity D).
- M1 is not used for discovery, training, features, indicators, entries, general execution, cross-market analysis, or SMT.
- M1 is allowed only for EUR_USD stop-loss verification: long stops use M1 bid lows, short stops use M1 ask highs.
- Download M5 and higher for EUR_USD, GBP_USD, and EUR_GBP. Download M1 for EUR_USD only, and only after the higher timeframes. Do not download GBP_USD or EUR_GBP M1.
- The received V1.2 note was cut off at "Account for: Historical bid". No further V1.2 execution rule from that sentence is inferred.

Version 1.1 | Research-only | EUR_USD execution; EUR_USD, GBP_USD, EUR_GBP research | OANDA

## 1. Authority and objective
Implement a reproducible quantitative research platform with two independent discovery engines: local deterministic strategy search orchestrated by Ollama Qwen 9B, and cloud machine learning on Colab. Maximize sustainable geometric monthly net equity growth subject to risk and evidence constraints. No fixed return target, no market regime labels, no live order placement. A strategy may abstain; the platform must return NO_QUALIFIED_MODEL when evidence is inadequate. Never claim profitability from discovery scores. All defaults below are provisional engineering choices and must be versioned before research starts.

## 2. Repository and implementation contract
Use Python 3.11, NumPy, pandas or Polars, PyArrow, Numba, Optuna, PyTorch, pytest, requests, SQLite, Git. Pin tested dependencies separately for Windows CPU/CUDA and Colab; do not assume CUDA version compatibility. Suggested tree:
```
atlas/
  configs/ research/ data/ execution/ validation/ registry/
  atlas_core/          # immutable shared interfaces and evaluator
  local_research/      # strategy DSL, search, Ollama adapter
  ml_research/         # features, labels, models, training
  notebooks/          # Colab launcher only
  tests/ fixtures/ scripts/ docs/
  pyproject.toml .env.example .gitignore README.md
```
Data, secrets, model weights and SQLite files stay out of Git. Separate discovery and evaluation processes with read-only evaluator code and dataset permissions. Every run records Git commit, configuration hash, dataset manifest hash, evaluator version, dependency versions, seed and hardware. Refuse incompatible resume rather than silently mixing results. Implement in milestones, with passing tests and a reproducible smoke run before advancing. Never invent successful tests or silently swallow exceptions.

## 3. OANDA historical acquisition
Use the v20 instrument candles endpoint GET /v3/instruments/{instrument}/candles for EUR_USD, GBP_USD and EUR_GBP against the configured practice host (normally https://api-fxpractice.oanda.com). Authenticate with bearer token from environment or Colab secrets; never print or commit it. No order endpoints. Request price=MBA, smooth=false, granularity=M1/M5/M15/M30/H1/H4/D/W; verify current endpoint parameters, limits and account access against official OANDA documentation before implementation. Page by time, at most the documented candle limit (commonly 5000), using explicit UTC from/to or count as permitted; avoid duplicate boundary candles. Probe earliest available date per instrument and granularity; do not assume identical coverage or guaranteed pre-2012 data. Use bounded retry with exponential backoff and jitter for 429/5xx/timeouts, honor Retry-After, stop on auth failures. Detect nonadvancing pagination. Persist raw responses and request metadata, checksum each partition, atomic write then manifest update. Resume from last verified partition. Incremental updates must not mutate frozen snapshots.

Canonical schema: instrument, granularity, open_time_utc, close_time_utc, complete, volume, bid_o/h/l/c, ask_o/h/l/c, mid_o/h/l/c, source, alignment metadata. Parse prices without rounding away precision; EUR/USD pip=0.0001, price precision from instrument metadata. Volume is provider tick/activity count, not centralized traded volume. Use UTC timestamps internally; explicitly configure daily alignment (proposed 17:00 America/New_York), weekly alignment and DST-aware close times. Calendar specialization uses UTC entry time initially; sessions use IANA time zones. Only completed candles available at decision time. Validate uniqueness, ordering, finite positive prices, OHLC bounds, corresponding bid/ask consistency (extrema need not occur simultaneously), gaps and coverage. Quarantine suspect data; no interpolation, synthetic spread repair or invented ticks. Distinguish expected closures from missing open-market intervals; block affected feature windows and trades. Reconcile native higher-timeframe candles with M1 aggregation where coverage overlaps; document differences. Use native candles or a single documented aggregation policy consistently. Store partitioned Parquet by instrument/granularity/year/month. Produce coverage report, gap report, spread quantiles and manifest. Compare sampled API responses against stored records.

### 3.1 Multi-instrument data contract
Download MBA candles for all three instruments at M1/M5/M15/M30/H1/H4/D/W. EUR_USD alone is eligible for simulated execution; GBP_USD and EUR_GBP are predictive inputs only. Maintain independent coverage manifests, instrument metadata and quarantine reports. Do not require auxiliary coverage for EUR_USD-only baselines. For multi-instrument experiments use common eligible timestamps and report coverage losses; compare baselines on identical samples as well as their full eligible histories. Join by completed candle availability time, with explicit freshness bounds and no backward filling from future observations. Missing or stale required inputs cause abstention; do not silently substitute another model unless the fallback is frozen and evaluated. Record source timestamps, instrument order and availability masks. Use the same data snapshot in both engines. Verify actual account access and coverage; do not assume synchronized ticks or historical depth.

## 4. Data partitions and leakage firewall
Discovery: earliest verified history through 2023-12-31. Validation: calendar 2024. Final locked holdout: 2025 onward to a predeclared snapshot date. Future paper data separate. Discovery processes physically receive only pre-2024 data; Colab never receives holdout files. Within discovery use expanding or rolling chronological folds, e.g. train through 2016/test 2017–18, train through 2018/test 2019–20, train through 2020/test 2021–23, adjusted for actual coverage before search. Purge training labels crossing fold boundaries; embargo according to maximum outcome horizon and overlap; use historical warmup only. Fit scalers, feature selection, calibration and thresholds on training portions only. No shuffled time splits, centered windows, future-filled data, full-sample normalization or unfinished higher-timeframe bars. Features joined by availability timestamp, not candle open. At each decision, all inputs must have been available. No labels crossing 2023/2024 or 2024/2025 boundaries. Freeze candidate shortlist, selector and risk rules before 2024 evaluation. Predeclare selection rule; do not iterate against 2024. Freeze chosen system before opening final holdout once. If it fails, report failure; any subsequent tuning requires genuinely new unseen data. Record every holdout access. Prior FXCM results are not independent evidence for calendar patterns already explored.

## 5. Shared signal and execution interfaces
Both engines export a strategy ID, version, timeframe, feature schema, calendar eligibility, deterministic inference function and order intent. Intent: decision timestamp, direction {-1,0,+1}, optional confidence/expected net return, stop distance, target distance, maximum holding duration, model ID. No engine supplies its own P&L. Shared simulator receives ordered intents and canonical M1 bid/ask data. Signals formed after completed bars; fill at first eligible executable quote after decision plus configured latency, approximated by next M1 open (never signal-bar close). Long enters ask/exits bid; short enters bid/exits ask. Slippage adverse on both sides, configured in pips; spread already embedded, never subtract twice. Use executable-side high/low for stop/target touches; when both touch in same bar assume stop first, or report conservative bounds. Gap-through stops fill at adverse available open; targets conservatively at target or worse if appropriate to order type. Do not assume fills inside missing data; invalidate affected evaluation or explicitly stress bound it. Time exits use next executable quote. No overlapping positions initially, no pyramiding, no martingale, no averaging down. Position sizes computed from equity, stop distance, adverse cost allowance, currency conversion, broker unit precision and margin limits; reject zero/invalid sizes. Default account currency USD, starting equity 10000 USD, risk 0.25% per trade, max portfolio drawdown 8%, all configurable and frozen. Track cash, realized/unrealized P&L, marked-to-market equity at executable side, exposure, margin and fees. Financing from historical schedule if obtainable; otherwise conservative documented proxy with sensitivity tests, never claim exact broker replication. Include rollover and weekend gaps. Stop new entries at risk limit; specify liquidation policy and model it. Risk limits cannot guarantee realized loss caps in gaps. No forced trades. Use M1 execution even for higher timeframe signals; M1 itself remains an approximation, not tick replay. [V1.2 removed M1 execution. V1.3.7: orders of every timeframe are filled on the M5 tape. V1.3.4: discovery records drawdown and gates on it; it does not halt. V2.0.4: financing comes from a dated schedule rebuilt from OANDA's method.]

## 6. Metrics and qualification
Compute calendar-month equity returns including inactive months, net of all costs. Geometric monthly return = exp(mean(log(1+r_month)))-1; ruin or nonpositive equity disqualifies. For specialists also report eligible-period metrics separately; never compare active-month-only returns to full-calendar returns without labeling. Max drawdown from chronological marked equity / running peak. Report trade count, exposure, turnover, profit factor, expectancy, worst month, downside deviation, longest losing streak, annual results, confidence intervals and costs. Score is not a percentage return. Provisional discovery rank: median fold geometric monthly return minus 0.5 times fold dispersion, subject to hard eligibility; record raw metrics. Require positive net geometric return in each applicable fold, drawdown <=8%, >=21 closed trades per applicable fold and evidence across at least three distinct eligible years overall; insufficient evidence means unqualified, not zero score. Count actual closed trades, not nonzero P&L bars. Use block bootstrap by week/month and sensitivity to parameters, delayed entry and 1.5x/2x incremental execution costs (spread stress via widened quotes, not double counting). Predeclare stress pass criteria (positive net return at 1.5x, report 2x). Report multiple-testing burden, number of attempted hypotheses and uncertainty; use adjusted significance or deflated performance estimates where justified. Compare no-trade, simple momentum and mean-reversion benchmarks. No qualification based solely on one profitable month. Do not optimize on final holdout. [V1.3.1 to V1.3.5 replace the provisional rank and define how each gate is measured.]

## 7. Calendar specialization and selection
No market regime classification. Search general models, 12 months, five weekdays, UTC hour buckets, explicitly defined local trading sessions, direction and timeframe. Start with one calendar restriction at a time; combinations only after adequate independent evidence and a predeclared search budget. Calendar eligibility determined by entry decision time; open positions continue under original exit policy after calendar changes. A monthly specialist is tested on that month across multiple years, not selected from the current month's future results. A weekday specialist uses known weekday only. Keep separate general and specialist leaderboards. Selector uses frozen discovery ranks, eligible calendar and timeframe, not hindsight. Initially select one eligible candidate with highest precomputed conservative rank; deterministic tie-break by lower drawdown then strategy ID. If no eligible qualified model or conflicting intents, abstain according to frozen rule. Backtest selector as a complete chronological portfolio, not sum of individual returns. Compare against general-only portfolio. No dynamic online adaptation until separately validated.

## 8. Local autonomous engine
Run continuously with bounded resource usage on Ryzen 5600/16 GB RAM/RTX 5060 Ti. Start with deterministic strategies: moving-average trend, breakout, momentum, mean reversion, RSI, volatility bands, candle statistics, time-of-day and multi-timeframe combinations. Prefer declarative typed strategy DSL with bounded parameter domains and causal operators. Compile vectorized features and Numba simulation; cache by data hash/feature parameters, batch parameter sweeps, benchmark before parallelizing. Avoid full Cartesian explosion and memory duplication. Optuna TPE or random baseline, successive halving only on comparable chronological evidence; full folds for finalists. Persistent SQLite experiment ledger with unique canonical candidate hash, trial status, parent hypothesis, params, fold metrics, failure reason, runtime, artifacts. Single writer or transactional coordination; recover stale RUNNING trials safely. Ollama Qwen 9B is researcher, not calculator or executor. Call local Ollama endpoint with structured JSON proposals; validate schema and bounds, reject duplicates. Default analyst interval 20 completed trials, adaptive 10–100 based on novelty/failures; log prompt/model/version/response. Give aggregated discovery metrics only, never validation/holdout or secrets. Propose hypotheses, prioritize families, diagnose failures, suggest bounded code changes. No unrestricted shell, network, filesystem or self-modification. New code runs in isolated worker with timeout, resource limits, no secrets/network, read-only data and evaluator. Require static checks, unit tests, causality tests and explicit approval for changes outside DSL. Never allow LLM to modify evaluator, risk gates, data split or tests. Compare LLM-guided search with equal-budget random/TPE baseline. If Ollama unavailable continue deterministic search. Stop/resume via CLI and graceful signal handling. [V1.3.6 and V1.3.7 define the seed rule and the search policy.]

## 9. Colab ML engine
Same core commit, config and pre-2024 dataset manifest as local. Notebook mounts Drive, installs pinned dependencies, verifies GPU and hashes, launches package CLI; no duplicated simulator logic. Cache data on ephemeral SSD, persist checkpoints and results to Drive using atomic versioned snapshots with checksums; do not run live SQLite directly on unreliable mounted filesystem. Copy consistent SQLite backups, not raw active WAL files. Resume latest verified snapshot; incomplete trial can restart deterministically. Keep best model weights and preprocessing per candidate; save optimizer/RNG state for interrupted long training where feasible. Never load untrusted pickle. Export state_dict or safe model format and architecture config.

Begin with linear/logistic and tree benchmarks (LightGBM, XGBoost, CatBoost), then residual MLP, CNN/TCN, GRU/LSTM, compact Transformer and multi-timeframe branches only if justified. Features: causal returns, candle geometry, spread, rolling volatility, momentum, lagged indicators, calendar encodings, completed higher timeframe features. No regime labels. Fit transformations per fold. Labels: future executable long/short net outcomes under explicit horizon/exit assumptions, or directional probabilities calibrated to costs; generate with same execution semantics and purge boundaries. Model outputs expected net return or calibrated probability, not direct fabricated P&L. Optimize threshold, lookback, horizon, architecture, learning rate, regularization, exits on discovery folds only. Use GPU BF16 when supported, FP32 metrics, adaptive batch sizing, CPU fallback, OOM recovery; benchmark throughput and memory. Small models first, short screening budgets then successive halving, full fold evaluation for finalists. Fixed seeds and report nondeterminism; repeat finalists across seeds. Avoid huge model capacity relative to independent market observations. Save after every completed trial. Cloud and local run simultaneously with separate ledgers and immutable artifact IDs; no concurrent shared DB writes. No guaranteed GPU availability or training speed. [V1.3.8 and V1.3.9 define labels, the single ML score and the Colab limits.]

### 9.1 Published quantitative ML implementations
Evaluate Microsoft Qlib (https://github.com/microsoft/qlib) as a source of published model implementations, not as a replacement for Atlas execution. Audit license, pinned commit, dependencies, model availability, input shapes and assumptions before adoption. Qlib is equity-oriented: remove cross-sectional ranking, equity calendars and equity-specific labels where inappropriate; use causal single-target FX features and Atlas labels. Candidate families include LightGBM, DoubleEnsemble, XGBoost, CatBoost, TCN, attention LSTM and compact Transformer; evaluate Temporal Fusion Transformer from a verified maintained implementation if compatible. Do not assume every model is present in Qlib or GPU-enabled. Record implementation provenance and paper references. No claims that proprietary bank weights or profitable institutional strategies are available. Benchmark simple linear and tree models first; promote advanced models only on discovery evidence. Compare equal compute budgets and common folds. TFT or other multi-horizon models may predict net long/short outcomes or quantiles for predefined horizons; known future calendar inputs are allowed, future market inputs are not. Calibrate thresholds on training data only. Export reproducible CPU inference with feature and prediction parity.

### 9.2 Shared cross-market research contract (also mandatory for section 8)
Both engines must support the same causal multi-instrument feature library and raw synchronized sequence inputs where appropriate. Candidate features: lagged log returns, rolling correlation/covariance, relative momentum, volatility ratios, lagged lead/lag statistics, spread and activity features, and SMT divergence. Use trailing windows only; estimate normalization, lag choices and correlation parameters inside training folds. No market regime classification. Define SMT mechanically: compare each pair's current completed high/low against its own preceding N completed bars (excluding current bar), with configurable causal tolerance and synchronization window; bullish divergence is one pair breaking its prior low while the other does not, bearish is the analogous high. Test both directions and pair roles; do not presume reversal. If pivot-based SMT is used, a pivot requiring k right-hand bars is available only after those k bars close; never backdate a signal. Unit-test ties, missing bars and confirmation delays.

Currency triangle: log(EUR_USD) - log(GBP_USD) - log(EUR_GBP) is a diagnostic/optional feature computed from aligned completed mid closes. The three prices are algebraically dependent; residuals may reflect asynchronous quotes, spreads or rounding rather than predictive information. Do not claim triangular arbitrage or independent information from the identity. Never multiply OHLC extrema as if simultaneous. Test lagged residuals and relative returns only under realistic availability and execution costs. No synthetic quotes used for execution.

Mandatory ablations: A EUR_USD only; B EUR_USD+GBP_USD; C EUR_USD+EUR_GBP; D all three; E all three with explicit SMT/triangle features removed versus included. For each compare matched timestamps, folds, model capacity, search budget and costs; report incremental net returns, drawdown, trade count, coverage, uncertainty and runtime. Feature/instrument selection is discovery-only. Track all attempted variants for multiple-testing control. Permit simpler models to win; no mandatory use of auxiliary instruments in finalists. Calendar features remain month, weekday, hour and session; initially test individual restrictions before combinations. The ML engine may learn hidden nonlinear relationships from synchronized inputs without explicit SMT features. The local engine may propose bounded cross-market DSL operators, subject to the same causal tests. No auxiliary pair orders, P&L or position sizing.

## 10. Artifact contract and merging
Each candidate exports manifest.json, config.json, feature_schema.json, metrics.json, trades.parquet, equity.parquet, model weights or declarative strategy, and checksums. Manifest includes strategy_id (content hash), engine, source commit, data hash, evaluator version, seed, timeframe, calendar eligibility, training cutoff, dependencies, inference entrypoint, required history, required instruments, per-instrument freshness limits, feature availability policy, model provenance and artifact hashes. Use UTC ISO timestamps, explicit units and schema version. Registry import validates hashes, schema, compatibility and duplicate IDs; re-evaluate shortlisted candidates with canonical evaluator. Reject mismatches. Keep local/cloud results separate until merge; never overwrite prior artifacts. Export inference package usable on CPU or RTX 5060 Ti without training or Ollama. Test prediction parity on frozen fixture across CPU/GPU within declared tolerance, including feature order and missing-data behavior.

## 11. Mandatory test matrix
Unit: pip conversion, long/short bid/ask fills, spread exactly once, slippage, fees, financing, gap stops, ambiguous stop/target, sizing, margin, zero trades, equity compounding, drawdown, calendar boundaries, DST, candle completion, pagination, duplicates and retry. Hand-calculated synthetic trades with exact expected P&L. Property tests: no fill before signal, no future feature dependency (mutate future candles and assert prior signals unchanged), no overlapping positions, no negative units, no trades in quarantined intervals, no label crossing folds, no validation access from discovery. Integration: mock OANDA pagination and failures, download resume, Parquet roundtrip, both engines produce same P&L for identical intents, checkpoint kill/restart, artifact import, CPU/GPU parity, selector conflicts, no eligible model. Security: secret redaction, path traversal, malicious LLM proposals, forbidden holdout access. Regression: fixed fixture golden outputs and evaluator versioning. Performance: measure candidates/minute, RAM/VRAM, cold/warm cache; compare optimized evaluator to simple reference on randomized fixtures. CI must pass before merge. No live API order tests. Actual OANDA read-only smoke test requires user credentials; never fabricate results.

Additional mandatory V1.1 tests: three-instrument pagination and independent coverage; missing/stale auxiliary candles cause configured abstention; asynchronous close timestamps cannot leak; future mutation of each auxiliary instrument leaves earlier features and signals unchanged; SMT breakout and delayed pivot confirmation fixtures; triangle identity on synthetic synchronized closes and nonzero residual on asynchronous fixtures; ablation matched timestamp and budget checks; reject any non-EUR_USD order intent; Qlib adapter label alignment and CPU inference parity. Test that single-instrument baselines remain usable when auxiliary data is absent. Report these tests separately before launching research.

## 12. CLI and operational acceptance
Implement commands (names proposed): atlas data probe/download/audit; atlas test; atlas research local --resume; atlas research ml --resume --minutes N; atlas registry import; atlas report discovery; atlas validate --year 2024 --frozen-manifest; atlas holdout --frozen-manifest --explicit-unlock. Discovery CLI cannot accept validation paths. Reports show completed/pruned/failed trials, speed, qualified counts, top candidates, fold metrics, warnings and data coverage. Logs structured and secret-free. On interruption preserve completed work, report incomplete trials. README provides Windows PowerShell setup, .env example without secrets, Colab launcher instructions, restart and export instructions. No deployment implementation yet; future server will poll completed candles at minute boundaries, deduplicate decisions, run due eligible models and apply risk controls. Define interface only; no order placement.

## 13. Milestones and stop gates
A: repository/config/fixtures; tests pass. B: three-instrument OANDA downloader and coverage audit; verify actual API access, no fabricated history. C: reference simulator and optimized parity; hand-calculated fixtures pass. D: freeze data split, metrics, risk, cross-market feature contract and interfaces; access firewall tests pass. E: local baseline and Ollama sandbox; demonstrate persistent resume and deterministic replay. F: Colab launcher, published-model compatibility audit, ML baseline and ablation runner; demonstrate checkpoint recovery and CPU inference. E/F may run in parallel after D. G: independent discovery reports and frozen shortlist/selector. H: 2024 validation once under predeclared rules. I: frozen 2025+ holdout once; failure is a valid result. J: deployment specification only after evidence supports proceeding. Never skip a gate to produce attractive results. Deliver code, tests, test logs, known limitations and exact run commands at every milestone.

## 14. Cursor implementation directive
Read this entire specification before editing. Inspect existing repository and identify reusable tested components; do not carry old model weights or unverified FXCM assumptions. Write an implementation plan and acceptance checklist. Implement A–D first, then E/F independently. Ask only for essential credentials/configuration through secure local mechanisms. Do not claim completion until tests actually run. Report failures, assumptions, unresolved API details and deviations. Preserve this document as the source of truth; changes to evaluation policy require explicit approval and a new version before research. Never promise error-free software or guaranteed returns. Official OANDA API details and historical coverage must be verified during implementation; this specification has not been executed or API-tested.


## 15. V1.1 change control
This revision supersedes V1.0. Preserve prior safeguards and provisional risk defaults. Start with the three specified instruments only; additional instruments or execution targets require explicit approval. No market regimes or live orders. Rebuild discovery snapshots and invalidate incompatible V1.0 experiment IDs; do not reuse prior FXCM results as independent validation. Verify official OANDA documentation and upstream model implementations during implementation. This document is a specification, not tested software.
