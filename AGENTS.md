# Project Atlas: instructions for coding agents

These apply to any agent that edits this repository for the owner (Cursor, Claude Code, or another). They restate rules of `ATLAS_MASTER_SPEC.md`; where the two differ, the spec wins.

## Read before editing

1. `ATLAS_MASTER_SPEC.md`. The newest version is at the top and overrides older text. Now V2.0.
2. `docs/DECISIONS.md`, for why each rule is what it is.
3. `docs/ARCHITECTURE.md`, for what exists, what exists in a first form, and what is planned.
4. `docs/IMPLEMENTATION_CHECKLIST.md`, for the current phase.

Read a file again immediately before changing it. Another agent may have edited it.

## What Atlas is for

Finding trading strategies on EUR_USD that make money after realistic OANDA costs on data they were not built on. An empty portfolio is an acceptable result. A falsely profitable one is not.

## Never

- Print, log or copy `.env` or any credential.
- Place an order, write order-placing code that can run without the owner's explicit flag, or contact a live trading host.
- Download data or add an instrument without the owner's approval.
- Read M1 candles for anything except stop-loss verification.
- Add market-regime classification, clustering into regimes or regime-based strategy selection.
- Let anything from 2024 on influence a hypothesis, feature, model, threshold or selection. Only `atlas/validation` opens candles from 2024 on, and every opening is logged.
- Delete, reset, rewrite or shorten a ledger, a log or an archive under `research/`. The count of everything tried only grows.
- Compute trade profit anywhere but `atlas.execution.simulate`.
- Make qualification easier, or a trade cheaper, to get a pass.
- State a result that was not computed, or say tests passed without running them.

## Needs the owner's approval and a spec version first

Everything listed in `atlas/atlas_core/protected.py` (`PROTECTED`): the simulator and its costs, the score and the gates, the trade floor, the luck hurdle and the count behind it, drawdown and risk limits, the split of the years, validation access, the data, the tests, the spec and the decision log.

When the owner has approved such a change, make it in one piece:

1. Write it into `ATLAS_MASTER_SPEC.md` under the next version: old rule, new rule, why.
2. Record it in `docs/DECISIONS.md`: previous rule, new rule, reason, affected components, verification performed.
3. Change the code and the tests together. Bump `atlas/atlas_core/version.py` when what the evaluator computes changes.
4. Run the whole suite, then update `docs/milestones/` and `docs/milestones/foundation_result.json`. `atlas research` refuses to start until that file records a pass for the current spec version.

A test that encodes a rule the owner has changed is rewritten for the new rule, with a comment naming the spec section. A test is never loosened to make a failure go away.

## Routine work

- Tests: `.\.venv\Scripts\python.exe -m pytest tests`. They use synthetic candles only and must not read `data/` or `research/`.
- Every look at the research years is counted. A variant goes through `atlas.local_research.screen.screen_and_record`. Any other data-dependent experiment (a relationship test, a feature choice, a model or hyperparameter comparison, a threshold) is recorded with `atlas.atlas_core.accounting.record_experiment` when it is run, whatever it finds.
- An autonomous component (the language model, code it proposes, a scheduler) writes only under `research/sandbox/`. It proposes and analyses; deterministic code computes.
- Record what was measured, with the numbers. Do not describe a correlation as a profit or a backtest as a forecast.
- When active research processes would conflict with a change, stop them with their stop files first and keep their results.

## The research engine

`atlas research discover` (`atlas/research_engine/`, spec V2.0.16 and V2.0.17) is the unattended process. It usually runs under `scripts\overnight_watchdog.ps1 -Mode engine`, which restarts it within a minute.

- To change its code: create `research\engine\STOP`, wait for the python process to exit, make the change, run the suite, delete `STOP`. To stop it for good, create `research\engine\STOP_WATCHDOG` as well.
- Research memory (`research/memory/memory.sqlite`) has one writer. Do not write to it while the engine runs.
- Its relationship test is a measurement in pips with an estimated cost. Never report one as a profit, and never let one stand in for the screen.
- A change to what a hypothesis or a model is (a feature, a label, a limit, a setting) makes a new definition, which is tested and counted again. Do not edit a definition in place to keep an old id.
- Trained models reach the count through a bundle (spec V2.0.18): `atlas research learn` writes one, on Colab or here, and the engine takes it in from `research\ml_inbox\`. Do not import a bundle's numbers any other way, and do not leave a bundle that was run out of the inbox: every setting it compared is a look that has to be counted.
- After any change under `atlas/`, run `scripts\pack_colab.py` again and tell the owner the zip on Drive is stale. Colab runs what was packed.
- A number that looks too good is checked before it is reported. The first hourly models showed a correlation of +0.35 that was two bars (`docs/DECISIONS.md`, "A defect found in it").
- The decision models of spec V2.0.20 (`atlas/research_engine/decisions.py`) were one test, written down before it was run. Do not run another version of it on its result: other hours, a margin over the cost, another refit schedule or another model family is one more try at the same question.

## Direct barrier research

`scripts\barrier_research.py --stage <name>` (spec V2.0.24 / V2.0.25, `atlas/research_engine/barriers.py`) judges signals as trades with independent stops, targets and holds, through the screen. It is run by hand, one stage at a time, and is not a background process. Stage `batch_a` is month-end displacement and H4 `|z|` fade only; do not start B/C without a new owner approval.

- A stage is written into the module before it is run. Choosing the next stage from a stage's results is an `allocation` experiment, recorded with those results.
- Every variant, its random baselines and its cost attribution are counted. Running the same stage again counts nothing new and does not change the definition.
- Gross means the mid-price simulation with no cost. Do not report the cost split as the gross result.

## The quote logger

`scripts\log_quote_spreads.py` (spec V2.0.21) may be running under `scripts\overnight_watchdog.ps1 -Mode quotes`, until four weeks after its first line.

- Once an hour it asks the practice host what the account is quoted for EUR_USD and keeps the spread. It has no order endpoint. Do not give it one, another host, or a field that holds a price: its quotes are from 2026 on.
- To stop it: create `research\audit\quotes\STOP`. To stop its watchdog as well, create `STOP_WATCHDOG` beside it.
- What it finds may inform a cost and nothing else, and what a trade costs is still changed only by the owner and a spec version. `scripts\log_quote_spreads.py --report` shows it.
- OANDA's position book begins in January 2017 (spec V2.0.22). It does not cover the first period of the screen, so it is not a research input; do not download it without a new decision by the owner.

## Ask the owner

For more data, another instrument, a change to costs, risk limits, qualification rules or the M1 restriction, any spending, and anything that places an order. Ordinary engineering choices are settled by evidence and recorded.
