# Research architecture upgrade: Phase 2, architecture

9 December 2026. Brief: `UPGRADE.md`, sections 4 to 8, 14, 20 (Phase 2) and 21. Spec V2.0, evaluator 2.0.0. The reasons and the evidence for every change are in `docs/DECISIONS.md`, "Decisions for V2.0"; this is the record of what was done.

## Result

- The spec is V2.0: fifteen sections, V2.0.1 to V2.0.15, at the top of `ATLAS_MASTER_SPEC.md`. Earlier sections they replace carry a note saying so.
- Three rules of evaluation changed, each decided by the owner, and one count was extended. All four are in the code and tested.
- The architecture of the later phases is specified and mapped in `docs/ARCHITECTURE.md`. Research memory, the hypothesis workflow, the model's research interface, the machine learning engine and the scheduler are not built yet.
- 166 tests pass. Nothing has been screened under the new rules, so N is still 3,929, the book is still empty, and no profit is claimed.

## Rule changes in force

| Rule | Before | Now | Spec |
|---|---|---|---|
| Traded pairs | EUR_USD and GBP_USD simulated | EUR_USD only; GBP_USD and EUR_GBP are support pairs | V2.0.2 |
| Daily trade floor | One trade per seven eligible daily bars: about 39 a year for an all-year daily model | The same, never more than 10 | V2.0.3 |
| Financing | 6% a year on a long, 2% on a short | A dated schedule: overnight-rate difference, 1.00% fee and 0.75% margin a side, no credits | V2.0.4 |
| The count N | Distinct variants screened | Variants per cost model, plus every recorded preliminary experiment | V2.0.7 |

The first is a restriction. The second makes a score easier to obtain on daily signals, as the owner decided. The third makes a hold longer than a day cheaper; it rests on the assumptions stated in V2.0.4. The fourth only raises the hurdle.

## What was built

| Item | Where |
|---|---|
| Financing schedule: loader, exact integer rates, refusal of credits and gaps | `atlas/atlas_core/financing.py` |
| Per-rollover rates in both kernels; overflow-safe arithmetic in the numba kernel | `kernel.py`, `simulator_numba.py`, `simulator.py` |
| The pinned schedule, discovery and validation loaders, cost-model identity | `atlas/atlas_core/policy.py` |
| Contexts carry the schedule; cost attribution can take it off | `atlas/local_research/evaluate.py`, `report.py` |
| Validation, the stopped search and the legacy ML runner charge the schedule | `atlas/validation/scoring.py`, `local_research/service.py`, `ml_research/runner.py` |
| Traded and support pairs | `atlas/atlas_core/instruments.py`, `local_research/crosspair.py`, `autoscreen.py` |
| Daily trade floor | `atlas/atlas_core/metrics.py` |
| Count of everything tried | `atlas/atlas_core/accounting.py`, `local_research/screen.py` |
| Protected infrastructure and the sandbox write check | `atlas/atlas_core/protected.py` |
| Instructions for coding agents | `AGENTS.md`, `CLAUDE.md`, `.cursor/rules/atlas-protected-rules.mdc` |
| Architecture, configuration | `docs/ARCHITECTURE.md`, `configs/v2_0.yaml` |
| Cost audit under either financing rule | `scripts/audit_costs.py` |

## Verification

- `.\.venv\Scripts\python.exe -m pytest tests -v --tb=line`: 166 passed. Log: `docs/milestones/pytest_v2_0.txt`. `foundation_result.json` records spec 2.0.
- The 14 hand-calculated simulator fixtures and the kernel parity tests pass unchanged, so nothing but the financing rule moved in what a trade costs.
- Seven tests encoded the old rules (two-pair screen, daily floor of 37). They were rewritten for the new rules; none was loosened.
- Real candles, 2011 to 2023, 823,194 EUR_USD probe trades under the schedule: mid move less spread, slippage and financing equals the simulator's profit to 4.4e-12 pips on every trade. A one-day round trip averages 3.29 pips (4.29 under the proxy), a ten-day one 9.46 (16.89). `research/audit/cost_audit_v20.json`.
- The project's schedule loads through the pinned hash, 3 January 2009 to 31 December 2023 for discovery, with the same identity for validation.

## State left behind

- No research process is running. `research/screen` holds `STOP`, `STOP_VALIDATE`, `STOP_BOOK` and `STOP_WATCHDOG`; `research/discovery` holds its stop files from V1.5.6.
- No ledger, log, report or archive was changed or removed. `research/screen/experiments.jsonl` does not exist yet: nothing has been recorded in it.
- Results stored before V2.0 keep the proxy's cost-model identity, `e4de7bde797ec698`. New results carry `4b56529961772ddb`.

## Not done, and why

- Research memory, the hypothesis workflow, the relationship tests, the expression language and the model's new interface: Phase 3. They are specified in V2.0.6, V2.0.8 and V2.0.9.
- Holds of five and ten days: Phase 4. The grid still ends at four days.
- The report page still shows the idea screen as it did; V2.0.13 says what it is to show.
- The Colab path was not run under V2.0. It needs the schedule file beside the package.
- The first commit still tracks a 328 MB zip, and `atlas/data` is still uncommitted. Both are the owner's to do.

## For the owner

Two readings were made inside decisions already taken, and are recorded in `docs/DECISIONS.md`:

1. The daily floor is a cap at 10, not a flat 10: a daily model limited to a month or a weekday keeps its lower floor of 3 or 7.
2. The financing margin is 0.75% a side with no credits, the smallest margin tried at which the rebuild was never cheaper than OANDA on EUR_USD in the one year OANDA publishes.
