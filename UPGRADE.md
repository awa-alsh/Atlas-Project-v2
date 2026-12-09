# PROJECT ATLAS — FUNDAMENTAL RESEARCH ARCHITECTURE UPGRADE

## 1. Read and understand the existing project

Before making any changes, read the following in full:

- `ATLAS_MASTER_SPEC.md`
- `docs/DECISIONS.md`
- Existing implementation and milestone records.
- Local autonomous research engine.
- Idea screening engine.
- Mathematical strategy DSL and building blocks.
- Execution simulator.
- Validation and portfolio construction engines.
- Legacy machine learning implementation.
- Research ledgers, experiment summaries and archived findings.

The latest specification version takes precedence.

Do not blindly implement this prompt without understanding the current architecture, previous failures and their causes.

Re-read files immediately before modifying them because other agents may have edited them.

Preserve compatible working infrastructure. Do not rebuild the entire project unnecessarily.

## 2. Fundamental project objective

Project Atlas exists to discover genuinely profitable trading strategies that generate sustainable compounded monthly returns on previously unseen data after realistic OANDA trading costs.

The objective is maximum sustainable monthly return, with approximately 3% monthly being an aspiration rather than a mandatory qualification threshold.

Maximum acceptable account drawdown is 15%, subject to existing stricter research and portfolio qualification rules.

The objective is not to produce attractive backtests, maximize the number of experiments or justify any particular trading methodology.

The system must discover genuine predictive information that can be converted into profitable trades.

If the available data, instruments and execution costs do not support this objective, establish that through evidence rather than manipulating qualification criteria.

## 3. Current diagnosis

The previous research has demonstrated several fundamental problems:

- Approximately 108,000 earlier strategy models predominantly discovered selection luck.
- Thousands of subsequent screened variants have failed strict qualification.
- Existing mathematical strategy families have demonstrated little or no persistent net trading edge.
- The legacy machine learning model demonstrated weak predictive information, but insufficient gross edge to overcome trading costs.
- The local LLM is largely restricted to selecting and combining predefined building blocks.
- The system is behaving more like an automated parameter optimizer than a genuine quantitative research scientist.
- Research memory is insufficiently focused on scientific findings and can lead to repeated investigation of failed hypotheses.
- Short-term trading costs consume a substantial proportion of the available predictive edge.
- Excessive emphasis on trading frequency may discourage potentially valuable longer-horizon opportunities.

Verify these diagnoses against the actual repository and research records. Correct any inaccurate assumptions before implementation.

Do not assume that a lack of profitable strategies proves that profitable strategies cannot exist.

Equally, do not assume that additional computational effort will inevitably discover profitability.

## 4. Establish two independent research engines

Atlas should operate two complementary research branches:

### Engine A: Autonomous mathematical and statistical research

Substantially improve the existing local research engine.

Its purpose is to discover new mathematical relationships, predictive signals and trading strategies.

### Engine B: Machine learning research

Develop a modern, independent machine learning research engine.

The existing `atlas/ml_research/predictor.py` is legacy code. Audit it for useful components and previous lessons, but do not assume its architecture should be retained.

Both engines must:

- Use the same standardized historical datasets.
- Use the same execution simulator.
- Use the same realistic trading costs.
- Use the same chronological research restrictions.
- Use the same qualification framework.
- Record all research attempts.
- Compete objectively on genuine net trading performance.
- Export compatible strategy definitions into the same strategy registry.
- Never independently calculate their own trading P&L.

Neither methodology receives preferential treatment.

## 5. Redesign the local mathematical research process

Replace the current emphasis on immediately generating complete trading strategies with a scientific discovery pipeline.

The proposed workflow is:

1. Formulate a measurable market hypothesis.
2. Define the mathematical relationship being investigated.
3. Specify the expected predictive behavior and relevant horizon.
4. Test whether the relationship actually exists.
5. Measure its magnitude, uncertainty and stability.
6. Investigate whether it persists across historical periods.
7. Determine whether its potential economic value exceeds realistic trading costs.
8. Construct a trading strategy only where justified.
9. Evaluate the strategy through the existing execution simulator.
10. Apply the existing strict qualification screen.
11. Record the findings in permanent scientific research memory.

The preliminary relationship analysis is not a substitute for the execution simulator or final strategy qualification.

Every data-dependent hypothesis, feature, threshold, horizon and strategy selection must be recorded so that multiple-testing bias cannot be hidden outside the formal screen.

Do not introduce an uncounted preliminary search that circumvents the existing luck hurdle.

## 6. Expand mathematical discovery capabilities

The research engine must be capable of investigating genuinely new relationships rather than merely combining the existing strategy families.

Investigate suitable methods including:

- Rolling and lagged cross-correlations.
- Cross-market lead-lag relationships.
- Currency relative strength.
- Currency-triangle relationships.
- Conditional probability distributions.
- Conditional forward returns.
- Statistical mean reversion.
- Momentum persistence and decay.
- Autocorrelation.
- Partial correlations.
- Mutual information.
- Information theory.
- Entropy-based measurements.
- Distribution asymmetry.
- Volatility-normalized price movements.
- Multi-timeframe relationships.
- Robust statistical estimators.
- Frequency-domain analysis where justified.
- Wavelet-based features where causal.
- Symbolic regression.
- Genetic programming.
- Mathematical expression discovery.
- Nonlinear transformations.
- Price displacement and subsequent continuation or reversal.
- Multi-day and weekly price structure.
- Calendar-related effects where statistically justified.

These are potential research methods, not instructions to implement every method immediately.

Prioritize approaches based on mathematical justification, information content, computational cost and previous findings.

Do not introduce market-regime classification, clustering into market regimes or hidden regime-based strategy selection.

Continuous measurable volatility, momentum and other numerical features remain permitted.

## 7. Give the local LLM genuine research capabilities

The local Ollama model should evolve from a restricted JSON-form generator into a research orchestrator.

It should be capable of:

- Proposing original mathematical hypotheses.
- Explaining why a relationship might exist.
- Defining measurable and falsifiable predictions.
- Proposing new causal indicators.
- Requesting appropriate statistical tests.
- Proposing mathematical expressions and transformations.
- Analyzing research results.
- Identifying weaknesses in previous experiments.
- Designing follow-up experiments.
- Recognizing when a hypothesis should be abandoned.
- Discovering relationships across instruments and timeframes.
- Learning from previous scientific findings.
- Allocating research effort toward promising unexplored directions.

Do not give the LLM unrestricted authority over the repository.

Use a controlled research interface, validated expression language or isolated experimental environment.

Any generated experimental code must be sandboxed, resource-limited and prevented from accessing secrets, locked data or protected infrastructure.

The LLM must never autonomously modify:

- Execution simulator rules.
- Transaction cost assumptions.
- Statistical qualification thresholds.
- Drawdown limits.
- Experiment accounting.
- Validation access controls.
- Historical data.
- Protected tests.
- Master specification.
- Order execution infrastructure.

The LLM proposes and analyzes. Deterministic numerical code performs calculations and establishes results.

Never trust numerical claims generated by the LLM without computational verification.

## 8. Build permanent scientific research memory

Replace reliance on recent experiment summaries with structured, persistent scientific memory.

The memory should record:

- Hypothesis identifier.
- Mathematical definition.
- Economic or behavioral rationale.
- Instruments and timeframes investigated.
- Data periods used.
- Parameters and variants investigated.
- Predictive effect magnitude.
- Statistical uncertainty.
- Gross and net economic value.
- Transaction cost sensitivity.
- Historical persistence.
- Failed assumptions.
- Known limitations.
- Relationships to previous hypotheses.
- Whether further investigation is justified.
- Reasons for abandoning an approach.

The system should retrieve relevant historical findings before proposing new experiments.

It must distinguish between:

- A genuinely new hypothesis.
- A meaningful extension of an existing hypothesis.
- A minor parameter variation.
- A previously disproven hypothesis.
- An exact or economically equivalent duplicate.

Preserve every existing ledger and archive.

Do not delete historical findings merely because the architecture has changed.

Research memory must be recoverable after restarts and usable across future autonomous research sessions.

## 9. Investigate larger price movements

A central weakness of previous research is that predicted price movements are small relative to execution costs.

Expand research beyond predominantly short-term trading.

Investigate dedicated strategies across:

| Research category | Signal timeframe | Potential holding period |
|---|---|---|
| Intraday | M5–H1 | Minutes to 8 hours |
| Short swing | H1–H4 | 8–48 hours |
| Swing | H4–D1 | 2–5 trading days |
| Extended swing | D1 | 5–10 trading days or longer where justified |

These are initial research categories, not fixed restrictions or preselected optimal holding periods.

Build dedicated H4 and D1 models rather than simply extending the holding period of an intraday model.

Investigate:

- Multi-day momentum.
- Weekly breakouts.
- Persistent relative strength.
- Longer-term cross-currency divergence.
- Multi-day mean reversion.
- Weekly price displacement.
- Larger asymmetric opportunities.
- Conditional distributions of future price movement.
- Probability of reaching larger favorable targets before adverse stops.
- Volatility-normalized stop and target distances.

Do not assume larger take-profit distances automatically create a trading edge.

Measure expected net return per trade, probability of success, adverse movement, holding costs and opportunity frequency.

Do not impose an additional arbitrary minimum trading frequency.

Preserve the existing mandatory trade-floor qualification rule. If that rule prevents meaningful longer-horizon research, report the conflict to the owner rather than silently changing it.

## 10. Rebuild machine learning research

Develop a separate machine learning research branch using the lessons from the legacy implementation.

Start with established, computationally efficient architectures:

- Regularized linear and logistic models as baselines.
- XGBoost.
- LightGBM.
- CatBoost.

Only investigate more complex architectures where evidence justifies them:

- Residual neural networks.
- Temporal convolutional networks.
- GRU.
- LSTM.
- Transformer-based time-series architectures.
- Established ensemble methods.

Do not assume neural networks are superior.

Compare every complex model against simpler baselines.

Investigate several distinct prediction objectives:

### A. Expected net return

Predict expected net long and short returns separately.

Allow the system to abstain when neither direction offers sufficient expected net value.

### B. Movement magnitude

Predict the expected magnitude and distribution of future price movements across different horizons.

### C. Barrier probabilities

Predict the probability of reaching a favorable target before an adverse stop within a defined holding period.

### D. Trade filtering

Use machine learning to determine whether an independently generated mathematical trading signal should be accepted or rejected.

### E. Cross-market prediction

Investigate whether synchronized information from EUR_USD, GBP_USD and EUR_GBP improves predictions.

### F. Uncertainty estimation

Investigate calibrated probabilities, quantile predictions and uncertainty estimates so that weak or unreliable predictions can be rejected.

All trading labels must be consistent with the existing simulator's execution rules.

No independently invented profit calculations.

Use actual historical bid/ask costs where applicable.

Do not subtract costs twice from labels or simulated results.

## 11. Cross-market research

Continue using:

- EUR_USD.
- GBP_USD.
- EUR_GBP.

EUR_USD may be traded in research where currently supported. Remove GBP_USD from actual trading, keep it only as a support pair, same as EUR GBP.

EUR_GBP remains a supporting instrument until its execution and account-currency conversion are correctly implemented and approved.

Investigate:

- Relative currency strength.
- Lead-lag effects.
- Cross-market momentum.
- SMT-style divergence.
- Currency-triangle residuals.
- Divergence persistence.
- Cross-market confirmation.
- Predictive relationships across different timeframes.

Recognize that these three instruments are mathematically related and do not represent three independent sources of information.

Conduct controlled feature ablations to establish whether supporting instruments genuinely improve predictive performance.

All features must use synchronized, completed historical candles.

No future information, centered calculations or hindsight-confirmed structures may enter a live-equivalent signal.

## 12. Audit transaction costs

Before further large-scale research, independently audit the existing execution cost calculations.

Measure historical costs by:

- Instrument.
- Hour of day.
- Day of week.
- Holding duration.
- Entry spread.
- Exit spread.
- Slippage.
- Financing.
- Rollover exposure.

Verify that spread costs are not double-counted.

A one-pip quoted spread at entry and exit generally represents approximately one pip of combined round-trip spread cost relative to midpoint prices, not two pips.

Distinguish:

- Gross midpoint-based theoretical movement.
- Bid/ask execution effects.
- Slippage.
- Financing.
- Final net simulator return.

The owner has not confirmed eligibility for OANDA core or commission-based pricing.

Do not assume alternative account pricing or cheaper execution.

Continue using the existing actual historical bid/ask prices and approved execution assumptions.

Report whether the previously measured 2.4–3.0 pip EUR_USD costs are correct and explain their components.

Investigate whether trading during cheaper hours improves net performance without hindsight selection.

## 13. Execution and M1 restrictions

Maintain one authoritative profit calculation path:

`atlas.execution.simulate`

Preserve:

- Actual OANDA bid/ask execution.
- Existing approved slippage.
- Financing proxy.
- Conservative stop handling.
- Existing execution safeguards.

M1 candles are exclusively permitted for stop-loss verification:

- Long stops checked against bid lows.
- Short stops checked against ask highs.

Never use M1 for:

- Signals.
- Features.
- Machine learning inputs.
- Indicators.
- General execution simulation.
- Entry timing.
- Strategy timeframes.

M5 remains the minimum strategy timeframe.

Resting limit orders may be worth investigating, but their implementation would require an explicit specification amendment, conservative fill rules and owner approval where necessary.

Do not reinterpret the existing M1 restriction to enable limit-order verification without approval.

## 14. Statistical integrity and qualification

Preserve the existing screening pass rule and luck hurdle.

Never reset the cumulative number of screened variants.

Never remove unsuccessful experiments from the statistical accounting.

The existing hurdle:

`sqrt(2 * ln(N))`

must continue to account for the cumulative research process as specified.

Extend experiment accounting to cover mathematical discovery, feature selection, ML architecture selection, hyperparameter optimization, threshold selection and other data-dependent research decisions.

Document how preliminary research contributes to selection bias and how it is accounted for.

Do not claim the existing hurdle alone guarantees statistical significance under every form of adaptive research.

Investigate supplementary robustness diagnostics, including:

- Block bootstrap confidence intervals.
- Serial dependence.
- Effective sample size.
- Multiple-testing effects.
- Parameter sensitivity.
- Performance concentration.
- Walk-forward persistence.
- Cost stress testing.

Supplementary diagnostics must not replace or weaken existing qualification requirements.

No rule changes that make qualification easier without explicit owner approval.

## 15. Historical research restrictions

Nothing from January 2024 onward may influence:

- Hypothesis generation.
- Feature selection.
- Strategy selection.
- Model architecture.
- Hyperparameters.
- Entry thresholds.
- Exit thresholds.
- Portfolio composition.
- Research allocation.

Maintain the existing training and walk-forward research periods through December 2023.

Where overlapping labels or holding periods create leakage risks, implement appropriate purging and embargoing.

All preprocessing, normalization, feature selection and model fitting must occur using only the information available within the relevant training period.

Preserve `research/validation/access_log.jsonl`.

The 2024–2026 validation period has already been accessed multiple times and must not be described as a completely untouched final test.

Do not use previous validation outcomes to steer the new research.

Genuinely unseen forward practice trading remains the ultimate independent test.

## 16. Research allocation and autonomy

Develop an evidence-driven research scheduler.

The system should allocate computational effort among:

- New mathematical hypotheses.
- Statistical relationship discovery.
- Longer-horizon research.
- Cross-market research.
- Refinement of genuinely promising findings.
- Independent machine learning experiments.
- Hybrid mathematical and ML strategies.
- Controlled exploration of unfamiliar methods.

Do not hardcode arbitrary permanent allocation percentages without evidence.

Record why computational effort is being allocated to particular research branches.

Stop repeatedly exploring a hypothesis when evidence indicates that it has insufficient predictive or economic value.

Do not abandon a promising hypothesis merely because its first implementation failed.

The system must distinguish between:

- No predictive information.
- Predictive information too weak to trade.
- Excessive execution costs.
- Poor strategy construction.
- Inadequate sample size.
- Implementation defects.
- Statistical selection luck.

## 17. Computational efficiency

Use the owner's existing hardware effectively:

- AMD Ryzen 5 5600.
- 6 CPU cores and 12 threads.
- 16 GB RAM.
- NVIDIA RTX 5060 Ti.
- Local Ollama Qwen3.5:9b.

Detect actual available GPU memory rather than assuming its capacity.

Use appropriate combinations of:

- NumPy.
- Numba.
- Efficient compiled numerical kernels.
- GPU-accelerated ML where supported.
- Cached causal features.
- Memory-efficient data structures.
- Parquet datasets.
- Incremental computations.
- Parallel processing.
- Persistent checkpoints.
- Deduplicated experiments.

Avoid unnecessary repeated data loading, feature calculations and simulator initialization.

Benchmark actual bottlenecks before optimizing.

Ensure Ollama and GPU-based model training do not exhaust GPU memory or interfere with each other.

Google Colab may be used as an optional independent research environment where beneficial, but the initial architecture should not depend on an uninterrupted Colab session.

## 18. Portfolio construction

Only qualified strategies may enter the candidate portfolio.

Investigate whether genuinely different profitable strategies provide diversification across:

- Instruments.
- Trading horizons.
- Signal families.
- Long and short exposure.
- Holding periods.
- Trade timing.

Preserve existing portfolio risk rules, including the 12% historical sizing constraint and 15% halt.

Do not increase risk simply to compensate for insufficient trading edge.

Do not assume individually profitable strategies will form a profitable combined portfolio.

Evaluate the combined portfolio using the authoritative execution infrastructure and realistic account-level constraints.

Do not repeatedly optimize the portfolio against 2024 onward.

## 19. Reporting and dashboard improvements

Update the research dashboard so the owner can understand what the system is actually learning.

Report:

- Unique hypotheses investigated.
- Total cumulative variants evaluated.
- Current statistical hurdle.
- Research throughput.
- Mathematical versus ML experiments.
- Research allocation.
- Predictive effect magnitude.
- Gross and net pips per trade.
- Gross and net R per trade.
- Trading costs.
- Trades per month.
- Holding duration.
- Monthly net return at standardized risk.
- Monthly net return at qualified sized risk.
- Maximum drawdown.
- Historical persistence.
- Cost stress results.
- Qualification status.
- Reasons for rejection.
- Promising scientific findings.
- Disproven hypotheses.
- Current computational bottlenecks.

Distinguish preliminary predictive findings from executable strategies and fully qualified strategies.

Do not rank zero-trade strategies above genuine evaluated strategies.

Do not present provisional, selected or contaminated validation results as independently established profitability.

The dashboard should communicate progress in scientific understanding, not merely the number of experiments completed.

## 20. Implementation sequence

Proceed in the following order.

### Phase 1 — Audit

Read the complete specification, decision history and existing implementation.

Verify the current project state, tests, active processes, data coverage, known defects and previous research findings.

Audit transaction cost calculations.

Produce a concise technical diagnosis supported by actual evidence.

### Phase 2 — Architecture

Design the improved scientific research pipeline, permanent research memory, experiment accounting and protected research interfaces.

Identify which existing components can be reused.

Update the master specification and decision log.

### Phase 3 — Mathematical research upgrade

Implement the scientific hypothesis workflow, statistical discovery tools, controlled mathematical expression discovery and persistent research memory.

Integrate them with the existing strict screening infrastructure.

### Phase 4 — Longer-horizon research

Implement dedicated H1, H4 and D1 research capabilities.

Investigate whether larger movements provide sufficient economic edge after costs.

### Phase 5 — Machine learning

Implement the independent cost-aware machine learning research branch.

Begin with simple models and established tree-based methods.

Investigate more complex architectures only when justified.

### Phase 6 — Autonomous operation

Integrate both research engines into a persistent research scheduler.

Ensure experiments are recoverable, deduplicated, accounted for and protected against leakage.

### Phase 7 — Qualification

Run the existing qualification framework without weakening it.

Only validate qualifying strategies under the existing validation access rules.

### Phase 8 — Portfolio

Construct a portfolio only when qualifying strategies exist.

Evaluate its account-level performance and risk.

Do not force portfolio construction when no strategy qualifies.

### Phase 9 — Future practice execution

Do not implement or run live order execution.

Practice execution infrastructure remains subject to the existing specification and explicit owner authorization.

Never place any order without the owner's explicit approval.

## 21. Update all permanent project instructions

This is a fundamental research architecture amendment, not a temporary conversation instruction.

Update:

- `ATLAS_MASTER_SPEC.md`
- `docs/DECISIONS.md`
- Master autonomous research prompt.
- Ollama research instructions.
- Cursor and Claude agent instructions.
- Persistent research memory.
- Research configuration.
- Architecture documentation.
- Implementation checklists.
- Automated tests.
- Dashboard documentation.
- Relevant milestone records.

Use the next appropriate specification version after verifying the latest version currently in the repository.

Every rule change must be recorded in the specification and decision log in the same change, including:

- Previous rule.
- New rule.
- Reason for the change.
- Affected components.
- Verification performed.

Rewrite conflicting sections rather than leaving contradictory instructions.

The master specification must remain the authoritative source of truth.

Do not change protected qualification or execution rules without owner approval.

## 22. Non-negotiable safeguards

- Never print, log or expose `.env` or API credentials.
- Never place orders.
- Never access a live trading host.
- Never download additional data without owner approval.
- Never add instruments without owner approval.
- Never use M1 for anything other than approved stop-loss verification.
- Never introduce market-regime classification.
- Never use 2024 onward to steer research.
- Never reset historical experiment counts.
- Never delete research ledgers or archives.
- Never weaken qualification rules to manufacture profitability.
- Never fabricate results.
- Never claim tests passed unless actually executed successfully.
- Never allow autonomous agents to modify protected research infrastructure.
- Never present predictive correlation as equivalent to profitability.
- Never present a backtest as a guarantee of future returns.

## 23. Operating instructions

Proceed autonomously with routine implementation decisions.

Do not repeatedly ask the owner to choose between ordinary technical alternatives that can be resolved through evidence.

Ask the owner when a decision requires:

- Additional data acquisition.
- Additional instruments.
- Changed trading costs.
- Changed risk limits.
- Changed qualification rules.
- Changed M1 restrictions.
- External expenditure.
- Order execution authorization.
- Other material changes to protected requirements.

Report after each major implementation phase.

Maintain a persistent checklist and checkpoint system.

If active research processes are incompatible with the upgrade, stop them gracefully and preserve their results before modifying affected components.

Run the relevant regression tests after each significant change.

Do not begin large-scale autonomous research until the necessary foundation and regression tests pass.

## 24. Final research philosophy

Atlas must become a scientific discovery platform rather than a brute-force strategy generator.

Its purpose is to discover where predictive information exists, understand its economic value, establish whether it persists, and determine whether it can survive realistic trading costs.

We are not looking for the best historical curve.

We are looking for genuine, repeatable, economically exploitable relationships that have a defensible chance of working on future data.

If no such relationship can be established, report that plainly with numerical evidence.

The owner would rather have an empty portfolio than a falsely profitable one.

Begin by auditing the repository, verifying the current state and updating the master specification. Then implement the upgraded architecture in tested, recoverable milestones.

Proceed.