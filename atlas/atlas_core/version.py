"""Evaluator identity. Bump only when evaluation semantics change.

1.3.0: the discovery score, the qualification inputs and the M1 stop check changed
(ATLAS_MASTER_SPEC.md V1.3). Trade P&L is unchanged from 1.1.0.
1.4.0: ten closed trades in every test year; two-family combinations (V1.4).
1.5.0: the trade floor depends on the timeframe; 21 trades per fold is withdrawn (V1.5.1).
Trade P&L and the score formula are unchanged from 1.3.0 to 1.5.0.
2.0.0: trade P&L changes for any position held across a rollover: financing is charged from the
dated schedule of V2.0.4 in place of two constant rates. The daily trade floor is capped at ten a
year (V2.0.3). Only EUR_USD is simulated (V2.0.2). The score formula, the fills, the spread, the
slippage and the gates are unchanged.

A ledger written by another evaluator version is refused on resume instead of
being mixed with this one.
"""

EVALUATOR_VERSION = "2.0.0"
SPEC_VERSION = "2.0"
SCHEMA_VERSION = "1.1"
NO_QUALIFIED_MODEL = "NO_QUALIFIED_MODEL"
DISCOVERY_SCORE_WARNING = "discovery score is not a realized return"
