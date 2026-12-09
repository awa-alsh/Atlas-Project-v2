"""Qlib compatibility gate.

Microsoft Qlib is MIT-licensed and is a useful catalogue of published models.
It is not adopted as a runtime dependency. Its benchmarks predict a
cross-sectional score for many equities on a China A-share calendar (Alpha158
/ Alpha360). Atlas keeps a single causal FX target and its own execution labels.

See docs/MODEL_COMPATIBILITY_AUDIT.md.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

EQUITY_MARKERS = {"cross_sectional_rank", "alpha158", "alpha360", "csi300", "china_equity_calendar"}


class EquityAssumptionError(ValueError):
    pass


class AlignmentError(ValueError):
    pass


def qlib_runtime_status() -> dict:
    try:
        import qlib  # type: ignore
    except Exception as exc:
        return {"imported": False, "adopted": False, "reason": exc.__class__.__name__}
    return {
        "imported": True,
        "version": getattr(qlib, "__version__", "unknown"),
        "adopted": False,
        "reason": "Qlib's equity data stack is not used; published model algorithms are adapted for a single FX target",
    }


def reject_equity_spec(spec: dict) -> None:
    markers = {str(key).lower() for key in spec} | {str(value).lower() for value in spec.values() if isinstance(value, str)}
    if markers & EQUITY_MARKERS or spec.get("cross_sectional_rank"):
        raise EquityAssumptionError("cross-sectional equity labels and calendars are rejected")
    if isinstance(spec.get("label"), str) and "rank" in spec["label"].lower():
        raise EquityAssumptionError("rank labels are not FX execution outcomes")


def align_fx_label(label: pd.Series, decision_times) -> np.ndarray:
    """Exact timestamp alignment. No forward fill and no cross-sectional level."""
    if isinstance(label.index, pd.MultiIndex):
        raise EquityAssumptionError("multi-instrument Qlib indexes are not accepted")
    values = label.copy()
    if getattr(values.to_numpy(), "ndim", 1) != 1:
        raise EquityAssumptionError("label must be one-dimensional")
    target_index = pd.DatetimeIndex(decision_times)
    if values.index.has_duplicates:
        raise AlignmentError("duplicate label timestamps")
    aligned = values.reindex(target_index)
    if aligned.isna().any():
        raise AlignmentError("label timestamps do not match decisions; refusing to fill")
    return aligned.to_numpy(dtype=float)
