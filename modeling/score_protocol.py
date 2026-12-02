"""Run-wide Legacy and V2 score definitions, independent of training and batching."""
from __future__ import annotations

import numpy as np

PROTOCOL = "SETA-CCC-MGCL-centered-V2"


def sigmoid(x):
    x = np.asarray(x, dtype=np.float64)
    out = np.empty_like(x)
    positive = x >= 0
    out[positive] = 1.0 / (1.0 + np.exp(-x[positive]))
    exponential = np.exp(x[~positive])
    out[~positive] = exponential / (1.0 + exponential)
    return out


def validate_logits(values, n_events, branch, enabled=True):
    if not enabled:
        return np.full(n_events, np.nan, dtype=np.float64)
    if values is None:
        raise ValueError(f"{branch}: enabled branch requires all {n_events} logits; got None")
    values = np.asarray(values, dtype=np.float64)
    if values.ndim != 1 or len(values) != n_events:
        raise ValueError(f"{branch}: expected a complete ({n_events},) logit vector, got {values.shape}")
    invalid = np.flatnonzero(~np.isfinite(values))
    if invalid.size:
        raise ValueError(f"{branch}: {invalid.size}/{n_events} missing or non-finite logits; "
                         f"first event indices={invalid[:10].tolist()}; cross-branch substitution is forbidden")
    return values


def centered_probability(values, n_events, branch, enabled=True):
    values = validate_logits(values, n_events, branch, enabled)
    if not enabled:
        return np.full(n_events, 0.5), {"enabled": False, "median": None, "std": None, "zero_std": None}
    median = float(np.median(values))
    std = float(np.std(values, ddof=0))
    if not np.isfinite(std):
        raise ValueError(f"{branch}: non-finite population standard deviation")
    if std == 0.0:
        probability = np.full(n_events, 0.5)
    else:
        probability = sigmoid((values - median) / (3.0 * std))
    return probability, {"enabled": True, "median": median, "std": std,
                         "zero_std": std == 0.0, "normalization_events": int(n_events)}


def compute_scores(dgi_logit, mgcl_logit, *, n_events, dgi_enabled=True, mgcl_enabled=True):
    """Call once, after assembling every event in one complete candidate set.

    std uses ddof=0. Disabled branches contribute exactly 0.5 to both protocols.
    No finite-value filtering, missing-value imputation, or chunk normalization.
    """
    if not isinstance(n_events, (int, np.integer)) or n_events <= 0:
        raise ValueError("n_events must be a positive complete-candidate event count")
    dgi = validate_logits(dgi_logit, n_events, "DGI", dgi_enabled)
    mgcl = validate_logits(mgcl_logit, n_events, "MGCL", mgcl_enabled)
    p_dgi, dgi_stats = centered_probability(dgi, n_events, "DGI", dgi_enabled)
    p_mgcl_v2, mgcl_stats = centered_probability(mgcl, n_events, "MGCL", mgcl_enabled)
    p_mgcl_legacy = sigmoid(mgcl) if mgcl_enabled else np.full(n_events, 0.5)
    return {
        "dgi_logit": dgi, "mgcl_logit": mgcl, "p_dgi": p_dgi,
        "p_mgcl_legacy": p_mgcl_legacy, "p_mgcl_v2": p_mgcl_v2,
        "confidence_legacy": 0.5 * p_dgi + 0.5 * p_mgcl_legacy,
        "confidence_v2": 0.5 * p_dgi + 0.5 * p_mgcl_v2,
        "metadata": {"protocol": PROTOCOL, "n_events": int(n_events),
                     "normalization_scope": "complete_candidate_set_in_one_run",
                     "std_ddof": 0, "scale_factor": 3.0,
                     "dgi": dgi_stats, "mgcl": mgcl_stats,
                     "interpretation": "Relative model support, not calibrated communication probability."},
    }
