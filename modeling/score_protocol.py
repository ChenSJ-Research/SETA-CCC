"""CE scores normalized over the complete candidate set, independent of batching."""
from __future__ import annotations

import numpy as np

PROTOCOL = "SETA-CCC-centered"


def sigmoid(x):
    x = np.asarray(x, dtype=np.float64)
    out = np.empty_like(x)
    positive = x >= 0
    out[positive] = 1.0 / (1.0 + np.exp(-x[positive]))
    exponential = np.exp(x[~positive])
    out[~positive] = exponential / (1.0 + exponential)
    return out


def validate_logits(values, n_events, branch):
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


def centered_score(values, n_events, branch):
    values = validate_logits(values, n_events, branch)
    median = float(np.median(values))
    std = float(np.std(values, ddof=0))
    if not np.isfinite(std):
        raise ValueError(f"{branch}: non-finite population standard deviation")
    if std == 0.0:
        score = np.full(n_events, 0.5)
    else:
        score = sigmoid((values - median) / (3.0 * std))
    return score, {"enabled": True, "median": median, "std": std,
                         "zero_std": std == 0.0, "normalization_events": int(n_events)}


def compute_scores(dgi_logit, mgcl_logit, *, n_events):
    """Call once, after assembling every event in one complete candidate set.

    std uses ddof=0. Both self-supervised branches are required.
    No finite-value filtering, missing-value imputation, or chunk normalization.
    """
    if not isinstance(n_events, (int, np.integer)) or n_events <= 0:
        raise ValueError("n_events must be a positive complete-candidate event count")
    dgi = validate_logits(dgi_logit, n_events, "DGI")
    mgcl = validate_logits(mgcl_logit, n_events, "MGCL")
    p_dgi, dgi_stats = centered_score(dgi, n_events, "DGI")
    p_mgcl_centered, mgcl_stats = centered_score(mgcl, n_events, "MGCL")
    p_mgcl_uncentered = sigmoid(mgcl)
    # Preserve established CSV fields, including comparison columns; confidence uses the centered score.
    return {
        "dgi_logit": dgi, "mgcl_logit": mgcl, "p_dgi": p_dgi,
        "p_mgcl_legacy": p_mgcl_uncentered, "p_mgcl_v2": p_mgcl_centered,
        "confidence_legacy": 0.5 * p_dgi + 0.5 * p_mgcl_uncentered,
        "confidence_v2": 0.5 * p_dgi + 0.5 * p_mgcl_centered,
        "metadata": {"protocol": PROTOCOL, "n_events": int(n_events),
                     "normalization_scope": "complete_candidate_set_in_one_run",
                     "std_ddof": 0, "scale_factor": 3.0,
                     "dgi": dgi_stats, "mgcl": mgcl_stats,
                     "interpretation": "Relative model support, not calibrated communication probability."},
    }
