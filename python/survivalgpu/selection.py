"""Criteria to select the strength θ of the penalties on a grid.

All the criteria are "lower is better", and are computed from the results of
a penalized fit: the unpenalized log-likelihood loglik(β̂), the effective degrees
of freedom, the penalty ½ β̂ᵀ S β̂ and the penalized Hessian H + S.

- AIC and BIC trade the fit loglik(β̂) against the edf.
- REML (more precisely LAML, the Laplace approximate marginal likelihood of
  Wood, Pya & Säfken, 2016) sees the penalty as a Gaussian prior
  β ~ N(0, S⁻) and maximizes the marginal likelihood of the data. We return
  its negative log, up to a constant, so that it is minimized like AIC/BIC.
"""

import numpy as np


def aic(loglik, edf):
    """Akaike information criterion: -2 loglik + 2 edf."""
    return -2 * np.asarray(loglik) + 2 * np.asarray(edf)


def bic(loglik, edf, n_events):
    """Bayesian information criterion: -2 loglik + log(n_events) edf.

    As in the WCE model, the sample size is the number of events (Volinsky &
    Raftery, 2000): in a Cox model, censored patients carry little information.
    """
    return -2 * np.asarray(loglik) + np.log(n_events) * np.asarray(edf)


def laml(*, loglik, penalty, hessian, log_det_penalty):
    """Laplace approximate negative log marginal likelihood (REML score).

        V(θ) = -loglik(β̂) + ½ β̂ᵀ S β̂ + ½ log|H + S| - ½ log|S|₊

    This is -log ∫ exp(loglik(β)) N(β; 0, S⁻) dβ, up to a constant that only
    depends on the dimension of the null space of S: the scores of models
    with different penalty blocks are not comparable.

    Args:
        loglik ((..., ) array): unpenalized log-likelihood loglik(β̂).
        penalty ((...,) array): ½ β̂ᵀ S β̂.
        hessian ((..., D, D) array): penalized Hessian H + S, symmetric
            positive definite.
        log_det_penalty ((...,) array): log |S|₊, see
            `penalties.log_pseudo_det`. -inf (a block with θ = 0) gives a
            score of +inf: an infinitely flat prior has no marginal likelihood.

    Returns:
        (...,) array: V, to be minimized.
    """
    sign, log_det_hessian = np.linalg.slogdet(np.asarray(hessian))
    if np.any(sign <= 0):
        msg = "The penalized Hessian H + S should be positive definite."
        raise ValueError(msg)
    return (
        -np.asarray(loglik)
        + np.asarray(penalty)
        + 0.5 * log_det_hessian
        - 0.5 * np.asarray(log_det_penalty)
    )
