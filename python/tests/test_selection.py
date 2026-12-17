"""Tests of the selection criteria (M4): AIC, BIC and REML on a grid of θ."""

import numpy as np
import pytest
from survivalgpu import CoxPHSurvivalAnalysis
from survivalgpu.penalties import QuadraticPenalty
from survivalgpu.selection import aic, bic, laml

# The formulas ==========================================================================


def test_aic_bic_by_hand():
    assert aic(-100.0, 3.0) == 206.0
    assert bic(-100.0, 3.0, np.e**2) == pytest.approx(206.0)
    # Broadcasting: a (L, n_batch) grid with one number of events per batch.
    np.testing.assert_allclose(
        bic(np.zeros((2, 3)), np.ones((2, 3)), np.array([1.0, np.e, np.e**2])),
        [[0.0, 1.0, 2.0], [0.0, 1.0, 2.0]],
    )


def test_laml_by_hand():
    # 1 coefficient: V = -loglik + pen + ½ log(h) - ½ log|S|₊
    v = laml(
        loglik=-10.0, penalty=0.5, hessian=[[np.e**2]], log_det_penalty=1.0
    )
    assert v == pytest.approx(10.0 + 0.5 + 1.0 - 0.5)


def test_laml_flat_prior_is_infinite():
    v = laml(
        loglik=-10.0, penalty=0.0, hessian=[[2.0]], log_det_penalty=-np.inf
    )
    assert v == np.inf


def test_laml_needs_a_positive_definite_hessian():
    with pytest.raises(ValueError, match="positive definite"):
        laml(loglik=0.0, penalty=0.0, hessian=[[-1.0]], log_det_penalty=0.0)


# REML is the Laplace approximation of the marginal likelihood ==========================


def one_covariate_data(seed=1, n=80):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, 1))
    risk = np.exp(0.5 * X[:, 0])
    stop = np.ceil(rng.exponential(10 / risk)).clip(1, 60).astype(np.int64)
    event = (rng.random(n) < 0.8).astype(np.int64)
    return X, stop, event


def ridge_grid(thetas, n_coef=1):
    return [
        [
            QuadraticPenalty(
                indices=np.arange(n_coef), S=np.eye(n_coef), theta=t
            )
        ]
        for t in thetas
    ]


def test_reml_matches_the_exact_marginal_likelihood():
    """With one coefficient, -log ∫ exp(loglik(β)) N(β; 0, 1/θ) dβ by quadrature.

    LAML is its Laplace approximation: with a near-Gaussian likelihood, both
    agree closely, constants included, for every θ.
    """
    X, stop, event = one_covariate_data()
    thetas = np.logspace(-1, 3, 9)
    grid = CoxPHSurvivalAnalysis(device="cpu").fit_grid(
        X, stop, event=event, alphas=ridge_grid(thetas)
    )

    # loglik(β) on a fine grid of β, wide enough to hold every posterior:
    mle = CoxPHSurvivalAnalysis(device="cpu")
    mle.fit(X, stop, event=event)
    b_hat, sd = mle.coef_[0, 0], 1 / np.sqrt(mle.hessian_[0, 0, 0])
    betas = np.linspace(min(0, b_hat) - 10 * sd, max(0, b_hat) + 10 * sd, 201)
    loglik = []
    for b in betas:  # maxiter=0: loglik at init, no Newton step
        model = CoxPHSurvivalAnalysis(device="cpu", maxiter=0)
        model.fit(X, stop, event=event, init=np.array([b]))
        loglik.append(model.loglik_[0])
    loglik = np.array(loglik)

    for theta, v in zip(thetas, grid.reml_grid_[:, 0], strict=True):
        log_integrand = (
            loglik + 0.5 * np.log(theta / (2 * np.pi)) - 0.5 * theta * betas**2
        )
        m = log_integrand.max()
        y = np.exp(log_integrand - m)
        integral = np.sum((y[1:] + y[:-1]) / 2 * np.diff(betas))  # trapezoids
        exact = -(m + np.log(integral))
        assert v == pytest.approx(exact, abs=1e-3), f"theta={theta}"


# Scores and selection in fit_grid ======================================================


def three_covariate_data(seed=0, n=300):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, 3))
    risk = np.exp(X @ np.array([0.8, -0.5, 0.3]))
    stop = np.ceil(rng.exponential(10 / risk)).clip(1, 60).astype(np.int64)
    event = (rng.random(n) < 0.8).astype(np.int64)
    return X, stop, event


THETAS = np.logspace(-2, 4, 13)


def test_scores_are_computed_from_the_grid_results():
    X, stop, event = three_covariate_data()
    grid = CoxPHSurvivalAnalysis(device="cpu").fit_grid(
        X, stop, event=event, alphas=ridge_grid(THETAS, 3)
    )
    assert grid.n_events_ == [event.sum()]
    np.testing.assert_allclose(
        grid.aic_grid_, -2 * grid.loglik_grid_ + 2 * grid.edf_grid_
    )
    np.testing.assert_allclose(
        grid.bic_grid_,
        -2 * grid.loglik_grid_ + np.log(event.sum()) * grid.edf_grid_,
    )
    # log |θ I_3|₊ = 3 log θ:
    _, logdet_h = np.linalg.slogdet(grid.hessian_grid_)
    np.testing.assert_allclose(
        grid.reml_grid_,
        -grid.loglik_grid_
        + grid.penalty_grid_
        + 0.5 * logdet_h
        - 1.5 * np.log(THETAS)[:, None],
    )


@pytest.mark.parametrize("criterion", ["aic", "bic", "reml"])
def test_best_index_minimizes_the_criterion(criterion):
    X, stop, event = three_covariate_data()
    grid = CoxPHSurvivalAnalysis(device="cpu").fit_grid(
        X, stop, event=event, alphas=ridge_grid(THETAS, 3), criterion=criterion
    )
    scores = getattr(grid, f"{criterion}_grid_")
    assert grid.criterion_ == criterion
    np.testing.assert_array_equal(grid.best_index_, scores.argmin(axis=0))
    np.testing.assert_array_equal(
        grid.best_theta_, THETAS[grid.best_index_, None]
    )


def test_reml_choice_for_a_ridge():
    """At the REML optimum of a ridge, θ = edf of the block / ‖β‖².

    (This is the fixed point of the Fellner-Schall update, used in M6.) On a
    grid with steps of 10^0.1 = +26%, the best θ is close to it.
    """
    X, stop, event = three_covariate_data()
    thetas = np.logspace(-1, 2, 31)
    grid = CoxPHSurvivalAnalysis(device="cpu").fit_grid(
        X, stop, event=event, alphas=ridge_grid(thetas, 3)
    )
    best = grid.best_index_[0]
    beta = grid.coef_grid_[best, 0]
    edf = grid.edf_by_block_grid_[best, 0, 0]
    assert grid.best_theta_[0, 0] == pytest.approx(
        edf / (beta @ beta), rel=0.15
    )


def test_selection_per_batch():
    X, stop, event = three_covariate_data()
    batch = np.arange(len(stop)) % 2
    grid = CoxPHSurvivalAnalysis(device="cpu").fit_grid(
        X,
        stop,
        event=event,
        patient=np.arange(len(stop)),
        batch=batch,
        alphas=ridge_grid(THETAS, 3),
    )
    assert grid.reml_grid_.shape == (len(THETAS), 2)
    np.testing.assert_array_equal(
        grid.n_events_, [event[batch == 0].sum(), event[batch == 1].sum()]
    )
    assert grid.best_index_.shape == (2,)
