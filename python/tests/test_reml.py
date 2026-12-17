"""Tests of the REML selection of θ with the Fellner-Schall iterations (M6)."""

import numpy as np
import pytest
from survivalgpu import CoxPHSurvivalAnalysis
from survivalgpu.penalties import (
    QuadraticPenalty,
    penalty_matrix,
    pinv_traces,
    with_thetas,
)
from survivalgpu.selection import fellner_schall_update
from survivalgpu.wce_features import difference_penalty

# The pieces of the update ==============================================================


def test_with_thetas_replaces_theta_only():
    blocks = [QuadraticPenalty(indices=[0], S=[[1.0]], theta=1.0, name="a")]
    (new,) = with_thetas(blocks, [7.0])
    assert new.theta == 7.0
    assert new.name == "a"
    assert blocks[0].theta == 1.0  # the original blocks are not modified


def _pinv_traces_by_hand(blocks, n_coef):
    S_pinv = np.linalg.pinv(penalty_matrix(blocks, n_coef), hermitian=True)
    return [
        np.trace(S_pinv[np.ix_(b.indices, b.indices)] @ b.S) for b in blocks
    ]


def test_pinv_traces_disjoint_blocks():
    blocks = [
        QuadraticPenalty(indices=[0, 1], S=np.eye(2), theta=4.0),
        QuadraticPenalty(
            indices=[2, 3, 4, 5], S=difference_penalty(n_atoms=4), theta=0.5
        ),
    ]
    traces = pinv_traces(blocks, 6)
    np.testing.assert_allclose(traces, [2 / 4.0, 2 / 0.5])  # rank / θ
    np.testing.assert_allclose(traces, _pinv_traces_by_hand(blocks, 6))


def test_pinv_traces_overlapping_blocks():
    blocks = [
        QuadraticPenalty(
            indices=[0, 1, 2], S=difference_penalty(n_atoms=3), theta=5.0
        ),
        QuadraticPenalty(indices=[0, 1, 2], S=np.eye(3), theta=0.1),
    ]
    np.testing.assert_allclose(
        pinv_traces(blocks, 3), _pinv_traces_by_hand(blocks, 3), rtol=1e-8
    )


def test_pinv_traces_needs_positive_thetas():
    with pytest.raises(ValueError, match="θ > 0"):
        pinv_traces([QuadraticPenalty(indices=[0], S=[[1.0]], theta=0.0)], 1)


def test_fellner_schall_update_by_hand():
    # Ridge on 2 coefficients: θ <- θ (2/θ - tr H⁻¹) / ‖β‖² = (2 - θ tr H⁻¹) / ‖β‖²
    new = fellner_schall_update(
        theta=[4.0], trace_pinv=[0.5], trace_imat=[0.1], quad=[2.0]
    )
    np.testing.assert_allclose(new, [4.0 * (0.5 - 0.1) / 2.0])
    # β in the null space of S_j: infinite penalty; numerator <= 0: no penalty.
    assert (
        fellner_schall_update(
            theta=1.0, trace_pinv=1.0, trace_imat=0.5, quad=0.0
        )
        == np.inf
    )
    assert (
        fellner_schall_update(
            theta=1.0, trace_pinv=0.5, trace_imat=0.7, quad=1.0
        )
        == 0.0
    )


# Data ==================================================================================


def make_data(coef=(0.8, -0.5, 0.3), seed=0, n=300):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, len(coef)))
    risk = np.exp(X @ np.array(coef))
    stop = np.ceil(rng.exponential(10 / risk)).clip(1, 60).astype(np.int64)
    event = (rng.random(n) < 0.8).astype(np.int64)
    return X, stop, event


def ridge(indices, theta=1.0, name="ridge"):
    k = len(indices)
    return QuadraticPenalty(
        indices=indices, S=np.eye(k), theta=theta, name=name
    )


# Newton converges in fewer than 8 iterations on these small problems: 10
# instead of the default 20 halves the run time, with the same results.
MAXITER = 10


def fit_reml(X, stop, event, blocks, **kwargs):
    model_kwargs = {k: kwargs.pop(k) for k in ("doscale",) if k in kwargs}
    model = CoxPHSurvivalAnalysis(
        alpha=blocks, device="cpu", maxiter=MAXITER, **model_kwargs
    )
    return model.fit_reml(X, stop, event=event, **kwargs)


def reml_on_grid(X, stop, event, blocks_grid):
    return CoxPHSurvivalAnalysis(device="cpu", maxiter=MAXITER).fit_grid(
        X, stop, event=event, alphas=blocks_grid
    )


# One REML fit of each kind, shared by the tests below (module scope: computed
# once). The tests must not modify them.


@pytest.fixture(scope="module")
def data():
    return make_data()


@pytest.fixture(scope="module")
def ridge_fit(data):
    return fit_reml(*data, [ridge([0, 1, 2])])


@pytest.fixture(scope="module")
def two_blocks():
    return [ridge([0], name="a"), ridge([1, 2], name="b")]


@pytest.fixture(scope="module")
def two_blocks_fit(data, two_blocks):
    return fit_reml(*data, two_blocks)


# fit_reml ==============================================================================


def test_ridge_reaches_the_fixed_point(ridge_fit):
    """At convergence, θ = edf of the block / ‖β‖² (the Fellner-Schall fixed point)."""
    model = ridge_fit
    assert model.converged_
    beta = model.coef_[0]
    np.testing.assert_allclose(
        model.theta_[0, 0],
        model.edf_by_block_[0, 0] / (beta @ beta),
        rtol=1e-6,
    )


def test_ridge_agrees_with_the_reml_grid(data, ridge_fit):
    """The Fellner-Schall fixed point neglects how H depends on β: it is close
    to, but not exactly at, the minimum of the REML score (0.2% here)."""
    model = ridge_fit
    thetas = np.linspace(2.9, 3.3, 21)  # steps of 0.6% around the optimum
    grid = reml_on_grid(*data, [[ridge([0, 1, 2], t)] for t in thetas])
    best = grid.reml_grid_[:, 0].argmin()
    assert model.theta_[0, 0] == pytest.approx(thetas[best], rel=0.02)
    assert model.reml_[0] <= grid.reml_grid_[best, 0] + 1e-4


def test_two_blocks_agree_with_a_2d_grid(data, two_blocks, two_blocks_fit):
    """Two θ at once: covariate 0 alone, covariates 1 and 2 together."""
    model = two_blocks_fit
    assert model.converged_
    assert model.penalty_names_ == ["a", "b"]

    values = np.logspace(-1, 2, 7)
    grid_blocks = [
        with_thetas(two_blocks, [ta, tb]) for ta in values for tb in values
    ]
    grid = reml_on_grid(*data, grid_blocks)
    # Continuous θ: at least as good as the best point of the 7 x 7 grid.
    assert model.reml_[0] <= grid.reml_grid_.min() + 1e-4


def test_rank_deficient_difference_penalty():
    """A P-spline-like block: smooth coefficients, 2nd-order differences (rank 4)."""
    coef = 0.4 * np.sin(np.linspace(0, np.pi, 6))
    X, stop, event = make_data(
        coef=coef
    )  # n=300: 6 iterations (14 with n=400)
    smooth = QuadraticPenalty(
        indices=np.arange(6),
        S=difference_penalty(n_atoms=6),
        theta=1.0,
        name="smooth",
    )
    model = fit_reml(X, stop, event, [smooth])
    assert model.converged_
    assert not model.at_boundary_.any()

    log_theta = np.log10(model.theta_[0, 0])
    thetas = np.logspace(log_theta - 0.5, log_theta + 0.5, 21)
    grid = reml_on_grid(
        X, stop, event, [with_thetas([smooth], [t]) for t in thetas]
    )
    best = grid.reml_grid_[:, 0].argmin()
    assert model.theta_[0, 0] == pytest.approx(thetas[best], rel=0.15)
    assert model.reml_[0] <= grid.reml_grid_[best, 0] + 1e-4


def test_reml_path_is_decreasing(two_blocks_fit):
    model = two_blocks_fit
    path = model.reml_path_[:, 0]
    assert np.all(np.diff(path) <= 1e-8 * np.abs(path[:-1]))
    assert model.theta_path_.shape == (model.n_iter_ + 1, 1, 2)


def test_final_fit_is_the_fit_with_the_selected_theta(
    data, two_blocks, two_blocks_fit
):
    model = two_blocks_fit
    ref = CoxPHSurvivalAnalysis(
        alpha=with_thetas(two_blocks, model.theta_[0]),
        device="cpu",
        maxiter=MAXITER,
    )
    ref.fit(*data[:2], event=data[2])
    for attr in ("coef_", "loglik_", "edf_", "edf_by_block_", "imat_"):
        np.testing.assert_allclose(
            getattr(model, attr), getattr(ref, attr), rtol=1e-10
        )


def test_one_theta_per_batch():
    """Two batches: each gets its own θ, as if it were fitted alone."""
    # The second batch is simulated with coefficients 3 times smaller:
    X0, stop0, event0 = make_data(n=200, seed=0)
    X1, stop1, event1 = make_data(coef=(0.27, -0.17, 0.1), n=200, seed=1)
    X, stop, event = (
        np.vstack([X0, X1]),
        np.hstack([stop0, stop1]),
        np.hstack([event0, event1]),
    )
    batch = (np.arange(400) >= 200).astype(np.int64)
    model = CoxPHSurvivalAnalysis(
        alpha=[ridge([0, 1, 2])], device="cpu", maxiter=MAXITER
    ).fit_reml(X, stop, event=event, patient=np.arange(400), batch=batch)
    assert model.theta_.shape == (2, 1)
    alone = fit_reml(X1, stop1, event1, [ridge([0, 1, 2])])
    np.testing.assert_allclose(model.theta_[1], alone.theta_[0], rtol=1e-5)
    assert (
        model.theta_[1, 0] > 2 * model.theta_[0, 0]
    )  # smaller effects: more shrinkage


def test_doscale_does_not_change_theta():
    X, stop, event = make_data()
    X[:, 2] *= 100
    blocks = [ridge([0, 1], name="a"), ridge([2], theta=1e-3, name="b")]
    a = fit_reml(X, stop, event, blocks, doscale=False)
    b = fit_reml(X, stop, event, blocks, doscale=True)
    np.testing.assert_allclose(a.theta_, b.theta_, rtol=1e-5)


def test_bounds(data):
    model = fit_reml(*data, [ridge([0, 1, 2])], theta_bounds=(0.01, 0.1))
    np.testing.assert_allclose(model.theta_, 0.1)  # the optimum (~3) is above
    assert model.at_boundary_.all()


def test_errors_and_warning(data):
    X, stop, event = data
    with pytest.raises(ValueError, match="at least one penalty block"):
        CoxPHSurvivalAnalysis(device="cpu").fit_reml(X, stop, event=event)
    with pytest.raises(ValueError, match="theta_bounds"):
        fit_reml(X, stop, event, [ridge([0])], theta_bounds=(1.0, 0.1))
    with pytest.warns(UserWarning, match="did not converge"):
        fit_reml(X, stop, event, [ridge([0, 1, 2])], max_iter=1)
