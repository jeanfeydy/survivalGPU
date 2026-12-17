"""Tests of the penalized CoxPHSurvivalAnalysis, built step by step.

M1 step 2: the model turns `alpha` into penalty blocks, and a single
penalty tensor is used both by the optimizer and by the statistics
(penalty_, edf_), and is passed on to the bootstrap.
"""

import numpy as np
import pytest
import torch
from survivalgpu import CoxPHSurvivalAnalysis
from survivalgpu.penalties import (
    QuadraticPenalty,
    penalties_from_alpha,
    penalty_matrix,
)

D = 3


def make_data(seed=0, n=300):
    """(start=0, stop] data with a real signal on the 3 covariates."""
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, D))
    risk = np.exp(X @ np.array([0.8, -0.5, 0.3]))
    stop = np.ceil(rng.exponential(10 / risk)).clip(1, 60).astype(np.int64)
    event = (rng.random(n) < 0.8).astype(np.int64)
    return X, stop, event


def fit(X, stop, event, **kwargs):
    init = kwargs.pop("init", None)
    model = CoxPHSurvivalAnalysis(device="cpu", **kwargs)
    model.fit(X, stop, event=event, init=init)
    return model


def unpenalized_score(X, stop, event, beta):
    """Gradient of the *unpenalized* log-likelihood at beta (no Newton step)."""
    return fit(X, stop, event, init=beta, maxiter=0).score_[0]


ALPHAS = {
    "scalar": 20.0,
    "vector": np.array([0.0, 20.0, 50.0]),
    "matrix": 50.0 * np.array([[1.0, -1, 0], [-1, 2, -1], [0, -1, 1]]),
}


# The penalty tensor ====================================================================


@pytest.mark.parametrize("alpha", ALPHAS.values(), ids=ALPHAS.keys())
@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_penalty_tensor_is_the_sum_of_the_blocks(alpha, dtype):
    model = CoxPHSurvivalAnalysis(alpha=alpha, dtype=dtype, device="cpu")
    P = model._penalty_tensor(D)

    assert P.dtype == (torch.float32 if dtype == np.float32 else torch.float64)
    expected = penalty_matrix(penalties_from_alpha(alpha, D), D)
    np.testing.assert_allclose(P.numpy(), expected, rtol=1e-6)


def test_no_penalty():
    X, stop, event = make_data()
    model = fit(X, stop, event)
    assert model._penalties(D) == []
    np.testing.assert_array_equal(model.penalty_, 0.0)
    np.testing.assert_allclose(model.edf_, D)


# The optimizer and the statistics use the same penalty =================================


@pytest.mark.parametrize("alpha", ALPHAS.values(), ids=ALPHAS.keys())
def test_optimum_is_stationary_for_the_same_penalty(alpha):
    """At the optimum, ∇loglik(β) = P β, with the P used for penalty_.

    If the optimizer and the statistics read two different penalties, the
    optimum would be stationary for one of them only.
    """
    X, stop, event = make_data()
    model = fit(X, stop, event, alpha=alpha)
    beta = model.coef_[0]
    P = penalty_matrix(model._penalties(D), D)

    np.testing.assert_allclose(
        unpenalized_score(X, stop, event, beta), P @ beta, atol=1e-6
    )
    np.testing.assert_allclose(
        model.penalty_[0], 0.5 * beta @ P @ beta, rtol=1e-8
    )


def test_free_covariate_stays_unpenalized():
    """alpha = [0, 20, 50]: covariate 0 has no block, its score is 0 at the optimum."""
    X, stop, event = make_data()
    model = fit(X, stop, event, alpha=ALPHAS["vector"])
    assert [b.name for b in model._penalties(D)] == ["ridge_1", "ridge_2"]

    score = unpenalized_score(X, stop, event, model.coef_[0])
    assert abs(score[0]) < 1e-6
    assert abs(score[1]) > 1e-3  # the penalized ones are pulled away from 0


# The legacy `alpha` formats ============================================================


def test_scalar_vector_and_matrix_alpha_give_the_same_fit():
    """One block, three blocks, or a full matrix: same P, hence same fit."""
    X, stop, event = make_data()
    fits = [
        fit(X, stop, event, alpha=alpha)
        for alpha in (2.0, np.full(D, 2.0), 2.0 * np.eye(D))
    ]
    for other in fits[1:]:
        np.testing.assert_allclose(other.coef_, fits[0].coef_, rtol=1e-10)
        np.testing.assert_allclose(other.edf_, fits[0].edf_, rtol=1e-10)


def test_non_symmetric_matrix_alpha_is_symmetrized():
    """βᵀAβ only depends on (A + Aᵀ)/2: same fit and same statistics."""
    X, stop, event = make_data()
    A = np.array([[4.0, 2.0, 0.0], [0.0, 4.0, 2.0], [0.0, 0.0, 4.0]])
    a = fit(X, stop, event, alpha=A)
    b = fit(X, stop, event, alpha=(A + A.T) / 2)

    np.testing.assert_allclose(a.coef_, b.coef_, rtol=1e-10)
    np.testing.assert_allclose(a.penalty_, b.penalty_, rtol=1e-10)
    np.testing.assert_allclose(a.edf_, b.edf_, rtol=1e-10)


@pytest.mark.parametrize("alpha", [np.ones(2), np.ones((2, 2))])
def test_wrong_alpha_shape_fails_at_fit(alpha):
    """A vector or square matrix of the wrong size: clear error at fit.

    (A non-square matrix is already rejected by the type check of __init__.)
    """
    X, stop, event = make_data()
    with pytest.raises(ValueError, match="alpha should have shape"):
        fit(X, stop, event, alpha=alpha)


# The bootstrap receives the same penalty ===============================================


def test_identity_resample_reproduces_the_main_fit():
    """A "resample" that takes every patient once is the original data.

    Its fit must then match the main fit, which requires the bootstrap to
    use the same penalty tensor (passed as `penalty_tensor` by `fit`).
    """
    X, stop, event = make_data()
    n = len(stop)
    model = CoxPHSurvivalAnalysis(
        alpha=ALPHAS["vector"], nbootstraps=1, batchsize=1, device="cpu"
    )
    model.fit(
        X,
        stop,
        event=event,
        patient=np.arange(n),
        bootstrap_indices=[torch.arange(n).view(1, n)],
    )
    np.testing.assert_allclose(
        model.bootstrap_coef_[0], model.coef_, rtol=1e-10
    )
    np.testing.assert_allclose(model.bootstrap_edf_[0], model.edf_, rtol=1e-10)


# M1 step 3: penalty and edf of each block ==============================================


@pytest.mark.parametrize(
    ("alpha", "names"),
    [
        (0.0, []),
        (ALPHAS["scalar"], ["ridge"]),
        (ALPHAS["vector"], ["ridge_1", "ridge_2"]),
        (ALPHAS["matrix"], ["matrix"]),
    ],
    ids=["none", "scalar", "vector", "matrix"],
)
def test_block_names_and_shapes(alpha, names):
    X, stop, event = make_data()
    model = fit(X, stop, event, alpha=alpha)
    assert model.penalty_names_ == names
    assert model.penalty_by_block_.shape == (1, len(names))
    assert model.edf_by_block_.shape == (1, len(names))


def test_block_penalty_by_hand():
    """penalty_by_block_[j] = ½ θ_j β[idx_j]ᵀ S_j β[idx_j], and they add up to penalty_."""
    X, stop, event = make_data()
    model = fit(X, stop, event, alpha=ALPHAS["vector"])
    beta = model.coef_[0]

    # Blocks ridge_1 (θ=20) and ridge_2 (θ=50), each on one coefficient:
    np.testing.assert_allclose(
        model.penalty_by_block_[0],
        [0.5 * 20.0 * beta[1] ** 2, 0.5 * 50.0 * beta[2] ** 2],
        rtol=1e-10,
    )
    np.testing.assert_allclose(
        model.penalty_by_block_.sum(axis=1), model.penalty_, rtol=1e-10
    )


def test_block_edf_by_hand():
    """edf of a block = Σ_{d in block} [I - H⁻¹ P]_dd, from the fitted imat_."""
    X, stop, event = make_data()
    model = fit(X, stop, event, alpha=ALPHAS["vector"])
    P = penalty_matrix(model._penalties(D), D)
    edf_per_coef = np.diag(np.eye(D) - model.imat_[0] @ P)

    np.testing.assert_allclose(
        model.edf_by_block_[0], edf_per_coef[[1, 2]], rtol=1e-8
    )


def test_block_edf_adds_up_with_free_coefficients():
    """Disjoint blocks: edf_ = (number of free coefficients) + Σ block edfs.

    A free coefficient has an edf of exactly 1, and each penalized one has
    an edf in (0, 1): the stronger the penalty, the smaller.
    """
    X, stop, event = make_data()
    model = fit(X, stop, event, alpha=ALPHAS["vector"])
    edf_blocks = model.edf_by_block_[0]

    np.testing.assert_allclose(model.edf_[0], 1 + edf_blocks.sum(), rtol=1e-10)
    assert np.all((edf_blocks > 0) & (edf_blocks < 1))
    assert edf_blocks[1] < edf_blocks[0]  # θ = 50 shrinks more than θ = 20


def test_block_edf_vanishes_for_a_huge_penalty():
    X, stop, event = make_data()
    model = fit(X, stop, event, alpha=np.array([0.0, 0.0, 1e8]))
    np.testing.assert_allclose(model.edf_by_block_[0], [0.0], atol=1e-4)
    np.testing.assert_allclose(model.edf_[0], 2.0, atol=1e-4)


def test_overlapping_blocks_count_shared_coefficients_twice():
    """A matrix block is one block over all D coefficients: its edf is edf_."""
    X, stop, event = make_data()
    model = fit(X, stop, event, alpha=ALPHAS["matrix"])
    np.testing.assert_allclose(model.edf_by_block_[0], model.edf_, rtol=1e-10)


def test_block_stats_do_not_depend_on_doscale():
    X, stop, event = make_data()
    X[:, 2] *= 100  # one badly scaled covariate
    alpha = np.array([5.0, 0.0, 0.002])
    a = fit(X, stop, event, alpha=alpha, doscale=False)
    b = fit(X, stop, event, alpha=alpha, doscale=True)
    np.testing.assert_allclose(
        a.penalty_by_block_, b.penalty_by_block_, rtol=1e-6
    )
    np.testing.assert_allclose(a.edf_by_block_, b.edf_by_block_, rtol=1e-6)


def test_block_stats_per_batch():
    """Two independent batches: one row of block statistics per batch."""
    X, stop, event = make_data()
    batch = np.arange(len(stop)) % 2
    model = CoxPHSurvivalAnalysis(alpha=ALPHAS["vector"], device="cpu")
    model.fit(X, stop, event=event, patient=np.arange(len(stop)), batch=batch)

    assert model.penalty_by_block_.shape == (2, 2)
    np.testing.assert_allclose(
        model.penalty_by_block_.sum(axis=1), model.penalty_, rtol=1e-10
    )
    assert not np.allclose(model.edf_by_block_[0], model.edf_by_block_[1])


# M2: CoxPHSurvivalAnalysis accepts the blocks themselves ===============================


def test_blocks_as_alpha_give_the_same_fit_as_the_array():
    X, stop, event = make_data()
    blocks = [
        QuadraticPenalty(indices=[1], S=[[1.0]], theta=20.0, name="b1"),
        QuadraticPenalty(indices=[2], S=[[1.0]], theta=50.0, name="b2"),
    ]
    a = fit(X, stop, event, alpha=blocks)
    b = fit(X, stop, event, alpha=ALPHAS["vector"])

    assert a.penalty_names_ == ["b1", "b2"]
    np.testing.assert_array_equal(a.coef_, b.coef_)
    np.testing.assert_array_equal(a.edf_by_block_, b.edf_by_block_)


# M3: several penalties in a single batched fit =========================================

GRID_ATTRS = {
    # grid attribute: matching attribute of a single fit
    "coef_grid_": "coef_",
    "std_grid_": "std_",
    "loglik_grid_": "loglik_",
    "penalty_grid_": "penalty_",
    "edf_grid_": "edf_",
    "penalty_by_block_grid_": "penalty_by_block_",
    "edf_by_block_grid_": "edf_by_block_",
    "hessian_grid_": "hessian_",
    "imat_grid_": "imat_",
}


def ridge_blocks(theta_1, theta_2):
    """Two ridge blocks, on covariates 1 and 2 (covariate 0 is free)."""
    return [
        QuadraticPenalty(indices=[1], S=[[1.0]], theta=theta_1, name="r1"),
        QuadraticPenalty(indices=[2], S=[[1.0]], theta=theta_2, name="r2"),
    ]


GRIDS = {
    "scalar": ([0.1, 1.0, 10.0, 100.0], {}),
    "blocks": (
        [ridge_blocks(t1, t2) for t1, t2 in [(1, 0), (5, 50), (100, 1)]],
        {},
    ),
    "doscale": ([0.1, 10.0, 1000.0], {"doscale": True}),
}


@pytest.mark.parametrize(
    ("alphas", "kwargs"), GRIDS.values(), ids=GRIDS.keys()
)
def test_grid_matches_sequential_fits(alphas, kwargs):
    """Fitting L penalties at once == L separate fits."""
    X, stop, event = make_data()
    if kwargs.get("doscale"):
        X[:, 2] *= 100
    grid = CoxPHSurvivalAnalysis(device="cpu", **kwargs).fit_grid(
        X, stop, event=event, alphas=alphas
    )
    for l, alpha in enumerate(alphas):
        single = fit(X, stop, event, alpha=alpha, **kwargs)
        for grid_attr, attr in GRID_ATTRS.items():
            np.testing.assert_allclose(
                getattr(grid, grid_attr)[l],
                getattr(single, attr),
                rtol=1e-10,
                atol=1e-12,
                err_msg=f"{grid_attr}[{l}]",
            )


def test_grid_with_batches():
    X, stop, event = make_data()
    batch = np.arange(len(stop)) % 2
    patient = np.arange(len(stop))
    alphas = [1.0, 30.0]
    grid = CoxPHSurvivalAnalysis(device="cpu").fit_grid(
        X, stop, event=event, patient=patient, batch=batch, alphas=alphas
    )
    assert grid.coef_grid_.shape == (2, 2, D)
    for l, alpha in enumerate(alphas):
        single = CoxPHSurvivalAnalysis(alpha=alpha, device="cpu")
        single.fit(X, stop, event=event, patient=patient, batch=batch)
        np.testing.assert_allclose(
            grid.coef_grid_[l], single.coef_, rtol=1e-10
        )
        np.testing.assert_allclose(grid.edf_grid_[l], single.edf_, rtol=1e-10)


def test_grid_thetas_names_and_edf_path():
    X, stop, event = make_data()
    alphas = [ridge_blocks(t, t) for t in (0.0, 1.0, 10.0, 1e3, 1e8)]
    grid = CoxPHSurvivalAnalysis(device="cpu").fit_grid(
        X, stop, event=event, alphas=alphas
    )
    assert grid.penalty_names_ == ["r1", "r2"]
    np.testing.assert_array_equal(
        grid.theta_grid_[:, 0], [0.0, 1.0, 10.0, 1e3, 1e8]
    )

    # θ = 0 is the unpenalized fit; the edf then decreases from D down to 1
    # (only covariate 0 stays free):
    np.testing.assert_allclose(grid.coef_grid_[0], fit(X, stop, event).coef_)
    edf = grid.edf_grid_[:, 0]
    np.testing.assert_allclose(edf[0], D)
    assert np.all(np.diff(edf) < 0)
    np.testing.assert_allclose(edf[-1], 1.0, atol=1e-4)


def test_grid_needs_the_same_blocks():
    X, stop, event = make_data()
    model = CoxPHSurvivalAnalysis(device="cpu")
    with pytest.raises(ValueError, match="same blocks"):
        # 0.0 gives no block at all, 1.0 gives one "ridge" block:
        model.fit_grid(X, stop, event=event, alphas=[0.0, 1.0])
    with pytest.raises(ValueError, match="at least one"):
        model.fit_grid(X, stop, event=event, alphas=[])
