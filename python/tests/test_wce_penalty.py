"""Tests of the penalty blocks built by WCESurvivalAnalysis (M2).

The Cox coefficients of a WCE model are [covariates..., WCE atoms...]. The
model builds the blocks: the ridge on the covariates (from the `alpha` of
its Cox model) and the P-spline block "wce" on the atoms (from
`lambda_pspline`), and passes them to the Cox model.
"""

import numpy as np
import pytest
from survivalgpu import (
    ConstantCovariate,
    CoxPHSurvivalAnalysis,
    WCECovariate,
    WCESurvivalAnalysis,
    simulate_dataset,
)
from survivalgpu.penalties import penalty_matrix
from survivalgpu.wce_features import difference_penalty

N_COV = 2
NKNOTS = 8
N_ATOMS = NKNOTS + 3 + 1  # cubic B-splines, unconstrained


def wce_model(n_covariates=N_COV, covariate_alpha=0.0, **kwargs):
    """A WCE model whose blocks can be built without fitting it."""
    kwargs = {
        "cutoff": 60,
        "nknots": NKNOTS,
        "knot_placement": "uniform",
        **kwargs,
    }
    model = WCESurvivalAnalysis(
        survival_model=CoxPHSurvivalAnalysis(alpha=covariate_alpha), **kwargs
    )
    model.n_covariates = n_covariates  # normally set by fit()
    return model


# Building the blocks (no fit, no pykeops) ============================================


@pytest.mark.parametrize(
    ("n_covariates", "covariate_alpha", "lam", "names"),
    [
        (N_COV, 1.0, 10.0, ["ridge", "wce"]),
        (N_COV, np.array([0.0, 3.0]), 10.0, ["ridge_1", "wce"]),
        (N_COV, 1.0, 0.0, ["ridge"]),
        (N_COV, 0.0, 0.0, []),
        (0, 0.0, 10.0, ["wce"]),
        (0, 1.0, 10.0, ["wce"]),  # no covariates: their alpha is ignored
    ],
)
def test_blocks_for_each_configuration(
    n_covariates, covariate_alpha, lam, names
):
    model = wce_model(n_covariates, covariate_alpha)
    blocks = model._penalties_for(NKNOTS, lam)
    assert [b.name for b in blocks] == names


def test_wce_block_sits_after_the_covariates():
    (_, wce) = wce_model(covariate_alpha=1.0)._penalties_for(NKNOTS, 10.0)
    np.testing.assert_array_equal(
        wce.indices, np.arange(N_COV, N_COV + N_ATOMS)
    )
    assert wce.theta == 10.0
    np.testing.assert_array_equal(wce.S, difference_penalty(n_atoms=N_ATOMS))


@pytest.mark.parametrize(
    ("constrained", "n_atoms", "rank"),
    [
        (None, N_ATOMS, N_ATOMS - 2),  # d=2: straight lines are not penalized
        (
            "right",
            N_ATOMS - 2,
            N_ATOMS - 2,
        ),  # two atoms set to 0: no free line
    ],
)
def test_wce_block_size_and_rank(constrained, n_atoms, rank):
    model = wce_model(constrained=constrained)
    (wce,) = model._penalties_for(NKNOTS, 10.0)
    assert wce.S.shape == (n_atoms, n_atoms)
    assert wce.rank == rank


def test_same_matrix_as_the_former_full_penalty():
    """The blocks add up to the matrix that _full_penalty used to build."""
    model = wce_model(covariate_alpha=1.0)
    n_full = N_COV + N_ATOMS
    P = penalty_matrix(model._penalties_for(NKNOTS, 10.0), n_full)

    expected = np.zeros((n_full, n_full))
    expected[:N_COV, :N_COV] = np.eye(N_COV)
    expected[N_COV:, N_COV:] = 10.0 * difference_penalty(n_atoms=N_ATOMS)
    np.testing.assert_array_equal(P, expected)


# Fitting (needs pykeops) =============================================================


def wce_data(n_patients=100, max_time=80):
    dose = WCECovariate(
        name="dose",
        values=[1, 2],
        scenario_name="bi_linear_scenario",
        HR_target=3.0,
    )
    sex = ConstantCovariate(
        name="sex", values=[0, 1], weights=[1, 1], coef=0.5
    )
    age = ConstantCovariate(
        name="age", values=[0, 1, 2], weights=[1, 1, 1], coef=0.2
    )
    df = simulate_dataset(
        max_time=max_time,
        n_patients=n_patients,
        list_covariates=[dose, sex, age],
        compress=False,
        seed=0,
    )
    # np.array(...) makes writable copies of the pandas columns:
    return {
        "dose": np.array(df["dose"], dtype=np.float64),
        "covariates": np.array(df[["sex", "age"]], dtype=np.float64),
        "start": np.array(df["start"], dtype=np.int64),
        "stop": np.array(df["stop"], dtype=np.int64),
        "event": np.array(df["events"], dtype=np.int64),
        "patient": np.array(df["patients"], dtype=np.int64),
    }


@pytest.mark.needs_keops()
def test_fitted_cox_model_has_the_wce_blocks():
    """The Cox model receives the two blocks and reports their statistics."""
    model = WCESurvivalAnalysis(
        cutoff=40,
        nknots=6,
        knot_placement="uniform",
        lambda_pspline=10.0,
        survival_model=CoxPHSurvivalAnalysis(alpha=1.0),
        device="cpu",
    )
    model.fit(**wce_data())
    cox = model.survival_model

    assert cox.penalty_names_ == ["ridge", "wce"]
    # Every coefficient is in exactly one block: the block edfs add up to edf_.
    np.testing.assert_allclose(
        cox.edf_by_block_.sum(axis=1), cox.edf_, rtol=1e-10
    )
    edf_ridge, edf_wce = cox.edf_by_block_[0]
    n_atoms = model._n_atoms_for(6)
    assert 0 < edf_ridge < N_COV
    assert 2 - 1e-6 < edf_wce < n_atoms  # straight lines stay free (d=2)
