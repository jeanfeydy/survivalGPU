import numpy as np
import pytest
from survivalgpu import CoxPHSurvivalAnalysis
from survivalgpu.wce_features import difference_penalty


def test_symmetric_psd():
    P = difference_penalty(n_atoms=14, diff_order=2)
    assert np.allclose(P, P.T)
    assert np.linalg.eigvalsh(P).min() > -1e-10


def test_null_space_unconstrained():
    # d=2 leaves straight lines unpenalized
    P = difference_penalty(n_atoms=14, diff_order=2)
    assert np.linalg.matrix_rank(P) == 14 - 2
    assert np.allclose(P @ np.arange(14.0), 0)


def test_null_space_right_constrained():
    # cubic, right constrained: last 2 atoms dropped -> no line fits two zeros
    P = difference_penalty(n_atoms=14, diff_order=2, keep=np.arange(12))
    assert P.shape == (12, 12)
    assert np.linalg.matrix_rank(P) == 12


def make_data(seed=0):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(300, 3))
    stop = rng.integers(1, 50, size=300).astype(np.int64)
    event = (rng.random(300) < 0.7).astype(np.int64)
    return X, stop, event


def fit(X, stop, event, **kwargs):
    model = CoxPHSurvivalAnalysis(**kwargs)
    model.fit(X, stop, event=event)
    return model


# d=1 difference penalty on 3 coefficients, scaled by λ=5
P_DIFF = 5.0 * np.array([[1.0, -1, 0], [-1, 2, -1], [0, -1, 1]])


def test_diag_matrix_equals_vector_alpha():
    """The new matrix path must agree with the existing ridge path."""
    X, stop, event = make_data()
    alpha = np.array([0.5, 1.0, 2.0])
    a = fit(X, stop, event, alpha=alpha)
    b = fit(X, stop, event, alpha=np.diag(alpha))
    np.testing.assert_allclose(a.coef_, b.coef_, rtol=1e-8)


def test_zero_matrix_equals_no_penalty():
    X, stop, event = make_data()
    a = fit(X, stop, event)
    b = fit(X, stop, event, alpha=np.zeros((3, 3)))
    np.testing.assert_allclose(a.coef_, b.coef_, rtol=1e-10)


def test_difference_penalty_shrinks_differences():
    """A strong difference penalty pulls the coefficients towards each other."""
    X, stop, event = make_data()
    free = fit(X, stop, event)
    pen = fit(X, stop, event, alpha=100 * P_DIFF)
    assert np.ptp(pen.coef_) < np.ptp(free.coef_)


def test_doscale_consistent():
    """The penalty acts on the natural coefficients: rescaling must not change the fit."""
    X, stop, event = make_data()
    X[:, 2] *= 100
    a = fit(X, stop, event, alpha=P_DIFF, doscale=False)
    b = fit(X, stop, event, alpha=P_DIFF, doscale=True)
    np.testing.assert_allclose(a.coef_, b.coef_, rtol=1e-6)


def test_float32():
    """einsum needs P and coef in the same dtype (newton evaluates in float64)."""
    X, stop, event = make_data()
    a = fit(X, stop, event, alpha=P_DIFF)
    b = fit(X, stop, event, alpha=P_DIFF, dtype=np.float32)
    np.testing.assert_allclose(a.coef_, b.coef_, rtol=1e-3)


def test_wrong_shape_rejected():
    X, stop, event = make_data()
    with pytest.raises(ValueError, match="alpha should be"):
        fit(X, stop, event, alpha=np.eye(4))
