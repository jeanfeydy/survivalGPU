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


def fit(X, stop, event, init=None, **kwargs):
    model = CoxPHSurvivalAnalysis(**kwargs)
    model.fit(X, stop, event=event, init=init)
    return model


P_DIFF = 5.0 * np.array([[1.0, -1, 0], [-1, 2, -1], [0, -1, 1]])  # d=1, rank 2


def test_no_penalty():
    X, stop, event = make_data()
    m = fit(X, stop, event)
    np.testing.assert_allclose(m.penalty_, 0.0)
    np.testing.assert_allclose(m.edf_, 3.0)


def test_penalty_value():
    X, stop, event = make_data()
    m = fit(X, stop, event, alpha=P_DIFF)
    c = m.coef_[0]
    np.testing.assert_allclose(m.penalty_[0], 0.5 * c @ P_DIFF @ c, rtol=1e-8)


def test_loglik_is_unpenalized():
    """Evaluate the unpenalized model at the penalized optimum (maxiter=0)."""
    X, stop, event = make_data()
    pen = fit(X, stop, event, alpha=P_DIFF)
    ref = fit(X, stop, event, init=pen.coef_[0], maxiter=0)
    np.testing.assert_allclose(pen.loglik_, ref.loglik_, rtol=1e-8)


def test_edf_equals_gray_formula():
    """D - tr(H⁻¹P) == tr(H⁻¹ I), with I = H - P the unpenalized information."""
    X, stop, event = make_data()
    m = fit(X, stop, event, alpha=P_DIFF)
    H, Hinv = m.hessian_[0], m.imat_[0]
    np.testing.assert_allclose(
        m.edf_[0], np.trace(Hinv @ (H - P_DIFF)), rtol=1e-6
    )


def test_edf_decreases_with_lambda():
    X, stop, event = make_data()
    edf = [
        fit(X, stop, event, alpha=lam * P_DIFF).edf_[0]
        for lam in [0.0, 1.0, 100.0, 1e6]
    ]
    assert edf[0] == pytest.approx(3.0)
    assert np.all(np.diff(edf) < 0)
    # rank(P_DIFF) = 2: only the constant direction stays free as λ → ∞
    assert edf[-1] == pytest.approx(1.0, abs=1e-2)


def test_doscale_invariance():
    X, stop, event = make_data()
    X[:, 2] *= 100
    a = fit(X, stop, event, alpha=P_DIFF, doscale=False)
    b = fit(X, stop, event, alpha=P_DIFF, doscale=True)
    np.testing.assert_allclose(a.edf_, b.edf_, rtol=1e-6)
    np.testing.assert_allclose(a.penalty_, b.penalty_, rtol=1e-6)
    np.testing.assert_allclose(a.loglik_, b.loglik_, rtol=1e-8)


def test_ridge_edf():
    """Scalar and vector alpha go through the same path."""
    X, stop, event = make_data()
    a = fit(X, stop, event, alpha=2.0)
    b = fit(X, stop, event, alpha=np.full(3, 2.0))
    np.testing.assert_allclose(a.edf_, b.edf_, rtol=1e-8)
    assert np.all(a.edf_ < 3.0)
