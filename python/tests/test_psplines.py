import numpy as np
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
