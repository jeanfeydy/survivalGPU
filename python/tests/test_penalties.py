import numpy as np
import pytest
from survivalgpu.penalties import (
    QuadraticPenalty,
    log_pseudo_det,
    penalties_from_alpha,
    penalty_matrix,
    same_blocks,
)
from survivalgpu.wce_features import difference_penalty

# QuadraticPenalty ======================================================================


def test_embed_places_block_at_indices():
    S = np.array([[2.0, -1.0], [-1.0, 2.0]])
    p = QuadraticPenalty(indices=[1, 3], S=S, theta=10.0)
    P = p.embed(4)

    expected = np.zeros((4, 4))
    expected[1, 1], expected[1, 3] = 20.0, -10.0
    expected[3, 1], expected[3, 3] = -10.0, 20.0
    np.testing.assert_array_equal(P, expected)


def test_rank():
    # Second-order difference penalty on 6 atoms: lines are not penalized.
    P = difference_penalty(n_atoms=6, diff_order=2)
    assert QuadraticPenalty(indices=np.arange(6), S=P).rank == 4
    assert QuadraticPenalty(indices=np.arange(3), S=np.eye(3)).rank == 3


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        (dict(indices=[0, 1], S=np.eye(3)), "should be a \\(2, 2\\)"),
        (dict(indices=[0, 0], S=np.eye(2)), "distinct"),
        (dict(indices=[-1], S=[[1.0]]), "distinct and >= 0"),
        (dict(indices=[0, 1], S=[[1.0, 1.0], [0.0, 1.0]]), "symmetric"),
        (dict(indices=[0, 1], S=[[1.0, 0.0], [0.0, -1.0]]), "semi-definite"),
        (dict(indices=[0], S=[[1.0]], theta=-1.0), "theta"),
        (dict(indices=[0], S=[[1.0]], theta=np.inf), "theta"),
    ],
)
def test_invalid_inputs(kwargs, match):
    with pytest.raises(ValueError, match=match):
        QuadraticPenalty(**kwargs)


def test_embed_out_of_range():
    p = QuadraticPenalty(indices=[0, 5], S=np.eye(2), name="too_far")
    with pytest.raises(ValueError, match="only has 3 coefficients"):
        p.embed(3)


# penalty_matrix ========================================================================


def test_penalty_matrix_sums_blocks():
    ridge = QuadraticPenalty(indices=[0, 1], S=np.eye(2), theta=2.0)
    smooth = QuadraticPenalty(
        indices=[2, 3, 4],
        S=difference_penalty(n_atoms=3, diff_order=1),
        theta=5.0,
    )
    P = penalty_matrix([ridge, smooth], 5)
    np.testing.assert_array_equal(P, ridge.embed(5) + smooth.embed(5))
    assert penalty_matrix([], 5).shape == (5, 5)
    assert not penalty_matrix([], 5).any()


def test_penalty_matrix_overlapping_blocks_add_up():
    a = QuadraticPenalty(indices=[0, 1], S=np.eye(2), theta=1.0)
    b = QuadraticPenalty(indices=[1, 2], S=np.eye(2), theta=3.0)
    np.testing.assert_array_equal(
        np.diag(penalty_matrix([a, b], 3)), [1.0, 4.0, 3.0]
    )


# penalties_from_alpha: the legacy `alpha` formats =====================================


def test_alpha_zero_means_no_penalty():
    assert penalties_from_alpha(0.0, 3) == []
    assert penalties_from_alpha(np.zeros(3), 3) == []
    assert penalties_from_alpha(np.zeros((3, 3)), 3) == []


def test_alpha_scalar():
    (p,) = penalties_from_alpha(2.0, 3)
    np.testing.assert_array_equal(penalty_matrix([p], 3), 2.0 * np.eye(3))
    assert p.rank == 3


def test_alpha_vector_gives_one_block_per_nonzero_entry():
    blocks = penalties_from_alpha(np.array([0.0, 2.0, 5.0]), 3)
    assert [b.name for b in blocks] == ["ridge_1", "ridge_2"]
    np.testing.assert_array_equal(
        penalty_matrix(blocks, 3), np.diag([0.0, 2.0, 5.0])
    )


def test_alpha_matrix_is_symmetrized():
    A = np.array([[2.0, 1.0], [0.0, 2.0]])
    (p,) = penalties_from_alpha(A, 2)
    np.testing.assert_array_equal(penalty_matrix([p], 2), (A + A.T) / 2)


@pytest.mark.parametrize(
    "alpha", [np.ones(2), np.ones((2, 2)), np.ones((3, 2)), np.ones((3, 3, 3))]
)
def test_alpha_wrong_shape(alpha):
    with pytest.raises(ValueError, match="alpha should"):
        penalties_from_alpha(alpha, 3)


def test_alpha_list_of_blocks_is_returned_as_a_new_list():
    blocks = [QuadraticPenalty(indices=[0], S=[[1.0]], theta=2.0, name="a")]
    out = penalties_from_alpha(blocks, 3)
    assert out == blocks
    assert (
        out is not blocks
    )  # appending to it must not change the caller's list
    assert penalties_from_alpha([], 3) == []


# same_blocks ===========================================================================


def test_same_blocks_ignores_theta_only():
    def block(theta=1.0, name="a", indices=(0, 1), S=None):
        S = np.eye(2) if S is None else S
        return QuadraticPenalty(
            indices=list(indices), S=S, theta=theta, name=name
        )

    assert same_blocks([block(theta=1.0)], [block(theta=50.0)])
    assert same_blocks([], [])
    assert not same_blocks([block()], [])
    assert not same_blocks([block()], [block(name="b")])
    assert not same_blocks([block()], [block(indices=(0, 2))])
    assert not same_blocks([block()], [block(S=2 * np.eye(2))])


# log |S|₊ ================================================================================


def test_log_pdet():
    assert QuadraticPenalty(indices=[0, 1], S=np.eye(2)).log_pdet == 0.0
    S = difference_penalty(n_atoms=6, diff_order=2)
    eigvals = np.linalg.eigvalsh(S)
    expected = np.sum(np.log(eigvals[eigvals > 1e-8]))  # the 4 nonzero ones
    assert QuadraticPenalty(
        indices=np.arange(6), S=S
    ).log_pdet == pytest.approx(expected)


def _log_pdet_of_total(blocks, n_coef):
    eigvals = np.linalg.eigvalsh(penalty_matrix(blocks, n_coef))
    return np.sum(np.log(eigvals[eigvals > 1e-8]))


def test_log_pseudo_det_disjoint_blocks():
    """The cheap formula Σ (rank log θ + log|S_j|₊) == the eigenvalues of the total."""
    blocks = [
        QuadraticPenalty(indices=[0, 1], S=np.eye(2), theta=3.0),
        QuadraticPenalty(
            indices=[3, 4, 5, 6], S=difference_penalty(n_atoms=4), theta=50.0
        ),
    ]
    assert log_pseudo_det(blocks, 8) == pytest.approx(
        _log_pdet_of_total(blocks, 8)
    )


def test_log_pseudo_det_overlapping_blocks():
    blocks = [
        QuadraticPenalty(
            indices=[0, 1, 2], S=difference_penalty(n_atoms=3), theta=5.0
        ),
        QuadraticPenalty(indices=[0, 1, 2], S=np.eye(3), theta=0.1),
    ]
    assert log_pseudo_det(blocks, 3) == pytest.approx(
        _log_pdet_of_total(blocks, 3)
    )


def test_log_pseudo_det_special_cases():
    assert log_pseudo_det([], 3) == 0.0
    flat = [QuadraticPenalty(indices=[0], S=[[1.0]], theta=0.0)]
    assert log_pseudo_det(flat, 3) == -np.inf
