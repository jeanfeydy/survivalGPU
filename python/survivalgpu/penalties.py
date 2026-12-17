"""Quadratic penalties on the coefficients of a Cox model.

A penalty is a sum of blocks. Each block acts on a subset of the
coefficients and has its own strength θ:

    penalty(β) = Σ_j  ½ θ_j  β[idx_j]ᵀ S_j β[idx_j]

- S_j is the *shape* of the penalty (identity for a ridge, Δᵀ Δ for a
  P-spline). It is fixed by the model.
- θ_j is its *strength* (lambda or alpha). It is what we will tune later.

Keeping S_j and θ_j apart (instead of storing only the summed matrix) is
what makes it possible to select each θ_j by cross-validation or REML.
"""

from dataclasses import dataclass, replace

import numpy as np

# Relative tolerance used for the symmetry, positivity and rank checks:
_TOL = 1e-10


@dataclass
class QuadraticPenalty:
    """One block ½ θ βᵀ S β, acting on the coefficients β[indices].

    Args:
        indices ((k,) int array): positions, in the full coefficient vector,
            of the coefficients this block penalizes.
        S ((k, k) float array): symmetric positive semi-definite matrix,
            the shape of the penalty.
        theta (float): strength of the penalty, >= 0.
        name (str, optional): label used in the outputs (e.g. "ridge", "wce").
    """

    indices: np.ndarray
    S: np.ndarray
    theta: float = 1.0
    name: str | None = None

    def __post_init__(self):
        # Normalize the types, so the rest of the code can rely on them:
        self.indices = np.atleast_1d(np.asarray(self.indices, dtype=np.int64))
        self.S = np.atleast_2d(np.asarray(self.S, dtype=np.float64))
        self.theta = float(self.theta)

        k = len(self.indices)
        if self.indices.ndim != 1 or k == 0:
            msg = f"indices should be a non-empty 1D array. Received {self.indices}."
            raise ValueError(msg)
        if np.any(self.indices < 0) or len(np.unique(self.indices)) != k:
            msg = f"indices should be distinct and >= 0. Received {self.indices}."
            raise ValueError(msg)
        if self.S.shape != (k, k):
            msg = (
                f"S should be a ({k}, {k}) matrix to match the {k} indices. "
                f"Received shape {self.S.shape}."
            )
            raise ValueError(msg)

        scale = max(1.0, np.abs(self.S).max())
        if not np.allclose(self.S, self.S.T, rtol=0, atol=_TOL * scale):
            msg = "S should be symmetric."
            raise ValueError(msg)
        if np.linalg.eigvalsh(self.S).min() < -_TOL * scale:
            msg = "S should be positive semi-definite."
            raise ValueError(msg)
        if not (np.isfinite(self.theta) and self.theta >= 0):
            msg = f"theta should be finite and >= 0. Received {self.theta}."
            raise ValueError(msg)

    @property
    def rank(self):
        """Numerical rank of S (= number of penalized directions)."""
        eigvals = np.linalg.eigvalsh(self.S)
        return int(np.sum(eigvals > _TOL * max(1.0, eigvals.max())))

    @property
    def log_pdet(self):
        """log of the pseudo-determinant of S: Σ log(λ) over its nonzero eigenvalues λ."""
        eigvals = np.linalg.eigvalsh(self.S)
        positive = eigvals[eigvals > _TOL * max(1.0, eigvals.max())]
        return float(np.sum(np.log(positive)))

    def embed(self, n_coef):
        """θ S placed at [indices, indices] in a (n_coef, n_coef) zero matrix."""
        if self.indices.max() >= n_coef:
            msg = (
                f"Penalty {self.name!r} acts on coefficient {self.indices.max()}, "
                f"but the model only has {n_coef} coefficients."
            )
            raise ValueError(msg)
        P = np.zeros((n_coef, n_coef))
        P[np.ix_(self.indices, self.indices)] = self.theta * self.S
        return P


def penalty_matrix(penalties, n_coef):
    """Total (n_coef, n_coef) matrix Σ_j θ_j S_j. Overlapping blocks are added."""
    P = np.zeros((n_coef, n_coef))
    for penalty in penalties:
        P += penalty.embed(n_coef)
    return P


def penalties_from_alpha(alpha, n_coef):
    """Converts the legacy `alpha` argument of CoxPHSurvivalAnalysis into blocks.

    - float: the same ridge on every coefficient -> one block, S = I.
    - (D,) array: one ridge per coefficient -> one block per nonzero entry,
      so that each of them can be tuned separately later.
    - (D, D) array: a full matrix -> one block, θ = 1, S = the matrix
      (symmetrized: βᵀ P β only depends on the symmetric part of P).
    - list of QuadraticPenalty: the blocks themselves, returned as a new list.

    A zero alpha (or an empty list) gives an empty list, i.e. no penalty.
    """
    if isinstance(alpha, list | tuple) and all(
        isinstance(block, QuadraticPenalty) for block in alpha
    ):
        return list(alpha)

    alpha = np.asarray(alpha, dtype=np.float64)

    if alpha.ndim == 0:
        if alpha == 0:
            return []
        return [
            QuadraticPenalty(
                indices=np.arange(n_coef), S=np.eye(n_coef), theta=alpha, name="ridge"
            )
        ]

    if alpha.ndim == 1:
        if alpha.shape != (n_coef,):
            msg = f"alpha should have shape ({n_coef},). Received {alpha.shape}."
            raise ValueError(msg)
        return [
            QuadraticPenalty(indices=[i], S=[[1.0]], theta=a, name=f"ridge_{i}")
            for i, a in enumerate(alpha)
            if a != 0
        ]

    if alpha.ndim == 2:
        if alpha.shape != (n_coef, n_coef):
            msg = (
                f"alpha should have shape ({n_coef}, {n_coef}). "
                f"Received {alpha.shape}."
            )
            raise ValueError(msg)
        if not alpha.any():
            return []
        return [
            QuadraticPenalty(
                indices=np.arange(n_coef),
                S=(alpha + alpha.T) / 2,
                theta=1.0,
                name="matrix",
            )
        ]

    msg = f"alpha should be a float, a 1D or a 2D array. Received {alpha.ndim}D."
    raise ValueError(msg)


def same_blocks(penalties_a, penalties_b):
    """True if both lists have the same blocks (names, indices, S), whatever their θ."""
    return len(penalties_a) == len(penalties_b) and all(
        a.name == b.name
        and np.array_equal(a.indices, b.indices)
        and np.array_equal(a.S, b.S)
        for a, b in zip(penalties_a, penalties_b, strict=True)
    )


def log_pseudo_det(penalties, n_coef):
    """log |Σ_j θ_j S_j|₊, the log pseudo-determinant of the total penalty.

    It is the log of the product of the nonzero eigenvalues: the penalty is
    not invertible in general (unpenalized coefficients, null space of a
    difference penalty), so the plain determinant would be 0.

    - Disjoint blocks: log |S|₊ = Σ_j (rank_j · log θ_j + log |S_j|₊), exact
      and cheap. A block with θ_j = 0 gives -inf (an infinitely flat prior).
    - Overlapping blocks: computed from the eigenvalues of the total matrix.
    - No block: 0.
    """
    if not penalties:
        return 0.0
    indices = np.concatenate([block.indices for block in penalties])
    if len(np.unique(indices)) == len(indices):  # disjoint blocks
        if any(block.theta == 0 for block in penalties):
            return -np.inf
        return float(
            sum(
                block.rank * np.log(block.theta) + block.log_pdet
                for block in penalties
            )
        )
    eigvals = np.linalg.eigvalsh(penalty_matrix(penalties, n_coef))
    positive = eigvals[eigvals > _TOL * max(1.0, eigvals.max())]
    return float(np.sum(np.log(positive)))


def with_thetas(penalties, thetas):
    """The same blocks, with new strengths θ (one per block)."""
    return [
        replace(block, theta=theta)
        for block, theta in zip(penalties, thetas, strict=True)
    ]


def pinv_traces(penalties, n_coef):
    """tr(S⁻ S_j) for each block j, with S⁻ the pseudo-inverse of S = Σ_j θ_j S_j.

    This is the first term of the Fellner-Schall update of θ_j.

    - Disjoint blocks: S⁻ is block-diagonal with blocks (θ_j S_j)⁻, and
      tr((θ_j S_j)⁻ S_j) = rank(S_j) / θ_j.
    - Overlapping blocks: S⁻ from the eigenvalues of the total matrix.

    Every θ_j must be > 0.
    """
    if any(block.theta <= 0 for block in penalties):
        msg = "pinv_traces needs strengths θ > 0."
        raise ValueError(msg)
    indices = np.concatenate([block.indices for block in penalties])
    if len(np.unique(indices)) == len(indices):  # disjoint blocks
        return np.array([block.rank / block.theta for block in penalties])

    eigvals, eigvecs = np.linalg.eigh(penalty_matrix(penalties, n_coef))
    keep = eigvals > _TOL * max(1.0, eigvals.max())
    S_pinv = (eigvecs[:, keep] / eigvals[keep]) @ eigvecs[:, keep].T
    return np.array(
        [
            np.trace(S_pinv[np.ix_(block.indices, block.indices)] @ block.S)
            for block in penalties
        ]
    )
