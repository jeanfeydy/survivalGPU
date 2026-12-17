import numpy as np
import pytest
import torch
from numpy.testing import assert_allclose
from survivalgpu.optimizers import newton
from survivalgpu.utils import numpy


def test_newton_convex():
    """Check that Newton's method works on a separable convex problem."""

    def loss(b):
        loss_1 = (b[:, 0] - 1) ** 2 + b[:, 0].exp()
        loss_2 = (b[:, 1] - 3) ** 4 + (-2 * b[:, 1]).exp()
        loss_3 = 1 + b[:, 2] ** 2 + b[:, 2].exp()

        return loss_1 + loss_2 + loss_3

    res = newton(
        loss=loss,
        start=torch.zeros(1, 3),
        maxiter=50,
        verbosity=0,
    )

    assert_allclose(
        numpy(res.x[0]), np.array([0.31492, 3.1005, -0.35173]), 1e-2
    )

    print("Three simple problems:")
    print(f"Newton solutions: {numpy(res.x[0])}")
    print("Should be equal to 0.31492  3.1005  -0.35173")
    print("")


def test_newton_coxph():
    """Checks that Newton's method works on a mini-CoxPH problem."""

    def loss(b):
        return (b * torch.FloatTensor([[0, -1, 4]])).logsumexp(dim=1)

    res = newton(
        loss=loss,
        start=torch.zeros(1, 1),
        maxiter=50,
        verbosity=0,
    )

    assert numpy(res.x[0]) == pytest.approx(-0.275057, 1e-2)
    assert numpy(res.fun) == pytest.approx(0.97509, 1e-2)

    print("Mini-CoxPH problem:")
    print(f"Newton solution: {numpy(res.x[0])}")
    print(f"Value: {numpy(res.fun)}")
    print("Should be equal to -0.275057 and 0.97509")
    print("")


# Early stopping (Newton decrement below eps) ===========================================


def quartic_loss(b):
    """Separable convex problems, one per row, with minimum at b = 1."""
    return ((b - 1) ** 4 + (b - 1) ** 2).sum(dim=1)


def test_newton_stops_when_converged():
    start = torch.zeros(1, 2, dtype=torch.float64)
    res = newton(loss=quartic_loss, start=start, maxiter=50)
    assert res.iterations < 10  # instead of always 50
    np.testing.assert_allclose(numpy(res.x), 1.0, atol=1e-12)
    assert numpy(res.jac).max() < 1e-12  # converged, not stalled


def test_newton_maxiter_still_bounds_the_iterations():
    """With maxiter=k, Newton never goes beyond the k-th iterate."""
    start = torch.zeros(1, 2, dtype=torch.float64)
    for k in range(4):
        res = newton(loss=quartic_loss, start=start, maxiter=k)
        assert res.iterations == k


def test_newton_rows_converge_independently():
    """Each row stops on its own: the result is the same as solving it alone."""
    start = torch.tensor([[0.99, 0.99], [-20.0, 30.0]], dtype=torch.float64)
    together = newton(loss=quartic_loss, start=start, maxiter=100)
    for row in range(2):
        alone = newton(
            loss=quartic_loss, start=start[row : row + 1], maxiter=100
        )
        np.testing.assert_allclose(numpy(together.x[row]), numpy(alone.x[0]))


def test_newton_warm_start_at_the_optimum():
    """Started at the optimum: at most one step, and the same solution."""
    start = torch.ones(3, 2, dtype=torch.float64)
    res = newton(loss=quartic_loss, start=start, maxiter=50)
    assert res.iterations <= 1
    np.testing.assert_allclose(numpy(res.x), 1.0)


def test_newton_eps_controls_the_stopping():
    start = torch.full((1, 2), -10.0, dtype=torch.float64)
    loose = newton(loss=quartic_loss, start=start, maxiter=100, eps=1e-2)
    tight = newton(loss=quartic_loss, start=start, maxiter=100, eps=1e-12)
    assert loose.iterations < tight.iterations
    # The last step is taken in both cases, so even the loose one is precise:
    np.testing.assert_allclose(numpy(loose.x), 1.0, atol=1e-3)
