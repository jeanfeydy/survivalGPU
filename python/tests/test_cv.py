"""Tests of the cross-validation of the penalty (M5)."""

import numpy as np
import pytest
import torch
from survivalgpu import CoxPHSurvivalAnalysis
from survivalgpu.bootstrap import Resampling
from survivalgpu.penalties import QuadraticPenalty


def make_data(seed=3, n=150):
    """One interval per patient: covariates with a signal, many tied times."""
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, 3))
    risk = np.exp(X @ np.array([0.8, -0.5, 0.3]))
    stop = np.ceil(rng.exponential(5 / risk)).clip(1, 15).astype(np.int64)
    event = (rng.random(n) < 0.8).astype(np.int64)
    patient = np.arange(n)
    return X, stop, event, patient


def make_multi_interval_data(seed=4, n_patients=80):
    """Three consecutive intervals (0, a], (a, b], (b, T] per patient.

    Time-varying covariates; the event, if any, ends the last interval.
    """
    rng = np.random.default_rng(seed)
    start, stop, event, patient = [], [], [], []
    for p in range(n_patients):
        T = int(rng.integers(3, 20))
        a, b = np.sort(rng.choice(np.arange(1, T), size=2, replace=False))
        start += [0, a, b]
        stop += [a, b, T]
        event += [0, 0, int(rng.random() < 0.8)]
        patient += [p, p, p]
    X = rng.normal(size=(len(stop), 3))
    return (
        X,
        np.array(start, dtype=np.int64),
        np.array(stop, dtype=np.int64),
        np.array(event, dtype=np.int64),
        np.array(patient, dtype=np.int64),
    )


def ridge_grid(thetas):
    return [
        [
            QuadraticPenalty(
                indices=[0, 1, 2], S=np.eye(3), theta=t, name="ridge"
            )
        ]
        for t in thetas
    ]


THETAS = [0.1, 3.0, 100.0, 1e4]


def fit_cv(X, stop, event, patient=None, batch=None, alphas=None, **kwargs):
    model_kwargs = {
        k: kwargs.pop(k) for k in ("ties", "batchsize") if k in kwargs
    }
    model = CoxPHSurvivalAnalysis(device="cpu", **model_kwargs)
    return model.fit_cv(
        X,
        stop,
        event=event,
        patient=patient,
        batch=batch,
        alphas=ridge_grid(THETAS) if alphas is None else alphas,
        **kwargs,
    )


# Resampling from counts ================================================================


def test_resampling_from_counts_matches_indices():
    patient = torch.tensor([0, 0, 1, 2, 2, 2])
    indices = torch.tensor([[0, 1, 2], [0, 0, 2]])
    a = Resampling(indices=indices, patient=patient)
    b = Resampling.from_counts(
        patient_counts=a.patient_counts, patient=patient
    )
    for attr in ("patient_weights", "interval_counts", "interval_weights"):
        assert torch.equal(getattr(a, attr), getattr(b, attr))


def test_resampling_from_counts_with_rows_of_different_sizes():
    """0/1 rows, as for CV folds: 2 patients in row 0, 1 patient in row 1."""
    counts = torch.tensor([[1, 0, 1], [0, 1, 0]])
    res = Resampling.from_counts(
        patient_counts=counts, patient=torch.tensor([0, 1, 1, 2])
    )
    assert len(res) == 2
    assert torch.equal(
        res.interval_counts, torch.tensor([[1, 0, 0, 1], [0, 1, 1, 0]])
    )


# The folds =============================================================================


def test_folds_are_balanced_and_stratified_by_event():
    X, stop, event, patient = make_data()
    model = fit_cv(X, stop, event, patient, n_folds=4, alphas=[1.0])
    folds = model.cv_folds_

    sizes = np.bincount(folds, minlength=4)
    events = np.bincount(folds[event == 1], minlength=4)
    assert sizes.max() - sizes.min() <= 1
    assert events.max() - events.min() <= 1


def test_folds_keep_the_intervals_of_a_patient_together():
    """Folds are made of patients: leaving out a fold removes all their intervals."""
    X, start, stop, event, patient = make_multi_interval_data()
    model = CoxPHSurvivalAnalysis(device="cpu").fit_cv(
        X,
        stop,
        start=start,
        event=event,
        patient=patient,
        alphas=[1.0],
        n_folds=4,
    )
    assert model.cv_folds_.shape == (
        patient.max() + 1,
    )  # one fold per patient id

    kept = (
        model.cv_folds_[patient] != 0
    )  # the intervals of the patients not in fold 0
    ref = CoxPHSurvivalAnalysis(alpha=1.0, device="cpu")
    ref.fit(X[kept], stop[kept], start=start[kept], event=event[kept])
    np.testing.assert_allclose(
        model.cv_coef_grid_[0, 0], ref.coef_, rtol=1e-10
    )


def test_folds_depend_on_the_seed_only():
    X, stop, event, patient = make_data()
    a = fit_cv(X, stop, event, patient, alphas=[1.0], seed=0).cv_folds_
    b = fit_cv(X, stop, event, patient, alphas=[1.0], seed=0).cv_folds_
    c = fit_cv(X, stop, event, patient, alphas=[1.0], seed=1).cv_folds_
    np.testing.assert_array_equal(a, b)
    assert not np.array_equal(a, c)


@pytest.mark.parametrize("n_folds", [1, 151])
def test_invalid_number_of_folds(n_folds):
    X, stop, event, patient = make_data()
    with pytest.raises(ValueError, match="n_folds"):
        fit_cv(X, stop, event, patient, alphas=[1.0], n_folds=n_folds)


# The fits and the CVPL =================================================================


@pytest.mark.parametrize("ties", ["efron", "breslow"])
def test_fold_fits_equal_fits_without_the_fold(ties):
    """A weight of 0 is the same as removing the patient, ties included."""
    X, stop, event, patient = make_data()
    model = fit_cv(X, stop, event, patient, ties=ties, n_folds=4)
    for l, theta in enumerate(THETAS):
        for k in range(4):
            kept = model.cv_folds_[patient] != k
            ref = CoxPHSurvivalAnalysis(ties=ties, alpha=theta, device="cpu")
            ref.fit(X[kept], stop[kept], event=event[kept])
            np.testing.assert_allclose(
                model.cv_coef_grid_[l, k], ref.coef_, rtol=1e-10, atol=1e-12
            )


def loglik_at(X, stop, event, beta):
    """Unpenalized log-likelihood at beta (maxiter=0: no Newton step)."""
    model = CoxPHSurvivalAnalysis(device="cpu", maxiter=0)
    model.fit(X, stop, event=event, init=beta)
    return model.loglik_[0]


def test_cvpl_terms_by_hand():
    """Term k = loglik(all patients) - loglik(without fold k), at β_k."""
    X, stop, event, patient = make_data()
    model = fit_cv(X, stop, event, patient, n_folds=3)
    for l in range(len(THETAS)):
        for k in range(3):
            beta = model.cv_coef_grid_[l, k, 0]
            kept = model.cv_folds_[patient] != k
            expected = loglik_at(X, stop, event, beta) - loglik_at(
                X[kept], stop[kept], event[kept], beta
            )
            np.testing.assert_allclose(
                model.cv_by_fold_grid_[l, k, 0], expected, rtol=1e-10
            )


def test_cv_score_and_selection():
    X, stop, event, patient = make_data()
    model = fit_cv(X, stop, event, patient)
    np.testing.assert_allclose(
        model.cv_grid_, -2 * model.cv_by_fold_grid_.sum(axis=1)
    )
    np.testing.assert_array_equal(
        model.best_index_, model.cv_grid_.argmin(axis=0)
    )
    np.testing.assert_array_equal(
        model.best_theta_, np.array(THETAS)[model.best_index_, None]
    )
    # With a real signal, a huge penalty predicts worse than the best one:
    assert model.cv_grid_[-1, 0] > model.cv_grid_.min()


def test_cv_per_batch():
    X, stop, event, patient = make_data()
    batch = patient % 2
    model = fit_cv(X, stop, event, patient, batch=batch, n_folds=3)
    assert model.cv_grid_.shape == (len(THETAS), 2)
    assert model.cv_coef_grid_.shape == (len(THETAS), 3, 2, 3)
    # Stratified by batch: every batch has patients in every fold.
    for b in (0, 1):
        assert set(model.cv_folds_[batch == b]) == {0, 1, 2}


# Chunks ================================================================================


def test_chunks_give_the_same_results():
    """batchsize=3: the L * K = 12 rows go through Newton by chunks of 3."""
    X, stop, event, patient = make_data()
    a = fit_cv(X, stop, event, patient, n_folds=3)
    b = fit_cv(X, stop, event, patient, n_folds=3, batchsize=3)
    np.testing.assert_allclose(a.cv_coef_grid_, b.cv_coef_grid_, rtol=1e-12)
    np.testing.assert_allclose(a.cv_grid_, b.cv_grid_, rtol=1e-12)

    grid_a = CoxPHSurvivalAnalysis(device="cpu").fit_grid(
        X, stop, event=event, alphas=ridge_grid(THETAS)
    )
    grid_b = CoxPHSurvivalAnalysis(device="cpu", batchsize=3).fit_grid(
        X, stop, event=event, alphas=ridge_grid(THETAS)
    )
    np.testing.assert_allclose(
        grid_a.coef_grid_, grid_b.coef_grid_, rtol=1e-12
    )
    np.testing.assert_allclose(
        grid_a.reml_grid_, grid_b.reml_grid_, rtol=1e-12
    )


def test_patient_ids_may_start_at_1_and_have_gaps():
    """Ids are kept as given: cv_folds_ is indexed by id, -1 for the missing ones."""
    X, stop, event, _ = make_data(n=60)
    patient = 2 * np.arange(60) + 1  # 1, 3, 5, ..., 119
    model = fit_cv(X, stop, event, patient, alphas=[1.0], n_folds=3)

    folds = model.cv_folds_
    assert folds.shape == (120,)
    np.testing.assert_array_equal(
        folds[0::2], -1
    )  # ids 0, 2, 4, ... do not exist
    assert set(folds[patient]) == {0, 1, 2}
    assert (
        np.bincount(folds[patient]).max() - np.bincount(folds[patient]).min()
        <= 1
    )

    kept = folds[patient] != 0
    ref = CoxPHSurvivalAnalysis(alpha=1.0, device="cpu")
    ref.fit(X[kept], stop[kept], event=event[kept])
    np.testing.assert_allclose(
        model.cv_coef_grid_[0, 0], ref.coef_, rtol=1e-10
    )
