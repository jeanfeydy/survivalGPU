"""Implements our main API for the Cox Proportional Hazards models.

We provide:

- CoxPHSurvivalAnalysis, a scikit-learn-like estimator.
- coxph_R, a functional wrapper around CoxPHSurvivalAnalysis that is used
by our R survivalGPU package via reticulate.

"""


# Use NumPy for basic array manipulation:
# We use functools.partial

# Python >= 3.7:
import warnings
from contextlib import nullcontext
from types import SimpleNamespace

import numpy as np

# Use PyTorch for fast array manipulations (on the GPU):
import torch

# The convex CoxPH objective:
from .bootstrap import Resampling
from .coxph_likelihood import coxph_objective
from .datasets import SurvivalDataset

# Convex optimizer for the CoxPH objective:
from .optimizers import newton
from .penalties import (
    QuadraticPenalty,
    log_pseudo_det,
    penalties_from_alpha,
    penalty_matrix,
    pinv_traces,
    same_blocks,
    with_thetas,
)
from .selection import aic, bic, fellner_schall_update, laml
from .typecheck import (
    Bool,
    Float64Array,
    FloatTensor,
    Int,
    Int64Array,
    Literal,
    Real,
    typecheck,
)
from .utils import default_device, float32, float64, numpy, use_cuda


class CoxPHSurvivalAnalysis:
    """Cox Proportional Hazards model.

    The API of this object is loosely based on scikit-survival.

    Args:
        alpha (float, (D,) or (D,D) float64 array, or list of QuadraticPenalty):
            Quadratic penalty 1/2 * coefᵀ P coef on the coefficients.
            - float: the same ridge penalty for every covariate.
            - (D,) array: one ridge penalty per covariate (0 = unpenalized).
            - (D,D) array: full symmetric positive semi-definite matrix P,
              e.g. a P-spline difference penalty.
            - list of QuadraticPenalty: the penalty blocks themselves,
              P = Σ_j θ_j S_j (see `survivalgpu.penalties`).
            Defaults to 0.0.
        ties (str): Ties handling method. One of "efron", "breslow".
        bootstrap (int): Number of bootstrap samples to use.
        batchsize (int): Number of bootstrap samples to process in parallel.
        maxiter (int): Maximum number of Newton iterations.
        eps (float): Convergence tolerance: Newton stops when its decrement
            gᵀ H⁻¹ g / 2 (the decrease of the objective that one more step would
            bring) is below eps. Defaults to 1e-9, as in R's survival::coxph.
        doscale (bool): Whether to scale the covariates for stability.
        verbosity (int): Verbosity level.
        mode (str or None): One of "unit length", "start zero", "any".
            Assumptions made on the (start, stop] intervals.
            Defaults to None, which selects automatically the fastest backend.
        dtype: np.float32 or np.float64. Defaults to np.float64.
    """

    @typecheck
    def __init__(
        self,
        alpha: Real
        | Float64Array["covariates"]
        | Float64Array["covariates covariates"]
        | list[QuadraticPenalty] = 0.0,
        ties: Literal["efron", "breslow"] = "efron",
        maxiter: Int = 20,
        eps: Real = 1e-9,
        doscale: Bool = False,
        verbosity: Int = 0,
        mode: Literal["unit length", "start zero", "any"] | None = None,
        dtype = np.float64,
        device = None,
        nbootstraps: Int | None = None,
        batchsize: Int | None = None,
    ):
        self.alpha = alpha
        self.ties = ties
        self.maxiter = maxiter
        self.eps = eps
        self.doscale = doscale
        self.verbosity = verbosity
        self.mode = mode
        if dtype == np.float32:
            self.dtype = float32
        elif dtype == np.float64:
            self.dtype = float64
        else:
            msg = f"dtype should be np.float32 or np.float64. Received {dtype}."
            raise ValueError(msg)
        self.device = device if device is not None else default_device
        self.nbootstraps = nbootstraps
        self.batchsize = batchsize


    @typecheck
    def _prepare(
        self,
        covariates: Float64Array["intervals covariates"],
        stop: Int64Array["intervals"],
        *,
        start: Int64Array["intervals"] | None = None,
        event: Int64Array["intervals"] | None = None,
        patient: Int64Array["intervals"] | None = None,
        strata: Int64Array["intervals"] | None = None,
        batch: Int64Array["patient"] | None = None,
    ):
        """Builds and pre-processes a TorchSurvivalDataset from raw input arrays.

        Shared by `fit()` and `bootstrap()`: both need the same sorted/scaled
        dataset, the auto-selected `mode`, and a `loss(*, bootstrap)` closure
        around the CoxPH objective, built with the same `scales`/`mode` so
        that a bootstrap resample is optimized exactly like the main fit.

        Results are stored as attributes: ``coef_``, ``std_``, ``means_``,
        ``score_``, ``loglik_``, ``loglik_init_``, ``sctest_init_``,
        ``hessian_``, ``imat_``, ``iter_``, and (if nbootstraps is set)
        ``bootstrap_coef_``.
        """
        # Pre-process the input data: ----------------------------------------------------
        # Create a dataset object: this enforces checks on the input data
        dataset = SurvivalDataset(
            covariates=covariates,
            stop=stop,
            start=start,
            event=event,
            patient=patient,
            strata=strata,
            batch=batch,
        )

        # Re-encode the data arrays as PyTorch tensors on the correct device,
        # with the correct dtype (float64 -> float32)

        dataset = dataset.to_torch(self.device)

        # Re-order the input arrays by lexicographical order on (batch, strata, stop, event):
        dataset.sort()

        # Scale the covariates for the sake of numerical stability:
        means, scales = dataset.scale(rescale=self.doscale)

        # Count the number of death times:
        dataset.count_deaths()

        # Filter out the times that have no impact on the CoxPH model
        # (e.g. censoring that occurs before the first death):

        # dataset.prune(mode=self.mode)

        n_batch, n_covariates = dataset.n_batch, dataset.n_covariates

        # Penalty: a single dense (D,D) matrix P, in the natural coefficient
        # space, built from the penalty blocks. The *same* tensor is used by
        # the optimizer (l2_reg) and by the statistics (penalty_, edf_).
        penalty_tensor = self._penalty_tensor(n_covariates)
        l2_reg = penalty_tensor

        # Choose the fastest implementation of the CoxPH objective, ----------------------
        # i.e. the partial neg-log-likelihood of the CoxPH model.
        if self.mode is not None:
            mode = self.mode

        # Case 1: all the intervals are )t-1, t] (i.e. no-interval mode),
        # we can group times using equality conditions on the stop times.
        # This is typically the case when using time-dependent covariates as in the WCE model.
        elif torch.all(dataset.stop == dataset.start + 1):
            mode = "unit length"

        # Case 2: all the intervals are )0, t]:
        # this opens the door to a more efficient implementation using a cumulative hazard.
        elif torch.all(dataset.start == 0):
            mode = "start zero"

        # Case 3: general case )start, stop], we use two cumulative hazards:
        else:
            mode = "any"


        # Define the loss function:
        def loss(*, bootstrap, penalty=None):
            """Our loss function, including the L2 regularization term.

            `penalty` replaces the model's own penalty: a (D,D) tensor, or a
            (B,D,D) tensor with one penalty matrix per row of `bootstrap`.
            """
            l2_reg_used = l2_reg if penalty is None else penalty

            def aux(coef):
                """Wrapper around the CoxPH objective."""
                B = len(bootstrap)
                assert coef.shape == (B * n_batch, n_covariates)

                obj = coxph_objective(
                    coef=coef.view(B, n_batch, n_covariates),
                    dataset=dataset,
                    ties=self.ties,
                    bootstrap=bootstrap,
                    l2_reg=l2_reg_used,
                    scales=scales,
                    mode=mode,
                )

                return obj.view(B * n_batch)

            return aux

        return dataset, means, scales, n_batch, n_covariates, mode, loss, penalty_tensor

    def _penalties(self, n_covariates):
        """The penalty blocks (list of QuadraticPenalty), from `self.alpha`."""
        return penalties_from_alpha(self.alpha, n_covariates)

    def _penalty_tensor(self, n_covariates):
        """Total penalty Σ θ_j S_j as a dense (D,D) tensor, in the natural space."""
        P = penalty_matrix(self._penalties(n_covariates), n_covariates)
        return torch.tensor(P, dtype=self.dtype, device=self.device)

    @staticmethod
    def _natural_and_scaled(*, coef, penalty_tensor, scales):
        """β and P in the natural space, and P_s in the optimizer (scaled) space.

        The optimizer works on scaled coefficients coef = β / scales, so that
        ½ βᵀ P β = ½ coefᵀ P_s coef with P_s = diag(scales) P diag(scales).
        """
        P = penalty_tensor.to(coef.dtype)
        if scales is None:
            return coef, P, P
        beta = coef * scales
        P_s = scales.view(-1, 1) * P * scales.view(1, -1)
        return beta, P, P_s

    @staticmethod
    def _penalty_stats(*, coef, imat, penalty_tensor, scales):
        """Penalty value and effective degrees of freedom.

        Args:
            coef ((B,D) tensor): coefficients, in the optimizer (scaled) space.
            imat ((B,D,D) tensor): inverse of the penalized Hessian, in the
                optimizer (scaled) space.
            penalty_tensor ((D,D) or (B,D,D) tensor): P, in the natural space,
                shared by the B fits or one per fit.
            scales ((D,) tensor or None): see `_rescale`.

        Returns:
            penalty ((B,) tensor): 1/2 * βᵀ P β, with β = coef * scales.
            edf ((B,) tensor): D - trace(H⁻¹ P_s), with P_s = S P S.
        """
        beta, P, P_s = CoxPHSurvivalAnalysis._natural_and_scaled(
            coef=coef, penalty_tensor=penalty_tensor, scales=scales
        )
        D = coef.shape[-1]
        imat = imat.to(coef.dtype)
        if P.ndim == 2:  # the same penalty for the B fits
            penalty = 0.5 * torch.einsum("bd,de,be->b", beta, P, beta)
            edf = D - torch.einsum("bde,ed->b", imat, P_s)
        else:  # one penalty per fit
            penalty = 0.5 * torch.einsum("bd,bde,be->b", beta, P, beta)
            edf = D - torch.einsum("bde,bed->b", imat, P_s)
        return penalty, edf

    @staticmethod
    def _block_stats(*, coef, imat, penalties, penalty_tensor, scales, thetas=None):
        """Penalty value and effective degrees of freedom of each penalty block.

        The edf of coefficient d is F[d, d], with F = I - H⁻¹ P_s (the
        "influence" of the data on that coefficient: 1 if unpenalized, -> 0
        when infinitely penalized). The edf of a block is the sum of F[d, d]
        over its coefficients, as for the smooth terms of mgcv. F[d, d] does
        not depend on the scaling, so no rescaling is needed.

        If two blocks share coefficients, these coefficients count in both
        blocks: the block edfs then don't add up to the total edf.

        Args:
            coef, imat, penalty_tensor, scales: see `_penalty_stats`.
            penalties (list of QuadraticPenalty): the J penalty blocks.
            thetas ((B,J) tensor, optional): the strength of each block in
                each of the B fits, when they differ from one fit to another
                (e.g. on a grid). Defaults to the θ of `penalties`.

        Returns:
            block_penalty ((B,J) tensor): ½ θ_j β[idx_j]ᵀ S_j β[idx_j].
            block_edf ((B,J) tensor): Σ_{d in idx_j} F[d, d].
        """
        beta, _, P_s = CoxPHSurvivalAnalysis._natural_and_scaled(
            coef=coef, penalty_tensor=penalty_tensor, scales=scales
        )
        # Diagonal of F = I - H⁻¹ P_s, for each of the B fits: (B, D)
        imat = imat.to(coef.dtype)
        if P_s.ndim == 2:  # the same penalty for the B fits
            edf_per_coef = 1 - torch.einsum("bde,ed->bd", imat, P_s)
        else:  # one penalty per fit
            edf_per_coef = 1 - torch.einsum("bde,bed->bd", imat, P_s)

        B, J = coef.shape[0], len(penalties)
        if thetas is None:
            thetas = coef.new_tensor([[block.theta for block in penalties]])
            thetas = thetas.reshape(1, J).expand(B, J)
        assert thetas.shape == (B, J)

        block_penalty = coef.new_zeros((B, J))
        block_edf = coef.new_zeros((B, J))
        for j, block in enumerate(penalties):
            idx = torch.as_tensor(block.indices, device=coef.device)
            S = torch.as_tensor(block.S, dtype=coef.dtype, device=coef.device)
            b = beta[:, idx]  # (B, k)
            block_penalty[:, j] = (
                0.5 * thetas[:, j] * torch.einsum("bd,de,be->b", b, S, b)
            )
            block_edf[:, j] = edf_per_coef[:, idx].sum(dim=-1)
        return block_penalty, block_edf

    @typecheck
    def fit(
        self,
        covariates: Float64Array["intervals covariates"],
        stop: Int64Array["intervals"],
        *,
        start: Int64Array["intervals"] | None = None,
        event: Int64Array["intervals"] | None = None,
        patient: Int64Array["intervals"] | None = None, # patient Id is needed for bootstraps purposes
        strata: Int64Array["intervals"] | None = None,
        batch: Int64Array["patient"] | None = None,
        init: Float64Array["covariates"] | None = None,
        bootstrap_indices=None,
        keep_bootstrap_indices: Bool = False,

    ):
        """Fits the CoxPH model to the data and stores the results as attributes.

        Args:
            covariates ((I,D) float64 array): covariate values for each interval.
            stop ((I,) int64 array): end time of each interval.
            start ((I,) int64 array, optional): start time of each interval.
                Defaults to 0 for every interval.
            event ((I,) int64 array, optional): 1 if the interval ends with an
                event (death), 0 if it is censored. Defaults to 1 for every interval.
            patient ((I,) int64 array, optional): patient id for each interval.
                Required to draw consistent bootstrap samples when several
                intervals belong to the same patient. Defaults to one interval
                per patient, i.e. patient = [0, 1, ..., I-1].
            strata ((I,) int64 array, optional): stratum id for each interval.
                Defaults to a single stratum for all patients.
            batch ((P,) int64 array, optional): batch id for each patient.
                Independent CoxPH models are fitted for each batch.
                Defaults to a single batch for all patients.
            init ((D,) float64 array, optional): initial values for the
                coefficients. Defaults to zeros.
            bootstrap_indices (optional): a list of raw (B,P) patient-index
                tensors to replay instead of drawing new ones -- see
                `bootstrap()`. Defaults to None, i.e. draw fresh indices.
            keep_bootstrap_indices (bool, optional): if True, store the
                (freshly-drawn or replayed) index chunks as
                `bootstrap_indices_`, so they can be replayed later by another
                `fit()` call. Defaults to False.

        Results are stored as attributes: ``coef_``, ``std_``, ``means_``,
        ``score_``, ``loglik_``, ``loglik_init_``, ``sctest_init_``,
        ``hessian_``, ``imat_``, ``iter_``, ``penalty_``, ``edf_``, and (if
        nbootstraps is set) ``bootstrap_coef_``, ``bootstrap_loglik_`` and
        ``bootstrap_n_events_`` (see `bootstrap()`).

        For each of the J penalty blocks (see `penalties.py`):
        ``penalty_names_`` (list of J names), ``penalty_by_block_`` ((n_batch, J),
        the value ½ θ_j βᵀ S_j β of each block) and ``edf_by_block_``
        ((n_batch, J), the effective degrees of freedom of the coefficients
        of each block).
        """
        dataset, means, scales, n_batch, n_covariates, _mode, loss, penalty_tensor = self._prepare(
            covariates=covariates,
            stop=stop,
            start=start,
            event=event,
            patient=patient,
            strata=strata,
            batch=batch,
        )

        # Run the Newton optimizer: ------------------------------------------------------


        # Vector of initial values of the Newton iteration.
        # Zero for all variables by default.
        if init is None:
            init_tensor = torch.zeros(
                (n_batch, n_covariates), dtype=self.dtype, device=self.device
            )

        else:
            init_tensor = torch.tensor(init, dtype=self.dtype, device=self.device)
            assert init_tensor.shape == (n_covariates,)
            init_tensor = init_tensor.repeat(n_batch, 1)



        res = newton(
            loss=loss(bootstrap=dataset.original_sample()),
            start=init_tensor,
            maxiter=self.maxiter,
            eps=self.eps,
            verbosity=self.verbosity,
        )

        # Extract the results: -----------------------------------------------------------


        # Penalty value and effective degrees of freedom (= D without penalty):
        penalty, edf = self._penalty_stats(
            coef=res.x, imat=res.imat, penalty_tensor=penalty_tensor, scales=scales
        )
        penalty_init, _ = self._penalty_stats(
            coef=init_tensor, imat=res.imat, penalty_tensor=penalty_tensor, scales=scales
        )
        self.penalty_ = penalty
        self.edf_ = edf

        # The same, for each penalty block:
        penalties = self._penalties(n_covariates)
        self.penalty_names_ = [block.name for block in penalties]
        self.penalty_by_block_, self.edf_by_block_ = self._block_stats(
            coef=res.x,
            imat=res.imat,
            penalties=penalties,
            penalty_tensor=penalty_tensor,
            scales=scales,
        )

        # Coef is the truly important result:
        self.coef_ = res.x

        # We also include information to ensure compatibility with the R survival package:
        self.means_ = means
        # Gradient of the log-likehood at the optimum:
        self.score_ = -res.jac
        # Score test statistics (= dot(step, gradient)) at iteration 0:
        self.sctest_init_ = res.score_test_init
        # Unpenalized log-likelihood at iteration 0
        # (res.fun_init = -loglik + penalty, so we add the penalty back):
        self.loglik_init_ = -res.fun_init + penalty_init
        # Unpenalized log-likelihood at the optimum:
        self.loglik_ = -res.fun + penalty
        # Hessian of the log-likelihood at the optimum:
        self.hessian_ = res.hess
        # Inverse of the Hessian at the optimum:
        self.imat_ = res.imat
        # Estimate for the standard errors of the coefficients:
        self.std_ = res.std
        # Number of Newton iteration
        self.iter_ = res.iterations

        # If required, compute a distribution of the coefficients using bootstrap: -------
        if (self.nbootstraps is not None) and (self.nbootstraps > 0):
            self.bootstrap(
                dataset=dataset,
                n_batch=n_batch,
                n_covariates=n_covariates,
                loss=loss,
                init=init,
                indices=bootstrap_indices,
                keep_indices=keep_bootstrap_indices,
                penalty_tensor=penalty_tensor,
                scales=scales,
            )

        # If the covariates have been normalized for the sake of stability,
        # we shouldn't forget to "de-normalize" the results:
        self._rescale(scales=scales, n_covariates=n_covariates)

        # And convert all the attributes to NumPy float64 arrays:
        self.to_numpy()

        # Finally, check the shapes of the results: --------------------------------------
        loglik_shape = (n_batch,)
        coef_shape = (n_batch, n_covariates)
        hessian_shape = (n_batch, n_covariates, n_covariates)


        assert self.means_.shape == (n_covariates,)  # TODO batch this...: coef_shape
        assert self.coef_.shape == coef_shape
        assert self.std_.shape == coef_shape
        assert self.score_.shape == coef_shape

        assert self.sctest_init_.shape == loglik_shape
        assert self.loglik_init_.shape == loglik_shape
        assert self.loglik_.shape == loglik_shape

        assert self.hessian_.shape == hessian_shape
        assert self.imat_.shape == hessian_shape

        assert self.penalty_.shape == loglik_shape
        assert self.edf_.shape == loglik_shape

        blocks_shape = (n_batch, len(self.penalty_names_))
        assert self.penalty_by_block_.shape == blocks_shape
        assert self.edf_by_block_.shape == blocks_shape

    def _penalty_grid(self, alphas, n_coef):
        """The L penalties of a grid, as lists of blocks with the same structure.

        Returns:
            grid (list of L lists of QuadraticPenalty): the blocks of each penalty.
            theta_grid ((L, J) array): the strength of each block in each penalty.
            penalty_grid ((L, D, D) tensor): the total matrix of each penalty.
        """
        if len(alphas) == 0:
            msg = "alphas should contain at least one penalty."
            raise ValueError(msg)
        grid = [penalties_from_alpha(alpha, n_coef) for alpha in alphas]
        if not all(same_blocks(grid[0], blocks) for blocks in grid[1:]):
            msg = (
                "All the penalties of the grid should have the same blocks "
                "(names, indices and S): only their strengths θ may differ."
            )
            raise ValueError(msg)
        L, J = len(grid), len(grid[0])
        theta_grid = np.array([[b.theta for b in blocks] for blocks in grid])
        penalty_grid = torch.tensor(
            np.stack([penalty_matrix(blocks, n_coef) for blocks in grid]),
            dtype=self.dtype,
            device=self.device,
        )
        return grid, theta_grid.reshape(L, J), penalty_grid

    def _init_rows(self, init, n_fits, n_covariates):
        """(n_fits, D) starting point of the Newton iterations: zeros, or `init`."""
        if init is None:
            return torch.zeros(
                (n_fits, n_covariates), dtype=self.dtype, device=self.device
            )
        init_tensor = torch.tensor(init, dtype=self.dtype, device=self.device)
        assert init_tensor.shape == (n_covariates,)
        return init_tensor.repeat(n_fits, 1)

    def _chunks(self, n_rows):
        """Slices of at most `self.batchsize` rows (all of them if None)."""
        size = n_rows if self.batchsize is None else self.batchsize
        return [slice(first, first + size) for first in range(0, n_rows, size)]

    def _fit_rows(
        self,
        *,
        dataset,
        loss,
        patient_counts,
        penalties,
        init,
        n_batch,
        n_covariates,
        start=None,
    ):
        """Fits one penalized model per row, in a batched Newton optimization.

        Row r weighs patient p `patient_counts[r, p]` times (1: as in the data,
        0: left out) and uses the penalty matrix `penalties[r]`. The rows are
        processed by chunks of `self.batchsize` rows, to bound the memory.

        Args:
            dataset, loss: as built by `_prepare()`.
            patient_counts ((R, P) int64 tensor): the weight of each patient.
            penalties ((R, D, D) tensor): the penalty matrix of each row.
            init ((D,) array or None): starting point of every fit.
            n_batch, n_covariates (int): as in `_prepare()`.
            start ((R * n_batch, D) tensor, optional): one starting point per
                fit, in the optimizer (scaled) space, e.g. the solution of a
                previous fit (warm start). Replaces `init`.

        Returns:
            SimpleNamespace with the Newton results x, fun, hess, imat, std of
            the R * n_batch fits, in the order r * n_batch + n (row r, batch n),
            in the optimizer (scaled) space.
        """
        results = []
        for rows in self._chunks(patient_counts.shape[0]):
            resampling = Resampling.from_counts(
                patient_counts=patient_counts[rows], patient=dataset.patient
            )
            if start is None:
                start_rows = self._init_rows(
                    init, len(resampling) * n_batch, n_covariates
                )
            else:
                start_rows = start[rows.start * n_batch : rows.stop * n_batch]
            results.append(
                newton(
                    loss=loss(bootstrap=resampling, penalty=penalties[rows]),
                    start=start_rows,
                    maxiter=self.maxiter,
                    eps=self.eps,
                    verbosity=self.verbosity,
                )
            )
        return SimpleNamespace(
            **{
                key: torch.cat([getattr(res, key) for res in results], dim=0)
                for key in ("x", "fun", "hess", "imat", "std")
            }
        )

    def _loglik_rows(self, *, dataset, loss, patient_counts, coef, n_batch):
        """Unpenalized log-likelihood of each row's weighted data, at given coefficients.

        Args:
            dataset, loss: as built by `_prepare()`.
            patient_counts ((R, P) int64 tensor): as in `_fit_rows()`.
            coef ((R * n_batch, D) tensor): coefficients in the optimizer
                (scaled) space, in the order r * n_batch + n.
            n_batch (int): as in `_prepare()`.

        Returns:
            (R * n_batch,) tensor.
        """
        D = coef.shape[-1]
        logliks = []
        with torch.no_grad():
            for rows in self._chunks(patient_counts.shape[0]):
                resampling = Resampling.from_counts(
                    patient_counts=patient_counts[rows], patient=dataset.patient
                )
                no_penalty = coef.new_zeros((len(resampling), D, D))
                fits = slice(rows.start * n_batch, rows.stop * n_batch)
                objective = loss(bootstrap=resampling, penalty=no_penalty)
                logliks.append(-objective(coef[fits]))
        return torch.cat(logliks, dim=0)

    @staticmethod
    def _cv_folds(dataset, n_folds, seed):
        """Fold of each patient id: patient-level folds, stratified by batch and event.

        Within each group of patients (same batch, with or without an event),
        the patients are shuffled and dealt in turn to the folds, so that every
        fold gets its share of the events of every batch. The dealing goes on
        from one group to the next, so that the folds have balanced sizes.

        Patient ids are kept as given (they may start at 1, or have gaps),
        while the per-patient arrays such as `dataset.batch` follow the sorted
        list of the ids that occur, `dataset.patient_unique`.

        Returns:
            (max id + 1,) int64 array: the fold of each patient id, and -1 for
            the ids that have no interval. It is indexed like the patient
            counts of a `Resampling`.
        """
        patient_ids = numpy(dataset.patient_unique)  # (P,), sorted
        n_patients = len(patient_ids)
        if not 2 <= n_folds <= n_patients:
            msg = (
                f"n_folds should be between 2 and the number of patients "
                f"({n_patients}). Received {n_folds}."
            )
            raise ValueError(msg)
        n_ids = int(patient_ids.max()) + 1
        has_event_by_id = np.zeros(n_ids, dtype=bool)
        has_event_by_id[numpy(dataset.patient[dataset.event == 1])] = True
        has_event = has_event_by_id[patient_ids]  # (P,), like dataset.batch
        batch = numpy(dataset.batch)  # (P,)

        rng = np.random.default_rng(seed)
        folds = np.empty(n_patients, dtype=np.int64)
        dealt = 0
        for b in np.unique(batch):
            for event in (True, False):
                members = np.flatnonzero((batch == b) & (has_event == event))
                rng.shuffle(members)
                folds[members] = (dealt + np.arange(len(members))) % n_folds
                dealt += len(members)

        folds_by_id = np.full(n_ids, -1, dtype=np.int64)
        folds_by_id[patient_ids] = folds
        return folds_by_id

    @typecheck
    def fit_cv(
        self,
        covariates: Float64Array["intervals covariates"],
        stop: Int64Array["intervals"],
        *,
        alphas: list,
        n_folds: Int = 5,
        seed: Int = 0,
        start: Int64Array["intervals"] | None = None,
        event: Int64Array["intervals"] | None = None,
        patient: Int64Array["intervals"] | None = None,
        strata: Int64Array["intervals"] | None = None,
        batch: Int64Array["patient"] | None = None,
        init: Float64Array["covariates"] | None = None,
    ):
        """Selects the penalty of a grid by K-fold cross-validation.

        The patients are split into K = `n_folds` folds (stratified by batch
        and by event, see `_cv_folds`). For each penalty θ of the grid and
        each fold k, the model is fitted without the patients of fold k, giving
        β_k(θ), and scored with the cross-validated partial log-likelihood of
        Verweij & van Houwelingen (1993):

            CVPL(θ) = Σ_k [ loglik(β_k(θ)) - loglik_k(β_k(θ)) ]

        where loglik uses all the patients and loglik_k all but those of fold
        k. Each term is the contribution of the patients of fold k, with the
        risk sets of the full data: the partial likelihood of fold k alone
        would suffer from its small risk sets.

        The L * K fits are batched, by chunks of `batchsize` rows. The model's
        own `alpha` is ignored.

        Args:
            covariates, stop, start, event, patient, strata, batch, init:
                see `fit()`. Folds are made of patients: all the intervals of
                a patient are in the same fold.
            alphas (list): the L penalties, as in `fit_grid()`.
            n_folds (int): number of folds K, between 2 and the number of
                patients. Defaults to 5.
            seed (int): seed of the random split into folds. Defaults to 0.

        Results are stored as attributes: ``cv_folds_`` (max id + 1,), the
        fold of each patient id (-1 for the ids that have no interval), so that
        ``cv_folds_[patient]`` is the fold of each interval; ``cv_coef_grid_`` (L, K, n_batch, D), the coefficients
        fitted without each fold; ``cv_by_fold_grid_`` (L, K, n_batch), the
        terms of CVPL; ``cv_grid_`` (L, n_batch) = -2 CVPL, the
        cross-validated deviance (lower is better); ``theta_grid_``,
        ``penalty_names_``; and the selection ``best_index_`` (n_batch,) and
        ``best_theta_`` (n_batch, J), as in `fit_grid()`.
        """
        dataset, _means, scales, n_batch, n_covariates, _mode, loss, _ = self._prepare(
            covariates=covariates,
            stop=stop,
            start=start,
            event=event,
            patient=patient,
            strata=strata,
            batch=batch,
        )
        grid, theta_grid, penalty_grid = self._penalty_grid(alphas, n_covariates)
        L, K = len(grid), n_folds

        folds = torch.as_tensor(
            self._cv_folds(dataset, n_folds, seed), device=self.device
        )
        # (K, P): 1 for the patients used to fit without fold k, 0 for fold k
        # (and 1, without effect, for the ids that have no interval).
        train = folds.view(1, -1) != torch.arange(K, device=self.device).view(-1, 1)
        train = train.long()

        # One row per (penalty l, fold k), in the order l * K + k: ----------------------
        patient_counts = train.repeat(L, 1)  # (L * K, P)
        penalties = penalty_grid.repeat_interleave(K, dim=0)  # (L * K, D, D)
        res = self._fit_rows(
            dataset=dataset,
            loss=loss,
            patient_counts=patient_counts,
            penalties=penalties,
            init=init,
            n_batch=n_batch,
            n_covariates=n_covariates,
        )

        # CVPL terms: loglik on all the patients minus loglik on the training ----------
        # patients, both unpenalized, at the coefficients fitted without fold k.
        penalty, _ = self._penalty_stats(
            coef=res.x,
            imat=res.imat,
            penalty_tensor=penalties.repeat_interleave(n_batch, dim=0),
            scales=scales,
        )
        loglik_train = -res.fun + penalty
        loglik_all = self._loglik_rows(
            dataset=dataset,
            loss=loss,
            patient_counts=torch.ones_like(patient_counts),
            coef=res.x,
            n_batch=n_batch,
        )
        cvpl_terms = (loglik_all - loglik_train).reshape(L, K, n_batch)

        coef = res.x if scales is None else res.x * scales
        self.penalty_names_ = [block.name for block in grid[0]]
        self.theta_grid_ = theta_grid
        self.cv_folds_ = numpy(folds)
        self.cv_coef_grid_ = numpy(coef.reshape(L, K, n_batch, n_covariates))
        self.cv_by_fold_grid_ = numpy(cvpl_terms)
        self.cv_grid_ = -2 * self.cv_by_fold_grid_.sum(axis=1)  # (L, n_batch)
        self.best_index_ = np.argmin(self.cv_grid_, axis=0)
        self.best_theta_ = theta_grid[self.best_index_]
        return self

    def _batch_penalty_tensor(self, blocks, thetas, n_coef):
        """(n_batch, D, D) tensor: the penalty of each batch, with its own θ."""
        return torch.tensor(
            np.stack(
                [penalty_matrix(with_thetas(blocks, t), n_coef) for t in thetas]
            ),
            dtype=self.dtype,
            device=self.device,
        )

    @typecheck
    def fit_reml(
        self,
        covariates: Float64Array["intervals covariates"],
        stop: Int64Array["intervals"],
        *,
        start: Int64Array["intervals"] | None = None,
        event: Int64Array["intervals"] | None = None,
        patient: Int64Array["intervals"] | None = None,
        strata: Int64Array["intervals"] | None = None,
        batch: Int64Array["patient"] | None = None,
        init: Float64Array["covariates"] | None = None,
        max_iter: Int = 100,
        tol: Real = 1e-6,
        theta_bounds: tuple[Real, Real] = (1e-8, 1e8),
    ):
        """Fits the model, with the strengths θ of its penalty blocks selected by REML.

        The blocks are those of `alpha` (see `survivalgpu.penalties`), and
        their θ are the starting values (a θ of 0 starts at 1). Each batch
        gets its own θ. The θ are updated with the Fellner-Schall iterations
        (Wood & Fasiolo, 2017):

            θ_j  <-  θ_j · [tr(S⁻ S_j) - tr((H + S)⁻¹ S_j)] / (βᵀ S_j β)

        with a refit of the model after each update, until the largest change
        of log θ is below `tol`. If an update increases the REML score of a
        batch, its step is halved (in log θ), up to 10 times.

        Args:
            covariates, stop, start, event, patient, strata, batch, init:
                see `fit()`.
            max_iter (int): maximum number of Fellner-Schall updates.
            tol (float): stop when max |Δ log θ| < tol.
            theta_bounds ((float, float)): θ is kept in [low, high]. A θ that
                reaches a bound is reported in ``at_boundary_``: e.g. the high
                bound means that the data ask for an infinite penalty.

        Results are stored as attributes:
            - the selection: ``theta_`` (n_batch, J), ``penalty_names_``,
              ``reml_`` (n_batch,), ``at_boundary_`` (n_batch, J),
              ``converged_``, ``n_iter_``, and the path of the iterations
              ``theta_path_`` (n_iter + 1, n_batch, J) and ``reml_path_``
              (n_iter + 1, n_batch).
            - the fit with the selected θ, as after `fit()`: ``coef_``,
              ``std_``, ``loglik_`` (unpenalized), ``penalty_``, ``edf_``,
              ``penalty_by_block_``, ``edf_by_block_``, ``hessian_``,
              ``imat_``.
        """
        dataset, _means, scales, n_batch, n_covariates, _mode, loss, _ = self._prepare(
            covariates=covariates,
            stop=stop,
            start=start,
            event=event,
            patient=patient,
            strata=strata,
            batch=batch,
        )
        blocks = self._penalties(n_covariates)
        if not blocks:
            msg = "fit_reml needs at least one penalty block: set alpha."
            raise ValueError(msg)
        low, high = theta_bounds
        if not 0 < low < high:
            msg = f"theta_bounds should satisfy 0 < low < high. Received {theta_bounds}."
            raise ValueError(msg)
        J = len(blocks)
        n_patients = int(dataset.patient.max()) + 1
        original_sample = torch.ones(
            (1, n_patients), dtype=torch.int64, device=self.device
        )

        def fit_at(thetas, start=None):
            """Fits the n_batch models, each with its θ: (n_batch, J) array.

            `start`: the solution of a previous fit (warm start), or None.
            """
            penalty = self._batch_penalty_tensor(blocks, thetas, n_covariates)
            res = self._fit_rows(
                dataset=dataset,
                loss=loss,
                patient_counts=original_sample,
                penalties=penalty.unsqueeze(0),  # (1 row, n_batch, D, D)
                init=init,
                n_batch=n_batch,
                n_covariates=n_covariates,
                start=start,
            )
            pen, edf = self._penalty_stats(
                coef=res.x, imat=res.imat, penalty_tensor=penalty, scales=scales
            )
            pen_by_block, edf_by_block = self._block_stats(
                coef=res.x,
                imat=res.imat,
                penalties=blocks,
                penalty_tensor=penalty,
                scales=scales,
                thetas=torch.tensor(thetas, dtype=self.dtype, device=self.device),
            )
            # Natural scale of the covariates (see `_rescale`):
            coef, std, hessian, imat = res.x, res.std, res.hess, res.imat
            if scales is not None:
                scales_2 = scales.view(-1, 1) * scales.view(1, -1)
                coef, std = coef * scales, std * scales
                hessian, imat = hessian / scales_2, imat * scales_2
            fitted = SimpleNamespace(
                x=res.x,  # the solution in the optimizer space, for warm starts
                coef=numpy(coef),
                std=numpy(std),
                loglik=numpy(-res.fun + pen),
                penalty=numpy(pen),
                edf=numpy(edf),
                penalty_by_block=numpy(pen_by_block),
                edf_by_block=numpy(edf_by_block),
                hessian=numpy(hessian),
                imat=numpy(imat),
            )
            fitted.reml = laml(
                loglik=fitted.loglik,
                penalty=fitted.penalty,
                hessian=fitted.hessian,
                log_det_penalty=np.array(
                    [
                        log_pseudo_det(with_thetas(blocks, t), n_covariates)
                        for t in thetas
                    ]
                ),
            )
            return fitted

        def update(thetas, fitted):
            """The Fellner-Schall update of the θ of each batch, clipped to the bounds."""
            new = np.empty_like(thetas)
            for n in range(n_batch):
                blocks_n = with_thetas(blocks, thetas[n])
                beta, imat = fitted.coef[n], fitted.imat[n]
                new[n] = fellner_schall_update(
                    theta=thetas[n],
                    trace_pinv=pinv_traces(blocks_n, n_covariates),
                    trace_imat=[
                        np.trace(imat[np.ix_(b.indices, b.indices)] @ b.S)
                        for b in blocks
                    ],
                    quad=[beta[b.indices] @ b.S @ beta[b.indices] for b in blocks],
                )
            return np.clip(new, low, high)

        # Starting point: the θ of the blocks (0 -> 1), the same for every batch.
        thetas = np.array([b.theta if b.theta > 0 else 1.0 for b in blocks])
        thetas = np.clip(np.tile(thetas, (n_batch, 1)), low, high)
        fitted = fit_at(thetas)
        theta_path, reml_path = [thetas], [fitted.reml]

        self.converged_ = False
        for _ in range(max_iter):
            proposal = update(thetas, fitted)
            for _ in range(10):  # halve the steps that increase the REML score
                # Warm start: the new θ are close, so is the new solution.
                new_fitted = fit_at(proposal, start=fitted.x)
                # Near the optimum, V barely changes: only an increase above
                # its numerical noise (relative 1e-8) is a real increase.
                worse = new_fitted.reml > fitted.reml + 1e-8 * np.abs(fitted.reml)
                if not worse.any():
                    break
                proposal[worse] = np.sqrt(thetas[worse] * proposal[worse])
            step = np.abs(np.log(proposal) - np.log(thetas)).max()
            thetas, fitted = proposal, new_fitted
            theta_path.append(thetas)
            reml_path.append(fitted.reml)
            if step < tol:
                self.converged_ = True
                break

        if not self.converged_:
            warnings.warn(
                f"fit_reml did not converge in {max_iter} iterations: "
                f"the last change of log θ was {step:.2e} > tol = {tol}.",
                stacklevel=2,
            )

        self.penalty_names_ = [block.name for block in blocks]
        self.theta_ = thetas
        self.reml_ = fitted.reml
        self.at_boundary_ = np.isclose(thetas, low) | np.isclose(thetas, high)
        self.n_iter_ = len(theta_path) - 1
        self.theta_path_ = np.stack(theta_path)
        self.reml_path_ = np.stack(reml_path)

        self.coef_ = fitted.coef
        self.std_ = fitted.std
        self.loglik_ = fitted.loglik
        self.penalty_ = fitted.penalty
        self.edf_ = fitted.edf
        self.penalty_by_block_ = fitted.penalty_by_block
        self.edf_by_block_ = fitted.edf_by_block
        self.hessian_ = fitted.hessian
        self.imat_ = fitted.imat

        assert self.theta_.shape == (n_batch, J)
        assert self.coef_.shape == (n_batch, n_covariates)
        return self

    @typecheck
    def fit_grid(
        self,
        covariates: Float64Array["intervals covariates"],
        stop: Int64Array["intervals"],
        *,
        alphas: list,
        criterion: Literal["aic", "bic", "reml"] = "reml",
        start: Int64Array["intervals"] | None = None,
        event: Int64Array["intervals"] | None = None,
        patient: Int64Array["intervals"] | None = None,
        strata: Int64Array["intervals"] | None = None,
        batch: Int64Array["patient"] | None = None,
        init: Float64Array["covariates"] | None = None,
    ):
        """Fits one model per penalty of a grid, all at once.

        The L penalties are fitted in a single (batched) Newton optimization:
        the original sample is repeated L times along the "bootstrap" axis of
        the objective, with one penalty matrix per copy. The model's own
        `alpha` is ignored.

        Args:
            covariates, stop, start, event, patient, strata, batch, init:
                see `fit()`. `init` is the starting point of every fit.
            alphas (list): the L penalties, each in any format accepted by
                `alpha` (float, (D,) or (D,D) array, list of QuadraticPenalty).
                They must all have the same blocks (same names, indices and
                S): only their strengths θ may differ. To include θ = 0 in
                the grid, give the blocks themselves, with theta=0.
            criterion (str): how to select the best penalty of the grid, for
                each batch: "aic", "bic" or "reml" (see `selection.py`).
                The three criteria are computed in any case. Defaults to "reml".

        Results are stored as attributes, with a leading axis of size L:
        ``coef_grid_``, ``std_grid_`` (L, n_batch, D); ``loglik_grid_``
        (unpenalized), ``penalty_grid_``, ``edf_grid_`` (L, n_batch);
        ``penalty_by_block_grid_``, ``edf_by_block_grid_`` (L, n_batch, J);
        ``hessian_grid_``, ``imat_grid_`` (L, n_batch, D, D);
        ``theta_grid_`` (L, J), the strength of each block in each fit; and
        ``penalty_names_``, the names of the J blocks.

        Scores of each fit, lower is better: ``aic_grid_``, ``bic_grid_``,
        ``reml_grid_`` (L, n_batch), with ``n_events_`` (n_batch,) used by the
        BIC. The selection, for each batch: ``best_index_`` (n_batch,), the
        index in the grid of the lowest score for `criterion`, and
        ``best_theta_`` (n_batch, J), the strengths of its blocks.
        """
        dataset, _means, scales, n_batch, n_covariates, _mode, loss, _ = self._prepare(
            covariates=covariates,
            stop=stop,
            start=start,
            event=event,
            patient=patient,
            strata=strata,
            batch=batch,
        )

        grid, theta_grid, penalty_grid = self._penalty_grid(alphas, n_covariates)
        L, J = theta_grid.shape

        # L copies of the original sample (each patient counts once), one per penalty:
        n_patients = int(dataset.patient.max()) + 1
        res = self._fit_rows(
            dataset=dataset,
            loss=loss,
            patient_counts=torch.ones(
                (L, n_patients), dtype=torch.int64, device=self.device
            ),
            penalties=penalty_grid,
            init=init,
            n_batch=n_batch,
            n_covariates=n_covariates,
        )

        # Statistics: the Newton results have one row per (penalty l, batch n), ----------
        # in the order l * n_batch + n, so each penalty is repeated n_batch times.
        penalty_rows = penalty_grid.repeat_interleave(n_batch, dim=0)
        theta_rows = torch.tensor(theta_grid, dtype=self.dtype, device=self.device)
        theta_rows = theta_rows.repeat_interleave(n_batch, dim=0)

        penalty, edf = self._penalty_stats(
            coef=res.x, imat=res.imat, penalty_tensor=penalty_rows, scales=scales
        )
        penalty_by_block, edf_by_block = self._block_stats(
            coef=res.x,
            imat=res.imat,
            penalties=grid[0],
            penalty_tensor=penalty_rows,
            scales=scales,
            thetas=theta_rows,
        )

        # Back to the natural scale of the covariates (see `_rescale`):
        coef, std, hessian, imat = res.x, res.std, res.hess, res.imat
        if scales is not None:
            scales_2 = scales.view(-1, 1) * scales.view(1, -1)
            coef, std = coef * scales, std * scales
            hessian, imat = hessian / scales_2, imat * scales_2

        def per_penalty(x):
            """(L * n_batch, ...) tensor -> (L, n_batch, ...) NumPy array."""
            return numpy(x.reshape(L, n_batch, *x.shape[1:]))

        self.penalty_names_ = [block.name for block in grid[0]]
        self.theta_grid_ = theta_grid
        self.coef_grid_ = per_penalty(coef)
        self.std_grid_ = per_penalty(std)
        self.loglik_grid_ = per_penalty(-res.fun + penalty)  # unpenalized
        self.penalty_grid_ = per_penalty(penalty)
        self.edf_grid_ = per_penalty(edf)
        self.penalty_by_block_grid_ = per_penalty(penalty_by_block)
        self.edf_by_block_grid_ = per_penalty(edf_by_block)
        self.hessian_grid_ = per_penalty(hessian)
        self.imat_grid_ = per_penalty(imat)

        # Scores of each fit, and selection: ---------------------------------------------
        # Number of events in each batch, for the BIC:
        self.n_events_ = numpy(
            torch.bincount(
                dataset.batch_intervals[dataset.event == 1], minlength=n_batch
            )
        ).astype(np.float64)
        # log |S|₊ only depends on the penalty: one value per fit of the grid.
        log_det_penalty = np.array(
            [log_pseudo_det(blocks, n_covariates) for blocks in grid]
        )
        self.aic_grid_ = aic(self.loglik_grid_, self.edf_grid_)
        self.bic_grid_ = bic(self.loglik_grid_, self.edf_grid_, self.n_events_)
        self.reml_grid_ = laml(
            loglik=self.loglik_grid_,
            penalty=self.penalty_grid_,
            hessian=self.hessian_grid_,
            log_det_penalty=log_det_penalty[:, None],  # (L, 1), for all batches
        )

        self.criterion_ = criterion
        scores = {
            "aic": self.aic_grid_,
            "bic": self.bic_grid_,
            "reml": self.reml_grid_,
        }[criterion]
        self.best_index_ = np.argmin(scores, axis=0)  # (n_batch,)
        self.best_theta_ = theta_grid[self.best_index_]  # (n_batch, J)

        assert self.coef_grid_.shape == (L, n_batch, n_covariates)
        assert self.loglik_grid_.shape == (L, n_batch)
        assert self.reml_grid_.shape == (L, n_batch)
        assert self.best_theta_.shape == (n_batch, J)
        assert self.edf_by_block_grid_.shape == (L, n_batch, J)
        assert self.imat_grid_.shape == (L, n_batch, n_covariates, n_covariates)
        return self

    @typecheck
    def bootstrap(
        self,
        *,
        dataset,
        n_batch: int,
        n_covariates: int,
        loss,
        init: Float64Array["covariates"] | None = None,
        indices=None,
        keep_indices: Bool = False,
        penalty_tensor=None,
        scales=None,
    ):
        """Fits the CoxPH model on a collection of bootstrap resamples.

        Shared building block for `fit()`'s own bootstrap loop, and for
        external callers (e.g. `WCESurvivalAnalysis`) that need to reuse the
        exact same resamples across several model configurations (e.g.
        several `nknots` candidates), so that each replicate is compared
        fairly across configurations.

        Args:
            dataset: the (sorted, scaled) `TorchSurvivalDataset` built by `_prepare()`.
            n_batch (int): number of independent batches, as in `fit()`.
            n_covariates (int): number of covariates, as in `fit()`.
            loss: the `loss(*, bootstrap)` closure built by `_prepare()`.
            init ((D,) float64 array, optional): initial values for the
                coefficients. Defaults to zeros.
            indices (optional): a list of raw (B,P) patient-index tensors to
                replay instead of drawing new ones (see
                `TorchSurvivalDataset.bootstrap_indices()`). Defaults to None,
                i.e. draw `self.nbootstraps` fresh indices, chunked by
                `self.batchsize`.
            keep_indices (bool, optional): if True, store the index chunks
                (freshly-drawn, or replayed from `indices`) as
                `bootstrap_indices_`, so a caller can replay the exact same
                resamples in a later `bootstrap()` call. Defaults to False.
            penalty_tensor ((D,D) tensor, optional): the penalty built by
                `_prepare()`. Defaults to None, i.e. rebuilt from `self.alpha`.
            scales ((D,) tensor, optional): the covariate scales built by
                `_prepare()`. Defaults to None (no scaling).

        Sets `self.bootstrap_coef_`, of shape (nbootstraps, n_batch, n_covariates);
        `self.bootstrap_loglik_`, of shape (nbootstraps, n_batch); and
        `self.bootstrap_n_events_`, of shape (nbootstraps,) -- the number of
        events in each replicate's own resampled data (not the original
        dataset's fixed event count), needed to compute a per-replicate
        information criterion.
        Also sets `self.bootstrap_edf_`, of shape (nbootstraps, n_batch): the
        effective degrees of freedom of each replicate. `bootstrap_loglik_` is
        the unpenalized log-likelihood, like `loglik_`.
        """
        if penalty_tensor is None:
            penalty_tensor = self._penalty_tensor(n_covariates)

        if indices is None:
            indices = dataset.bootstrap_indices(
                nbootstraps=self.nbootstraps, batchsize=self.batchsize
            )

        if keep_indices:
            indices = list(indices)
            self.bootstrap_indices_ = indices

        bootstrap_coef = []
        bootstrap_loglik = []
        bootstrap_edf = []
        bootstrap_n_events = []
        for chunk in indices:
            bootstrap = Resampling(indices=chunk, patient=dataset.patient)
            B = len(bootstrap)

            # Vector of initial values of the Newton iteration.
            # Zero for all variables by default.
            if init is None:
                init_tensor = torch.zeros(
                    (B * n_batch, n_covariates),
                    dtype=self.dtype,
                    device=self.device,
                )
            else:
                init_tensor = torch.tensor(init, dtype=self.dtype, device=self.device)
                assert init_tensor.shape == (n_covariates,)
                init_tensor = init_tensor.repeat(B * n_batch, 1)

            res = newton(
                loss=loss(bootstrap=bootstrap),
                start=init_tensor,
                maxiter=self.maxiter,
                eps=self.eps,
                verbosity=self.verbosity,
            )
            # Reshaping (instead of stacking un-reshaped chunks) lets chunks
            # of different sizes be concatenated below -- the last chunk is
            # smaller than the others whenever nbootstraps % batchsize != 0.
            bootstrap_coef.append(res.x.reshape(B, n_batch, n_covariates))
            # Unpenalized log-likelihood at the optimum, same convention as loglik_:
            penalty, edf = self._penalty_stats(
                coef=res.x, imat=res.imat, penalty_tensor=penalty_tensor, scales=scales
            )
            bootstrap_loglik.append((-res.fun + penalty).reshape(B, n_batch))
            bootstrap_edf.append(edf.reshape(B, n_batch))
            # Weighted number of events actually present in this replicate's
            # resampled data, matching how interval_weights already enters
            # the likelihood itself:
            bootstrap_n_events.append(
                (bootstrap.interval_weights.to(self.dtype) * dataset.event.to(self.dtype)).sum(dim=-1)
            )

        self.bootstrap_coef_ = torch.cat(bootstrap_coef, dim=0)
        self.bootstrap_loglik_ = torch.cat(bootstrap_loglik, dim=0)
        self.bootstrap_n_events_ = torch.cat(bootstrap_n_events, dim=0)
        self.bootstrap_edf_ = torch.cat(bootstrap_edf, dim=0)
        assert self.bootstrap_coef_.shape == (self.nbootstraps, n_batch, n_covariates)
        assert self.bootstrap_loglik_.shape == (self.nbootstraps, n_batch)
        assert self.bootstrap_n_events_.shape == (self.nbootstraps,)
        assert self.bootstrap_edf_.shape == (self.nbootstraps, n_batch)
    @typecheck
    def _rescale(
        self,
        *,
        scales: FloatTensor["covariates"] | None,
        n_covariates: int,
    ):
        """Restores proper scaling for the parameters of the CoxPH model.

        For the sake of numerical stability (and backward compatibility with the R
        survival package), if doscale is True, we normalize the covariates with:

        cov[:,i] *= scales[i]

        where

        scales[i] = 1 / mean(abs(cov[:,i])).

        This induces a scaling of the model parameters that we "undo" with the code below.
        """

        # If the covariates have been normalized for the sake of stability,
        # we shouldn't forget to "de-normalize" the results:

        if scales is not None:
            assert scales.shape == (n_covariates,)

            # (B,D) * (D,) = (B,D)
            self.coef_ = self.coef_ * scales
            self.std_ = self.std_ * scales
            self.score_ = self.score_ / scales

            # (B,D,D) * (D,D) = (B,D,D)
            scales_2 = scales.view(n_covariates, 1) * scales.view(1, n_covariates)
            self.hessian_ = self.hessian_ / scales_2
            self.imat_ = self.imat_ * scales_2

    @typecheck
    def to_numpy(self):
        self.means_ = numpy(self.means_)
        self.coef_ = numpy(self.coef_)
        self.std_ = numpy(self.std_)
        self.score_ = numpy(self.score_)

        self.sctest_init_ = numpy(self.sctest_init_)
        self.loglik_init_ = numpy(self.loglik_init_)
        self.loglik_ = numpy(self.loglik_)
        self.penalty_ = numpy(self.penalty_)
        self.edf_ = numpy(self.edf_)
        self.penalty_by_block_ = numpy(self.penalty_by_block_)
        self.edf_by_block_ = numpy(self.edf_by_block_)

        self.hessian_ = numpy(self.hessian_)
        self.imat_ = numpy(self.imat_)

        if hasattr(self, "bootstrap_coef_"):
            self.bootstrap_coef_ = numpy(self.bootstrap_coef_)
            self.bootstrap_loglik_ = numpy(self.bootstrap_loglik_)
            self.bootstrap_n_events_ = numpy(self.bootstrap_n_events_)
            self.bootstrap_edf_ = numpy(self.bootstrap_edf_)


# Functional Numpy API, called by our R wrapper:
def coxph_numpy(
    *,
    x,
    start,
    stop,
    deaths,
    patient_id=None,
    bootstrap=0,
    batchsize=None,
    ties="efron",
    # survtype,
    strata=None,
    maxiter=20,
    init=None,
    eps=1e-5,
    alpha=0,
    verbosity=0,
    doscale=False,
    device,
    dtype = np.float64,
):
    """Implements the Cox Proportional Hazards model.

    Args:
        x ((N,D) float32 tensor): the input features.
        times ((N,) int32 tensor): observation times.
        deaths ((N,) int32 tensor): 1 if the subjects dies at time t, 0 if it survives.
        bootstrap (int, optional): Number of repeats for the bootstrap cross-validation.
            Defaults to 1.
        batchsize (int, optional): Number of bootstrap copies that should be handled at a time.
            Defaults to 0, which means that we handle all copies at once.
            If you run into out of memory errors, please consider using batchsize=100, 10 or 1.
        ties (str, optional): method to handle ties - either "efron" or "breslow".
            Defaults to "efron".

    Raises:
        ValueError: If the batchsize is non-zero and does not divide the requested
            number of bootstraps.

    Returns:
        dict of torch Tensors: with keys
            "coef": (B,D) or (B,C,D) tensor of optimal weights for each bootstrap.
            "loglik init": (B,) or (B,C) tensor of values of the log-likelihood at iteration 0.
            "sctest init": (B,) or (B,C) tensor of values of the score test at iteration 0.
            "loglik": (B,) or (B,C) tensor of values of the log-likelihood at the optimum.
            "u": (B,D) or (B,C,D) tensor of gradients of the log-likelihood at the optimum (should be close to zero).
            "hessian": (B,D,D) or (B,C,D,D) tensor that represents, for each bootstrap, the Hessian of the neg-log-likelihood at the optimum - this should be a symmetric, positive (D,D) matrix.
            "imat": (B,D,D) or (B,C,D,D) tensor that represents, for each bootstrap, the inverse of the Hessian above. This corresponds to an estimated variance matrix for the optimal coefficients.
    """

    model = CoxPHSurvivalAnalysis(
        alpha=alpha,
        ties=ties,
        maxiter=maxiter,
        eps=eps,
        doscale=doscale,
        verbosity=verbosity,
        dtype = dtype,
        device = device,
        nbootstraps=bootstrap,
        batchsize=batchsize
   )

    # Configure 'start' according to survtype ('counting' or 'right')
    # start = times - 1 if survtype == "counting" else None

    # mock use of strata to avoid unused argument warning


    model.fit(
        covariates=x,
        stop=stop,
        start=start,
        event=deaths,
        strata=strata,
        patient=patient_id,
        init=init,
    )

    # Step 5: turn the list of dicts into a dicts of concatenated results ==========
    output = {
        "means": model.means_,
        "coef": model.coef_,
        "std": model.std_,
        "loglik init": model.loglik_init_,
        "loglik": model.loglik_,
        "sctest_init": model.sctest_init_,
        "u": model.score_,
        "imat": model.imat_,
        "hessian": model.hessian_,
        "iter": model.iter_,
        "penalty": model.penalty_,
        "edf": model.edf_,
    }

    if hasattr(model, "bootstrap_coef_"):
        output["bootstrap_coef"] = model.bootstrap_coef_

    return output



def coxph_R(
    data_X,
    data_Y,
    start,
    stop,
    death,
    covars,
    # survtype,
    patient_id=None,
    bootstrap=0,
    batchsize=0,
    ties="efron",
    strata=None,
    maxiter=20,
    init=None,
    doscale=False,
    profile=None,
    device=None,
    double_precision = True
):

    if patient_id == "None":
        patient_id = None
    if isinstance(covars, str):
        covars = [covars]

    if start == "None":
        start = None
    if device == "None":
        device = None

    if device not in [None, "cpu", "cuda"]:
        msg = f"device should be None, 'cpu' or 'cuda'. Received {device}."
        raise ValueError(msg)

    if device == "cuda" and not use_cuda:
        msg = "CUDA device requested but no GPU available."
        raise ValueError(msg)

    if profile is not None:
        print("Profile trace:", profile)
        print("use_cuda:", use_cuda)
        myprof = torch.autograd.profiler.profile(use_cuda=use_cuda)
    else:
        myprof = nullcontext()

    if strata is not None:
        strata = np.array(strata, dtype=np.int64)
    with myprof as prof:

        if start is not None:
            start = np.array(data_Y[start], dtype=np.int64)
            assert start.dtype == np.int64


        if patient_id is not None:
            patient_id = np.array(data_Y[patient_id], dtype =np.int64)
            assert patient_id.dtype == np.int64


        stop = np.array(data_Y[stop], dtype=np.int64)
        deaths = np.array(data_Y[death], dtype=np.int64)
        # N = len(stop)


        assert stop.dtype == np.int64
        assert deaths.dtype == np.int64




        # cov = [data_X[covar] for covar in covars]
        # x = np.array(cov).T.reshape([N, len(cov)])

        dtype = np.float64 if double_precision else np.float32

        if init is not None:
            # np.atleast_1d guards against reticulate unboxing a length-1 R
            # vector (single-covariate model) into a bare Python scalar,
            # which would otherwise produce a 0-d array here. Cast to
            # float64 (not the double_precision-dependent `dtype` below):
            # like `covariates`/`stop`/`deaths`, .fit()'s raw numpy
            # boundary always expects float64/int64, regardless of
            # double_precision -- that flag only affects internal torch
            # tensor precision, applied later.
            init = np.atleast_1d(np.array(init, dtype=np.float64))

        res = coxph_numpy(
            x=data_X,
            start=start,
            stop=stop,
            deaths=deaths,
            ties=ties,
            # survtype=survtype,
            strata=strata,
            patient_id=patient_id,
            device = device,
            bootstrap=int(bootstrap),
            batchsize=int(batchsize) if batchsize > 0 else None,
            maxiter=int(maxiter) if profile is None else 1,
            init=init,
            verbosity=0,
            alpha=0.0,
            doscale=doscale,
            dtype=dtype
        )

    if profile is not None:
        prof.export_chrome_trace(profile)

    return res
