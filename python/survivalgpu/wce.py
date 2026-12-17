# Python >= 3.7:
import itertools
import warnings
from contextlib import nullcontext

import numpy as np

# Use PyTorch for fast array manipulations (on the GPU):
import torch

from .coxph import CoxPHSurvivalAnalysis
from .penalties import QuadraticPenalty, penalties_from_alpha, with_thetas
from .typecheck import (
    Float64Array,
    Int,
    Int64Array,
    Literal,
    Real,
    TorchDevice,
    typecheck,
)
from .utils import default_device, float32, float64, use_cuda
from .wce_features import (
    bspline_atoms,
    difference_penalty,
    wce_features_batch,
)


class WCESurvivalAnalysis:
    @typecheck
    def __init__(
        self,
        *,
        cutoff: Int,
        nknots: Int | list[Int] | tuple[Int, ...] = 1,
        order: Int = 3,
        constrained: Literal["right", "left"] | None = None,
        knot_placement: Literal["quantile", "uniform"] = "quantile",
        criterion: Literal["aic", "bic", "cv", "reml"] = "bic",
        lambda_pspline: Real | list[Real] | tuple[Real, ...] | None = None,
        diff_order: Int = 2,
        survival_model=None,
        dtype = np.float64,
        device = None,
        nbootstraps: Int | None = None,
        batchsize: Int | None = None,
        cv_folds: Int = 5,
        cv_seed: Int = 0,
    ):
        """Weighted Cumulative Exposure Model that combines B-spline time-varying features with a CoxPH analysis.

        The total number of degrees of freedom for the risk function (i.e. WCE covariates)
        is equal to:

            nknots + order + 1 if constrained is None,
            nknots + 2         if constrained is "left" or "right".

        Args:
            cutoff (int): Size of the time window for the risk function.
            nknots (int or list of int): Number of knots for the B-splines.
                If several candidates are given, one model is fitted per
                candidate and the one that minimizes the information
                criterion is selected; with `nbootstraps`, this selection is
                repeated in every bootstrap replicate (see `fit()`).
            order (int): Order of the B-splines used to model the risk function.
                `order == 0` corresponds to a piecewise constant risk function,
                `order == 1` corresponds to a piecewise linear risk function,
                `order == 3` corresponds to a piecewise cubic risk function.
            criterion (str): How to select among the candidates. Defaults to "bic".

                - "aic" or "bic": the information criterion reported in
                    `self.info_criterion_`, with a penalty of 2 (AIC) or
                    log(n_events) (BIC, Volinsky and Raftery, 2000) per
                    (effective) degree of freedom.
                - "cv": the cross-validated deviance of each (nknots, λ)
                    candidate (`cv_folds` folds of patients, see
                    `CoxPHSurvivalAnalysis.fit_cv`), reported in `self.cv_grid_`.
                    The ridge on the covariates stays fixed.
                - "reml": λ is not taken from a grid, but selected on a
                    continuous scale by REML (see
                    `CoxPHSurvivalAnalysis.fit_reml`), together with the ridge on
                    the covariates if the Cox model has one: `lambda_pspline`
                    and the `alpha` of the Cox model are then starting values
                    (lambda_pspline=None starts at 1). Needs a single `nknots`
                    and a single `lambda_pspline`, since REML scores of
                    different spline bases are not comparable.

                With "cv" and "reml", `self.info_criterion_` reports the BIC.
                Bootstrap is not supported yet with "cv" and "reml".
            constrained (str or None): Whether the B-splines should be constrained.
                Defaults to None (i.e. no constraint).

                Other options are:

                - "Left" or "L": the drug has no immediate effect on the risk.
                    We remove features that correspond to basis functions that have
                    a non-zero value or derivative on the "left" of the domain,
                    i.e. around the exposure time.
                    This is useful to model a risk function that has no "immediate" impact.

                - "Right" or "R": the drug has no effect on the risk around the cutoff time.
                    We remove features that correspond to basis functions that have
                    a non-zero value or derivative on the "right" of the domain,
                    i.e. around the "exposure+cutoff" time.
                    This is useful to model a risk function that vanishes "at infinity".
            knot_placement (str): How to position the B-Spline knots. Defaults to "quantile".

                - "quantile": matches the WCE R package convention. The `nknots`
                    inner knots sit at regular quantiles of the time window, but the
                    boundary "padding" knots are always spaced by 1, regardless of
                    the interior spacing. For a large cutoff relative to nknots,
                    this makes the boundary basis functions narrower than the
                    interior ones.

                - "uniform": every knot -- inner and boundary padding alike -- is
                    spaced by the same amount, cutoff / (nknots + 1), so all basis
                    functions have the same width. This is the design required by
                    P-splines (Eilers & Marx, 1996): their difference penalty on
                    adjacent coefficients assumes equally-spaced knots, and the
                    uneven "quantile" spacing distorts that penalty near the
                    boundaries.
            lambda_pspline (float or list of float, optional): P-spline
                smoothing parameter λ (Eilers & Marx, 1996). If set, the WCE
                coefficients alpha are estimated by maximizing the penalized
                partial likelihood
                    loglik(alpha) - λ/2 * |Δ_d alpha|²,
                where Δ_d is the `diff_order`-th order difference operator.
                The usual recipe is to use many knots (e.g. nknots=10 to 20,
                with knot_placement="uniform") and let λ control the smoothness.
                If several values are given, one model is fitted per
                (nknots, λ) pair and the one that minimizes the information
                criterion (with effective degrees of freedom) is selected.
                Defaults to None, i.e. no penalty.
            diff_order (int): order d of the difference penalty. d=2 (default)
                shrinks the risk function towards a straight line, d=1 towards
                a constant. Ignored if `lambda_pspline` is None.
            survival_model: Estimator that will be used to
                perform a risk analysis from the WCE covariates.
                For now, we only support the CoxPHSurvivalAnalysis model.
                Its `alpha` is used as a ridge penalty on the non-WCE
                covariates only (float, (C,) or (C,C) array); the WCE
                coefficients are penalized through `lambda_pspline`.
            dtype: Either np.float32 or np.float64. Defaults to np.float64.
            device: Device (e.g. "cpu" or "cuda") on which to run the computations.
                Defaults to the best available device.
            nbootstraps (int, optional): Number of bootstrap resamples to fit, in addition to the main model.
                Defaults to None (i.e. no bootstrapping).
            batchsize (int, optional): Number of bootstrap resamples to process at once on the GPU.
                Defaults to None, i.e. all the bootstraps are processed at once.
                Also used for the cross-validation fits.
            cv_folds (int): number of folds for criterion="cv". Defaults to 5.
            cv_seed (int): seed of the random split into folds for
                criterion="cv". Defaults to 0.
        """
        # Let the model remember the parameters of the analysis.
        # Note that all type and value checks are performed in the attribute setters:
        self.order = order
        self.cutoff = cutoff
        self.nknots = nknots
        self.constrained = constrained
        self.knot_placement = knot_placement
        self.criterion = criterion
        self.lambda_pspline = lambda_pspline
        self.diff_order = diff_order
        self.cv_folds = cv_folds
        self.cv_seed = cv_seed

        if criterion == "reml":
            if len(self.nknots_candidates) > 1:
                msg = (
                    'criterion="reml" needs a single nknots: the REML scores of '
                    f"different spline bases are not comparable. Received {nknots}. "
                    'Use criterion="cv" to compare several nknots.'
                )
                raise ValueError(msg)
            if len(self.lambda_pspline_candidates) > 1:
                msg = (
                    'criterion="reml" selects λ on a continuous scale: '
                    "lambda_pspline should be a single starting value, or None. "
                    f"Received {lambda_pspline}."
                )
                raise ValueError(msg)
            if self.lambda_pspline is None:
                self.lambda_pspline = 1.0
        if criterion in ("cv", "reml") and nbootstraps:
            msg = f'Bootstrap is not supported yet with criterion="{criterion}".'
            raise NotImplementedError(msg)

        if self.penalized and self.knot_placement != "uniform":
            warnings.warn(
                "P-splines (lambda_pspline is not None) assume equally spaced "
                f"knots, but knot_placement={self.knot_placement!r}: the boundary "
                "basis functions are narrower than the interior ones, which "
                "distorts the difference penalty. Consider knot_placement='uniform'.",
                stacklevel=2,
            )

        if survival_model is None:
            survival_model = CoxPHSurvivalAnalysis()

        # Penalty on the non-WCE covariates, as set by the user on their Cox model.
        # The Cox model is recreated below, so we save it before it is lost.
        self.covariate_alpha = getattr(survival_model, "alpha", 0.0)

        if isinstance(survival_model, CoxPHSurvivalAnalysis):
            survival_model = CoxPHSurvivalAnalysis(
                maxiter=20, device=device, nbootstraps=nbootstraps, batchsize=batchsize, dtype = dtype
            )


        self.survival_model = survival_model



        if dtype == np.float32:
            self.dtype = float32
        elif dtype == np.float64:
            self.dtype = float64
        else:
            msg = f"dtype should be np.float32 or np.float64. Received {dtype}."
            raise ValueError(msg)

        self.device = device if device is not None else default_device

        if nbootstraps == 0:
            nbootstraps = None

        self.nbootstraps = nbootstraps
        self.batchsize = batchsize





    @staticmethod
    def _validate_non_negative_int(value, name):
        if int(value) != value:
            msg = (
                f"{name} should be an integer. "
                f"Received {value} of type {type(value)}."
            )
            raise TypeError(msg)

        if int(value) < 0:
            msg = f"{name} should be >= 0. " f"Received {value}."
            raise ValueError(msg)

        return int(value)

    def set_non_negative_int(self, value, name):
        setattr(self, "_" + name, self._validate_non_negative_int(value, name))

    # The order should be an integer >= 0 --------------------------------
    @property
    def order(self):
        return self._order

    @order.setter
    def order(self, new_o):
        self.set_non_negative_int(new_o, "order")

    # nknots is either a single non-negative integer, or a list of candidate
    # values to try (stored as a sorted, deduplicated tuple) -----------------------------
    @property
    def nknots(self):
        return self._nknots

    @nknots.setter
    def nknots(self, new_n):
        if isinstance(new_n, list | tuple):
            if len(new_n) == 0:
                msg = "nknots must contain at least one candidate value."
                raise ValueError(msg)
            candidates = sorted(
                {self._validate_non_negative_int(n, "nknots") for n in new_n}
            )
            self._nknots = tuple(candidates)
        else:
            self.set_non_negative_int(new_n, "nknots")

    @property
    def nknots_candidates(self):
        """The candidate `nknots` values to fit and select from, always as a tuple."""
        return self.nknots if isinstance(self.nknots, tuple) else (self.nknots,)

    # The cutoff value should be an integer >= 0 -----------------------------------------
    @property
    def cutoff(self):
        return self._cutoff

    @cutoff.setter
    def cutoff(self, new_cutoff):
        self.set_non_negative_int(new_cutoff, "cutoff")

    # lambda_pspline is None (no penalty), a single λ >= 0, or a tuple of candidates -----
    @property
    def lambda_pspline(self):
        return self._lambda_pspline

    @lambda_pspline.setter
    def lambda_pspline(self, new_lambda):
        if new_lambda is None:
            self._lambda_pspline = None
            return

        if isinstance(new_lambda, list | tuple | np.ndarray):
            values = list(new_lambda)
        else:
            values = [new_lambda]
        if len(values) == 0:
            msg = "lambda_pspline must contain at least one candidate value."
            raise ValueError(msg)

        values = sorted({float(v) for v in values})
        if values[0] < 0 or not np.all(np.isfinite(values)):
            msg = (
                "lambda_pspline should only contain finite values >= 0. "
                f"Received {new_lambda}."
            )
            raise ValueError(msg)
        self._lambda_pspline = tuple(values) if len(values) > 1 else values[0]

    @property
    def lambda_pspline_candidates(self):
        """The candidate λ values, always as a tuple ((0.0,) if no penalty)."""
        if self.lambda_pspline is None:
            return (0.0,)
        if isinstance(self.lambda_pspline, tuple):
            return self.lambda_pspline
        return (self.lambda_pspline,)

    @property
    def penalized(self):
        """True if at least one candidate λ is > 0."""
        return any(lam > 0 for lam in self.lambda_pspline_candidates)

    @property
    def candidates(self):
        """All the (nknots, λ) pairs to fit, nknots-major."""
        return list(
            itertools.product(self.nknots_candidates, self.lambda_pspline_candidates)
        )

    # diff_order is an integer >= 0 --------------------------------------------------------
    @property
    def diff_order(self):
        return self._diff_order

    @diff_order.setter
    def diff_order(self, new_d):
        self.set_non_negative_int(new_d, "diff_order")

    # "Constrained" only accepts three values: None, "Left" and "Right" ------------------
    @property
    def constrained(self):
        return self._constrained

    @constrained.setter
    def constrained(self, new_c):
        supported_values = [None, "left", "right"]
        if new_c not in supported_values:
            msg = (
                f"constrained should be one of {supported_values}. "
                f"Received {new_c}."
            )
            raise ValueError(msg)
        self._constrained = new_c

    # "knot_placement" only accepts "quantile" and "uniform" -----------------------------
    @property
    def knot_placement(self):
        return self._knot_placement

    @knot_placement.setter
    def knot_placement(self, new_k):
        supported_values = ["quantile", "uniform"]
        if new_k not in supported_values:
            msg = (
                f"knot_placement should be one of {supported_values}. "
                f"Received {new_k}."
            )
            raise ValueError(msg)
        self._knot_placement = new_k

    # The number of WCE features depends on nknots, the order and constrained -----------
    def _n_atoms_for(self, nknots):
        if self.constrained is None:
            return nknots + self.order + 1
        else:
            # TODO: fix when self.order != 3
            return nknots + 2

    @property
    def n_atoms(self):
        if isinstance(self.nknots, tuple):
            msg = (
                "n_atoms is not defined when nknots is a list of candidates "
                f"(nknots={self.nknots}): it depends on which candidate you "
                "mean. Use _n_atoms_for(candidate), or fit the model and "
                "look at WCE_coef_grid_."
            )
            raise TypeError(msg)
        return self._n_atoms_for(self.nknots)

    # Functions related to the B-Spline atoms --------------------------------------------
    def _constrain(self, features, *, nknots):
        """Enforces a boundary condition on the B-Spline by discarding some basis functions.

        Args:
            features ((N,D) tensor): Time-dependent WCE features.
                Each line corresponds to a sampling time.
                Each column corresponds to a WCE basis function (= "atom").
            nknots: Number of interior knots used to build `features`.

        Returns:
            truncated features ((N,D) or (N,D-(order-1)) tensor: Relevant WCE features.
        """
        assert len(features.shape) == 2
        assert features.shape[1] == nknots + self.order + 1

        # TODO: fix when self.order != 3

        if self.constrained == "right":
            return features[:, : -(self.order - 1)]

        elif self.constrained == "left":
            return features[:, (self.order - 1) :]

        elif self.constrained is None:
            return features
        else:
            msg = (
                "constrained should be None, 'left' or 'right'. "
                f"Received {self.constrained}."
            )
            raise ValueError(msg)

    def _atoms_for(self, nknots):
        """Samples the B-spline basis functions on the interval [0, cutoff-1]."""
        atoms, _ = bspline_atoms(
            cutoff=self.cutoff, order=self.order, nknots=nknots,
            knot_placement=self.knot_placement, dtype=self.dtype,
            device=self.device,
        )
        atoms = self._constrain(atoms, nknots=nknots)
        assert atoms.shape == (self.cutoff, self._n_atoms_for(nknots))
        return atoms

    def _kept_atoms(self, nknots):
        """Indices of the atoms that survive `_constrain`, among the nknots + order + 1."""
        idx = np.arange(nknots + self.order + 1)
        return self._constrain(idx.reshape(1, -1), nknots=nknots)[0]

    def _wce_penalty(self, nknots, lambda_pspline, keep_zero=False):
        """P-spline block λ Δ_dᵀ Δ_d on the WCE atoms, or None if λ = 0.

        With keep_zero=True, λ = 0 gives a block with θ = 0 instead of None:
        a grid of λ then has the same blocks everywhere (see `fit_grid`).

        The Cox coefficients are [covariates..., WCE atoms...]: the atoms sit
        after the n_covariates non-WCE coefficients. The difference penalty is
        built on all the atoms, then restricted to the ones kept by
        `constrained`.
        """
        if lambda_pspline == 0 and not keep_zero:
            return None
        S = difference_penalty(
            n_atoms=nknots + self.order + 1,
            diff_order=self.diff_order,
            keep=self._kept_atoms(nknots),
        )
        n_atoms = self._n_atoms_for(nknots)
        assert S.shape == (n_atoms, n_atoms)
        start = self.n_covariates
        return QuadraticPenalty(
            indices=np.arange(start, start + n_atoms),
            S=S,
            theta=lambda_pspline,
            name="wce",
        )

    def _covariate_penalties(self):
        """Blocks on the non-WCE covariates, from the `alpha` of the Cox model.

        The covariates are the first coefficients, so the blocks built by
        `penalties_from_alpha` on n_covariates coefficients are already at the
        right indices.
        """
        if self.n_covariates == 0:
            return []
        return penalties_from_alpha(self.covariate_alpha, self.n_covariates)

    def _penalties_for(self, nknots, lambda_pspline, keep_zero=False):
        """All the penalty blocks of the Cox model for one (nknots, λ) candidate."""
        penalties = self._covariate_penalties()
        wce = self._wce_penalty(nknots, lambda_pspline, keep_zero=keep_zero)
        if wce is not None:
            penalties.append(wce)
        return penalties

    @property
    def atoms(self):
        """Samples the B-spline basis functions on the interval [0, cutoff-1]."""
        if isinstance(self.nknots, tuple):
            msg = (
                "atoms is not defined when nknots is a list of candidates "
                f"(nknots={self.nknots}): it depends on which candidate you "
                "mean. Use _atoms_for(candidate)."
            )
            raise TypeError(msg)
        return self._atoms_for(self.nknots)

    @property
    def atom_areas(self):
        """Compute the "total risk area under the curve" that is associated to the B-spline basis functions."""
        areas = self.atoms.sum(0)  # {Cutoff, Features) -> (Features,)
        assert areas.shape == (self.n_atoms,)
        return areas

    def plot_basis(self, ax=None, show=True):
        """Plots the B-spline basis functions ("atoms") used to model the risk function.

        This is useful to visually check that a given basis configuration
        (order, nknots, constrained, ...) behaves as expected.

        Args:
            ax (matplotlib.axes.Axes, optional): axes to draw on.
                Defaults to None, i.e. a new figure and axes are created.
            show (bool, optional): whether to call plt.show(). Defaults to True.

        Returns:
            matplotlib.axes.Axes: the axes that were used for the plot.
        """
        import matplotlib.pyplot as plt

        atoms = self.atoms.detach().cpu().numpy()

        if ax is None:
            _, ax = plt.subplots(figsize=(10, 6))

        for i, atom in enumerate(atoms.T):
            ax.plot(atom, label=f"Atom {i}")

        ax.plot(atoms.sum(1), "--", color="black", label="Sum")
        ax.set_xlabel("Time")
        ax.set_ylabel("Basis value")
        ax.set_title(
            f"B-spline basis (order={self.order}, nknots={self.nknots}, "
            f"constrained={self.constrained}, knot_placement={self.knot_placement})"
        )
        ax.legend()

        if show:
            plt.show()

        return ax

    def plot_fitted_basis(self, index=0, ax=None, show=True):
        """Plots the fitted B-spline atoms, scaled by their estimated coefficients.

        Requires the model to have been `.fit()` first: each basis function is
        multiplied by its corresponding entry in `WCE_coef_`, and their sum
        (the dashed curve) is exactly `risk_function_`. Useful to see how much
        each atom actually contributes to the fitted risk function.

        Args:
            index (int, optional): which row of `WCE_coef_` to plot -- the
                main fit is at index 0, bootstrap resamples (if any) come
                after. Defaults to 0.
            ax (matplotlib.axes.Axes, optional): axes to draw on.
                Defaults to None, i.e. a new figure and axes are created.
            show (bool, optional): whether to call plt.show(). Defaults to True.

        Returns:
            matplotlib.axes.Axes: the axes that were used for the plot.
        """
        import matplotlib.pyplot as plt

        atoms = self.atoms.detach().cpu().numpy()  # (cutoff, n_atoms)
        coef = self.WCE_coef_[index]  # (n_atoms,)
        scaled_atoms = atoms * coef[None, :]

        if ax is None:
            _, ax = plt.subplots(figsize=(10, 6))

        for i, atom in enumerate(scaled_atoms.T):
            ax.plot(atom, label=f"Atom {i} * coef")

        ax.plot(
            self.risk_function_[index].detach().cpu().numpy(),
            "--", color="black", linewidth=2, label="Risk function (sum)",
        )
        ax.axhline(0, color="grey", linewidth=0.8)
        ax.set_xlabel("Time")
        ax.set_ylabel("Log hazard contribution")
        ax.set_title(
            f"Fitted B-spline basis (order={self.order}, nknots={self.nknots}, "
            f"constrained={self.constrained}, knot_placement={self.knot_placement})"
        )
        ax.legend()

        if show:
            plt.show()

        return ax

    # Computation of the WCE features ====================================================

    @typecheck
    def _wce_features(
        self,
        *,
        patient: Int64Array["intervals"],
        dose: Float64Array["intervals"],
        time: Int64Array["intervals"],
        nknots: Int,
    ):
        """Computes the WCE B-Spline covariates on a batch of patients and drugs."""

        patient = torch.from_numpy(patient).to(self.device)
        dose = torch.from_numpy(dose).to(self.device)
        time = torch.from_numpy(time).to(self.device)

        wce_features, knots = wce_features_batch(
            ids=patient,
            times=time,
            doses=dose,
            nknots=nknots,
            cutoff=self.cutoff,
            order=self.order,
            knot_placement=self.knot_placement,
            dtype=self.dtype,
            device=self.device,
        )

        wce_features = wce_features.cpu().numpy()
        knots = knots.cpu().numpy()

        wce_features = self._constrain(wce_features, nknots=nknots)
        assert wce_features.shape == (len(time), self._n_atoms_for(nknots))
        return wce_features, knots

    @typecheck
    def fit(
        self,
        *,
        dose: Float64Array["intervals"],
        stop: Int64Array["intervals"],
        start: Int64Array["intervals"],
        event: Int64Array["intervals"],
        patient: Int64Array["intervals"],
        covariates: Float64Array["intervals covariates"] | None = None,
        strata: Int64Array["intervals"] | None = None,
        batch: Int64Array["intervals"] | None = None,
        init: Float64Array["fullcovariates"] | None = None,
    ):
        """Fits the WCE model to the data and stores the results as attributes.

        Args:
            dose ((I,) float64 array): drug dose received during each interval.
            stop ((I,) int64 array): end time of each interval.
            start ((I,) int64 array): start time of each interval.
                Currently, only unit-length intervals (stop == start + 1) are supported.
            event ((I,) int64 array): 1 if the interval ends with an event (death),
                0 if it is censored.
            patient ((I,) int64 array): patient id for each interval.
            covariates ((I,C) float64 array, optional): additional (non-WCE)
                covariates. Defaults to None, i.e. only the WCE features are used.
            strata ((I,) int64 array, optional): stratum id for each interval.
                Defaults to a single stratum for all patients.
            batch ((I,) int64 array, optional): batch id for each interval.
                Independent WCE models are fitted for each batch.
            init ((C + n_atoms,) float64 array, optional): initial values for
                the coefficients. Defaults to zeros.

        Results are stored as attributes: ``knots_``, ``coef_``, ``WCE_coef_``,
        ``risk_function_``, ``std_``, ``SED_``, ``means_``, ``score_``,
        ``loglik_``, ``loglik_init_``, ``sctest_init_``, ``hessian_``,
        ``imat_``, ``iter_``, ``n_events_``, ``info_criterion_``, and (if
        nbootstraps is set) ``bootstrap_coef_``, ``bootstrap_risk_functions_``
        and, only when a single nknots value is given, ``bootstrap_WCE_coef_``.

        When `nknots` is a list of candidates, one model is fitted per
        candidate and the flat attributes above reflect whichever one
        minimizes ``info_criterion_`` (see also ``best_index_``,
        ``best_nknots_``). Every candidate's own results are kept in parallel
        ``*_grid_`` attributes: ``knots_grid_``, ``coef_grid_``,
        ``WCE_coef_grid_``, ``std_grid_``, ``SED_grid_``,
        ``risk_function_grid_``, ``loglik_grid_``, ``info_criterion_grid_``.

        If, in addition, `nbootstraps` is set, every bootstrap replicate
        independently selects its own best candidate by information
        criterion on its own resampled data (all candidates share the same
        resamples, drawn once): ``bootstrap_coef_`` and
        ``bootstrap_risk_functions_`` reflect that per-replicate winner, and
        ``bootstrap_best_index_``, ``bootstrap_best_nknots_`` record which
        candidate won each replicate. The full per-candidate bootstrap grid
        is kept in ``bootstrap_coef_grid_``, ``bootstrap_WCE_coef_grid_``,
        ``bootstrap_risk_functions_grid_``, ``bootstrap_loglik_grid_``,
        ``bootstrap_info_criterion_grid_``, plus the (candidate-invariant)
        ``bootstrap_n_events_``.

        P-splines: ``edf_`` (effective degrees of freedom, used in
        ``info_criterion_``), ``penalty_``, ``edf_grid_``, ``penalty_grid_``.
        ``loglik_`` is the unpenalized log-likelihood.

        With several `lambda_pspline` values, one model is fitted per
        (nknots, λ) pair (``candidates_``, ``nknots_grid_``,
        ``lambda_pspline_grid_``). Every ``*_grid_`` attribute is indexed by
        that flat list, and the winner is reported in ``best_nknots_`` and
        ``best_lambda_pspline_``.
        """

        if not np.all(stop == start + 1):
            msg = "Currently, we only support unit length intervals."

            raise NotImplementedError(msg)

        if len(self.lambda_pspline_candidates) > 1 and self.nbootstraps is not None:
            msg = (
                "Bootstrap with several lambda_pspline candidates is not "
                f"supported yet. Received {self.lambda_pspline}."
            )
            raise NotImplementedError(msg)
        lambda_pspline = self.lambda_pspline_candidates[0]

        if covariates is None:
            # No external covariates, just drug doses:
            self.n_covariates = 0
        else:
            # We observe other covariates such as the sex, etc.
            self.n_covariates = covariates.shape[-1]

        self.n_events_ = int(np.sum(event))
        # Penalty per degree of freedom for the information criterion: AIC uses
        # 2, BIC uses log(n_events), the BIC of Volinsky and Raftery (2000).
        # Candidate-invariant, since it only depends on the (fixed) data, not
        # on nknots.
        penalty_per_df = 2.0 if self.criterion == "aic" else np.log(self.n_events_)

        knots_grid = []
        edf_grid = []
        penalty_grid = []
        coef_grid = []
        WCE_coef_grid = []
        std_grid = []
        SED_grid = []
        risk_function_grid = []
        loglik_grid = []
        info_criterion_grid = []

        # "Usual" CoxPH diagnostics, ragged across candidates (their width
        # depends on nknots) -- kept per candidate and resolved to the
        # selected winner's own values after the loop, alongside coef_ etc.
        means_grid = []
        score_grid = []
        sctest_init_grid = []
        loglik_init_grid = []
        hessian_grid = []
        imat_grid = []
        iter_grid = []

        bootstrap_coef_grid = []
        bootstrap_WCE_coef_grid = []
        bootstrap_risk_functions_grid = []
        bootstrap_loglik_grid = []
        bootstrap_info_criterion_grid = []
        # Shared across every candidate, so that a given bootstrap replicate
        # resamples the exact same patients regardless of nknots: drawn once
        # by the first candidate (below), then replayed by every other one.
        shared_bootstrap_indices = None
        # WCE features, knots and atoms, computed once per nknots value:
        features_cache = {}

        def candidate_inputs(nknots):
            """(Cox covariates = [covariates, WCE features], knots, atoms) for nknots.

            The time-dependent features (= exposures) only depend on nknots,
            not on λ: they are computed once per nknots.
            """
            if nknots not in features_cache:
                exposures, knots = self._wce_features(
                    patient=patient, dose=dose, time=stop, nknots=nknots
                )
                exposures = np.array(exposures, dtype=np.float64)
                assert exposures.shape == (len(stop), self._n_atoms_for(nknots))
                if covariates is not None:
                    exposures = np.concatenate((covariates, exposures), axis=-1)
                features_cache[nknots] = (exposures, knots, self._atoms_for(nknots))
            return features_cache[nknots]

        data = dict(
            start=start,
            stop=stop,
            event=event,
            patient=patient,
            strata=strata,
            batch=batch,
            init=init,
        )

        # Selection by CV or REML, before the fits below: ---------------------------------
        candidates = self.candidates
        # REML: the selected blocks, used by the fit below instead of the grid.
        selected_penalties = None
        # CV: the cross-validated deviance of each candidate, (n_candidates, n_batch).
        cv_grid = None

        if self.criterion == "reml":
            ((nknots, lambda_start),) = candidates
            cox_covariates, _, _ = candidate_inputs(nknots)
            blocks = self._penalties_for(nknots, lambda_start)
            self.survival_model.alpha = blocks
            reml = self.survival_model.fit_reml(covariates=cox_covariates, **data)
            # One WCE model (batch) for now: the θ of the first batch.
            selected_penalties = with_thetas(blocks, reml.theta_[0])
            self.penalty_names_ = reml.penalty_names_
            self.theta_ = reml.theta_
            self.reml_ = reml.reml_
            self.at_boundary_ = reml.at_boundary_
            self.reml_converged_ = reml.converged_
            lambda_selected = reml.theta_[0, reml.penalty_names_.index("wce")]
            candidates = [(nknots, float(lambda_selected))]

        elif self.criterion == "cv":
            cv_scores = []
            for nknots in self.nknots_candidates:
                cox_covariates, _, _ = candidate_inputs(nknots)
                # θ = 0 is kept as a block, so that the λ grid has the same blocks:
                alphas = [
                    self._penalties_for(nknots, lam, keep_zero=True)
                    for lam in self.lambda_pspline_candidates
                ]
                cv = self.survival_model.fit_cv(
                    cox_covariates,
                    alphas=alphas,
                    n_folds=self.cv_folds,
                    seed=self.cv_seed,
                    **data,
                )
                cv_scores.extend(cv.cv_grid_)  # one row per λ, as in self.candidates
            # The folds only depend on the patients: the same for every nknots.
            self.cv_folds_ = self.survival_model.cv_folds_
            cv_grid = np.stack(cv_scores)

        # Fit one WCE model per candidate (nknots, λ) pair. -------------------------------
        for i, (nknots, lambda_pspline) in enumerate(candidates):
            n_atoms = self._n_atoms_for(nknots)

            # Step 1: the time-dependent features (= exposures), with the covariates:
            candidate_covariates, knots, atoms = candidate_inputs(nknots)

            # Step 2: perform a CoxPH regression with the new covariates.
            # Ridge on the covariates + P-spline penalty on the WCE atoms:
            if selected_penalties is not None:
                self.survival_model.alpha = selected_penalties
            else:
                self.survival_model.alpha = self._penalties_for(nknots, lambda_pspline)

            self.survival_model.fit(
                covariates=candidate_covariates,
                start=start,
                stop=stop,
                event=event,
                patient=patient,
                strata=strata,
                batch=batch,
                init=init,
                bootstrap_indices=shared_bootstrap_indices,
                keep_bootstrap_indices=(i == 0),
            )

            # Step 3: extract this candidate's results ------------------------------------
            n_batch = len(self.survival_model.coef_)
            assert self.survival_model.coef_.shape == (
                n_batch,
                self.n_covariates + n_atoms,
            )

            # Coefficients for the covariates:
            coef = self.survival_model.coef_[:, : self.n_covariates]
            assert coef.shape == (n_batch, self.n_covariates)

            # Coefficients for the WCE B-Spline features:
            WCE_coef = self.survival_model.coef_[:, self.n_covariates :]
            assert WCE_coef.shape == (n_batch, n_atoms)

            # Estimated risk function:
            # (n_batch, n_atoms) @ (n_atoms, cutoff) -> (n_batch, cutoff)
            risk_function = torch.from_numpy(WCE_coef).to(self.device) @ atoms.to(self.dtype).T
            assert risk_function.shape == (n_batch, self.cutoff)

            # Standard deviations for the coefficients:
            std = self.survival_model.std_[:, : self.n_covariates]
            assert std.shape == (n_batch, self.n_covariates)

            # Standard deviations for the WCE B-Spline weights:
            SED = self.survival_model.std_[:, self.n_covariates :]
            assert SED.shape == (n_batch, n_atoms)

            # Unpenalized log-likelihood and effective degrees of freedom
            # (edf = n_covariates + n_atoms without penalty, i.e. the usual count):
            loglik = np.asarray(self.survival_model.loglik_)
            edf = np.asarray(self.survival_model.edf_)
            info_criterion = -2 * loglik + edf * penalty_per_df

            knots_grid.append(knots)
            coef_grid.append(coef)
            WCE_coef_grid.append(WCE_coef)
            std_grid.append(std)
            SED_grid.append(SED)
            risk_function_grid.append(risk_function)
            loglik_grid.append(loglik)
            info_criterion_grid.append(info_criterion)
            edf_grid.append(edf)
            penalty_grid.append(np.asarray(self.survival_model.penalty_))

            # Bootstrap results for this candidate: --------------------------------------
            # every candidate reuses the same resample plan, drawn once by
            # the first candidate above (bootstrap_indices=shared_bootstrap_indices).
            if self.nbootstraps is not None:
                if i == 0:
                    shared_bootstrap_indices = self.survival_model.bootstrap_indices_
                    # Candidate-invariant (depends on the resamples and the
                    # fixed event data, not on nknots): capture it once.
                    self.bootstrap_n_events_ = self.survival_model.bootstrap_n_events_
                else:
                    # Self-verifying invariant: if this ever fails, resamples
                    # were redrawn instead of shared across candidates.
                    assert np.allclose(
                        self.survival_model.bootstrap_n_events_,
                        self.bootstrap_n_events_,
                    )

                assert self.survival_model.bootstrap_coef_.shape == (
                    self.nbootstraps,
                    n_batch,
                    self.n_covariates + n_atoms,
                )

                # Bootstrap coefficients for the covariates:
                bootstrap_coef = self.survival_model.bootstrap_coef_[
                    :, :, : self.n_covariates
                ]
                assert bootstrap_coef.shape == (
                    self.nbootstraps,
                    n_batch,
                    self.n_covariates,
                )

                # Bootstrap weights for the WCE B-Spline features:
                bootstrap_WCE_coef = self.survival_model.bootstrap_coef_[
                    :, :, self.n_covariates :
                ]
                assert bootstrap_WCE_coef.shape == (
                    self.nbootstraps,
                    n_batch,
                    n_atoms,
                )

                # Estimated risk function:
                # (nbootstraps, n_batch, n_atoms) @ (n_atoms, cutoff) -> (nbootstraps, n_batch, cutoff)
                bootstrap_risk_functions = torch.tensor(bootstrap_WCE_coef, dtype=self.dtype).to(self.device) @ atoms.to(self.dtype).T

                bootstrap_coef_grid.append(bootstrap_coef)
                bootstrap_WCE_coef_grid.append(bootstrap_WCE_coef)
                bootstrap_risk_functions_grid.append(bootstrap_risk_functions)
                bootstrap_loglik_grid.append(np.asarray(self.survival_model.bootstrap_loglik_))

                # Per-replicate information criterion for this candidate,
                # using this replicate's own (resample-weighted) event count
                # rather than the fixed self.n_events_ used for the main fit:
                if self.criterion == "aic":
                    bootstrap_penalty_per_df = 2.0
                else:
                    bootstrap_penalty_per_df = np.log(self.bootstrap_n_events_)[:, None]
                bootstrap_info_criterion = (
                    -2 * np.asarray(self.survival_model.bootstrap_loglik_)
                    + np.asarray(self.survival_model.bootstrap_edf_)
                    * bootstrap_penalty_per_df
                )
                bootstrap_info_criterion_grid.append(bootstrap_info_criterion)

            # Usual CoxPH results: kept per candidate (ragged, like WCE_coef_
            # above) and resolved to the selected winner's own values below,
            # alongside coef_/risk_function_/etc.
            means_grid.append(self.survival_model.means_)
            score_grid.append(self.survival_model.score_)
            sctest_init_grid.append(self.survival_model.sctest_init_)
            loglik_init_grid.append(self.survival_model.loglik_init_)
            hessian_grid.append(self.survival_model.hessian_)
            imat_grid.append(self.survival_model.imat_)
            iter_grid.append(self.survival_model.iter_)

        # Stack the fixed-width results into dense (n_candidates, ...) grids. ------------
        self.candidates_ = candidates
        self.nknots_grid_ = np.asarray([c[0] for c in self.candidates_])
        self.lambda_pspline_grid_ = np.asarray(
            [c[1] for c in self.candidates_], dtype=np.float64
        )
        self.knots_grid_ = knots_grid
        self.coef_grid_ = np.stack(coef_grid)
        self.WCE_coef_grid_ = WCE_coef_grid
        self.std_grid_ = np.stack(std_grid)
        self.SED_grid_ = SED_grid
        self.risk_function_grid_ = torch.stack(risk_function_grid)
        self.loglik_grid_ = np.stack(loglik_grid)
        self.info_criterion_grid_ = np.stack(info_criterion_grid)
        self.edf_grid_ = np.stack(edf_grid)
        self.penalty_grid_ = np.stack(penalty_grid)

        if self.nbootstraps is not None:
            # (n_candidates, nbootstraps, n_batch, n_covariates):
            self.bootstrap_coef_grid_ = np.stack(bootstrap_coef_grid)
            # Ragged (width depends on nknots): list of (nbootstraps, n_batch, n_atoms_c).
            self.bootstrap_WCE_coef_grid_ = bootstrap_WCE_coef_grid
            # (n_candidates, nbootstraps, n_batch, cutoff):
            self.bootstrap_risk_functions_grid_ = torch.stack(bootstrap_risk_functions_grid)
            # (n_candidates, nbootstraps, n_batch):
            self.bootstrap_loglik_grid_ = np.stack(bootstrap_loglik_grid)
            self.bootstrap_info_criterion_grid_ = np.stack(bootstrap_info_criterion_grid)

            # Select, independently for every replicate (and batch column),
            # the candidate that minimizes the information criterion on that
            # replicate's own resampled data -- this is what lets the
            # bootstrap distribution reflect knot-selection uncertainty,
            # instead of conditioning on a single fixed nknots.
            self.bootstrap_best_index_ = self.bootstrap_info_criterion_grid_.argmin(axis=0)
            self.bootstrap_best_nknots_ = np.asarray(self.nknots_candidates)[
                self.bootstrap_best_index_
            ]

            boot_idx = np.arange(self.nbootstraps).reshape(-1, 1)
            batch_idx2 = np.arange(n_batch).reshape(1, -1)
            self.bootstrap_coef_ = self.bootstrap_coef_grid_[
                self.bootstrap_best_index_, boot_idx, batch_idx2
            ]
            self.bootstrap_risk_functions_ = self.bootstrap_risk_functions_grid_[
                self.bootstrap_best_index_, boot_idx, batch_idx2
            ]

            # Ragged (width depends on nknots): only dense when there is a
            # single candidate, matching today's scalar-nknots contract.
            if len(self.nknots_candidates) == 1:
                self.bootstrap_WCE_coef_ = self.bootstrap_WCE_coef_grid_[0]

        # Select the candidate that minimizes the criterion, per batch column:
        # the CV deviance with criterion="cv", the information criterion otherwise
        # (with "reml", there is a single candidate: the REML selection).
        if cv_grid is not None:
            self.cv_grid_ = cv_grid
            self.best_index_ = cv_grid.argmin(axis=0)
        else:
            self.best_index_ = self.info_criterion_grid_.argmin(axis=0)
        self.best_nknots_ = self.nknots_grid_[self.best_index_]
        self.best_lambda_pspline_ = self.lambda_pspline_grid_[self.best_index_]

        # "Usual" CoxPH diagnostics for the selected winner. Like means_/
        # score_/hessian_/imat_ themselves (see the "TODO batch this" note on
        # means_' shape), this picks a single winner rather than one per
        # batch column: not batch-aware, but no worse than before.
        winner = int(self.best_index_[0])
        self.means_ = means_grid[winner]
        self.score_ = score_grid[winner]
        self.sctest_init_ = sctest_init_grid[winner]
        self.loglik_init_ = loglik_init_grid[winner]
        self.hessian_ = hessian_grid[winner]
        self.imat_ = imat_grid[winner]
        self.iter_ = iter_grid[winner]

        batch_idx = np.arange(n_batch)
        self.coef_ = self.coef_grid_[self.best_index_, batch_idx]
        self.std_ = self.std_grid_[self.best_index_, batch_idx]
        self.risk_function_ = self.risk_function_grid_[self.best_index_, batch_idx]
        self.loglik_ = self.loglik_grid_[self.best_index_, batch_idx]
        self.info_criterion_ = self.info_criterion_grid_[self.best_index_, batch_idx]
        self.edf_ = self.edf_grid_[self.best_index_, batch_idx]
        self.penalty_ = self.penalty_grid_[self.best_index_, batch_idx]

        # Ragged across candidates (their width depends on nknots): stay dense
        # whenever every batch column agrees on the same winning candidate
        # (true whenever there is a single candidate, and in practice always
        # true today, since `batch` -- and thus more than one column -- is
        # never used); only fall back to one entry per batch column when
        # different columns genuinely pick different candidates.
        if len(set(self.best_index_.tolist())) == 1:
            winner = int(self.best_index_[0])
            self.knots_ = self.knots_grid_[winner]
            self.WCE_coef_ = self.WCE_coef_grid_[winner]
            self.SED_ = self.SED_grid_[winner]
        else:
            self.knots_ = [self.knots_grid_[i] for i in self.best_index_]
            self.WCE_coef_ = [self.WCE_coef_grid_[i][b] for b, i in enumerate(self.best_index_)]
            self.SED_ = [self.SED_grid_[i][b] for b, i in enumerate(self.best_index_)]


    def HR(self, vecnum, vecdenom, level=0.95):
        """Computes the Hazard Ratio between two exposure scenarios.

        Each scenario is a vector of doses in reverse chronological order: the
        first value is the dose at the current time, the second the dose one
        time unit earlier, and so on. A vector longer than ``cutoff`` is
        truncated, and a shorter one is padded with zeros (no exposure further
        back in time).

        Args:
            vecnum (array-like of float): doses of the scenario of interest
                (numerator of the HR).
            vecdenom (array-like of float): doses of the reference scenario
                (denominator of the HR).
            level (float, optional): confidence level of the bootstrap interval,
                used only if the model was fitted with bootstrap. Defaults to 0.95.

        Returns:
            dict: ``{"HR": hr}`` with the Hazard Ratio as a float. If the model
            was fitted with bootstrap, also ``"CI_lower"`` and ``"CI_upper"``:
            the bounds of the bootstrap percentile interval at ``level``.
        """

        cutoff = self.cutoff

        def fit_length(x):
            x = np.atleast_1d(np.asarray(x, dtype=np.float64))[:cutoff]
            return np.pad(x, (0, cutoff - len(x)))

        diff = fit_length(vecnum) - fit_length(vecdenom)

        if hasattr(self, "bootstrap_risk_functions_"):
            hr_boot = np.exp(self.bootstrap_risk_functions_.squeeze(1).cpu().numpy() @ diff).tolist()
            lower = np.quantile(hr_boot, (1-level)/2).tolist()
            upper = np.quantile(hr_boot, 1-(1-level)/2).tolist()
            hr = np.exp(self.risk_function_.reshape(-1).cpu().numpy() @ diff).tolist()
            return {"HR" : hr, "CI_lower": lower, "CI_upper": upper}

        else:
            hr = np.exp(self.risk_function_.reshape(-1).cpu().numpy() @ diff).tolist()
            return {"HR" : hr}



def wce_numpy(
    *,
    ids,
    covariates,
    doses,
    events,
    start,
    stop,
    cutoff: Int,
    nknots=1,
    order: Int = 3,
    constrained: Literal["right", "left"] | None = None,
    knot_placement: Literal["quantile", "uniform"] = "quantile",
    criterion: Literal["aic", "bic"] = "bic",
    strata: Int64Array["intervals"] | None = None,
    batch: Int64Array["intervals"] | None = None,
    init: Float64Array["fullcovariates"] | None = None,
    nbootstraps: Int | None = None,
    batchsize: Int | None = None,
    device: TorchDevice | None = None,
    dtype = np.float64,
    **kwargs,
):
    """Internal function: this is not meant to be called directly by end users.
    It is the computational backend used by `wce_R`, which is the function
    actually invoked from R (via reticulate) as part of the R WCE interface.

    Args:
        ids ((I,) array): patient id for each interval.
        covariates ((I,C) array or None): additional (non-WCE) covariates.
        doses ((I,) array): drug dose received during each interval.
        events ((I,) array): 1 if the interval ends with an event (death),
            0 if it is censored.
        start ((I,) array): start time of each interval.
        stop ((I,) array): end time of each interval.
      cutoff (int): size of the time window for Zthe risk function.
        nknots (int or list[int], optional): number of knots for the
            B-splines, or a list of candidate values to try -- the candidate
            that minimizes `criterion` is selected. Defaults to 1.
        order (int, optional): order of the B-splines. Defaults to 3.
        constrained ("left", "right" or None, optional): boundary constraint
            on the B-splines. Defaults to None.
        knot_placement ("quantile" or "uniform", optional): how to position
            the B-spline knots. "uniform" spaces every knot (including the
            boundary padding) equally, which is required for P-splines.
            Defaults to "quantile".
        criterion ("aic" or "bic", optional): information criterion reported
            as "info_criterion" in the output. Defaults to "bic".
        strata ((I,) int64 array, optional): stratum id for each interval.
        batch ((I,) int64 array, optional): batch id for each interval.
        init ((fullcovariates,) float64 array, optional): initial values for
            the coefficients.
        nbootstraps (int, optional): number of bootstrap resamples. 0 is
            treated as None (no bootstrapping).
        batchsize (int, optional): number of bootstrap resamples processed
            at once on the GPU.
        device (optional): device on which to run the computations.
        dtype (optional): np.float32 or np.float64. Defaults to np.float64.
        **kwargs: extra keyword arguments forwarded to CoxPHSurvivalAnalysis.

    Returns:
        dict: with keys "knotsmat", "coef", "std", "WCE_coef", "SED",
            "risk_function", "info_criterion", "means", "score", "sctest_init",
            "loglik_init", "loglik", "hessian", "imat", "iter", "best_nknots",
            "nknots_grid", "info_criterion_grid", "loglik_grid", and (if
            nbootstraps is set) "bootstrap_coef", "bootstrap_risk_functions",
            "bootstrap_best_nknots", and (only when a single nknots candidate
            was given) "bootstrap_WCE_coef".
    """
    if nbootstraps == 0:
        nbootstraps = None

    surv_model = CoxPHSurvivalAnalysis(**kwargs)
    model = WCESurvivalAnalysis(
        cutoff=cutoff,
        nknots=nknots,
        order=order,
        constrained=constrained,
        knot_placement=knot_placement,
        criterion=criterion,
        survival_model=surv_model,
        nbootstraps=nbootstraps,
        batchsize=batchsize,
        device=device,
        dtype=dtype
    )

    model.fit(
        dose=doses,
        stop=stop,
        start=start,
        event=events,
        patient=ids,
        covariates=covariates,
        strata=strata,
        batch=batch,
        init=init,
    )

    # # Estimate the standard deviations of the coefficients for the covariates:
    # variances = torch.diagonal(result["imat"], dim1=1, dim2=2)
    # stds = torch.sqrt(variances)
    # result["std"] = stds[:, :ncovariates]
    # result["SED"] = stds[:, ncovariates:]



    output = dict(
        knotsmat=model.knots_,
        coef=model.coef_,
        std=model.std_,
        WCE_coef=model.WCE_coef_,
        SED=model.SED_,
        risk_function=model.risk_function_.cpu().numpy(),
        info_criterion=model.info_criterion_,
        means=model.means_,
        score=model.score_,
        sctest_init=model.sctest_init_,
        loglik_init=model.loglik_init_,
        loglik=model.loglik_,
        hessian=model.hessian_,
        imat=model.imat_,
        iter=model.iter_,
        # Diagnostics for the candidate-selection grid -- always present,
        # even for a single nknots value (a grid of size one):
        best_nknots=model.best_nknots_,
        nknots_grid=np.asarray(model.nknots_candidates),
        info_criterion_grid=model.info_criterion_grid_,
        loglik_grid=model.loglik_grid_,
    )


    if nbootstraps is not None:
        output.update(
            bootstrap_coef=model.bootstrap_coef_,
            bootstrap_risk_functions=model.bootstrap_risk_functions_.squeeze(axis=1).cpu().numpy(),
            # Which candidate won each replicate -- the actual measure of
            # knot-selection uncertainty this feature is about:
            bootstrap_best_nknots=model.bootstrap_best_nknots_,
        )
        if hasattr(model, "bootstrap_WCE_coef_"):
            # Only meaningful when there was a single candidate: with several
            # candidates, different replicates may have selected different
            # (differently-sized) spline coefficients, so there is no single
            # dense array to report here.
            output["bootstrap_WCE_coef"] = model.bootstrap_WCE_coef_


    return output



def wce_R(
    *,
    data,
    ids,
    covars,
    start,
    stop,
    doses,
    events,
    # WCE parameters:
    cutoff,
    nknots=1,
    order=3,
    constrained=None,
    knot_placement="quantile",
    aic=False,
    bootstrap=None,
    # Cox parameters:
    profile=None,
    batchsize=0,
    ties="efron",
    maxiter=20,
    init=None,
    doscale=False,
    strata = None,
    device = None,
    double_precision = True,
):
    """Internal function: this is not meant to be called directly by end users.
    R-facing wrapper around wce_numpy: fits a WCE model from a long-format data.frame.

    Args:
        data (pandas.DataFrame): the long-format dataset.
        ids (str): name of the column with patient ids.
        covars (list[str] or None): names of additional (non-WCE) covariate columns.
        start (str): name of the column with interval start times.
        stop (str): name of the column with interval end times.
        doses (str): name of the column with drug doses.
        events (str): name of the column with the event indicator.
        cutoff (int): size of the time window for the risk function.
        nknots (int or array-like of int, optional): number of knots for the
            B-splines, or several candidate values to try (as sent by R for a
            numeric vector) -- the candidate that minimizes the information
            criterion is selected. Defaults to 1.
        order (int, optional): order of the B-splines. Defaults to 3.
        constrained (str or None, optional): one of "None"/None, "left"/"Left"/"l"/"L"
            or "right"/"Right"/"r"/"R". Defaults to None.
        knot_placement ("quantile" or "uniform", optional): how to position
            the B-spline knots. "uniform" spaces every knot (including the
            boundary padding) equally, which is required for P-splines.
            Defaults to "quantile".
        aic (bool, optional): if True, "info_criterion" in the output is the
            AIC (penalty = 2 per degree of freedom); otherwise it is the BIC
            (penalty = log(n_events) per degree of freedom). Matches the
            `aic` argument of the reference `WCE` R package. Defaults to False.
        bootstrap (int): number of bootstrap resamples (0 disables bootstrapping).
            Must be set to an integer, since it is converted with int(bootstrap).
        profile (str, optional): if set, path where a Chrome trace of the
            computation is exported. Defaults to None.
        batchsize (int, optional): number of bootstrap resamples processed at
            once on the GPU; 0 means "process all at once". Defaults to 0.
        ties ("breslow" or "efron", optional): tie-handling method. Defaults to "efron".
        maxiter (int, optional): maximum number of Newton iterations. Defaults to 20.
        init (array, optional): initial values for the coefficients.
        doscale (bool, optional): whether to rescale the covariates. Defaults to False.
        strata (array, optional): stratum id for each interval.
        device (str or None, optional): "None", "cpu" or "cuda". Defaults to None
            (auto-select).
        double_precision (bool, optional): if True, use float64; otherwise
            float32. Defaults to True.

    Returns:
        dict: with keys "knotsmat", "coef", "std", "WCE_coef", "SED",
            "risk_function", "info_criterion", "means", "score", "sctest_init",
            "loglik_init", "loglik", "hessian", "imat", "iter", "best_nknots",
            "nknots_grid", "info_criterion_grid", "loglik_grid", and (if
            bootstrap > 0) "bootstrap_coef", "bootstrap_risk_functions",
            "bootstrap_best_nknots", and (only when a single nknots candidate
            was given) "bootstrap_WCE_coef".
    """

    if constrained == "None":
        constrained = None
    elif constrained in ["L", "l", "Left", "left"]:
        constrained = "left"
    elif constrained in ["R", "r", "Right", "right"]:
        constrained = "right"
    else:
        msg = f"constrained should be 'None', 'left', 'Left', 'l', 'L', 'right', 'Right', or 'R'. Received {constrained}."
        raise ValueError(msg)


    if device == "None":
        device = None

    if device not in [None, "cpu", "cuda"]:
        msg = f"device should be None, 'cpu' or 'cuda'. Received {device}."
        raise ValueError(msg)

    if device == "cuda" and not use_cuda:
        msg = "CUDA device requested but no GPU available."
        raise ValueError(msg)



    # if device is not None:
    #     if device == "cpu":
    #         device = torch.device("cpu")
    #     elif device == "cuda":
    #         device = torch.device("cuda")
    #     else:
    #         msg = f"device should be 'cpu' or 'cuda'. Received {device}."
    #         raise ValueError(msg)
    #     torch.cuda.set_device(device)

    if device == torch.device("cuda") and not use_cuda:
        msg = "CUDA device requested but no GPU available."
        raise ValueError(msg)

    dtype = np.float64 if double_precision else np.float32



    ids = np.array(data[ids], dtype = np.int64)
    doses = np.array(data[doses], dtype = np.float64)
    start = np.array(data[start], dtype = np.int64)
    stop = np.array(data[stop], dtype = np.int64)
    events = np.array(data[events], dtype = np.int64)
    N = len(stop)





    #TODO type of covars, test must be OK for None, in first part will ignore it
    if covars is not None and len(covars) > 0:
        cov = [data[covar] for covar in covars]
        covariates = np.array(cov).reshape([len(cov), N]).T.reshape([N, len(cov)])
    else:
        covariates = None

    if profile is not None:
        print("Profile trace:", profile)
        print("use_cuda:", use_cuda)
        myprof = torch.autograd.profiler.profile(use_cuda=use_cuda)
    else:
        myprof = nullcontext()

    if strata is not None:
        strata = np.array(strata, dtype=np.int64)

    if init is not None:
        # np.atleast_1d guards against reticulate unboxing a length-1 R
        # vector into a bare Python scalar; cast to float64 regardless of
        # double_precision, matching the raw numpy .fit() boundary's own
        # dtype contract (see the analogous fix in coxph.py).
        init = np.atleast_1d(np.array(init, dtype=np.float64))

    # nknots may be a single value or (for an R numeric vector, converted by
    # reticulate into e.g. a NumPy array) several candidates to try -- either
    # way, coerce it into a plain Python int or list[int]:
    nknots_arg = np.atleast_1d(nknots).astype(int).tolist()
    if len(nknots_arg) == 1:
        nknots_arg = nknots_arg[0]

    with myprof as prof:
        res = wce_numpy(
            ids=ids,
            covariates=covariates,
            doses=doses,
            events=events,
            start=start,
            stop=stop,
            cutoff=int(cutoff),
            nknots=nknots_arg,
            order=int(order),
            constrained=constrained,
            knot_placement=knot_placement,
            criterion="aic" if aic else "bic",
            strata=strata,
            batch=None,
            init=init,
            nbootstraps=int(bootstrap),
            batchsize=int(batchsize) if batchsize > 0 else None,
            device=device,
            maxiter=int(maxiter),
            ties=ties,
            doscale=doscale,
            dtype=dtype,
        )

    if profile is not None:
        prof.export_chrome_trace(profile)

    return res
