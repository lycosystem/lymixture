"""Tests for named mixture bounds, the analytical solver, and EM integration.

Place beside test_mixture_model.py and fixtures.py in the tests package.
Run: python -m unittest tests.test_mixture_bounds -v
Include the real-optimizer smoke test with LYMIXTURE_RUN_SLOW_TESTS=1.

Utility tests need only NumPy and the two new utils functions. Integration
tests require the project's installed lymph/lymixture dependencies and the
existing tests/data/patients.csv fixture. They do not test AIP or sampling.
"""

import os
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pandas as pd
from lymph.models import Unilateral

from lymixture import em, utils
from . import fixtures


class ParseMixtureBoundsTests(unittest.TestCase):
    def test_label_alignment_and_defaults(self):
        # Deliberately use unsorted subgroup names and component labels.
        lower, upper = utils.parse_mixture_bounds(
            {"C01": {1: [0.8, 1.0]}, "C09": {2: [0.0, 0.1]}},
            subgroups=["C09", "C01"],
            components=[2, 0, 1],
        )
        np.testing.assert_array_equal(lower, [[0, 0], [0, 0], [0, 0.8]])
        np.testing.assert_array_equal(upper, [[0.1, 1], [1, 1], [1, 1]])

    def test_empty_mapping_means_unrestricted(self):
        lower, upper = utils.parse_mixture_bounds(
            {}, subgroups=["C01", "C09"], components=[0, 1, 2]
        )
        np.testing.assert_array_equal(lower, np.zeros((3, 2)))
        np.testing.assert_array_equal(upper, np.ones((3, 2)))

    def test_invalid_constraints_are_rejected(self):
        cases = [
            {"unknown": {0: [0, 1]}},
            {"C01": {9: [0, 1]}},
            {"C01": {0: [0.2]}},
            {"C01": {0: [0, 0.5, 1]}},
            {"C01": {0: [-0.1, 1]}},
            {"C01": {0: [0, 1.1]}},
            {"C01": {0: [0.8, 0.2]}},
            {"C01": {0: [np.nan, 1]}},
            {"C01": {0: [0, np.inf]}},
            {"C01": {0: [0.6, 1], 1: [0.6, 1]}},
            {"C01": {0: [0, 0.4], 1: [0, 0.4]}},
        ]
        for bounds in cases:
            with self.subTest(bounds=bounds), self.assertRaises(ValueError):
                utils.parse_mixture_bounds(
                    bounds, subgroups=["C01"], components=[0, 1]
                )


class BoundedWeightsTests(unittest.TestCase):
    def assert_feasible(self, w, lower, upper):
        self.assertTrue(np.all(np.isfinite(w)))
        self.assertAlmostEqual(float(w.sum()), 1.0, places=12)
        self.assertTrue(np.all(w >= np.asarray(lower) - 1e-12))
        self.assertTrue(np.all(w <= np.asarray(upper) + 1e-12))

    def test_known_optima(self):
        # Expected vectors are hand-derived, not calculated with this solver.
        cases = [
            ("unconstrained", [.2, .5, .3], [0, 0, 0], [1, 1, 1], [.2, .5, .3]),
            ("inactive bounds", [.2, .5, .3], [.1, .1, .1], [.8, .8, .8], [.2, .5, .3]),
            ("lower bound", [.75, .1, .1, .05], [.8, 0, 0, 0], [1]*4, [.8, .08, .08, .04]),
            ("upper bound", [.7, .2, .1], [0]*3, [.4, 1, 1], [.4, .4, .2]),
            ("mixed bounds", [.65, .25, .1], [0, 0, .2], [.4, 1, 1], [.4, .4, .2]),
            ("fixed coefficient", [.6, .3, .1], [.2, 0, 0], [.2, 1, 1], [.2, .6, .2]),
            ("fixed zero", [.7, .3, 0], [0]*3, [1, 1, 0], [.7, .3, 0]),
            ("lower sum one", [.2, .3, .5], [.2, .4, .4], [1]*3, [.2, .4, .4]),
            ("upper sum one", [.2, .3, .5], [0]*3, [.2, .4, .4], [.2, .4, .4]),
            ("coincident breakpoints", [.5, .5], [0, 0], [.5, 1], [.5, .5]),
            ("no free components", [.9, .1], [0, .4], [.6, 1], [.6, .4]),
            ("zero count at lower", [.6, .4, 0], [0, 0, .2], [1]*3, [.48, .32, .2]),
            ("zero count capacity equality", [1, 0], [0, .4], [.6, 1], [.6, .4]),
            ("large multiplier", [.6, .4], [.8, .02], [1, .5], [.8, .2]),
        ]
        for name, p, lower, upper, expected in cases:
            with self.subTest(case=name):
                w = utils.bounded_weights(p, lower, upper)
                self.assert_feasible(w, lower, upper)
                np.testing.assert_allclose(w, expected, rtol=0, atol=1e-12)

    def test_zero_counts_absorb_residual_without_requiring_unique_allocation(self):
        lower, upper = np.array([0, .1, 0]), np.array([.6, .2, .8])
        w = utils.bounded_weights([1, 0, 0], lower, upper)
        self.assert_feasible(w, lower, upper)
        self.assertAlmostEqual(w[0], .6)
        self.assertAlmostEqual(w[1:].sum(), .4)
        # Any feasible allocation of the residual among zero counts is optimal.

    def test_all_zero_counts_return_a_feasible_vector(self):
        lower, upper = [.1, 0, .2], [.4, .8, .6]
        w = utils.bounded_weights([0, 0, 0], lower, upper)
        self.assert_feasible(w, lower, upper)

    def test_positive_count_with_forced_zero_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "upper bound zero"):
            utils.bounded_weights([.7, .3], [0, 0], [1, 0])

    def test_invalid_solver_inputs(self):
        cases = [
            ([], [], []),
            ([[.5, .5]], [0, 0], [1, 1]),
            ([.5, .5], [0], [1, 1]),
            ([-.1, 1.1], [0, 0], [1, 1]),
            ([np.nan, .5], [0, 0], [1, 1]),
            ([np.inf, .5], [0, 0], [1, 1]),
            ([.5, .5], [.6, .6], [1, 1]),
            ([.5, .5], [0, 0], [.4, .4]),
        ]
        for p, lower, upper in cases:
            with self.subTest(p=p, lower=lower), self.assertRaises(ValueError):
                utils.bounded_weights(p, lower, upper)

    def test_read_only_inputs_and_no_mutation(self):
        arrays = [np.array(x) for x in ([.75, .1, .1, .05], [.8, 0, 0, 0], [1., 1, 1, 1])]
        originals = [x.copy() for x in arrays]
        for x in arrays:
            x.setflags(write=False)
        w = utils.bounded_weights(*arrays)
        np.testing.assert_allclose(w, [.8, .08, .08, .04])
        for actual, original in zip(arrays, originals):
            np.testing.assert_array_equal(actual, original)

    def test_count_scaling_and_component_permutation(self):
        p = np.array([.75, .1, .1, .05])
        lower, upper = np.array([.8, 0, 0, 0]), np.ones(4)
        expected = np.array([.8, .08, .08, .04])
        for scale in [1e-6, 1, 100, 1e6]:
            np.testing.assert_allclose(utils.bounded_weights(scale*p, lower, upper), expected)
        order = np.array([2, 0, 3, 1])
        np.testing.assert_allclose(
            utils.bounded_weights(p[order], lower[order], upper[order]), expected[order]
        )

    def test_seeded_cases_satisfy_marginal_reward_conditions(self):
        # Independent optimality check: no feasible infinitesimal transfer
        # from a donor to a recipient may increase the concave objective.
        rng = np.random.default_rng(42)
        for case in range(40):
            with self.subTest(case=case):
                feasible = rng.dirichlet(np.ones(4))
                lower = feasible * rng.uniform(.1, .9, 4)
                upper = feasible + (1-feasible) * rng.uniform(.1, .9, 4)
                p = rng.dirichlet(np.ones(4))
                p[rng.random(4) < .25] = 0
                w = utils.bounded_weights(p, lower, upper)
                self.assert_feasible(w, lower, upper)
                gradient = p / w  # All lower bounds here are strictly positive.
                donors = w > lower + 1e-10
                recipients = w < upper - 1e-10
                if donors.any() and recipients.any():
                    self.assertLessEqual(
                        gradient[recipients].max(), gradient[donors].min() + 1e-8
                    )


class BoundedEMTests(fixtures.MixtureModelFixture):
    """Real model/data; mock only HMM optimization for focused M-step tests."""

    def setUp(self):
        super().setUp()
        self.setup_rng(seed=42)
        self.setup_mixture_model(
            model_cls=Unilateral, num_components=3, graph_size="small", load_data=True
        )
        self.model = self.mixture_model
        
        max_time = self.model.components[0].max_time

        for stage, probability in [("early", .3), ("late", .6)]:
            self.model.set_distribution(
                stage,
                utils.binom_pmf(
                    np.arange(max_time + 1),
                    max_time,
                    probability,
                ),
            )

        self.model.set_modality("max_llh", spec=.95, sens=.9)
        self.model.set_mixture_coefs(np.full((3, len(self.model.subgroups)), 1/3))
        self.model.set_params(**{
            k: .2 for k in self.model.get_params(model_params_only=True)
        })
        self.coefs = self.model.get_mixture_coefs(norm=False)
        self.target = self.coefs.columns[0]
        self.mask = np.asarray(self.model.get_resp_indices(subgroup=self.target))
        self.resps = np.tile([.2, .5, .3], (len(self.model.patient_data), 1))
        self.resps[self.mask] = [.6, .3, .1]
        self.model.set_resps(np.full_like(self.resps, 1/3))  # Deliberately stale.

    def run_mstep(self, bounds, *, force_read_only=False):
        def stationary_optimizer(fun, x0, args=(), **kwargs):
            args = args if isinstance(args, tuple) else (args,)
            value = fun(np.asarray(x0), *args)
            self.assertTrue(np.isfinite(value))
            return SimpleNamespace(success=True, x=np.asarray(x0).copy(), fun=value)

        # Force a read-only NumPy result at the conversion boundary. This
        # catches the earlier np.asarray(...) bug independently of pandas version.
        original_log_normalize = utils.log_normalize

        class ReadOnlyLogWeights(np.ndarray):
            def __array_ufunc__(self, ufunc, method, *inputs, **kwargs):
                inputs = tuple(np.asarray(x) if isinstance(x, ReadOnlyLogWeights) else x for x in inputs)
                result = getattr(ufunc, method)(*inputs, **kwargs)
                if ufunc is np.exp and isinstance(result, np.ndarray):
                    result.setflags(write=False)
                return result

        def normalize_for_test(values, axis):
            result = original_log_normalize(values, axis=axis)
            if force_read_only:
                return np.asarray(result).view(ReadOnlyLogWeights)
            return result

        with np.errstate(divide="ignore"):
            log_resps = np.log(self.resps)
        with patch.object(em.opt, "minimize", side_effect=stationary_optimizer), patch.object(
            em.utils, "log_normalize", side_effect=normalize_for_test
        ):
            return em.maximization(
                self.model, log_resps, parallelize=False, mixture_bounds=bounds
            )

    def test_bounded_update_and_returned_params(self):
        bounds = {self.target: {0: [.8, 1]}}
        params = self.run_mstep(bounds, force_read_only=True)
        actual = self.model.get_mixture_coefs(norm=False)
        np.testing.assert_allclose(actual[self.target], [.8, .15, .05])
        for label in actual.columns:
            if label != self.target:
                np.testing.assert_allclose(actual[label], [.2, .5, .3])
        np.testing.assert_allclose(self.model.get_resps(norm=False), self.resps)
        # The next E-step applies returned params; it must not restore old weights.
        log_resps = em.expectation(self.model, params, log=True)
        np.testing.assert_allclose(self.model.get_mixture_coefs()[self.target], [.8, .15, .05])
        np.testing.assert_allclose(np.exp(log_resps).sum(axis=1), 1)

    def test_unconstrained_and_empty_bounds_match_ordinary_update(self):
        for bounds in [None, {}]:
            with self.subTest(bounds=bounds):
                self.run_mstep(bounds)
                for label in self.coefs.columns:
                    mask = np.asarray(self.model.get_resp_indices(subgroup=label))
                    np.testing.assert_allclose(
                        self.model.get_mixture_coefs()[label], self.resps[mask].mean(axis=0)
                    )

    def test_shared_optimizer_path_preserves_bounds(self):
        self.model.shared_transmission = True
        self.run_mstep({self.target: {0: [.8, 1]}})
        np.testing.assert_allclose(self.model.get_mixture_coefs()[self.target], [.8, .15, .05])

    def test_fixed_zero_survives_next_estep(self):
        self.resps[self.mask] = [.7, .3, 0]
        params = self.run_mstep({self.target: {2: [0, 0]}})
        self.assertEqual(self.model.get_mixture_coefs().loc[2, self.target], 0)
        log_resps = em.expectation(self.model, params, log=True)
        self.assertTrue(np.all(np.isneginf(log_resps[self.mask, 2])))
        self.assertTrue(np.all(np.isfinite(log_resps[self.mask, :2])))

    def test_small_positive_weight_and_responsibility_are_preserved(self):
        self.resps[self.mask] = [1-2e-9, 1e-9, 1e-9]
        params = self.run_mstep({self.target: {1: [1e-9, 1e-9]}})
        self.model.set_params(**params)
        self.assertAlmostEqual(
            self.model.get_mixture_coefs().loc[1, self.target] / 1e-9, 1.0, places=10
        )
        np.testing.assert_allclose(
            self.model.get_resps().to_numpy()[self.mask, 1:], 1e-9, rtol=1e-10, atol=0
        )

    def test_invalid_bounds_fail_before_model_mutation(self):
        before_weights = self.model.get_mixture_coefs(norm=False).copy()
        before_resps = self.model.get_resps(norm=False).copy()
        with self.assertRaises(ValueError):
            self.run_mstep({self.target: {0: [.8, 1], 1: [.8, 1]}})
        pd.testing.assert_frame_equal(self.model.get_mixture_coefs(norm=False), before_weights)
        pd.testing.assert_frame_equal(self.model.get_resps(norm=False), before_resps)

    @unittest.skipUnless(
        os.environ.get("LYMIXTURE_RUN_SLOW_TESTS") == "1",
        "Set LYMIXTURE_RUN_SLOW_TESTS=1 to run actual HMM optimization.",
    )
    def test_real_em_iterations_preserve_bounds_and_likelihood(self):
        bounds = {self.target: {0: [.8, 1]}}
        initial = self.model.get_mixture_coefs(norm=False).to_numpy(copy=True)
        initial[:, 0] = [.8, .15, .05]
        self.model.set_mixture_coefs(initial)
        # Distinct, interior component parameters avoid a symmetric starting fit.
        for i, component in enumerate(self.model.components):
            component.set_params(**{k: .15 + .1*i for k in component.get_params()})
        params = self.model.get_params()
        previous = self.model.incomplete_data_likelihood(log=True)
        self.assertTrue(np.isfinite(previous))
        for _ in range(2):
            latent = em.expectation(self.model, params, log=True)
            params = em.maximization(
                self.model, latent, parallelize=False, mixture_bounds=bounds
            )
            weights = self.model.get_mixture_coefs()
            self.assertGreaterEqual(weights.loc[0, self.target], .8-1e-12)
            np.testing.assert_allclose(weights.sum(axis=0), 1, atol=1e-12, rtol=0)
            current = self.model.incomplete_data_likelihood(log=True)
            self.assertTrue(np.isfinite(current))
            self.assertGreaterEqual(current, previous - 1e-7*max(1, abs(previous)))
            previous = current


if __name__ == "__main__":
    unittest.main()
