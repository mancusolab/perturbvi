# pattern: Functional Core

import pytest

import jax.numpy as jnp

from jax import random

from perturbvi import utils
from perturbvi.common import ModelParams
from perturbvi.utils import compute_lfsr


def _zero_effect_params():
    return ModelParams(
        x_ssq=jnp.array(0.0),
        mean_z=jnp.zeros((1, 1)),
        var_z=jnp.eye(1),
        mean_w=jnp.zeros((1, 1, 1)),
        var_w=jnp.zeros((1, 1)),
        alpha=jnp.ones((1, 1, 1)),
        tau=jnp.array(1.0),
        tau_0=jnp.ones((1, 1)),
        theta=None,
        pi=jnp.ones((1, 1)),
        ann_state=None,
        mean_beta=jnp.zeros((1, 1)),
        var_beta=jnp.zeros((1, 1)),
        tau_beta=jnp.ones((1,)),
        p=jnp.ones((1,)),
        p_hat=jnp.ones((1, 1)),
    )


def test_lfsr_gives_maximum_uncertainty_for_exact_zero_effects():
    lfsr = compute_lfsr(random.PRNGKey(0), _zero_effect_params(), iters=3)

    assert jnp.array_equal(lfsr, jnp.ones((1, 1)))


def test_lfsr_runs_one_jitted_scan_per_chunk(monkeypatch):
    calls = []

    def fake_lfsr_step(key, params, iters, cdf):
        calls.append(iters)
        return jnp.full((1, 1), iters), jnp.zeros((1, 1))

    monkeypatch.setattr("perturbvi.utils._compute_lfsr_step", fake_lfsr_step)

    lfsr = compute_lfsr(random.PRNGKey(0), _zero_effect_params(), iters=205)

    assert calls == [100, 100, 5]
    assert jnp.array_equal(lfsr, jnp.zeros((1, 1)))


@pytest.mark.parametrize("iters", [0, -1, False, 1.5, "10"])
def test_lfsr_rejects_invalid_iteration_counts(iters):
    with pytest.raises(ValueError, match="iters must be a positive integer"):
        compute_lfsr(random.PRNGKey(0), _zero_effect_params(), iters=iters)


def test_lfsr_samples_only_selected_loadings_and_sums_components(monkeypatch):
    params = _zero_effect_params()._replace(
        mean_w=jnp.array([[[2.0, 100.0]], [[-2.0, 100.0]]]),
        var_w=jnp.full((2, 1), 0.25),
        alpha=jnp.array([[[1.0, 0.0]], [[1.0, 0.0]]]),
        mean_beta=jnp.ones((1, 1)),
    )
    shapes = []

    def normal(key, shape):
        shapes.append(shape)
        return jnp.ones(shape)

    monkeypatch.setattr(utils.rdm, "normal", normal)
    utils._compute_lfsr_step.clear_cache()
    try:
        cdf = jnp.cumsum(params.alpha, axis=-1)
        positive, negative = utils._compute_lfsr_step(random.PRNGKey(0), params, 5, cdf)
        assert jnp.array_equal(positive, jnp.array([[5.0, 5.0]]))
        assert jnp.array_equal(negative, jnp.array([[0.0, 5.0]]))
        assert (2, 1) in shapes
        assert (2, 1, 2) not in shapes
    finally:
        utils._compute_lfsr_step.clear_cache()


def test_lfsr_preserves_categorical_mixture_sign_probabilities():
    params = _zero_effect_params()._replace(
        mean_w=jnp.array([[[1.0, -1.0]]]),
        var_w=jnp.full((1, 1), 0.04),
        alpha=jnp.array([[[0.3, 0.7]]]),
        mean_beta=jnp.ones((1, 1)),
    )
    # Each unselected gene has an exact zero effect, counted in both signs.
    # Conditional Gaussian sign errors are negligible at five standard deviations.
    lfsr = compute_lfsr(random.PRNGKey(0), params, iters=20000)
    assert jnp.allclose(lfsr, jnp.array([[0.7, 0.3]]), atol=0.02)


@pytest.mark.parametrize("dtype", [jnp.float32, jnp.float64])
@pytest.mark.parametrize("alpha, draw, selected", [
    ([0.0, 0.0, 1.0], 0.0, 2),
    ([0.5, 0.0, 0.5], 0.5, 2),
    ([0.3, 0.3, 0.4, 0.0], 0.99999994, 2),
    ([0.0, 0.7999999, 0.2, 0.0], 0.99999994, 2),
])
def test_lfsr_cdf_boundaries_skip_zero_probability_genes(monkeypatch, dtype, alpha, draw, selected):
    params = _zero_effect_params()._replace(
        alpha=jnp.array([[alpha]], dtype=dtype),
        mean_w=jnp.ones((1, 1, len(alpha)), dtype=dtype),
        mean_beta=jnp.ones((1, 1), dtype=dtype),
    )
    monkeypatch.setattr(utils.rdm, "uniform", lambda key, shape: jnp.full(shape, draw))
    utils._compute_lfsr_step.clear_cache()
    try:
        lfsr = compute_lfsr(random.PRNGKey(0), params, iters=1)
        expected = jnp.ones((1, len(alpha))).at[0, selected].set(0.0)
        assert jnp.array_equal(lfsr, expected)
    finally:
        utils._compute_lfsr_step.clear_cache()


def test_lfsr_scatter_keeps_factors_separate_and_sums_collisions():
    params = _zero_effect_params()._replace(
        alpha=jnp.array([[[1.0, 0.0], [1.0, 0.0]], [[1.0, 0.0], [0.0, 1.0]]]),
        mean_w=jnp.array([[[2.0, 100.0], [-4.0, 100.0]], [[-3.0, 100.0], [100.0, 5.0]]]),
        var_w=jnp.zeros((2, 2)),
        mean_beta=jnp.array([[1.0, 0.0], [0.0, 1.0], [-1.0, -1.0]]),
        var_beta=jnp.zeros((3, 2)),
        p_hat=jnp.ones((2, 3)),
    )
    # W = [[-1, 0], [-4, 5]]; unselected means must not contribute.
    cdf = jnp.cumsum(params.alpha, axis=-1)
    positive, negative = utils._compute_lfsr_step(random.PRNGKey(0), params, 3, cdf)
    assert jnp.array_equal(positive, jnp.array([[0.0, 3.0], [0.0, 3.0], [3.0, 0.0]]))
    assert jnp.array_equal(negative, jnp.array([[3.0, 3.0], [3.0, 0.0], [0.0, 3.0]]))


@pytest.mark.parametrize("dtype", [jnp.float32, jnp.float64])
def test_lfsr_keeps_loading_when_draw_equals_rounded_cdf_endpoint(monkeypatch, dtype):
    endpoint = jnp.nextafter(jnp.array(1.0, dtype=dtype), jnp.array(0.0, dtype=dtype))
    params = _zero_effect_params()._replace(
        alpha=jnp.array([[[0.4, 0.6]]], dtype=dtype),
        mean_w=jnp.ones((1, 1, 2), dtype=dtype),
        mean_beta=jnp.ones((1, 1), dtype=dtype),
    )
    cdf = jnp.array([[[0.4, endpoint]]], dtype=dtype)
    monkeypatch.setattr(utils.rdm, "uniform", lambda key, shape: jnp.full(shape, endpoint))
    utils._compute_lfsr_step.clear_cache()
    try:
        positive, negative = utils._compute_lfsr_step(random.PRNGKey(0), params, 3, cdf)
        assert jnp.array_equal(positive, jnp.array([[3.0, 3.0]]))
        assert jnp.array_equal(negative, jnp.array([[3.0, 0.0]]))
    finally:
        utils._compute_lfsr_step.clear_cache()
