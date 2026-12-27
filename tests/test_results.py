"""Retained numerical and precision checks for the current result interfaces."""

from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

import jax

from perturbvi import estimate_lfsr, FitResults, infer, save_results
from perturbvi._results import _posterior
from perturbvi.infer import compute_pve


@pytest.fixture
def fitted(tmp_path):
    rng = np.random.default_rng(0)
    n_cells, n_genes, n_perturbations = 80, 30, 6
    X = rng.normal(size=(n_cells, n_genes))
    G = np.zeros((n_cells, n_perturbations))
    G[np.arange(n_cells), np.arange(n_cells) % n_perturbations] = 1
    inference = infer(X, G, z_dim=3, l_dim=5, tau=20, max_iter=2, seed=0, verbose=False)
    fit = FitResults(
        inference=inference,
        gene_names=tuple(f"gene_{index}" for index in range(n_genes)),
        perturbation_names=tuple(f"target_{index}" for index in range(n_perturbations)),
    )
    output = tmp_path / "fit"
    save_results(fit, output)
    return fit, output


def test_weighting_and_total_effect_are_applied_once():
    W = np.array([[2., -3.], [4., 5.]])
    beta = np.array([[3., 2.], [-1., 4.]])
    probability = np.array([[.5, .25], [.75, .5]])
    inference = SimpleNamespace(
        params=SimpleNamespace(W=W, mean_w=W[None], mean_beta=beta, p_hat=probability.T),
    )
    fit = FitResults(inference, ("001", "NA"), ("drug", "guide"))
    expected_B = np.array([[1.5, .5], [-.75, 2.]])
    np.testing.assert_array_equal(fit.W, W)
    np.testing.assert_array_equal(fit.B, expected_B)
    np.testing.assert_array_equal(fit.BW, expected_B @ W)


def test_saved_fit_preserves_precision_and_lfsr_reproducibility(fitted):
    fit, output = fitted
    params, genes, perturbations = _posterior(output)
    left = estimate_lfsr(output, draws=12, seed=19)
    right = estimate_lfsr(output, draws=12, seed=19)
    assert jax.config.jax_enable_x64
    assert params.mean_w.dtype == fit.params.mean_w.dtype
    np.testing.assert_array_equal(params.mean_w, fit.params.mean_w)
    assert genes == fit.gene_names
    assert perturbations == fit.perturbation_names
    pd.testing.assert_frame_equal(left, right, check_exact=True)
    assert np.isfinite(left).all().all()
    assert left.min().min() >= 0 and left.max().max() <= 1


def test_float64_saved_fit_round_trip(tmp_path):
    rng = np.random.default_rng(94)
    output = tmp_path / "float64"
    inference = infer(rng.normal(size=(24, 7)), np.eye(2)[np.arange(24) % 2],
                      z_dim=2, l_dim=3, tau=10, max_iter=2, verbose=False)
    assert inference.params.mean_w.dtype == np.dtype("float64")
    fit = FitResults(inference, tuple(f"g{i}" for i in range(7)), ("A", "B"))
    expected = estimate_lfsr(fit, draws=11, seed=7)
    save_results(fit, output)
    saved = {
        path.name: pd.read_csv(path, index_col=0, float_precision="round_trip")
        for path in output.glob("*.csv")
    }
    actual = estimate_lfsr(output, draws=11, seed=7)
    save_results(output)
    assert jax.config.jax_enable_x64
    pd.testing.assert_frame_equal(expected, actual, check_exact=True)
    for name, table in saved.items():
        regenerated = pd.read_csv(output / name, index_col=0, float_precision="round_trip")
        pd.testing.assert_frame_equal(table, regenerated, check_exact=True)


def test_compute_pve_matches_outer_product_definition():
    rng = np.random.default_rng(42)
    n_dim, z_dim, p_dim = 50, 5, 30
    mean_z = jax.numpy.asarray(rng.normal(size=(n_dim, z_dim)), dtype=jax.numpy.float64)
    W = jax.numpy.asarray(rng.normal(size=(z_dim, p_dim)), dtype=jax.numpy.float64)
    tau = jax.numpy.asarray(2.5, dtype=jax.numpy.float64)
    params = SimpleNamespace(n_dim=n_dim, mean_z=mean_z, W=W, tau=tau)

    actual = np.asarray(compute_pve(params))
    sk_ref = np.array([np.sum((np.asarray(mean_z)[:, k : k + 1] * np.asarray(W)[k, :]) ** 2) for k in range(z_dim)])
    expected = sk_ref / (np.sum(sk_ref) + p_dim * n_dim * (1.0 / float(tau)))
    np.testing.assert_allclose(actual, expected, rtol=1e-13, atol=1e-15)


def test_relative_tol_stopping_and_validation():
    rng = np.random.default_rng(7)
    X = rng.normal(size=(24, 7))
    G = np.eye(2)[np.arange(24) % 2]
    with pytest.raises(ValueError, match="tol must be"):
        infer(X, G, z_dim=2, l_dim=3, tol=0.0, verbose=False)
    res = infer(X, G, z_dim=2, l_dim=3, tol=1e-8, max_iter=5, verbose=False)
    assert np.isfinite(float(res.elbo.elbo))
