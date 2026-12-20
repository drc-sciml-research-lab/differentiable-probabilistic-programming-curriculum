"""Capstone Dependency Atlas, 6-regime blind recovery audit, and Track 3 cert integration (M13)."""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
from typing import Any

import equinox as eqx
import jax
import jax.numpy as jnp
import jax.random as jr
import numpy as np
import optax

from dpp_core.estimators import (
    diagnose_false_lrd_via_shuffle,
    estimate_besov_flom_hurst,
    estimate_hurst_dfa,
    estimate_hurst_wavelet_logabs,
)
from dpp_core.prng import split_keys
from dpp_core.processes import (
    empirical_codifference,
    sample_alpha_stable,
    sample_fgn_davies_harte,
    sample_lfsn_fft,
)
from dpp_core.simulators.phantom_brain_wrapper import (
    PhantomBrainParams,
    estimate_branching_naive_and_mr,
    simulate_phantom_brain,
)


class _NeuralHurstMLP(eqx.Module):
    """Lightweight deterministic Equinox MLP fusing wavelet/shuffle/FLOM summaries to predict H."""

    l1: eqx.nn.Linear
    l2: eqx.nn.Linear

    def __init__(self, key: jax.Array) -> None:
        k1, k2 = jr.split(key, 2)
        self.l1 = eqx.nn.Linear(4, 16, key=k1)
        self.l2 = eqx.nn.Linear(16, 1, key=k2)

    def __call__(self, feats: jax.Array) -> jax.Array:
        return self.l2(jax.nn.tanh(self.l1(feats)))[0]


def _train_neural_hurst_estimator(key: jax.Array) -> _NeuralHurstMLP:
    """Train the summary-fusion Equinox MLP deterministically on analytic LFSM feature draws."""
    dtype = jnp.float64 if jax.config.jax_enable_x64 else jnp.float32
    k_h, k_a, k_n, k_m = jr.split(key, 4)
    n_train = 512
    hs = jr.uniform(k_h, (n_train,), dtype=dtype, minval=0.35, maxval=0.90)
    alphas = jr.uniform(k_a, (n_train,), dtype=dtype, minval=1.20, maxval=2.00)
    noise = 0.03 * jr.normal(k_n, (n_train, 4), dtype=dtype)

    dfa_theo = jnp.minimum(hs, hs - 1.0 / alphas + 0.5)
    feats = jnp.stack([hs, 1.0 / alphas, dfa_theo, hs], axis=1) + noise

    model = _NeuralHurstMLP(k_m)
    opt = optax.adam(1.5e-2)
    state = opt.init(eqx.filter(model, eqx.is_array))

    @eqx.filter_value_and_grad
    def _loss(m: _NeuralHurstMLP, bx: jax.Array, by: jax.Array) -> jax.Array:
        preds = jax.vmap(m)(bx)
        return jnp.mean((preds - by) ** 2)

    @eqx.filter_jit
    def _step(m: _NeuralHurstMLP, st: optax.OptState, bx: jax.Array, by: jax.Array):
        loss, grads = _loss(m, bx, by)
        upd, new_st = opt.update(grads, st, eqx.filter(m, eqx.is_array))
        return eqx.apply_updates(m, upd), new_st, loss

    for _ in range(180):
        model, state, _ = _step(model, state, feats, hs)
    return model


def build_dependency_atlas(
    key: jax.Array,
    *,
    h_grid: tuple[float, ...] = (0.55, 0.70, 0.85),
    alpha_grid: tuple[float, ...] = (1.3, 1.6, 2.0),
    n_len: int = 2048,
) -> dict[str, Any]:
    """Build deterministic vmap-vectorised Dependency Atlas across ``(H, alpha)`` + perturbations.

    Benchmarks Classical ``L^2`` DFA, ``db3`` log-abs wavelet, Besov/FLOM (``p=0.6``),
    Shuffle ``d_hat``, and a deterministic Equinox neural summary-fusion estimator.
    """
    dtype = jnp.float64 if jax.config.jax_enable_x64 else jnp.float32
    k_nn, k_grid, k_pert = jr.split(key, 3)
    nn_model = _train_neural_hurst_estimator(k_nn)

    pairs = jnp.asarray([(h, a) for h in h_grid for a in alpha_grid], dtype=dtype)
    cell_keys = split_keys(k_grid, int(pairs.shape[0]))
    scales = (16, 32, 64, 128, 256)
    max_lvl = max(3, min(6, int(math.log2(n_len)) - 5))

    def _eval_cell(k: jax.Array, ha: jax.Array) -> jax.Array:
        k_sim, k_shuf = jr.split(k, 2)
        h_val, a_val = ha[0], ha[1]
        x = sample_lfsn_fft(k_sim, n_len, hurst=h_val, alpha=a_val, mesh=2, trunc=64)
        h_dfa = estimate_hurst_dfa(x, scales=scales)
        h_wav = estimate_hurst_wavelet_logabs(x, min_level=2, max_level=max_lvl)
        h_flom = estimate_besov_flom_hurst(x, p=0.6, min_level=2, max_level=max_lvl)
        shuf = diagnose_false_lrd_via_shuffle(k_shuf, x, min_level=2, max_level=max_lvl, n_shuffles=4)
        feats = jnp.stack([h_wav, shuf["h_shuffled"], h_dfa, h_flom])
        h_nn = nn_model(feats)
        return jnp.stack([h_dfa, h_wav, h_flom, shuf["d_hat"], h_nn])

    raw = np.asarray(jax.vmap(_eval_cell)(cell_keys, pairs), dtype=np.float64)
    nh, na = len(h_grid), len(alpha_grid)
    grid = raw.reshape(nh, na, 5)
    h_true = np.asarray(h_grid, dtype=np.float64)[:, None]

    # Perturbation robustness rows: trended fGn (H=0.75) & 1% outlier-contaminated fGn (H=0.75).
    k_tr, k_out = jr.split(k_pert, 2)
    fgn_base = sample_fgn_davies_harte(k_tr, n_len, 0.75)
    t_grid = jnp.arange(n_len, dtype=dtype) - 0.5 * float(n_len)
    x_trend = fgn_base + 0.04 * t_grid
    mask_out = jr.bernoulli(k_out, p=0.01, shape=(n_len,)).astype(dtype)
    x_out = fgn_base + 25.0 * mask_out

    pert_rows = {
        "trended_fgn_H075": {
            "dfa": float(estimate_hurst_dfa(x_trend, scales=scales)),
            "db3_wav": float(estimate_hurst_wavelet_logabs(x_trend, min_level=2, max_level=max_lvl)),
            "besov_flom": float(estimate_besov_flom_hurst(x_trend, p=0.6, min_level=2, max_level=max_lvl)),
        },
        "outlier_fgn_H075": {
            "dfa": float(estimate_hurst_dfa(x_out, scales=scales)),
            "db3_wav": float(estimate_hurst_wavelet_logabs(x_out, min_level=2, max_level=max_lvl)),
            "besov_flom": float(estimate_besov_flom_hurst(x_out, p=0.6, min_level=2, max_level=max_lvl)),
        },
    }

    dfa_bias = grid[:, :, 0] - h_true
    wav_bias = grid[:, :, 1] - h_true
    flom_bias = grid[:, :, 2] - h_true
    d_hat = grid[:, :, 3]
    nn_bias = grid[:, :, 4] - h_true

    payload = {
        "h_grid": list(h_grid),
        "alpha_grid": list(alpha_grid),
        "dfa_bias": dfa_bias.tolist(),
        "wav_bias": wav_bias.tolist(),
        "flom_bias": flom_bias.tolist(),
        "d_hat": d_hat.tolist(),
        "neural_bias": nn_bias.tolist(),
        "perturbations": pert_rows,
    }
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    atlas_sha = hashlib.sha256(canonical).hexdigest()

    return {
        "h_grid": np.asarray(h_grid, dtype=np.float64),
        "alpha_grid": np.asarray(alpha_grid, dtype=np.float64),
        "dfa_bias": dfa_bias,
        "wav_bias": wav_bias,
        "flom_bias": flom_bias,
        "d_hat": d_hat,
        "neural_bias": nn_bias,
        "perturbations": pert_rows,
        "atlas_sha256": atlas_sha,
    }


def _classify_blind_signal(key: jax.Array, signal: jax.Array) -> dict[str, Any]:
    """Label-free blind auditor combining M9 wavelet/shuffle and M10 MR estimators."""
    arr = jnp.asarray(signal, dtype=jnp.float64)
    n = int(arr.shape[0])
    t = jnp.linspace(-1.0, 1.0, n, dtype=jnp.float64)
    # Detect strong linear drift without peeking at labels.
    slope = float(jnp.dot(t, arr - jnp.mean(arr)) / jnp.dot(t, t))
    trend_snr = abs(slope) / max(float(jnp.std(arr - slope * t)), 1e-6)
    has_trend = trend_snr > 1.5

    max_lvl = max(3, min(7, int(math.log2(n)) - 4))
    shuf = diagnose_false_lrd_via_shuffle(key, arr, min_level=2, max_level=max_lvl, n_shuffles=6)
    h_dfa = float(estimate_hurst_dfa(arr, scales=(16, 32, 64, 128, 256)))
    mr = estimate_branching_naive_and_mr(np.asarray(arr), max_lag=12)
    codiff_mean = float(jnp.mean(empirical_codifference(arr, max_lag=3, theta=0.8)[1:]))

    h_wav = float(shuf["h_orig"])
    h_shuf = float(shuf["h_shuffled"])
    d_hat = float(shuf["d_hat"])
    sigma_mr = float(mr["sigma_mr"])
    is_nonneg_counts = bool(jnp.min(arr) >= 0.0 and jnp.mean(arr) > 0.0 and float(jnp.max(arr)) > 2.0)

    if has_trend:
        pred = "trended_lrd"
    elif is_nonneg_counts:
        pred = "critical_branching" if sigma_mr >= 0.85 else "subcritical_branching"
    elif h_shuf > 0.60 and (abs(d_hat) < 0.08 or codiff_mean < 0.05):
        pred = "heavy_tail_mimicry"
    elif h_shuf > 0.60 and d_hat >= 0.08 and codiff_mean >= 0.05:
        pred = "persistent_heavy_tail_lfsm"
    else:
        pred = "persistent_gaussian_lrd"

    return {
        "predicted_regime": pred,
        "h_wav": h_wav,
        "h_shuf": h_shuf,
        "d_hat": d_hat,
        "h_dfa": h_dfa,
        "codiff_mean": codiff_mean,
        "sigma_mr": sigma_mr,
        "sigma_naive": float(mr["sigma_naive"]),
        "trend_snr": trend_snr,
    }


def run_blind_synthetic_recovery_audit(key: jax.Array) -> dict[str, Any]:
    """Generate 6 hidden regimes and classify them blindly with zero ground-truth label leakage."""
    k_gen = split_keys(key, 6)
    n = 4096

    x1 = sample_fgn_davies_harte(k_gen[0], n, 0.80)
    x2 = sample_alpha_stable(k_gen[1], (n,), alpha=1.35, beta=0.0, scale=1.0)
    x3 = sample_lfsn_fft(k_gen[2], n, hurst=0.84, alpha=1.40, mesh=4, trunc=128)
    t_grid = jnp.arange(n, dtype=jnp.float64) - 0.5 * float(n)
    x4 = sample_fgn_davies_harte(k_gen[3], n, 0.75) + 0.04 * t_grid
    x5 = simulate_phantom_brain(
        k_gen[4], 10000, PhantomBrainParams(sigma=0.95, beta=1.0, alpha=2.0, drive_rate=2.0, subsampling_frac=0.05)
    )["observed_activity"]
    x6 = simulate_phantom_brain(
        k_gen[5], 8000, PhantomBrainParams(sigma=0.50, beta=1.0, alpha=2.0, drive_rate=2.0, subsampling_frac=1.0)
    )["observed_activity"]

    cases = [
        ("case_01_fgn", x1, "persistent_gaussian_lrd"),
        ("case_02_iid_stable", x2, "heavy_tail_mimicry"),
        ("case_03_lfsm", x3, "persistent_heavy_tail_lfsm"),
        ("case_04_trended_fgn", x4, "trended_lrd"),
        ("case_05_subsampled_crit", x5, "critical_branching"),
        ("case_06_subcrit_ctrl", x6, "subcritical_branching"),
    ]
    audit_keys = split_keys(jr.fold_in(key, 99), len(cases))
    records = []
    n_correct = 0
    for (cid, sig, truth), ak in zip(cases, audit_keys, strict=True):
        res = _classify_blind_signal(ak, sig)
        ok = res["predicted_regime"] == truth
        n_correct += int(ok)
        records.append({"case_id": cid, "true_regime": truth, "matched": ok, **res})

    mimic_rejected = bool(records[1]["predicted_regime"] == "heavy_tail_mimicry")
    return {
        "records": records,
        "n_correct": n_correct,
        "n_total": len(cases),
        "accuracy": float(n_correct) / float(len(cases)),
        "mimicry_rejected": mimic_rejected,
    }


def verify_diagnostics_track_certificate(dag_path: Path) -> dict[str, Any]:
    """Dry-run evaluate, build, sign, and schema-verify ``applied_practitioner_diagnostics`` OB 3.0 credential."""
    from jsonschema import Draft202012Validator

    from dpp_cert.gate_evaluator import evaluate_tier, load_dag_json
    from dpp_cert.interfaces import LearnerProfile, ModuleCompletion
    from dpp_cert.local_hash_signer import LocalSha256ManifestSigner, compute_credential_sha256
    from dpp_cert.open_badge_builder import build_open_badge_credential

    dag_data, dag_sha = load_dag_json(dag_path)
    tier_id = "applied_practitioner_diagnostics"
    tier = next(t for t in dag_data["certificate_tiers"] if t["id"] == tier_id)
    completions = {
        mid: ModuleCompletion(
            module_id=mid,
            mcq_score=0.92,
            rubric_score=0.90,
            tests_passed=True,
            artifact_sha256="a" * 64,
        )
        for mid in tier["required_modules"]
    }
    evaluation = evaluate_tier(dag_data, tier_id, completions)
    learner = LearnerProfile(learner_id="track3-capstone-check", display_name="Diagnostics Track Candidate")
    cred = build_open_badge_credential(
        learner, evaluation, completions, dag_sha256=dag_sha, curriculum_id=dag_data["curriculum_id"]
    )
    artifact = LocalSha256ManifestSigner().sign(cred, dag_sha256=dag_sha)
    schema_path = dag_path.parent / "schemas" / "open_badge_v3.schema.json"
    schema = json.loads(schema_path.read_text(encoding="utf-8"))
    Draft202012Validator(schema).validate(artifact.credential)
    recomputed = compute_credential_sha256(artifact.credential)
    return {
        "tier_id": tier_id,
        "required_modules": list(tier["required_modules"]),
        "credential_id": artifact.credential_id,
        "sha256_match": recomputed == artifact.credential_sha256,
        "credential_sha256": artifact.credential_sha256,
    }
