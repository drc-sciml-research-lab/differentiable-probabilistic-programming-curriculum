"""Unified Fractional & Heavy-Tailed Neural Dynamics Engine (M12 Capstone A)."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import equinox as eqx
import jax
import jax.numpy as jnp
import jax.random as jr
import numpy as np

from dpp_core.autodiff import DampedFixedPointSolver, solve_fixed_point_ift
from dpp_core.fractional import (
    caputo_l1_solve,
    gl_fractional_deriv_direct,
    gl_fractional_deriv_fft,
    make_graded_mesh,
    measure_caputo_l1_orders,
)
from dpp_core.neural_dynamics import (
    LevyNeuralSDE,
    ecf_flom_loss,
    jump_girsanov_guard,
)
from dpp_core.processes import sample_alpha_stable
from dpp_core.stiff_odes import compare_explicit_vs_implicit_stiff


def _work_dtype() -> jnp.dtype[Any]:
    return jnp.float64 if jax.config.jax_enable_x64 else jnp.float32


class FractionalLevyEngine(eqx.Module):
    """Unified SciML engine composing M2 IFT, M7 fractional operators, and M8 Levy-SDE."""

    fp_solver: DampedFixedPointSolver
    levy_sde: LevyNeuralSDE
    beta: float = eqx.field(static=True)
    alpha: float = eqx.field(static=True)

    def __init__(self, key: jax.Array, *, beta: float = 0.5, alpha: float = 1.45) -> None:
        if not (0.0 < beta <= 1.0):
            raise ValueError(f"Fractional order beta must lie in (0, 1], got {beta}")
        if not (0.0 < alpha <= 2.0):
            raise ValueError(f"Levy index alpha must lie in (0, 2], got {alpha}")
        k_fp, k_sde = jr.split(key, 2)
        self.fp_solver = DampedFixedPointSolver(4, k_fp, spectral_scale=0.45, damping=0.6, tol=1e-13)
        self.levy_sde = LevyNeuralSDE(k_sde, alpha=alpha)
        self.beta = float(beta)
        self.alpha = float(alpha)

    def solve_fractional_relaxation(self, *, lam: float = 1.0, u0: float = 1.0, n_steps: int = 64) -> tuple[jax.Array, jax.Array]:
        r_opt = (2.0 - self.beta) / self.beta
        ts = make_graded_mesh(n_steps, t1=1.0, r=r_opt)
        us = caputo_l1_solve(self.beta, lam, u0, lambda t: jnp.zeros_like(t), ts)
        return ts, us

    def spectral_fractional_deriv(self, y: jax.Array, dt: float) -> jax.Array:
        return gl_fractional_deriv_fft(y, self.beta, dt)

    def simulate_levy_terminal(self, key: jax.Array, *, n_samples: int = 64, n_steps: int = 24) -> jax.Array:
        """Sample terminal states from the Levy-SDE without invoking invalid Brownian Girsanov KL."""
        keys = jr.split(key, n_samples)
        return jax.vmap(lambda kk: self.levy_sde.sample_path(kk, 0.0, t1=1.0, n_steps=n_steps)[-1])(keys)


def run_gradient_and_stability_suite(key: jax.Array) -> dict[str, Any]:
    """Run unified cross-module verification across M2, M4, M7, and M8 in float64."""
    dtype = _work_dtype()
    k_m2, k_m8a, k_m8b = jr.split(key, 3)

    # M2: Custom-VJP IFT vs. complex-step derivative
    theta = jnp.asarray([0.65, -0.15], dtype=dtype)
    solver = DampedFixedPointSolver(4, k_m2, spectral_scale=0.45)
    x = jnp.linspace(-0.4, 0.4, 4, dtype=dtype)
    g_ift = float(jax.grad(lambda th: jnp.sum(solve_fixed_point_ift(th, solver.w_mat, x) ** 2))(theta)[0])
    eps = 1e-20
    th_c = theta.astype(jnp.complex128).at[0].add(1j * eps)
    g_cs = float(jnp.imag(jnp.sum(solve_fixed_point_ift(th_c, solver.w_mat.astype(jnp.complex128), x.astype(jnp.complex128)) ** 2)) / eps)
    m2_grad_err = abs(g_ift - g_cs)

    # M4: Stiff explicit Euler blowup vs. L-stable Kvaerno3
    stiff = compare_explicit_vs_implicit_stiff(stiffness=100.0, dt=0.05, t1=1.0)
    m4_euler_err = float(stiff["max_err_euler"])
    m4_kvaerno_err = float(stiff["max_err_kvaerno3"])

    # M7: GL FFT equivalence, custom-VJP gradcheck, and Stynes graded L1 order gain
    t = jnp.linspace(0.0, 1.0, 64, dtype=dtype)
    dt = float(t[1] - t[0])
    y = jnp.sin(2.0 * np.pi * t) + 0.25 * t**2
    beta = 0.55
    m7_fft_err = float(jnp.max(jnp.abs(gl_fractional_deriv_fft(y, beta, dt) - gl_fractional_deriv_direct(y, beta, dt))))
    loss_gl = lambda yy, bb: jnp.sum(jnp.sin(gl_fractional_deriv_fft(yy, bb, dt)))  # noqa: E731
    _, g_beta = jax.grad(loss_gl, argnums=(0, 1))(y, beta)
    fd_eps = 1e-6
    fd_beta = float((loss_gl(y, beta + fd_eps) - loss_gl(y, beta - fd_eps)) / (2.0 * fd_eps))
    m7_vjp_err = abs(float(g_beta) - fd_beta)
    l1 = measure_caputo_l1_orders(beta=0.5, lam=1.0, ns=(32, 64, 128, 256))
    m7_order_u = float(l1["order_uniform"])
    m7_order_g = float(l1["order_graded"])

    # M8: Girsanov guard and finite ECF/FLOM gradient at alpha = 1.3
    m8_guard_ok = False
    try:
        jump_girsanov_guard(alpha=1.3, has_jumps=True)
    except ValueError:
        m8_guard_ok = True
    p_s = sample_alpha_stable(k_m8a, (96,), alpha=1.3, scale=0.5)
    t_s = sample_alpha_stable(k_m8b, (96,), alpha=1.3, scale=0.7)
    g_ecf = jax.grad(lambda z: ecf_flom_loss(z, t_s, p=0.6))(p_s)
    m8_grad_finite = bool(jnp.all(jnp.isfinite(g_ecf)))

    all_passed = bool(
        m2_grad_err < 1e-9
        and m4_euler_err > 1e3
        and m4_kvaerno_err < 1e-4
        and m7_fft_err < 1e-11
        and m7_vjp_err < 1e-6
        and m7_order_g > m7_order_u + 0.5
        and m8_guard_ok
        and m8_grad_finite
    )
    return {
        "m2_ift_abs_err": m2_grad_err,
        "m4_euler_err": m4_euler_err,
        "m4_kvaerno3_err": m4_kvaerno_err,
        "m7_fft_direct_err": m7_fft_err,
        "m7_vjp_beta_err": m7_vjp_err,
        "m7_order_uniform": m7_order_u,
        "m7_order_graded": m7_order_g,
        "m8_girsanov_blocked": m8_guard_ok,
        "m8_ecf_grad_finite": m8_grad_finite,
        "all_passed": all_passed,
    }


def generate_reproducible_paper_figures(key: jax.Array) -> dict[str, Any]:
    """Generate canonical deterministic figure payloads and full 64-char SHA-256 checksum."""
    k_eng, k_sim = jr.split(key, 2)
    suite = run_gradient_and_stability_suite(k_eng)
    eng = FractionalLevyEngine(k_eng, beta=0.5, alpha=1.45)
    ts, us = eng.solve_fractional_relaxation(lam=1.0, u0=1.0, n_steps=64)
    term_samples = eng.simulate_levy_terminal(k_sim, n_samples=64, n_steps=24)

    canonical_payload = {
        "beta": eng.beta,
        "alpha": eng.alpha,
        "suite": {
            "m2_ift_abs_err": round(float(suite["m2_ift_abs_err"]), 14),
            "m4_euler_err": round(float(suite["m4_euler_err"]), 4),
            "m4_kvaerno3_err": round(float(suite["m4_kvaerno3_err"]), 10),
            "m7_fft_direct_err": round(float(suite["m7_fft_direct_err"]), 14),
            "m7_vjp_beta_err": round(float(suite["m7_vjp_beta_err"]), 10),
            "m7_order_uniform": round(float(suite["m7_order_uniform"]), 8),
            "m7_order_graded": round(float(suite["m7_order_graded"]), 8),
            "m8_girsanov_blocked": bool(suite["m8_girsanov_blocked"]),
            "m8_ecf_grad_finite": bool(suite["m8_ecf_grad_finite"]),
        },
        "relaxation_ts": [round(float(v), 8) for v in np.asarray(ts[::8])],
        "relaxation_us": [round(float(v), 8) for v in np.asarray(us[::8])],
        "levy_sample_quantiles": [round(float(v), 8) for v in np.quantile(np.asarray(term_samples), [0.1, 0.25, 0.5, 0.75, 0.9])],
    }
    encoded = json.dumps(canonical_payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    digest = hashlib.sha256(encoded).hexdigest()
    return {
        "figures_sha256": digest,
        "payload": canonical_payload,
        "relaxation_ts": np.asarray(ts),
        "relaxation_us": np.asarray(us),
        "levy_terminal_samples": np.asarray(term_samples),
        "suite": suite,
    }


def verify_sciml_and_fellow_certificates(dag_path: Path) -> dict[str, Any]:
    """Evaluate, sign, and schema-verify foundations_micro, applied_practitioner_sciml, and research_fellow."""
    from jsonschema import Draft202012Validator

    from dpp_cert.gate_evaluator import evaluate_tier, load_dag_json
    from dpp_cert.interfaces import LearnerProfile, ModuleCompletion
    from dpp_cert.local_hash_signer import LocalSha256ManifestSigner, compute_credential_sha256
    from dpp_cert.open_badge_builder import build_open_badge_credential

    dag_data, dag_sha = load_dag_json(dag_path)
    schema = json.loads((dag_path.parent / "schemas" / "open_badge_v3.schema.json").read_text(encoding="utf-8"))
    validator = Draft202012Validator(schema)
    all_modules = [m["id"] for m in dag_data["modules"]]
    completions = {
        mid: ModuleCompletion(
            module_id=mid,
            mcq_score=0.94,
            rubric_score=0.90,
            tests_passed=True,
            artifact_sha256="b" * 64,
        )
        for mid in all_modules
    }
    learner = LearnerProfile(learner_id="capstone-m12-check", display_name="Full Curriculum Candidate")
    signer = LocalSha256ManifestSigner()

    results: dict[str, Any] = {}
    for tier_id in ("foundations_micro", "applied_practitioner_sciml", "research_fellow"):
        tier = next(t for t in dag_data["certificate_tiers"] if t["id"] == tier_id)
        extras = set(tier.get("extra_requirements", []))
        evaluation = evaluate_tier(dag_data, tier_id, completions, extra_requirements_met=extras)
        assert evaluation.eligible, f"Tier {tier_id} not eligible: {evaluation.reasons}"
        cred = build_open_badge_credential(
            learner, evaluation, completions, dag_sha256=dag_sha, curriculum_id=dag_data["curriculum_id"]
        )
        artifact = signer.sign(cred, dag_sha256=dag_sha)
        validator.validate(artifact.credential)
        results[tier_id] = {
            "eligible": bool(evaluation.eligible),
            "sha256_match": compute_credential_sha256(artifact.credential) == artifact.credential_sha256,
            "earned_endorsements": list(evaluation.earned_endorsements),
            "credential_id": artifact.credential_id,
            "credential_sha256": artifact.credential_sha256,
        }
    return results
