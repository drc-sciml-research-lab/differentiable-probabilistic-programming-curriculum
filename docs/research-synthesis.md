# Multi-Track Research Synthesis (Tracks A–D)

All citations, publication years, DOIs/URLs, release versions, and empirical findings below were verified against primary peer-reviewed literature, official documentation, and standards specifications as of December 2026. BibTeX keys correspond to `resources/bibliography.bib`.

---

## Track A — Differentiable & Probabilistic Programming SOTA

1. **AD & Modular Implicit Differentiation:** Foundations anchor on Griewank & Walther (2008) and Baydin et al. (2018), unified recently by Blondel & Roulet (2024, `arxiv.org/abs/2403.14606`). Blondel et al. (2022, `arxiv.org/abs/2105.15183`) decouple optimality conditions $F(x^\star,\theta)=0$ from solvers via the Implicit Function Theorem (IFT). Crucially, **`google/jaxopt` is officially deprecated/unmaintained**; **Optimistix** (Rader, Lyons & Kidger, 2024, `arxiv.org/abs/2402.09983`) + **Lineax** replace it on top of Equinox.
2. **Adjoint Sensitivity Through ODE/SDE/CDE Solvers:** Continuous reverse-time adjoints (`BacksolveAdjoint`, Chen et al., 2018) suffer reverse-time exponential instability on stiff/dissipative modes (ANODE, Gholami et al., 2019; ACA, Zhuang et al., 2020; MALI, Zhuang et al., 2021; Kidger PhD thesis, 2022, `arxiv.org/abs/2202.02435`).
   - **Diffrax default:** `RecursiveCheckpointAdjoint` ($\mathcal{O}(\log N)$ memory, exact discrete gradients, no `jvp`/Hessians).
   - **Forward / nested AD:** `DirectAdjoint` ($\mathcal{O}(N)$ memory) or `ForwardMode` ($\lesssim 100$ parameters; Ma et al., 2021).
   - **Equilibria:** `ImplicitAdjoint`.
   - **SDEs:** Virtual Brownian Trees / Brownian Intervals (Li et al., 2020) and algebraically reversible **Reversible Heun** (Kidger et al., 2021).
3. **Jump / Lévy & Fractional Neural Differential Equations:** Neural Jump SDEs require discontinuous adjoint jumps at event times (Jia & Benson, 2019). Recent SOTA covers Neural Lévy SDEs (2025, `arxiv.org/abs/2509.01041`), neural tilting VI (Kındap et al., 2026, `arxiv.org/abs/2605.10934`), FROND (Kang et al., ICLR 2024), Neural FDEs (Coelho et al., 2025), and fractional adjoint backpropagation (Kang et al., AAAI 2025, `arxiv.org/abs/2503.16666`) proving Caputo memory kernels incur $\mathcal{O}(Q+Nd)$ memory and $\mathcal{O}(NC+N^2)$ backward time without memory compression.
4. **Modern Inference, SBI & Heavy-Tail Ergodicity:**
   - **Core samplers:** HMC/NUTS (Hoffman & Gelman, 2014; Betancourt, 2017), **Pathfinder** quasi-Newton VI (Zhang et al., 2022), **MCHMC/MCLMC** (Robnik et al., 2023), and **OT-resampling Differentiable Particle Filters** (Corenflos et al., 2021).
   - **SBI:** Cranmer et al. (2020), `sbibm` (Lueckmann et al., 2021), Flow Matching Posterior Estimation (Wildberger et al., 2023), Simformer (Gloeckler et al., 2024), and practical workflows (Deistler et al., 2025). **`sbijax`** (Dirmeier et al., JOSS 2026, DOI `10.21105/joss.11195`) provides native JAX composition without PyTorch `sbi` overhead.
   - **Ergodicity boundary:** Livingstone et al. (2019) prove standard Euclidean HMC on $\pi(x) \propto \exp(-c|x|^\beta)$ is geometrically ergodic **only for $1 \le \beta \le 2$**; heavy tails ($\beta < 1$) break CLT and produce deceptive diagnostics unless repaired via non-centering (Betancourt & Girolami, 2015), diffeomorphic transforms (Johnson & Geyer, 2012), or **Stereographic MCMC** (Yang, Łatuszyński & Roberts, *Annals of Statistics* 2024).
   - **Validation:** Rank-normalized, folded split-$\widehat{R}$ (Vehtari et al., 2021) remains valid under infinite variance; SBC (Talts et al., 2018) should pair simultaneous ECDF bands (Säilynoja et al., 2022) with joint-likelihood test quantities (Modrák et al., 2023).
5. **Stack Trade-Offs (Verified Late-2026 Versions Installed in `uv.lock`):** `jax 0.12.1`, `equinox 0.13.8`, `diffrax 0.7.2`, `lineax 0.1.1`, `optimistix 0.1.0`, `numpyro 0.22.0`, `blackjax 1.7.1`, `optax 0.2.9`, `arviz 1.0` series, `distrax` avoided in favor of `numpyro.distributions`. Compared to Julia SciML (`SciMLBenchmarks.jl`, 20–100× faster GPU ODE ensembles), PyTorch/`sbi`, and Stan, JAX+Equinox+Diffrax+NumPyro+BlackJAX offers the strongest single-language Python synthesis of pure functional AD, SciML solvers, and glass-box/high-level inference.

---

## Track B — Applied Math, Numerical Analysis & Non-Standard Dynamics

1. **Numerical Stability & Conditioning:** Dahlquist's Second Barrier (1963: A-stable LMM order $p \le 2$), A- vs. L-stability ringing (Hairer & Wanner, 1996/2010; Butcher, 2016), finite-time Euler–Maruyama divergence under superlinear SDE coefficients (Hutzenthaler, Jentzen & Kloeden, 2011), and complex-step derivative verification avoiding subtractive cancellation (Squire & Trapp, 1998, DOI `10.1137/S003614459631241X`).
2. **Fractional Calculus & Fast Memory Kernels:** Samko–Kilbas–Marichev (1993), Podlubny (1999), Kilbas–Srivastava–Trujillo (2006), Diethelm (2010), and contour-based Mittag-Leffler evaluation (Garrappa, 2015). Uniform-mesh L1 (Sun & Wu, 2006; Lin & Xu, 2007) degrades from $O(N^{-(2-\alpha)})$ to $O(N^{-\alpha})$ at Caputo initial singularities; **graded meshes** $t_n = T(n/N)^r$ with $r \ge (2-\alpha)/\alpha$ restore optimal order (Stynes, O'Riordan & Gracia, 2017). **Toeplitz-FFT** (Hairer, Lubich & Schlichte, 1985; Garrappa, 2018) and **Sum-of-Exponentials (SOE)** (Jiang et al., 2017, $O(\log N_T)$ or $O(\log^2 N_T)$ auxiliary modes) break the $O(N^2)$ bottleneck.
3. **$\alpha$-Stable Laws, LFSM, Regularity & The Variance Trap:**
   - **Nolan's $S^0$ parameterisation** (Nolan, 2020) eliminates the $\alpha=1$ discontinuity in $S^1$. Sampling via Chambers–Mallows–Stuck (1976) and FFT-LFSM (Stoev & Taqqu, 2004); density inversion via Gil-Pelaez (1951) and Zolotarev integrals (Nolan, 1997).
   - **Moment boundaries:** For $\alpha < 2$, $\mathbb{E}[|X|^p] < \infty \iff p < \alpha$. Covariance is replaced by FLOM ($p < \alpha$), covariation ($\alpha > 1$), and **codifference** (all $\alpha \in (0,2]$; Samorodnitsky & Taqqu, 1994; Nikias & Shao, 1995).
   - **MF-DFA crossover & variance trap:** Generalising Kantelhardt et al. (2002, Eq. 27), LFSM with memory $d = H - 1/\alpha$ yields $h(q) = H$ for $q \le \alpha$ and $h(q) = H - 1/\alpha + 1/q = d + 1/q$ for $q > \alpha$. Classical $L^2$ DFA ($q=2$) reports $0.5$ on i.i.d. $\alpha$-stable noise despite $H = 1/\alpha$, while MF-DFA produces spurious multifractality (Baruník & Krištoufek, 2010). Infinite-variance periodogram/Whittle CIs break Gaussian asymptotics (Mikosch et al., 1995; Kokoszka & Taqqu, 1996), and non-stationarity ($d \ge 1/2$) biases naive spectral slopes (Velasco, 1999).
   - **Valid heavy-tail estimators & Besov regularity:** Log-absolute / fractional wavelet scalograms (Stoev, Pipiras & Taqqu, 2002; Stoev & Taqqu, 2005; Roueff & Taqqu, 2009), high-frequency $p$-power variation (Basse-O'Connor et al., 2017; Mazur et al., 2020), and Besov wavelet norms $B^s_{p,q}$ ($p < \alpha$, quasi-Banach for $p < 1$; Triebel, 1983; Di Nezza et al., 2012; Ayache, Roueff & Xiao, 2009; Rosenbaum, 2009), matching LFSM's exact path dichotomy ($H < 1/\alpha$ locally unbounded vs. $H > 1/\alpha$ locally $\gamma$-Hölder for $\gamma < H - 1/\alpha$; Besov $s < H$ a.s. under $p < \alpha$).
4. **Criticality, Biophysics & Computational Neuroscience:** Neuronal avalanches (Beggs & Plenz, 2003; Friedman et al., 2012; Muñoz, 2018), **subsampling bias & MR estimator** ($\hat{m} \approx 0.98$, Priesemann et al., 2009/2014; Wilting & Priesemann, 2018), **non-critical power-law mimicry** (Touboul & Destexhe, 2010/2017), **CSN power-law testing** (Clauset, Shalizi & Newman, 2009), weak ergodicity breaking in crowded cells (Metzler et al., 2014), fractional neural adaptation / fLIF (Lundstrom et al., 2008; Teka et al., 2014), and EEG/MEG LRTC (Linkenkaer-Hansen et al., 2001).

---

## Track C — Learning Science & EdTech Evidence Base

| Finding | Primary Meta-Analysis / Empirical Source | Effect Size / Result | Platform Design Action |
| :--- | :--- | :--- | :--- |
| Retrieval beats restudying at delay | Adesope et al. (2017); Pan & Rickard (2018) | $g = 0.51\text{–}0.61$; transfer $d = 0.40$ | Elaborated diagnostic/debugging retrieval, not rote derivation flashcards |
| Interleaved method selection | Rohrer et al. (2015) | $d = 0.42$ (1d), $d = 0.79$ (30d) | Interleave estimator/adjoint/sampler-choice prompts |
| Optimal spacing ratio | Cepeda et al. (2006, 2008) | ~5–10% of 1-yr retention interval | Schedule reviews at expanding gaps (1d → 5d → 21d → 60d) |
| Worked examples + backward fading | Barbieri et al. (2023); Atkinson et al. (2003); Ashman et al. (2020) | $g = 0.48$ in mathematics | Use for high-element-interactivity derivations/APIs |
| Productive Failure + Consolidation | Sinha & Kapur (2021) | $g = 0.36$ (bias-adj. $0.87$; high-fidelity $0.37\text{–}0.58$) | Use for conceptual paradoxes (variance trap, funnel, stiff backsolve) |
| Expertise Reversal Effect | Kalyuga et al. (2003, 2007); Chernikova et al. (2020) | Simulations $g = 0.85$ (novices: examples; experts: reflection) | Entry diagnostic bypass + collapsible derivations |
| Spatial Contiguity (split-attention) | Schroeder & Cenkci (2018) | $g = 0.63$ | Co-locate equations, code, and diagnostic plots |
| Guided vs. unassisted discovery | Alfieri et al. (2011) | Guided $d = 0.50$ vs. unassisted $d = -0.38$ | Preset pathology modes + predict/explain prompts |
| High-information feedback | Wisniewski et al. (2020); Sadler (1998) | $d = 0.99$ vs. right/wrong $d = 0.24$ | Every MCQ distractor maps to a named misconception + remediation |
| Active learning vs. feeling of learning | Deslauriers et al. (2019); Sentance et al. (2019) | $+0.46$ SD learning / $-0.56$ SD felt learning | Mandatory **PRIMM** predict-before-run gates |
| Notebook reproducibility failure | Pimentel et al. (2019) | ~4% exact re-execution on GitHub | Reactive Marimo `.py` workbooks + stateless `pytest` |
| Mastery & rubrics + self-calibration | Kulik et al. (1990); Panadero et al. (2023); Falchikov & Goldfinch (2000) | $d = 0.52$; rubrics $g = 0.45$; peer–expert $r \approx 0.69$ | Executable specs + gold & subtly-flawed calibrated exemplars |
| Gamification / streaks hype | Sailer & Homner (2020) | Behavioral $g = 0.25$ (needs narrative + collab) | Reject XP/streaks; use authentic CURE project milestones |

---

## Track D — Platform Stack, Sandboxing & Verifiable Credentials

- **Publishing & Workbooks:** Material for MkDocs entered maintenance mode Nov 5, 2025 (EOL May 5, 2027). Split publishing (**Quarto**) from interactive workbooks (**Marimo** `.py`). Guard Marimo×JAX reactivity with pure `src/dpp_core` kernels, lazy runtime, `mo.ui.run_button`, and `jax.block_until_ready`.
- **Execution & Sandboxing:** Standard Pyodide/Marimo WASM lacks JAX/XLA support. Local-first **`uv`** + PEP 723 standalone simulations in Phase 1; **Modal Sandboxes** (GPU) / **E2B Firecracker** (CPU microVMs) in Phase 2+.
- **Grading:** Pure `pytest` + `hypothesis` (`deadline=None`) + `chex` + `jax.test_util.check_grads` + complex-step + deterministic fixed-seed SBC.
- **Credentials & PDF:** **1EdTech Open Badges 3.0 Final Release (May 29, 2024, `context-3.0.3.json`)** + **W3C Verifiable Credentials Data Model v2.0 (May 15, 2025, `v2`)** using `validFrom` and `evidence`. **ReportLab 4.x/5.x** pure Python (BSD, zero OS binaries, built-in vector `QrCodeWidget`). Phase 2+ swaps `CredentialSigner` to KMS Ed25519 **`eddsa-rdfc-2022`** (W3C Rec May 15, 2025).
- **Commercial Boundary:** Apache-2.0 (`LICENSE-CODE`) + CC BY-NC-SA 4.0 (`LICENSE-CONTENT`), private **All Rights Reserved** companion repo for hidden tests & full solutions, LTI 1.3 Advantage / xAPI (IEEE 9274.1.1-2023) deferred to Phase 2+.

## Cross-Track Synthesis & Conflict Resolution

1. **Pure-Browser Accessibility (Track D) vs. JAX/XLA Research Rigour (Tracks A–B):** Resolved by restricting WASM strictly to optional pure-NumPy conceptual widgets (`simulations/`) while running all JAX/Diffrax/NumPyro labs natively via `uv`.
2. **Productive Failure (Track C) vs. High-Element-Interactivity Math (Track B):** Resolved by conditional sequencing—Worked Examples + Backward Fading for formal definitions (Besov norms, custom VJPs, Caputo graded L1), Productive Failure + Consolidation for conceptual paradoxes (variance trap, stiff adjoint instability, Neal's funnel).
3. **Statistical Calibration Tests (Track A) vs. Deterministic CI (Track D):** Resolved via fixed typed `jax.random.key` streams and pre-calibrated thresholds in PR CI, reserving rotating-seed stress SBC for nightly runs.
4. **Open-Source Adoption vs. Commercial IP Protection (Track D):** Resolved via dual licensing (`LICENSE-CODE` Apache-2.0 vs. `LICENSE-CONTENT` CC BY-NC-SA 4.0) and strict repo separation for hidden tests and solution keys.
