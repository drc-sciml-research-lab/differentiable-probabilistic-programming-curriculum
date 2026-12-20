# Calibrated Rubric Exemplars — M6

## Score 3 (Exemplary)
- Reports BlackJAX `nuts` step size, `acf1`, max tail excursion, and mean leapfrog steps on both $\mathcal{N}(0,1)$ and Cauchy$(0,1)$, tying the difference directly to vanishing tail restoring force $U'(x)=2x/(1+x^2)$.
- Shows exact analytic gradient vs. pathwise and REINFORCE estimators (`stop_gradient` verified), quantifies variance reduction ratio, and confirms NumPyro `SVI` converges to $(\mu,\sigma)\approx(2.0, 0.5)$.
- Implements incremental log-space tempered SMC (`logsumexp` + RWM rejuvenation) and compares conjugate vs. Equinox NPE SBC KS $p$-values and 90% CI coverage while explicitly warning that returning the prior also yields uniform ranks.

## Score 2 (Proficient, Minor Omissions)
- Runs all four methods cleanly and passes SBC uniformity, but omits either the prior-return SBC caveat or the `stop_gradient` explanation in the REINFORCE derivation.

## Score 1 (Developing)
- Reports posterior means without SBC rank histograms or 90% coverage, or confuses forward KL (mass-covering) with reverse KL (mode-seeking) when discussing SVI.

## Score 0 (Insufficient)
- Uses unnormalized SMC weights, omits likelihood increment $(\gamma_{t+1}-\gamma_t)$, or claims HMC is geometrically ergodic on Cauchy$(0,1)$.
