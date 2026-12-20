# M9 Mini Research Project Report

**Module:** M9 — Long-Range Dependence, Heavy Tails & The Variance Trap  
**Author:** *(Insert name)*  
**JAX / Backend / x64 / Grid Checksum:** *(Insert JAX version, backend, `x64` flag, and full grid SHA-256)*

## 1. Problem Statement And Hypotheses
*(State pre-registered hypotheses on estimator bias across $(\alpha, d)$ and the 4 contamination conditions.)*

## 2. Mathematical And Numerical Setup
*(Document Nolan $S^0$ convention, `db3` vanishing moments, `float64` guard, `sample_lfsn_fft` (`mesh`, `trunc`), and typed PRNG splitting.)*

## 3. Experimental Design And Reproducibility
*(Provide exact command line, hardware metadata, seed schedule, and SHA-256 checksum of the benchmark grid array.)*

## 4. Results And Calibration Audit
*(Insert $(H, \alpha)$ bias/MAE heatmaps, empirical vs. theoretical $h(q)$ crossover curves, shuffle false-LRD ROC/rates, and note any Monte Carlo scatter without invoking invalid Gaussian CLT error bars for $\alpha < 2$.)*

## 5. Limitations And Negative Results
*(Document regimes where estimators still fail, e.g., finite-$N$ truncation bias at $H \to 1$, $\alpha \le 1.1$ heavy spikes masking small $d$, and cubic trends defeating `db3`.)*
