# M9 Starter Lab — The Variance Trap

Implement the pure-JAX `float64` estimators inside [`lab_stub.py`](lab_stub.py).

- Test your implementation against the automated verification suite:
  ```bash
  DPP_GRADE_STARTER=1 JAX_PLATFORMS=cpu JAX_ENABLE_X64=1 \
    uv run --frozen pytest -v modules/M09-lrd-heavy-tails-variance-trap/tests/test_m09.py
  ```
- Without `DPP_GRADE_STARTER=1`, `tests/test_m09.py` verifies the shared reference kernels in `src/dpp_core/`.
- Do **not** commit completed solutions inside this public starter directory; institutional/private solutions live in the separate companion repository.
