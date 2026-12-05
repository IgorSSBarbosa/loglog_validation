"""A model to copy when adding your own -- registered as MODELS["template"] in tools/models.py.

See TUTORIAL.md. Copy this file to models/<your_name>.py, replace the body of
`simulate` (and `cost_hint`) with your simulator, and add one entry to
tools/models.py's MODELS dict.

The toy simulated here, so that the template runs as it stands:

    Y_i = sqrt(E_1 + ... + E_i),   E_j i.i.d. Exponential(1).

Its answer is known, which lets a first run be checked by hand: E_1 + ... + E_i
is Gamma(i, 1), so

    E Y_i = Gamma(i + 1/2) / Gamma(i) = i^(1/2) * (1 - 1/(8i) + O(i^-2)),

that is gamma = 1/2, a_0 = 1, omega_1 = 1, a_1 = -1/8. As for every model here,
these values stay out of the code (PLAN.md ground rule 4): no `target_fn`.
"""

from __future__ import annotations

import numpy as np

# Bound on the (rows, i) block of exponentials held at once, in bytes, so that a
# large n does not need n * i floats of memory.
_WORKING_SET_BYTES = 256 * 1024 * 1024


def simulate(i: int, n: int, params: dict, rng: np.random.Generator) -> np.ndarray:
    """n i.i.d. samples of Y_i at scale i.

    The contract (models/README.md, "Adding a model"):
    - return exactly n values, one per independent sample, for this one scale;
    - draw only from `rng`, never from np.random.* or a module-level generator;
    - if n is split into blocks, split along n (rows), so the output does not
      depend on the block size.
    """
    block = max(1, min(n, _WORKING_SET_BYTES // (8 * i)))
    out = np.empty(n)
    for start in range(0, n, block):
        rows = min(block, n - start)
        out[start:start + rows] = np.sqrt(rng.standard_exponential((rows, i)).sum(axis=1))
    return out


def cost_hint(i: int, params: dict | None = None) -> float:
    """Work for one sample at scale i, in any unit: here, i exponentials drawn.

    Only ratios across scales matter. Declaring it makes the cost exponent d known
    (here d = 1) instead of fitted from the clock; leave it out if you cannot count
    the work, and the pilot measures d from the wall clock.
    """
    return float(i)
