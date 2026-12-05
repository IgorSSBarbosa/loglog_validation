# Using the pipeline on your own model

This walks through adding a model and running the article's pipeline on it: the pilot
(Step 1), the allocation (Step 2), the long run (Step 3) and the checks (Step 4). It uses
`models/template.py`, a toy that runs as it stands and has a known answer, so you can
see what a correct run looks like before trying yours.

You need a family of random variables $Y_i \ge 0$ indexed by a scale $i$, whose mean
behaves like $i^\gamma$ for large $i$, and a simulator that draws samples of $Y_i$. The
pipeline estimates $\gamma$ with an error bar that includes the finite-size bias.

## 1. Write the model

Copy the template and replace the body of `simulate`:

```bash
cp models/template.py models/mymodel.py
```

```python
def simulate(i: int, n: int, params: dict, rng: np.random.Generator) -> np.ndarray:
    """n i.i.d. samples of Y_i at scale i."""
```

The rules (`models/README.md`, "Adding a model", explains each):

- Return exactly `n` independent samples for the one scale `i`, not their mean.
- Draw only from `rng`. Never call `np.random.*` or keep a generator at module level:
  each replicate is handed its own random stream, and a model that reaches around it
  makes "independent" replicates correlated.
- If you split `n` into blocks to save memory, split along `n`, so the output does
  not depend on the block size.
- `params` is the `"params"` object of your recipe, passed through unchanged.

Optionally, write `cost_hint(i, params)`: the work one sample at scale $i$ costs, in any
unit (steps, sites visited). Only ratios across scales matter. With it, the cost
exponent $d$ is known exactly; without it, the pilot measures $d$ from the wall clock.

The template's toy is $Y_i = \sqrt{E_1 + \dots + E_i}$ with $E_j$ i.i.d.
Exponential(1). Its mean is $\Gamma(i+\tfrac12)/\Gamma(i) = i^{1/2}(1 - \tfrac{1}{8i} + \dots)$,
so $\gamma = 1/2$, the correction exponent is $\omega_1 = 1$, and $d = 1$ (it draws $i$
exponentials per sample).

## 2. Register it

Add one entry to the `MODELS` dict in `tools/models.py`, and the import at the top:

```python
from models import mymodel as model_mymodel
...
    "mymodel": ModelSpec(
        simulate=model_mymodel.simulate,
        cost_hint=model_mymodel.cost_hint,   # omit if you have none
    ),
```

No driver changes: every script finds the model through the recipe's `"model"` field.
A model that runs on a GPU and pays a large fixed cost per call should also set
`batched_cost=True` (see the comments in `ModelSpec`).

## 3. Check the model before running the pipeline

The pipeline trusts the simulator. Two checks catch most mistakes: the mean against
any case you know exactly, and the block-size rule.

```python
import numpy as np
from scipy.special import gammaln
from tools.models import MODELS
import models.template as t

m = MODELS["template"]
y = m.simulate(64, 200_000, {}, np.random.default_rng(1))
exact = np.exp(gammaln(64.5) - gammaln(64))
print((y.mean() - exact) / (y.std() / np.sqrt(len(y))))   # within a few units

a = m.simulate(16, 1000, {}, np.random.default_rng(5))
t._WORKING_SET_BYTES = 8 * 16 * 7                           # force blocks of 7 rows
b = m.simulate(16, 1000, {}, np.random.default_rng(5))
print(np.array_equal(a, b))                                  # True
```

Run it from the repository root (`python3 -c "..."` or a script there).

## 4. Write the pilot recipe

Recipes live in `experiments/<exp>/recipes/`, and results are written next to them in
`experiments/<exp>/data/`. The template's, `experiments/template/recipes/samples_pilot.json`:

```json
{
  "kind": "samples",
  "model": "template",
  "params": {},
  "scales": [4, 8, 16, 32, 64, 128],
  "n": 20000,
  "seed": null
}
```

- **`scales`**: the pilot's ladder. Use a geometric ladder (ratio 2) of about six
  scales, starting **small**: the correction $a_1 i^{-\omega_1}$ is largest at small
  $i$, and the pilot has to see it to measure $\omega_1$. The pipeline never changes
  these scales; it picks the long run's scales itself.
- **`n`**: samples per scale in the first pilot round. If the pilot is not precise
  enough, it doubles them, so start small.
- **`params`**: whatever your `simulate` reads.
- **`seed`**: `null` here; give the seed on the command line instead.

The full format is in `models/README.md`, "The recipe format".

## 5. Run the pipeline

```bash
python3 src/study/autopilot.py -meta experiments/template/recipes/samples_pilot.json \
        --study tutorial --time 5m --seed 1
```

- `--time` is the total wall clock, pilot included. The pilot takes at most a quarter
  (`--pilot-cap`) and the long run gets what is left.
- `--seed` drives everything; the pilot and the long run get independent streams.
- `--replicates` (default 3) is the number of independent long runs averaged.
- `--max-scale L` caps the long run's largest scale when your model cannot go
  higher (memory, integer range).

What it does, in order: the pilot measures $d$, $\omega_1$, $a_1$ and the
throughput on your ladder; the allocation chooses the long run's scales and $n$ for
the time left; the cost is re-fitted on those scales; the long run draws; the report
computes $\hat\gamma$; the checks (local slopes, the $\omega_1$ fit over ranges) run
last. Everything lands in `experiments/template/data/tutorial/`.

`src/study/README.md` explains each step, and how to run them one at a time
(`pilot.py`, `plan.py`, `run.py`, `report.py`) when you want to read each verdict
before spending more time.

## 6. Read the result

Open `report.md`. For the run above (2026-12-05, 5 min on one CPU host):

```
## +0.50006 ± 0.00011

95% [0.49995, 0.50018] -- ... A bound on |gamma_hat - gamma|, so it overcovers,
and unlike the replicate interval below it carries the finite-size bias.

For comparison, the Student-t replicate interval is [0.50005, 0.50007] ...
```

The true value, $1/2$, is inside the first interval and **outside** the second. That
is the point of the first one: the three replicates agree with each other to
$2.5\times10^{-6}$, but all of them share the same finite-size bias, about
$6\times10^{-5}$ here, and no number of replicates reveals it. The 95% radius
(`B_fs` in the table under it) includes that bias, estimated from the fitted
$\omega_1$ and $a_1$. Quote the first interval.

The other files:

| file | what it holds |
|---|---|
| `answer.json` | $\hat\gamma$ (`gamma`), the 95% radius (`wilson.half_width`), its bias part (`wilson.B_fs`), the joint $\omega_1$ fit (`joint_refit`) |
| `details.md`, `constants.json` | $d$, $\omega_1$, $a_1$, $\mathrm{cv}$, each with its error and where it came from |
| `pilot.json`, `plan.json`, `final.json` | the pilot, the accepted allocation, the long run's per-scale summaries and seeds |
| `autopilot.json` | every decision the run made, and why |
| `local_slope.json`, `omega_aic.json` | the checks |

## 7. Look at the checks

```bash
python3 experiments/46_pipeline_erwurn_gpu/plot_pipeline.py --study experiments/template/data/tutorial
```

This draws the article's figures for your study (`pipeline_*.png`), including one per
assumption the estimate rests on. `ARTICLE.md`, "The checks of Step 4", says what each
figure checks and what a failure looks like. In short:

- the local slopes should settle towards a constant as the scale grows;
- the pilot's fit, extrapolated, should follow the long-run points;
- the spread of $Y_i / \mathbb E Y_i$ should not grow with the scale;
- the measured cost should follow the fitted $i^d$.

## 8. When something fails

| what you see | the cause | what to do |
|---|---|---|
| `PILOT DID NOT DETERMINE THE CONSTANTS -- nothing was drawn`, with "most likely cause: THE LADDER" | a pure power law still fits the pilot: no curvature for $\omega_1$ to be fitted to | extend `scales` **downward**; more samples help far less than a smaller scale |
| the same, with "the ladder is not the limit" | the curvature is seen but $\omega_1$ is not yet precise | raise `--time`, or `--pilot-cap` |
| `pilot.py` refuses before drawing, about $n_i = 1$ | the ladder is too wide for the budget | use fewer, smaller scales |
| the model fails at a large scale, or the plan is marked `CAPPED` | the model cannot draw that high | `--max-scale`; read the reported bias, since more time then buys samples, not depth |
| the long run takes much longer than predicted | the cost at large scales differs from the pilot's | autopilot already re-fits the cost on the long run's scales; check `pipeline_check_A6` |
| the local slopes do not settle, or the extrapolated fit leaves the long-run points | the correction expansion does not hold on these scales yet | go to larger scales; the error bar is not trustworthy until it does |
| an error that an average is not positive | $\mathbb E Y_i > 0$ fails at some scale | redefine the observable |

`--force` runs the long run even when the pilot failed. The answer is then stamped
`forced: true` in `autopilot.json`, because it rests on constants known to be
undetermined.

## 9. When it works

Put your model's tests next to it, record in the experiment's `README.md` what you
expect and what you measured, and copy the figures you want to keep into
`experiments/<exp>/images/` (`data/` is not tracked by git).
