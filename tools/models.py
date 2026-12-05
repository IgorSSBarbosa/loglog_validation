"""Model registry: names a model to src/generate/generate.py, src/estimate/measure_cost.py, and
src/report/plot_loglog.py via a recipe's "model" field, so those scripts are single,
shared drivers rather than one copy per experiment. This module is purely an
importer/registry -- each model's actual sampling logic lives in its own
models/<name>.py (a sibling of tools/, not a submodule of it).

Adding a model means writing a models/<name>.py with a `simulate(i, n,
params, rng) -> array of n samples` function (and, only if the article gives
a known closed form for it, a `target_fn(i, params) -> E[Y_i]` and a
`true_gamma_key` naming which params key holds the true gamma) and adding
one entry here -- no changes to the driver scripts themselves.

Import note: this file is `tools.models` and the simulator package is
`models` -- two different names for two different things, which is exactly why
every import in this repo is written out in full. `from models import srw`
below reaches models/srw.py, never this file.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import numpy as np

from models import erw as model_erw
from models import erw_gpu as model_erw_gpu
from models import erw_urn_gpu as model_erw_urn_gpu
from models import percolation2d as model_percolation2d
from models import percolation2d_gpu as model_percolation2d_gpu
from models import percolation_tau as model_percolation_tau
from models import percolation_tau_gpu as model_percolation_tau_gpu
from models import percolation_susceptibility as model_percolation_susceptibility
from models import percolation_susceptibility_gpu as model_percolation_susceptibility_gpu
from models import percolation_susceptibility_L_gpu as model_percolation_susceptibility_L_gpu
from models import percolation_susceptibility_explore as model_percolation_susceptibility_explore
from models import percolation_susceptibility_layers as model_percolation_susceptibility_layers
from models import percolation_susceptibility_layers_gpu as model_percolation_susceptibility_layers_gpu
from models import percolation_susceptibility_hybrid as model_percolation_susceptibility_hybrid
from models import percolation_c1_gpu as model_percolation_c1_gpu
from models import percolation_tau_leath as model_percolation_tau_leath
from models import percolation_tau_zd as model_percolation_tau_zd
from models import percolation_zd as model_percolation_zd
from models import percolation_zd_gpu as model_percolation_zd_gpu
from models import percolation_zd_stream as model_percolation_zd_stream
from models import rwre as model_rwre
from models import rwre_gpu as model_rwre_gpu
from models import rwre_gpu_lazy as model_rwre_gpu_lazy
from models import srw as model_srw
from models import synthetic as model_synthetic
from models import template as model_template


@dataclass(frozen=True)
class ModelSpec:
    """What the rest of the repo needs to know about a model.

    `simulate` is the only required field. `cost_hint` is what makes a model
    plannable: see the note below on why it exists and what unit it is in.
    """

    simulate: Callable[[int, int, dict, np.random.Generator], np.ndarray]
    target_fn: Callable[[np.ndarray, dict], np.ndarray] | None = None
    true_gamma_key: str | None = None
    #: cost_hint(i, params) -> expected work for ONE sample at scale i, in the
    #: model's own natural unit (walk steps, sites explored, lattice updates --
    #: whatever the model actually counts). Only RATIOS across scales matter,
    #: so the unit is free; a constant factor cancels in the allocation.
    #:
    #: Why declared rather than timed. Assumption cost_is_power_law wants
    #: cost(i) = i**d, and wall clock does not satisfy it: a fixed per-call
    #: overhead makes measured time affine, a + b*i**d. Measured on srw, which
    #: is Theta(k) by construction so d = 1 exactly:
    #:
    #:     time, pure power law      d_hat = 0.771   (23% low)
    #:     time, affine a + b*i**d   d_hat = 1.006
    #:     declared step count       d     = 1.000   exactly, no fit
    #:
    #: and restricted to k <= 16384, the regime where omega_1 has to be
    #: measured, the pure-time fit gives 0.506 -- 49% low, because the overhead
    #: is 88% of the measurement at k = 256. Timing still runs, as a
    #: cross-check (tools/cost_model.py's `compare_cost_models`); a declared
    #: hint that disagrees with the clock is a warning, not a silent choice.
    cost_hint: Callable[[int, dict], float] | None = None
    #: shared_sampler(scales, n, params, rng) -> ({scale: n samples}, info)
    #:
    #: The whole ladder drawn from ONE set of n underlying realizations,
    #: instead of `simulate` being called once per scale with an independent
    #: stream. Declared only by models where one realization contains every
    #: rung at once -- percolation_tau, where a single lattice holds clusters
    #: of every size below its cutoff -- and it exists to make the cheap
    #: version of that measurement runnable (user, 2026-09-05).
    #:
    #: It deliberately BREAKS PLAN.md ground rule 2 across scales: the rungs
    #: share randomness, so Cov(Ybar_s, Ybar_s') != 0 and the CLT of eq. (583)
    #: does not apply to them as written. That is the experiment. The rule
    #: still holds where it is load-bearing -- rows are i.i.d., and replicates
    #: draw independent streams -- and every run drawn this way is stamped
    #: `shared_lattice` in its metadata (src/generate/generate_shared.py) so
    #: no reader can mistake one for the other.
    shared_sampler: Callable[..., tuple[dict, dict]] | None = None
    #: True for a model whose simulate() pays a large FIXED cost per call and
    #: very little per sample, so the clock can only see i**d inside a big
    #: call. The *_gpu models (user, 2026-09-16): one call spends 1.2-1.7 ms
    #: creating a cuRAND generator, launching kernels and syncing, whatever
    #: the box, while one sample of 1e6 sites is ~0.1 ms of device work. Timed
    #: one sample per call, as `time_over_scales` and `probe_window` do, that
    #: measures the fixed cost: affine d = 1.10 +/- 0.26 on percolation2d_gpu,
    #: declared 2. A batched model is timed by tools/cost_model.py's
    #: `probe_batched` instead, which reads the cost of one more sample off
    #: the slope in n. This describes how the model's cost is shaped, not what
    #: device it runs on, so the drivers still never learn about hardware.
    batched_cost: bool = False
    #: True for a batched_cost model whose one sample is a long SERIAL chain
    #: run in parallel across samples: a call of few samples then takes the
    #: latency of one, and the time grows with n only once the device is full.
    #: models/rwre_gpu.py (user, 2026-09-24): 0.2 ms at k = 128 for every n
    #: from 1 to 256. It makes `probe_batched` walk n on until the device is
    #: saturated (tools/cost_model.py's `_saturate`); every other model's probe
    #: is unchanged.
    latency_bound: bool = False
    #: device_fill() -> how many samples one call runs at once (one "wave"),
    #: for a latency_bound model that knows it. `probe_batched` then rounds n
    #: up to whole waves, so that neither of its two timed calls ends in a
    #: part-empty wave. Without it, on erw_urn_gpu (261,120 resident threads)
    #: n = 131,072 paired with 4n = 524,288, two waves plus 2,048 samples,
    #: and the marginal cost read ~3x high at every scale where the walk
    #: stopped there: d = 0.96 to 1.75 between probes of one machine (user,
    #: 2026-10-28, experiment 46). None leaves the probe as it was.
    device_fill: Callable[[], int] | None = None
    #: "article" for the samplers behind the article's results (ARTICLE.md, "Where
    #: each part of the article lives"), "template" for the model to copy
    #: (TUTORIAL.md), "exploratory" for the rest: the test models (srw,
    #: synthetic), CPU references of GPU samplers, earlier versions. A label for
    #: readers only; no driver reads it. An article model may import from an
    #: exploratory one (erw_urn_gpu from erw, percolation_c1_gpu from
    #: percolation_zd and percolation_zd_gpu, the susceptibility models from
    #: percolation_susceptibility and percolation_susceptibility_layers_gpu).
    role: str = "exploratory"


MODELS: dict[str, ModelSpec] = {
    "synthetic": ModelSpec(
        simulate=model_synthetic.simulate,
        cost_hint=model_synthetic.cost_hint,
        target_fn=model_synthetic.target_fn,
        true_gamma_key="gamma",
    ),
    "srw": ModelSpec(
        simulate=model_srw.simulate,
        cost_hint=model_srw.cost_hint,
        # No target_fn/true_gamma_key: no article-sanctioned closed form for
        # SRW yet (see models/srw.py, experiments/01_srw/README.md). This is
        # what keeps src/report/plot_loglog.py from overlaying a reference curve or
        # reporting a true_gamma for this model -- not a special case in the
        # driver, just the absence of a target_fn here. The gamma-hat
        # estimators themselves still run (comparing estimators against each
        # other doesn't need a known truth), flagged as exploratory instead.
    ),
    "rwre": ModelSpec(
        simulate=model_rwre.simulate,
        cost_hint=model_rwre.cost_hint,
        # srw's observable Y_k = |X_k| on a DYNAMIC disordered environment: a
        # 1-D SSEP at density params["alpha"], with the walker's drift
        # depending on whether it stands on a particle or a hole. At p = 1/2
        # the environment is invisible and this IS srw, which makes
        # experiments/01_srw a literal control arm.
        #
        # cost_hint(i) = i * W(i) = window_c * i**1.5, so Assumption 7 holds
        # with d = 3/2 exactly -- the third model whose d is known rather than
        # fitted, and the first non-integer one.
        #
        # No target_fn/true_gamma_key, as everywhere else -- but here for a
        # different reason. Elsewhere the truth is known and deliberately kept
        # out of the code path; at alpha = 1/2 there IS no known gamma. The
        # proven CLT for this model (Hilario-Kious-Teixeira, arXiv:1906.03167)
        # covers only the densities where the speed is non-zero, and alpha =
        # 1/2 with symmetric drifts is exactly the zero-speed case they leave
        # open. See experiments/02_rwre/README.md.
    ),
    "rwre_gpu": ModelSpec(
        simulate=model_rwre_gpu.simulate,
        # rwre's own cost_hint (i * W(i), d = 3/2) and window, imported, so
        # neither can drift. The same walker on the same stirred SSEP, one
        # CUDA block per sample with its window in shared memory, Philox
        # seeded from the driver's rng -- equal to rwre in DISTRIBUTION, not
        # bit for bit. See models/rwre_gpu.py, experiments/13_rwre_gpu.
        cost_hint=model_rwre_gpu.cost_hint,
        batched_cost=True,              # as percolation2d_gpu
        # One CUDA block walks one sample's k steps in series, so a call of
        # few samples costs one sample's latency. See ModelSpec.latency_bound.
        latency_bound=True,
    ),
    "rwre_gpu_lazy": ModelSpec(
        role="article",
        simulate=model_rwre_gpu_lazy.simulate,
        # rwre's walk on Z itself, the environment simulated only where the
        # walker has looked (plans/rwre_gpu_lazy.md §2): exact, no window, so
        # no max_steps either -- a sample that outgrows `cap` raises. A
        # different random stream from rwre_gpu (Philox keyed by what each
        # draw is for), equal to rwre in DISTRIBUTION. See
        # models/rwre_gpu_lazy.py, experiments/18_rwre_gpu_lazy.
        #
        # No cost_hint (Igor, 2026-10-02, plan §9 Q2): the work is
        # k * W(k) with W the deque width, which grows like
        # k**max(gamma, 1/2) only as an expectation about the very exponent
        # being measured. Declaring it would be a guessed formula; d is fitted
        # by the pilot's clock and scored by hand (E1) against
        # 1 + max(gamma, 1/2) in the experiment README.
        batched_cost=True,              # as rwre_gpu
        latency_bound=True,             # one warp walks one sample in series
    ),
    "erw": ModelSpec(
        simulate=model_erw.simulate,
        cost_hint=model_erw.cost_hint,
        # srw's observable Y_k = |S_k| for a walk with complete memory: each
        # step copies (w.p. params["p"]) or flips a uniformly chosen past
        # step (Bercu, J. Phys. A 51 (2018) 015201, eq. 2.1). At p = 1/2 this
        # IS srw in law, so experiments/01_srw is again a control arm.
        #
        # cost_hint(i) = i, d = 1 -- up to the log log i doubling passes
        # models/erw.py's docstring measures as flat per step.
        #
        # No target_fn/true_gamma_key. gamma IS known here -- 1/2 below
        # p = 3/4, 2p - 1 above (Bercu eqs. 3.5, 3.11-3.12), with a log at
        # p = 3/4 that eq. (232) cannot represent -- and, as for srw, it stays
        # out of the code path and goes in the experiment README instead.
    ),
    "erw_gpu": ModelSpec(
        simulate=model_erw_gpu.simulate,
        # erw's own cost_hint (i), imported, so it cannot drift. The same
        # random-recursive-tree sampler, pointer doubling ported one to one
        # to CuPy, cuRAND seeded from the driver's rng -- equal to erw in
        # DISTRIBUTION, not bit for bit. See models/erw_gpu.py,
        # experiments/12_erw_gpu.
        cost_hint=model_erw_gpu.cost_hint,
        batched_cost=True,              # as percolation2d_gpu
    ),
    "erw_urn_gpu": ModelSpec(
        role="article",
        simulate=model_erw_urn_gpu.simulate,
        # erw's own cost_hint (i), imported, so it cannot drift. The same walk
        # drawn as the urn it is: one thread per sample keeps (m, #up steps)
        # and draws each step from eq. (2.2)'s two coins, in integers, Philox
        # seeded from the driver's rng -- equal to erw in DISTRIBUTION, not
        # bit for bit. See models/erw_urn_gpu.py, experiments/14_erw_urn_gpu.
        cost_hint=model_erw_urn_gpu.cost_hint,
        batched_cost=True,              # as percolation2d_gpu
        # One thread walks one sample's k steps in series, so a call of fewer
        # samples than the device holds costs one sample's latency. See
        # ModelSpec.latency_bound.
        latency_bound=True,
        device_fill=model_erw_urn_gpu.resident_threads,
    ),
    "percolation2d": ModelSpec(
        simulate=model_percolation2d.simulate,
        cost_hint=model_percolation2d.cost_hint,
        # No target_fn/true_gamma_key, for the same reason as srw above:
        # gamma = d_f = 91/48 is known from the literature but is kept OUT of
        # the code path so no estimator is handed the answer it is measuring.
        # It lives as a written acceptance criterion in
        # experiments/03_percolation_zd/README.md. See models/percolation2d.py.
    ),
    "percolation2d_gpu": ModelSpec(
        simulate=model_percolation2d_gpu.simulate,
        # The SAME function object as percolation2d's: the GPU module imports
        # it, so the declared i**2 cannot drift -- a device changes the wall
        # clock, not the work. Same observable and parameters; a different
        # random stream (cuRAND, seeded from the driver's rng), so a seed
        # recorded for one model does not reproduce the other. Equal in
        # DISTRIBUTION, which is what its tests check. Importing it never
        # imports cupy; simulate() raises without a GPU. See
        # models/percolation2d_gpu.py, experiments/07_percolation2d_gpu.
        cost_hint=model_percolation2d_gpu.cost_hint,
        # One call is ~1.3 ms of fixed cost and one sample almost nothing, so
        # d is timed on the slope in n, not one sample per call. See
        # ModelSpec.batched_cost.
        batched_cost=True,
    ),
    "percolation_tau": ModelSpec(
        simulate=model_percolation_tau.simulate,
        cost_hint=model_percolation_tau.cost_hint,
        # No target_fn/true_gamma_key, for the same reason as the two above.
        # The scale handed to simulate() here is a CLUSTER SIZE s, not a box
        # side, and gamma = 1 - tau: the Fisher exponent tau = 187/91 and the
        # hyperscaling relation tau = 1 + d/d_f stay OUT of the code and enter
        # only as --expect-gamma / --truth at reporting time. See
        # models/percolation_tau.py.
        shared_sampler=model_percolation_tau.shared_sampler,
    ),
    "percolation_tau_gpu": ModelSpec(
        simulate=model_percolation_tau_gpu.simulate,
        # percolation_tau's own cost_hint (L(s)**2) and box rules, imported,
        # so neither can drift. Same cluster-number density on a CUDA GPU,
        # cuRAND seeded from the driver's rng -- equal in DISTRIBUTION, not bit
        # for bit; for shared_sampler also in the covariance between rungs,
        # and its info is stamped `shared_lattice` as the CPU one is. See
        # models/percolation_tau_gpu.py, experiments/10_percolation_tau_gpu.
        cost_hint=model_percolation_tau_gpu.cost_hint,
        shared_sampler=model_percolation_tau_gpu.shared_sampler,
        batched_cost=True,              # as percolation2d_gpu
    ),
    "percolation_zd": ModelSpec(
        simulate=model_percolation_zd.simulate,
        cost_hint=model_percolation_zd.cost_hint,
        # models/percolation2d.py generalized to a spatial dimension that is a
        # PARAMETER, so Assumption 7's cost exponent d IS params["dim"]:
        # cost_hint(i) = i**dim, exactly, and one model exercises the
        # allocation theory at d = 2..6 (PLAN.md ladder step 4). At dim = 2 it
        # reproduces MODELS["percolation2d"] bit for bit.
        #
        # No target_fn/true_gamma_key, for the same reason as every model
        # above: d_f(dim), and the exact mean-field d_f = 4 for dim >= 6, are
        # acceptance criteria in experiments/05_percolation_highd/README.md and
        # reach the code only as --expect-gamma / --truth at reporting time.
    ),
    "percolation_zd_gpu": ModelSpec(
        simulate=model_percolation_zd_gpu.simulate,
        # percolation_zd's own cost_hint (i**dim), imported, so it cannot
        # drift. Every anchor, geometry and dim of the CPU model, drawn and
        # labelled on a CUDA GPU from a cuRAND stream seeded by the driver's
        # rng -- equal to percolation_zd in DISTRIBUTION, not bit for bit.
        # See models/percolation_zd_gpu.py, experiments/08_percolation_zd_gpu.
        cost_hint=model_percolation_zd_gpu.cost_hint,
        batched_cost=True,              # as percolation2d_gpu
    ),
    "percolation_c1_gpu": ModelSpec(
        role="article",
        simulate=model_percolation_c1_gpu.simulate,
        # Largest cluster C1 on percolation_zd_gpu's lattice (Zhang et al.
        # 2020's observable, site not bond), torus by default. Same draw, label
        # and merge, imported, so the same cost_hint (i**dim). Experiment 47.
        cost_hint=model_percolation_c1_gpu.cost_hint,
        batched_cost=True,              # as percolation_zd_gpu
    ),
    "percolation_zd_stream": ModelSpec(
        simulate=model_percolation_zd_stream.simulate,
        cost_hint=model_percolation_zd_stream.cost_hint,
        # percolation_zd swept in slabs: same observable, same parameters, same
        # cost_hint (i**dim -- streaming changes the MEMORY, not the work), but
        # O(i**(dim-1)) working set instead of O(i**dim). It IS bit-identical
        # to percolation_zd at a given seed: numpy fills C-order, so sweeping
        # ONE sample's planes in order consumes exactly the stream that model's
        # single rng.random(size=(rows,) + (i,)*dim) call does. That is a test.
        # It stays a separate model anyway, for the reason in
        # plans/streaming_percolation.md §6 (as corrected): the performance
        # profile is the opposite one -- ~0.65x the throughput for 200-790x
        # less memory -- so which model to reach for is a real choice, not an
        # implementation detail to hide behind one name.
    ),
    "percolation_susceptibility": ModelSpec(
        simulate=model_percolation_susceptibility.simulate,
        cost_hint=model_percolation_susceptibility.cost_hint,
        # The first OFF-CRITICAL model here: the ladder is in the distance to
        # p_c (eps = eps0/x, p = p_c - eps), not in a length, so eq. (232)'s
        # gamma is the SUSCEPTIBILITY exponent gamma_susc = 43/18 in dim 2 --
        # the same letter in the same equation as percolation_zd's d_f = 91/48,
        # a different number because the ladder is different. Recipes say
        # gamma_susc. With params["moment"] = 2 the same design measures
        # (4-tau)/sigma, and the two together give sigma and tau.
        #
        # No target_fn/true_gamma_key, as everywhere else: 43/18, 91/36 and
        # 187/91 are acceptance criteria in
        # experiments/06_susceptibility/README.md, not inputs.
    ),
    "percolation_susceptibility_gpu": ModelSpec(
        simulate=model_percolation_susceptibility_gpu.simulate,
        # percolation_susceptibility's own cost_hint (L(x)**dim, ceil'd L) and
        # box rule, imported, so neither can drift. Same off-critical
        # observable on a CUDA GPU, cuRAND seeded from the driver's rng --
        # equal in DISTRIBUTION, not bit for bit. See
        # models/percolation_susceptibility_gpu.py,
        # experiments/09_percolation_susceptibility_gpu.
        cost_hint=model_percolation_susceptibility_gpu.cost_hint,
        batched_cost=True,              # as percolation2d_gpu
    ),
    "percolation_susceptibility_L_gpu": ModelSpec(
        simulate=model_percolation_susceptibility_L_gpu.simulate,
        # The same observable and stream, with the scale = the BOX SIDE L, not
        # the distance x: p = p_c - eps0/x(L), x(L) = (L/c)**(1/nu_box). On
        # L = 2**k nothing is rounded and L/x**nu_box = c on every rung, which
        # the x-ladder's ceil() broke (plans/exact_box_ladder.md). cost_hint(L)
        # is L**dim exactly, so the declared d = dim. The exponent it yields is
        # gamma_L, in L units; gamma_susc = nu_box * gamma_L is written up by
        # hand, the drivers never learn nu_box. GPU only (user, 2026-09-21).
        cost_hint=model_percolation_susceptibility_L_gpu.cost_hint,
        batched_cost=True,              # as percolation2d_gpu
    ),
    "percolation_susceptibility_explore": ModelSpec(
        role="article",
        # The same S(p) as percolation_susceptibility, measured on Z^dim itself
        # by growing the clusters of seeds on an axis segment -- memory ~
        # cluster, not box (user, 2026-11-03). No cost_hint: the work is
        # ~ m * S(p), and S(p) is the estimand (ground rule 4); the planner
        # times it. See models/percolation_susceptibility_explore.py.
        simulate=model_percolation_susceptibility_explore.simulate,
        # One call runs its samples across threads and a sample's cost is
        # heavy-tailed and usually ~0 (a closed seed): only a big call shows
        # i**d, and a small one takes the slowest sample's latency. Timed one
        # sample per call, the probe climbed to x = 32768 (user, 2026-11-03).
        batched_cost=True,
        latency_bound=True,
        device_fill=model_percolation_susceptibility_explore.device_fill,
    ),
    "percolation_susceptibility_layers": ModelSpec(
        role="article",
        # The explore model's S(p) from the origin, grown breadth first by
        # chemical layer, keeping only the last three layers once the table
        # holds max_live sites: memory ~ three layers, not |C| (user,
        # 2026-11-11). Same lattice and seed draw, so the same Y sample by
        # sample. No cost_hint and timed batched, as the explore model.
        simulate=model_percolation_susceptibility_layers.simulate,
        batched_cost=True,
        latency_bound=True,
        device_fill=model_percolation_susceptibility_layers.device_fill,
    ),
    "percolation_susceptibility_layers_gpu": ModelSpec(
        # percolation_susceptibility_layers with each cluster grown on the GPU,
        # one chemical layer per launch (user, 2026-11-12). Same samples bit
        # for bit; samples run one after another, so small clusters are slow
        # here (~25 us a layer). Experiment 59. Timed batched, as the CPU model.
        simulate=model_percolation_susceptibility_layers_gpu.simulate,
        batched_cost=True,
        latency_bound=True,
    ),
    "percolation_susceptibility_hybrid": ModelSpec(
        role="article",
        # The layers models' S(p): every sample starts on a CPU thread; one
        # that would pass `cut` sites is regrown from its seed on the GPU
        # (user, 2026-11-12). Same samples bit for bit. Experiment 60.
        simulate=model_percolation_susceptibility_hybrid.simulate,
        batched_cost=True,
        latency_bound=True,
        device_fill=model_percolation_susceptibility_hybrid.device_fill,
    ),
    "percolation_tau_leath": ModelSpec(
        role="article",
        # Q(s) = P(|C(0)| >= s) ~ s**(2-tau) by Leath growth from the origin,
        # Mertens & Moore Sec. V (user, 2026-11-08). gamma = 2 - tau. No
        # cost_hint: the work ~ s**(3-tau) holds the estimand (ground rule 4).
        # Timed as the exploration model, for the same reasons.
        simulate=model_percolation_tau_leath.simulate,
        batched_cost=True,
        latency_bound=True,
        device_fill=model_percolation_tau_leath.device_fill,
    ),
    "percolation_tau_zd": ModelSpec(
        simulate=model_percolation_tau_zd.simulate,
        cost_hint=model_percolation_tau_zd.cost_hint,
        # models/percolation_tau.py generalized the same way. The scale is a
        # CLUSTER SIZE s and gamma = 1 - tau with tau = 1 + dim/d_f; at
        # dim >= 6 that is EXACTLY 5/2, the first real (unplanted) process in
        # this repo with a rational target. Kept out of the code path all the
        # same.
        shared_sampler=model_percolation_tau_zd.shared_sampler,
    ),
    "template": ModelSpec(
        role="template",
        simulate=model_template.simulate,
        cost_hint=model_template.cost_hint,
        # The model to copy when adding one (TUTORIAL.md): a toy with a known
        # answer, gamma = 1/2, omega_1 = 1, so a first run can be checked by hand.
    ),
}


def get_model(name: str) -> ModelSpec:
    if name not in MODELS:
        raise ValueError(f"unknown model {name!r}; known: {list(MODELS)}")
    return MODELS[name]
