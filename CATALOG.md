# Repository catalog

A map of every first-party module, what it is for, and how the pieces connect.
Written 2026-08-24 as step zero of a reorganization, refreshed 2026-08-25: the point is to make the
current structure legible enough to change safely, **not** to defend it. Where the
current placement looks wrong, the "Notes" column says so.

Scope: `tools/`, `src/`, `calibration/`, `models/` — 32 modules, 11,143 non-blank
lines, 189 module-level public functions (§4 indexes the ones worth naming; counts
re-measured 2026-09-04, and the earlier "23 modules, ~5,900 lines" predated
`exercise_all.py`, which is 2,596 lines on its own). Not covered: `tools/tests/`
(gitignored, local-only) and `experiments/*/` (recipes + data, no code).

---

## 1. The experiment ladder

```mermaid
flowchart TB
    subgraph inputs[" "]
        direction LR
        ART["article.tex<br/><i>eq. 232, 526, 583, 720, 945</i>"]
        TRUTH["srw known truth<br/><i>γ=½, ω₁=1, a₁=-¼, d=1</i>"]
    end

    subgraph expA["Experiment A — cost exponent d"]
        MC["estimate/measure_cost.py<br/>time simulate() per scale"]
        CM["cost_model.py<br/>affine fit a + b·i^d"]
        MC --> CM
    end

    subgraph expB["Experiment B — correction exponent ω₁"]
        GEN["generate/generate.py<br/>snr allocation, n ∝ i^2ω₁"]
        EO["estimate/estimate_omega1.py"]
        CORR["correction.py<br/>fit log a₀+γ log i+a₁i^-ω₁"]
        GEN --> EO --> CORR
    end

    subgraph expC["Experiment C — γ under a budget"]
        AE["budget/allocation_experiment.py<br/>sweep m₀ × B, paired arms"]
        ALLOC["allocation.py<br/>prop:opt + tuned constant"]
        PA["report/plot_allocation.py"]
        ALLOC --> AE --> PA
    end

    subgraph expP["Experiment P — which observable? (percolation)"]
        CO["estimate/compare_observables.py<br/>R full experiments per arm"]
        P2D["models/percolation2d.py<br/>south vs origin, box vs cylinder<br/>p_c, d=2"]
        PTAU["models/percolation_tau.py<br/>ladder in CLUSTER SIZE s<br/>γ = 1-τ, d = 2·box_exponent"]
        PZD["models/percolation_zd.py<br/>dim is a PARAMETER<br/>cost d = dim; face/face_far/origin/slab(k)"]
        PTZD["models/percolation_tau_zd.py<br/>cluster size s on Z^dim<br/>τ = 1+dim/d_f, exact 5/2 at dim≥6"]
        P2D --> CO
        PTAU --> CO
    end

    subgraph check["calibration/ — are the error bars real?"]
        CC["calibration/check_coverage.py<br/>arms: planted / planting / rate / wilson"]
        COV["coverage.py<br/>coverage_test, t vs normal"]
        WIL["wilson.py<br/>eq. 720 bound, γ only"]
        NL["calibration/check_no_leakage.py<br/>plant a truth, see if γ̂ follows"]
        CC --> COV
        CC --> WIL
    end

    subgraph plan["Planning & verification"]
        AT["budget/allocation_table.py<br/>precision vs wall clock"]
        VP["calibration/verify_prediction.py<br/>predicted vs real seconds"]
    end

    ART --> expA & expB & expC & check
    TRUTH -.scores only.-> expB & expC & check

    CM -- "d = 1.007" --> ALLOC
    CM -- d --> AT
    CORR -- "a₁ = -0.275, ω₁ = 0.984" --> ALLOC
    CORR -- a₁, ω₁, cv --> AT
    AE -- measured argmin --> AT
    AT --> VP
    CORR -.error bars under test.-> CC
    WIL -.alternative interval for γ.-> AT

    classDef done fill:#1baf7a22,stroke:#1baf7a,stroke-width:2px
    classDef todo fill:#eb683422,stroke:#eb6834,stroke-width:2px,stroke-dasharray:4 3
    class expA,expB,expC,check done
```

**Reading the diagram.** Solid arrows carry measured constants; dotted arrows are
"is validated by" / "is an alternative to". All four boxes are complete as of
2026-09-04, when Experiment A was closed: $d$ has two independent determinations
that agree — the affine wall-clock fit ($0.9969 \pm 0.0586$ on a pilot ladder) and
each model's declared `cost_hint` (exact for srw) — and `measure_cost.py` and
`pilot.py` score one against the other on every run, so the cross-check A existed
to perform is now standing rather than pending. Its second planned route, the
amortized/batched timing comparison, was dropped: the affine fit already separates
the per-call overhead by fitting it as a parameter.

The dependency that matters most for reorganization: **B and A feed C, and nothing
feeds back.** The ladder is a DAG, so the three experiments could be split into
separate packages without cycles. The only shared state is the measured constants,
which travel as JSON on disk (`omega1.json`, cost-probe metadata), not as imports.

---

## 2. Classification

Tags, as requested, with one addition (`model`) flagged in §5:

| tag | meaning |
|---|---|
| `tool` | generic infrastructure, no statistics of its own |
| `statistical tool` | estimators, inference, calibration |
| `budget tool` | allocation, cost model, budget accounting |
| `plot tool` | produces figures |
| `experiment` | a runnable driver that produces a result someone reads |
| `model` | the simulated object under study *(added — see §5)* |

---

## 3. Modules

### `tools/` — imported, not run directly (one exception: `artifacts.py --migrate`)

| module | L | tags | purpose | depends on |
|---|---|---|---|---|
| `loglog.py` | 253 | `statistical tool` | Four $\hat\gamma$ estimators + the article's closed-form eq. (526) weights. **The canonical weight definition** — `allocation.py` and `wilson.py` import it. | — |
| `correction.py` | 215 | `statistical tool` | Two $\omega_1$ estimators: direct fit of eq. (232), and bias-decay fit. Non-convex in $\omega_1$, hence multi-restart. | — |
| `local_slope.py` | 519 | `statistical tool` | Consecutive-point slopes $s_k$ (eq. 526 at $m=2$) from $R$ replicate means per scale, with se; the local exponent $w_k$ of $\Delta s_k$ (flat under Prop. 820's power law, drifting to 0 under $c/\ln i$); the (P) power and (L) log fits compared by $\chi^2$, $p$ only; the exact mean/cv merge a top-up needs. No I/O. | — |
| `loglog_log.py` | 150 | `statistical tool` | The loglog-log plot (user, 2026-10-16): $\omega_1$ as minus the slope of $\ln\lvert\gamma_k-\hat\gamma\rvert$ against $\ln k$, GLS on the exact delta-method covariance (shared $\hat\gamma$, shared scales); points resolved at 3 sd with the majority sign. $\hat\gamma$ external (independent draw) or linear in the same means. No I/O. | — |
| `allocation.py` | 475 | `budget tool` | `prop:opt` (eq. 945–946), `lem:budget` costs, and the **tuned constant** $\kappa$ that the rate theorem drops. Also `snr`/`neyman` per-scale rules. | `loglog` |
| `cost_model.py` | 287 | `budget tool`, `statistical tool` | Cost exponent $d$: pure power law and the affine $a + b\,i^d$ that fixed the small-scale regime. Timing aggregators + median CI, and the declared-vs-measured cross-check. The probes: one sample per call for most models, `probe_batched` (the slope in $n$) for a `batched_cost` model, walked on to a full device for a `latency_bound` one. | `loglog` |
| `wilson.py` | 321 | `statistical tool` | Article `eq:wilson`'s three-term bound (2026-11-04 revision), **for $\gamma$ only**. `moment_bounds` reads its constants off real samples. `sigma_se_ols`: the finite-m standard error on any grid of scales. | `loglog` |
| `lmin_rule.py` | 91 | `statistical tool` | The published FSS papers' $L_{\min}$ rule (smallest acceptable, stable $\chi^2$), applied to the straight log-log line; thresholds set by the user, 2026-10-26. No I/O. | — |
| `coverage.py` | 356 | `statistical tool` | Calibration harness: do our stated error bars cover? `coverage_test`, `coverage_multi`, `rescore`, `combine_se`, Welch–Satterthwaite dof. | — |
| `artifacts.py` | 314 | `tool` | The naming registry: what every file on disk is called, in (recipes, by `kind`) and out (run artifacts, by content). Provenance is stamped inside each file, not in its name. | — |
| `rng.py` | 89 | `tool` | Seeding + `seed_record`. Exists to close one trap: a spawned child carries its **parent's** entropy, so passing it as an int collapses every replicate onto one stream. | — |
| `persistence.py` | 153 | `tool` | Run directories, `samples.npz` vs chunked `samples/`, metadata sidecars, content hashing. | — |
| `models.py` | 368 | `tool` | `ModelSpec` registry. Pure importer — simulation lives in `models/`. `batched_cost` marks the `*_gpu` models, which are timed by the slope in $n$; `latency_bound` marks one whose sample is a serial chain (`rwre_gpu`, `rwre_gpu_lazy`). | `srw`, `rwre`, `erw`, `synthetic`, `percolation2d`, `percolation_tau`, `percolation_zd`, `percolation_tau_zd` |
| `loglog_plot.py` | 185 | `plot tool` | Generic log-log chart + the four-estimator comparison chart. | — |

### `src/` — the scripts a human runs

Split into four layers on 2026-08-25 (see §5.3); the two self-checks moved out to
`calibration/` the same day (§5.2's neighbourhood).

| module | L | tags | purpose | depends on |
|---|---|---|---|---|
| `generate/generate.py` | 357 | `experiment`, `tool` | Draw samples per a recipe. Allocation rules (`snr`/`neyman`), chunked output for large $n$. | `allocation`, `models`, `persistence` |
| `generate/generate_shared.py` | 172 | `experiment`, `tool` | The cheap counterpart: draws the WHOLE ladder from one set of realizations, for models declaring a `shared_sampler`. Rungs are correlated by construction — every run is stamped `shared_lattice` so it cannot be mistaken for an independent one. | `models`, `persistence`, `artifacts` |
| `estimate/measure_cost.py` | 214 | `experiment`, `budget tool` | **Experiment A**: time `simulate()` per scale, fit $d$, and score it against the model's declared `cost_hint`. A `batched_cost` model is timed per sample inside a large call (`probe_batched`). | `cost_model`, `loglog`, `models`, `persistence` |
| `estimate/estimate_omega1.py` | 198 | `experiment`, `statistical tool` | **Experiment B**: $\omega_1$, $a_1$, $\gamma$, $a_0$ from one run. | `correction`, `loglog`, `persistence` |
| `estimate/omega_loglog.py` | 130 | `statistical tool` | $\omega_1$ from the loglog-log plot of a finished study: pilot $\gamma_k$ against the final's `answer.json` $\hat\gamma$. `omega_loglog.json` + `.png` (log-log and loglog-log panels). Pilot-only studies: exp 19's `omega_loglog_top.py`. | `loglog_log`, `artifacts` |
| `estimate/omega_windows.py` | 158 | `statistical tool` | $\omega_1$ window by window from `local_slope.json`: $w_k$ (4 points) beside a weighted LS fit of $a + bk + c\rho^{-\omega k}$ on each run of `--width` (default 5) points, with 68% profile intervals, $\gamma = b/\log\rho$ and $a_1$. Points weighted by their CLT se. Draws `omega_aic.json`'s best range over the windows when present. Draws nothing. Run by `study/local_slope.py` on every completed run. `omega_windows.json` + `.png`. | `local_slope`, `artifacts` |
| `estimate/omega_aic.py` | 202 | `statistical tool` | The AIC fit, model-agnostic: `omega_ranges` on a study's `local_slope.json` points (CLT se); best closed $(i_{\min}, i_{\max})$, $\hat\omega$ and $\hat\gamma$ each $\pm$ stat $\pm$ range systematic. `--all` for every study under a data root. Run by `study/local_slope.py` on every completed run. `omega_aic.json` + `omega_aic_fit.png`. | `local_slope`, `artifacts` |
| `estimate/compare_observables.py` | 265 | `experiment`, `statistical tool` | Two observables of the same $\gamma$, one budget: $R$ independent full experiments per arm, scored by bias/sd/RMSE against a reporting-only `--truth`. Written for percolation's side-vs-origin question. | `generate`, `loglog`, `models`, `rng`, `artifacts` |
| `budget/allocation_experiment.py` | 348 | `experiment`, `budget tool` | **Experiment C**: sweep $m_0\times B$; paired `prop:opt` / tuned arms. | `allocation`, `loglog`, `models`, `persistence` |
| `budget/protocol_arm.py` | 199 | `experiment`, `budget tool` | **Arm B** of `plans/literature_fss_protocols.md`: a published allocation (sizes and sample counts, literally) drawn with `generate()`, $\hat\gamma$ by the log-log OLS over all sizes and over the $\chi^2$-chosen window, finite-m se, $\pm1.96$ se coverage against a reporting-only truth; also Avena & Thomann's single-point $\log\bar Y_n/\log n$ on the same draws (no error bar). | `lmin_rule`, `loglog`, `wilson`, `generate`, `rng`, `artifacts` |
| `budget/allocation_table.py` | 630 | `budget tool`, `statistical tool` | Planning: precision vs wall clock. Discovers run groups, pools replicates, reports provenance. **Largest module — see §5.** | `allocation`, `correction`, `persistence` |
| `report/plot_allocation.py` | 326 | `plot tool` | Experiment C's two panels: $m_0$ tradeoff, and measured vs predicted decay rate. | `allocation_experiment`, `allocation_table`, `coverage` |
| `report/plot_loglog.py` | 162 | `plot tool` | Raw data + estimator comparison for any run. | `loglog`, `loglog_plot`, `models`, `persistence` |
| `report/plot_cost.py` | 88 | `plot tool` | Cost-probe timings. | `loglog_plot` |
| `report/plot_aic_sweep.py` | 115 | `plot tool` | The AIC fit's $\hat\omega$, $\hat\gamma$ against one swept model parameter over a glob of studies; no truth drawn. `omega_aic_sweep.json` + `.png`. | `artifacts` |
| `study/refit_cost.py` | 200 | `experiment` | Step 2b: when the plan's window ends above the pilot's scales, times a short run (1% of the planned draws) at each window scale, re-fits eq. (cost) $t(i)=\kappa_0+\kappa_1 i^d$, replaces `d` in `constants.json` and writes the window's throughput to `cost_refit.json`, which `plan.py` prefers. `autopilot.py` runs it and re-plans by default (`--no-refit-cost`). | `cost_model`, `constants`, `artifacts`, `models`, `rng` |
| `study/local_slope.py` | 460 | `experiment`, `statistical tool` | Below a finished study: brings every stored replicate mean to the final's $n$ (reuse / top-up / drop+redraw), draws the gap scales, then $s_k$, $w_k$ and the two fits, `local_slope.json` + `.png`, then runs `estimate/omega_aic.py` and `estimate/omega_windows.py`. `--truth` is reporting only. | `local_slope`, `generate`, `rng`, `summary`, `artifacts`, `constants` |

### `calibration/` — checks on our own machinery, not on a model

| module | L | tags | purpose | depends on |
|---|---|---|---|---|
| `check_coverage.py` | 461 | `experiment`, `statistical tool` | **Checkpoint 0.4**: four arms — `planted`, `planting`, `rate`, `wilson`. Holds srw's exact moments as *scoring* truth. | `coverage`, `wilson`, `correction`, `allocation`, `generate` |
| `verify_prediction.py` | 190 | `experiment`, `budget tool` | Runs tuned ladders for real; predicted vs measured seconds and RMSE. | `allocation`, `allocation_table`, `generate` |
| `check_no_leakage.py` | 715 | `experiment`, `tool` | The falsification test: plants $\gamma,a_0,a_1,\omega_1,d$ from a seeded generator that appears in no recipe or default, runs the real pipeline, and regresses recovered on planted. A hardcoded constant gives slope 0. Four arms (`gamma`, `correction`, `cost`, `srw`), and `--inject-leak` puts the old `FALLBACK_OMEGA1` back to prove the check can fail. | `pilot`, `correction`, `loglog`, `cost_model`, `synthetic`, `srw` |
| `exercise_all.py` | 2596 | `experiment`, `tool` | The audit: every public function and every CLI flag called once, in dependency order, reporting PASS/FAIL/NOTE. Asks whether each call behaves as *documented* — error branches and flag combinations included — where `tools/tests/` asserts closed forms. Also a static pass: unused imports, uncalled public functions, and the PLAN.md layering rule checked rather than assumed. | everything |

### `models/` — the simulated objects

| module | L | tags | purpose |
|---|---|---|---|
| `srw.py` | 143 | `model` | $\lvert S_k\rvert$ for a $\pm1$ random walk. Deliberately $\Theta(k)$: integer-style stepping, **not** `binomial`, so it stays a percolation stand-in with real cost. |
| `rwre.py` | 246 | `model` | $\lvert X_k\rvert$ for a walker whose drift depends on whether it stands on a particle or a hole of a 1-D SSEP. Stirring environment (product Bernoulli exactly invariant), periodic $\sqrt k$ window, so $\mathrm{cost}(i)=i\,W(i)$ and $d=3/2$ exactly (`window_exponent` sets $k^{3/4}$; `window_slope`/`window_offset` a linear $W=ak+b$). At $p=1/2$ it **is** `srw`. The first model here whose $\gamma$ nobody knows. |
| `erw.py` | 208 | `model` | $\lvert S_k\rvert$ for the elephant random walk (Bercu 2018): each step copies (w.p. `p`) or flips a uniformly chosen past step, first step fair. The literal rule, drawn up front as a random recursive tree and resolved by pointer doubling; bit-identical under any row blocking. $\mathrm{cost}(i)=i$, $d=1$ up to $\log\log i$. $\gamma=1/2$ below $p=3/4$, $2p-1$ above, a log at $3/4$ — known, and kept out of the code path. At $p=1/2$ it **is** `srw`. |
| `erw_gpu.py` | 180 | `model` | `erw` on a CUDA GPU: the same tree sampler, `_resolve` ported one to one to CuPy (float64 uniforms, int32 ancestors), cuRAND seeded by one integer from the driver's rng. `cost_hint` and `_check` imported from `erw`. Equal to `erw` in distribution, not bit for bit; the block size is a fixed function of $k$. ~0.5–0.6 ns/step, 50–70× the CPU model. |
| `erw_urn_gpu.py` | 205 | `model` | `erw` as an urn on a CUDA GPU: one thread per sample keeps $(m, U_m)$ and draws each step as eq. (2.2)'s two coins (a $+1$ w.p. $U_m/m$, reversed w.p. $1-p$), in integers, one `RawKernel` launch. Philox seeded by one integer from the driver's rng, subsequence per sample. `cost_hint` and `_check` imported from `erw`; `resident_threads()` is the $n$ that fills the device. Equal to `erw` in distribution. 2.35 ps/step, ~240× `erw_gpu`. `latency_bound`. |
| `rwre_gpu.py` | 225 | `model` | `rwre` on a CUDA GPU: one `RawKernel` launch per call, one CUDA block per sample with its window in shared memory, `rwre`'s step order and per-sample parity. Philox seeded by one integer from the driver's rng, subsequence per (sample, thread), so a sample's draw does not depend on chunking. `cost_hint`, `_check`, `window_width` imported from `rwre`; `max_steps` is the shared-memory ceiling on $k$. Equal to `rwre` in distribution. Device cost $k\,(a+bW)$, so the clock's $d$ is 1.28 at $k=1024$ and reaches 3/2 only asymptotically. 4,600–10,800× the CPU model. `latency_bound`. |
| `rwre_gpu_lazy.py` | 584 | `model` | `rwre` on $\mathbb Z$ with a lazily revealed environment (plans/rwre_gpu_lazy.md), phases A and B: `layout` byte (reference, any `swap_prob`) or bit (default, two bit-planes, masked-XOR sweep, `swap_prob` $=1/2$), bit-identical; one warp per sample, a deque of $\{U,0,1\}$ cells in shared memory with both ends $U$, skip-read. Philox4x32-10 keyed by what each draw is for, so the output does not depend on launch chunk, `growth`, `cap` or `layout`. Exact: equal to `rwre` in distribution with no window. `MODELS["rwre_gpu_lazy"]`, no `cost_hint` (the clock fits $d$), `batched_cost`, `latency_bound`. See `experiments/18_rwre_gpu_lazy/README.md`. |
| `template.py` | 53 | `model` | The model to copy when adding one (`TUTORIAL.md`): $Y_i=\sqrt{E_1+\dots+E_i}$, $E_j$ i.i.d. Exponential(1), so $\gamma=1/2$, $\omega_1=1$, $a_1=-1/8$, $d=1$. No `target_fn`. |
| `synthetic.py` | 136 | `model` | Planted eq. (232) generator with arbitrary $(a_j,\omega_j)$ and pluggable noise. The only model with a `target_fn`. |
| `percolation2d.py` | 390 | `model` | Critical site percolation, $Y_i$ = sites connected to the south side of an $i\times i$ box. Switches: `anchor` (south/origin), `geometry` (box/cylinder). $\gamma=d_f$, $d=2$. |
| `percolation_zd.py` | 700 | `model` | `percolation2d.py` with the **spatial dimension as a parameter** — bit-identical to it at `dim=2`, and $\mathrm{cost}(i)=i^{\texttt{dim}}$, so the article's $d$ *is* the dimension. Anchors: `face` (ground rule 7, measures $\max(d_f,\texttt{dim}-1)$), `face_far` (measures $d_f$ in every dimension), `origin` (measures $\gamma/\nu$, **not** $d_f$), `slab` with `anchor_dim` $=k$ (the seed set's dimension as a knob; the plateau in $k$ is $d_f$). Geometries: box/cylinder/torus. `crossing_fraction` guards the per-dimension $p_c$ table. |
| `percolation_tau_leath.py` | 276 | `model` | Leath growth from the open origin on $\mathbb Z^{\texttt{dim}}$ at the tabulated $p_c$ (Mertens & Moore 2018, Sec. V): $Y_s$ = fraction of $K=\lceil c\,s^{\kappa}\rceil$ fresh clusters reaching $s$ sites, $\mathbb E Y_s = Q(s)\sim s^{2-\tau}$, so $\gamma = 2-\tau$. Lazy splitmix64 lattice as `percolation_susceptibility_explore.py`. Default $\kappa=0$ breaks Assumption sigma_converges on purpose ($\sigma_s^2\sim s^{\tau-2}$). No `cost_hint` ($\sim s^{3-\tau}$ holds the answer). |
| `percolation_tau_zd.py` | 640 | `model` | `percolation_tau.py` the same way. $\tau = 1+\texttt{dim}/d_f$, **exactly $5/2$ for $\texttt{dim}\ge6$** — the first real process here with a rational target. `box_exponent` defaults to $1/d_f$, not $1/\texttt{dim}$: the 2-D default's cutoff drift is $0.052$ there and $0.333$ at $\texttt{dim}=6$. |
| `percolation_tau.py` | 497 | `model` | The cluster-number density at $p_c$ — **the ladder variable is a cluster size $s$, not a box side**, and $\gamma = 1-\tau$. Each rung gets its own $L(s)=\lceil f s^{b}\rceil$ torus, which is what replaces "discard the top of the $s$-range". Switches: `observable` (bin/tail), `geometry` (torus/box). |
| `percolation_susceptibility_L_gpu.py` | 217 | `model` | The off-critical susceptibility (GPU only) with the **ladder variable the box side $L$**, $p(L)=p_c-\varepsilon_0/x(L)$, $x(L)=(L/c)^{1/\nu_{\text{box}}}$. On $L=2^k$ nothing is rounded and $L/x^{\nu_{\text{box}}}=c$ on every rung, which the $x$-ladder's $\lceil c\,x^{\nu_{\text{box}}}\rceil$ broke (the d = 4 $\omega_1$ zig-zag). $\mathrm{cost}(L)=L^{\texttt{dim}}$ exactly, so $d=\texttt{dim}$. The exponent it yields is $\gamma_L=\gamma_{\text{susc}}/\nu_{\text{box}}$; the tools never learn $\nu_{\text{box}}$. Shares `percolation_susceptibility_gpu`'s draw (`_susceptibility_gpu_at`). |
| `percolation_susceptibility_layers.py` | 268 | `model` | The explore model's $S(p)$ from the origin (same splitmix64 lattice and seed draw, so the same $Y$ sample by sample), grown breadth first by chemical layer. Once the table holds `max_live` sites (default $2^{20}$) it is rebuilt keeping layers $\ge \ell-1$ only (exact: neighbours' chemical distances differ by $\le 1$); a rebuild that frees nothing raises MemoryError. Memory ~ three layers, not $|C|$. `explore_layers` also returns per-call sums of $N_\ell$, $N_\ell^2$ (the layer profile) and per-sample depth. No `cost_hint`. Experiment 58. |
| `percolation_susceptibility_layers_gpu.py` | 395 | `model` | The layers model with each cluster grown on a CUDA GPU: one cooperative launch runs many chemical layers with a `grid.sync()` between them (one thread per site and direction; `atomicCAS` on the hash slot decides which thread claims a newly found site, so no frontier colouring). Same $|C|$, depth and $N_\ell$ as the CPU model, seed by seed. The kernel stops before a layer whose worst case $(2d-1)N_\ell$ could overfill the table or buffer; the host then drops old layers / grows and relaunches. Samples run one after another: ~5.8 µs a layer + 0.7 ns a site + ~0.12 ms a sample, faster than one CPU thread above $|C|\approx1.6\cdot10^4$. Experiment 59. |
| `percolation_susceptibility_hybrid.py` | 234 | `model` | The layers models' $S(p)$ split by size: every sample starts on a CPU thread (numba, per-thread table cleared not reallocated); one that would pass `cut` sites is handed to the GPU, which regrows it from its seed with `percolation_susceptibility_layers_gpu.grow_cluster` (the lattice is a function of the seed, so a hand-off moves one integer, no cluster state). CPU chunks and the GPU queue overlap (nogil batch + a GPU thread). Same $Y$ as the CPU model, seed by seed. Experiment 60. |

---

## 4. Function index

<details>
<summary><b>tools/</b> — the public surface worth naming (67 module-level functions in all)</summary>

| function | module | what it is |
|---|---|---|
| `ols_slope` | loglog | OLS fit, returns (slope, intercept) |
| `gamma_all_points` | loglog | $\hat\gamma$ from every scale |
| `gamma_two_point` | loglog | $\hat\gamma$ from adjacent pairs |
| `gamma_drop_leading` | loglog | $\hat\gamma$ dropping the smallest scales |
| `closed_form_weights` | loglog | **eq. (526)** — the one definition |
| `gamma_closed_form` | loglog | eq. (523–526); validates the consecutive grid |
| `gamma_mle` | loglog | Gaussian MLE, with `trustworthy` diagnostics |
| `compare_methods` | loglog | all four, bundled |
| `fit_correction` | correction | eq. (232) fit → $(a_0,\gamma,a_1,\omega_1)$ |
| `fit_correction_pinned` | correction | the same fit with $\gamma$ pinned to the long run's $\hat\gamma$, with $\chi^2$ p-value; since 2026-11-07 only `answer.json`'s `pilot_refit_all_scales`, for comparison |
| `omega1_from_bias_decay` | correction | $\omega_1$ from how $\hat\gamma_i$ drifts |
| `local_slopes` | local_slope | $s_k$, $\Delta s_k$, $w_k$ with Jacobian-propagated se and resolved flags |
| `fit_power`, `fit_log` | local_slope | (P) $\gamma + c\,i^{-\omega}$ and (L) $\gamma + c/\ln i$ on $s_k$, with $\chi^2$, dof, $p$ |
| `omega_windows` | local_slope | $a + bk + c\rho^{-\omega k}$ by weighted LS on each run of `width` consecutive log-log points; $\omega$ profiled, 68% interval at $\chi^2_{\min}+1$ |
| `clt_se_log` | local_slope | se of mean $\log\overline Y$ per scale from each replicate's own cv and $n$: $\sqrt{\sum_r \mathrm{cv}_r^2/n_r}/R$ |
| `omega_ranges` | local_slope | $a + bk + c\rho^{-\omega k}$ on every run of $\ge 6$ points (any increasing scales); range scored by AIC with data cuts (Jay & Neil 2021); best closed $(i_{\min}, i_{\max}, \hat\omega)$ (none if no fit closes), stat and range-systematic errors. Without `gamma_pin`, on pilot + long run (`report.joint_refit`, since 2026-11-11): the $\omega_1, a_1$ of $B_{fs}$. `gamma_pin` ties $\gamma$ to $\hat\gamma$: `report.pinned_refit`, kept in `answer.json` for comparison only |
| `merge_means` | local_slope | exact $(n, \bar Y, \mathrm{cv})$ of two independent samples' union |
| `total_cost` | allocation | `lem:budget` geometric sum |
| `feasible` | allocation | $\theta_1+d\theta_2=1$ self-check |
| `optimal_allocation` | allocation | **eq. (945–946)**, as written |
| `allocation_constants` | allocation | $C_b$, $C_s$, $G$, $\kappa$, offset |
| `tuned_allocation` | allocation | eq. (946) + restored constant; optional `m0_max` ceiling (a ladder that cannot climb as far as the budget would like) |
| `predict_error` | allocation | bias/sd/RMSE for a given ladder |
| `ladder` | allocation | **def:alloc**'s scale set; rejects rounding collisions |
| `max_m0_for_scale` | allocation | `ladder` inverted: the largest $m_0$ whose ladder ends at or below a ceiling; the `m0_max` of `tuned_allocation` |
| `n_for_budget` | allocation | largest uniform $n$ within $B$ |
| `rate_exponent`, `rate_exponent_se` | allocation | eq. (941)/(966) decay slope + its own error |
| `snr_allocation` | allocation | $n_i\propto i^{2\omega_1}$ — right for $\omega_1$ |
| `neyman_allocation` | allocation | $n_i\propto i^{-d/2}$ — kept as the documented *wrong* answer |
| `estimate_cost_exponent` | cost_model | pure power-law $d$ |
| `estimate_cost_affine` | cost_model | $a+b\,i^d$ — the fit that rescued small scales |
| `estimate_cost_affine_at_d` | cost_model | $a+b\,i^d$ at a given $d$, fitting only $a$, $b$ (`plan.py --d`) |
| `aggregate` | cost_model | min/median/mean/q95/iqmean |
| `median_ci` | cost_model | order-statistic CI |
| `sigma_se` | wilson | eq. (720) 4th term |
| `sigma_se_per_scale` | wilson | non-uniform $n$ (**not** in the article) |
| `sigma_se_ols` | wilson | non-uniform $n$ on any grid of scales (**not** in the article); equals `sigma_se_per_scale` on a $\rho^k$ grid |
| `line_chi2`, `acceptable`, `scan`, `select_lmin` | lmin_rule | $\chi^2$ of the weighted log-log line; the $L_{\min}$ rule |
| `finite_size_bias` | wilson | $\mathcal B_{\rm fs}$ |
| `good_event_bias` | wilson | $\mathcal B_{\rm good}$ |
| `moment_bounds` | wilson | $\sigma_\infty^2,\sigma^2_{\max}$ from samples |
| `wilson_interval` | wilson | the assembled bound + `complete` flag |
| `format_interval` | wilson | breakdown, incompleteness first |
| `wilson_score_interval` | coverage | **binomial** score CI — unrelated to eq. (720) |
| `interval` | coverage | est ± q·se, normal or $t_{\rm dof}$ |
| `coverage_test` | coverage | replay N times, count hits |
| `coverage_multi` | coverage | many quantities, one pass |
| `rescore` | coverage | re-ask at another level, free |
| `combine_se` | coverage | quadrature + Welch–Satterthwaite |
| `consistency_threshold` | coverage | the honest \|z\| cut-off |
| `se_ratio`, `format_result` | coverage | diagnostics |
| `declared_exponent` | cost_model | $d$ from a model's own `cost_hint` — exact, not fitted |
| `probe_batched` | cost_model | cost of ONE more sample, $(t(4n)-t(n))/3n$, for a `batched_cost` (GPU) model; with `latency_bound`, $n$ first doubles until $t(4n)\ge3.5\,t(n)$ (`_saturate`) |
| `compare_cost_models`, `format_cost_comparison` | cost_model | declared vs wall clock, two tolerances |
| `ARTIFACTS`, `artifact_path`, `write_artifact`, `read_artifact` | artifacts | run outputs, named for content |
| `classify`, `migrate`, `find_artifacts` | artifacts | legacy rescue |
| `RECIPES`, `load_recipe`, `recipe_kind`, `recipe_name` | artifacts | inputs, validated by `kind` on load |
| `default_out_dir` | artifacts | the experiment's `data/`, not the recipe's sibling |
| `as_seed_sequence`, `seed_record`, `spawn` | rng | ground rule 2's seeding, round-trippable |
| `normalize_scales_n`, `run_dir`, `save_samples`, `open_scale_writer`, `load_samples`, `load_metadata`, `content_id`, `write_metadata` | persistence | run I/O |
| `ModelSpec`, `get_model` | models | registry |
| `loglog_points`, `loglog_plot`, `estimates_plot` | loglog_plot | charts |

</details>

<details>
<summary><b>src/ + calibration/</b> — the public surface worth naming (37 module-level functions in all)</summary>

| function | module | what it is |
|---|---|---|
| `generate`, `reproduce` | generate | draw / regenerate from a recipe |
| `measure` | measure_cost | time `simulate()` per scale |
| `estimate` | estimate_omega1 | both $\omega_1$ estimates for a run |
| `compare`, `format_report` | compare_observables | $R$ replicates per arm; bias/sd/RMSE head to head |
| `run_cell` | allocation_experiment | one replicate |
| `sweep` | allocation_experiment | the $m_0\times B$ grid, both arms |
| `summarize` | allocation_experiment | per-budget arm scoring |
| `estimate`, `score`, `run` | protocol_arm | one replicate's three estimates (full, window, single-point); bias, RMSE, coverage; the whole arm |
| `exact_mean`, `exact_sd` | check_coverage | srw truth (scoring only) |
| `exact_mean_abs_srw` | check_no_leakage | $\mathbb E\lvert S_k\rvert$ at any $q$ (scoring only) |
| `arm_gamma`, `arm_correction`, `arm_cost`, `arm_srw` | check_no_leakage | one planted grid each |
| `responsiveness`, `judge` | check_no_leakage | does $\hat\theta$ move with $\theta$? |
| `inject_leak`, `parse_leaks` | check_no_leakage | the negative control |
| `make_experiment` | check_coverage | replay Experiment B, both centres |
| `make_wilson_experiment` | check_coverage | eq. (720) coverage arm |
| `make_rate_experiment` | check_coverage | analytic-se arm |
| `check_planting` | check_coverage | KS: is $\overline Y$ really Gaussian? |
| `discover_groups`, `format_groups`, `choose_group`, `find_omega1_runs` | allocation_table | run-group discovery/selection |
| `measured_a1`, `measured_correction`, `measured_cv`, `measured_cost_exponent`, `measured_throughput` | allocation_table | constants, with provenance |
| `predicted_rate`, `budget_for_m0`, `offset_uncertainty` | allocation_table | planning math |
| `build_rows`, `build_budget_rows`, `human_time` | allocation_table | table rendering |
| `run_ladder`, `verify` | verify_prediction | predicted vs real |
| `plot_allocation` | plot_allocation | Experiment C figure |

</details>

---

## 5. Observations for the reorganization

Things the table makes visible, offered as input to a future restructuring.
**Items 3 and part of 6 have since been acted on** (2026-08-25) and are kept here
with their outcome, rather than deleted, so the reasoning stays readable.

1. **`src/budget/allocation_table.py` is 630 lines and does three jobs**: discovering
   run groups on disk, extracting measured constants with provenance, and
   rendering tables. *Partly addressed* (2026-08-25): `ladder`, `n_for_budget` and
   `rate_exponent(_se)` moved from `allocation_experiment` into `tools/allocation.py`,
   which removed `check_coverage`'s reach into `src/budget` entirely. What remains is
   the constant-extraction half of `allocation_table` itself, which
   `plot_allocation.py` and `verify_prediction.py` still import; splitting it into
   `tools/measured.py` would finish the job.

2. **`calibration/check_coverage.py` holds srw's exact moments.** Deliberate — truth must
   never reach an estimator — but it means a *driver* owns model knowledge. If
   Phase 2 adds RWRE, this file will grow a second model's truth. A
   `models/<name>_truth.py` convention, imported only by drivers, would scale
   better while keeping the separation.

3. ~~**The `tool` / `experiment` split is clean, but `src/` mixes two kinds of
   script**: generators of data and readers of it. A `src/run/` vs `src/report/`
   split would make the DAG in §1 visible in the filesystem.~~ **Done**, with four
   layers rather than two — `generate/`, `estimate/`, `budget/`, `report/` — named
   for the question each answers rather than for read/write. Note this did *not*
   fix item 1: `allocation_table.py` is still imported by three siblings, now
   across layer boundaries, which is if anything more visible.

4. **`models/` needed a sixth tag.** Your five don't cover a simulated object;
   `tool` would be misleading since these *are* the thing under study. I used
   `model` — say if you'd rather fold it into `tool`.

5. **Two names collide meaningfully**: `wilson.py`'s eq. (720) interval and
   `coverage.py`'s `wilson_score_interval` (binomial). Both docstrings warn, but
   a rename (`score_interval`?) would remove the trap.

6. ~~**Experiment A is the only dashed box.** Either run it as the cross-check
   `plans/three_experiment_ladder.md` §2 describes, or close the item explicitly
   — right now `measure_cost.py` is doing A's job without A's name.~~ **Closed
   explicitly** (user, 2026-09-04), which was the second of the two options.
   `measure_cost.py` and `src/study/pilot.py` both score the measured $d$ against
   the model's declared `cost_hint` on every run, so A's cross-check is standing
   rather than pending; the amortized/batched comparison is dropped because the
   affine fit already separates the overhead it was meant to expose. See TODO.md
   for the full statement.
