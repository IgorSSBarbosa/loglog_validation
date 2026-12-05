# TODO

Checked items are struck through. One checkpoint at a time; each is "done" only when
its numeric acceptance criterion (see PLAN.md) passes, not when it runs without error.

## Setup
- [x] ~~Read article theorems relevant to simulation (Sections 2-4, Appendix technical
      proofs, notation summary)~~
- [x] ~~Survey `presentation18-05-2026/` for reusable lessons; identify the pool-reuse
      bug (`analysis/*.py` slicing a shared `V_pool` across regimes/budgets)~~
- [x] ~~Survey `loglog_experiments/` (prior attempt); decide fresh restart, no code
      ported~~
- [x] ~~Write `PLAN.md`~~
- [x] ~~Pin `requirements.txt` (numpy, scipy for stats/bootstrap, matplotlib, pytest)~~
- [x] ~~`git init`, first commit of scaffolding~~

## Phase 0 — Synthetic (see PLAN.md for full checkpoint table)
- [x] ~~Planted generator (`generator.py`): pluggable noise family, arbitrary-length
      $(a_j,\omega_j)$ corrections, CLI (`-meta config.json`) + programmatic
      (`generate(out_dir=...)`) entry points, JSON reproducibility~~
- [x] ~~Persist actual samples (`.npz`, not just metadata); stop rewriting the input
      recipe -- output (data + metadata, same stem) goes to `data/` instead.
      `load_samples()` reads persisted data directly; `reproduce()` regenerates from
      the recipe as a separate correctness check~~
- [x] ~~`plot_loglog.py` takes a data path (`-data`, the `.npz`) instead of a JSON --
      one recipe can produce many runs, so a JSON was ambiguous about which data was
      meant; metadata for the reference-curve overlay is now optional (`load_metadata`
      returns None rather than erroring if missing), never required just to plot~~
- [x] ~~`tools/loglog_plot.py`: generic log-log plot of $\overline Y_i$ vs $i$ (any
      experiment's `{scale: samples}`), $\pm 1$ SE bars, optional known-$\mathbb{E} Y_i$
      overlay; `experiments/00_synthetic/plot_loglog.py` wires it to `generator.py`~~
- [x] ~~`tools/loglog.py`: three $\hat\gamma$ estimators (`gamma_all_points`,
      `gamma_two_point`, `gamma_drop_leading`) as the general OLS slope of
      $\log\overline Y_i$ vs $\log i$; `compare_methods` bundles them.
      `plot_loglog.py` writes `data/<stem>_results.json`. Verified: exact recovery
      on a noiseless planted power law, unsorted-input handling~~
- [x] ~~4th estimator, `gamma_mle`: MLE under $\overline Y_k\sim\mathcal N(\mu_k,
      \sigma^2\mu_k^2/n_k)$ (not the Hill estimator originally requested — see
      below). Full derivation + second-order/concavity analysis in
      `derivations/mle_gamma_estimator.tex`; direct joint optimization over
      $(\gamma,\log a_0,\log\sigma^2)$, with `converged`/`region_ok`/`hessian_pd`/
      `trustworthy` diagnostics that must be checked before trusting `gamma_hat`.
      Verified: 200-replicate Monte Carlo matches the derivation's numbers exactly
      (5/200 not-trustworthy, always via optimizer non-convergence rather than a
      bad estimate); `compare_methods`/`loglog_points` updated to thread `n`
      through~~
- [x] ~~`tools/loglog_plot.py`'s `estimates_plot`: visualizes `compare_methods`'
      four estimators (dataviz-skill palette; two_point/drop_leading vs smallest
      scale in window, all_points/mle as reference lines, mle styled by its
      `trustworthy` status color rather than a 4th hue); `plot_loglog.py` writes
      `images/<stem>_estimates.png`. Verified against both a 3-scale and a dense
      10-scale synthetic run, and the untrustworthy-MLE styling path~~
- [x] ~~`generator.py`: record per-scale wall-clock draw time (`timing_seconds` in
      the output metadata JSON -- raw material for a future meta-log-log plot of
      cost(i) vs i, to estimate the article's cost-model exponent d) and an
      opt-in `progress` flag (stderr, one line per scale; off by default so
      library/Monte-Carlo callers aren't spammed, on for the CLI, which also
      gains an `elapsed_ms` column in its summary table)~~
- [ ] Decide how checkpoint acceptance criteria actually get verified going forward
      (the first attempt, a standalone `run_checkpoint_0_1.py` script, was removed —
      unclear value, not the right shape; alternative not yet agreed)
- [ ] 0.1 fidelity check — reopen once verification approach is settled
- [x] ~~0.2 the article's exact closed-form $w_{k,m}$ weighted estimator (eq. 523-526)
      + algebraic-identity unit tests (eq. 542) — `tools/loglog.py`'s general OLS form
      is mathematically equivalent on a consecutive grid but the closed form itself
      isn't implemented/tested yet~~ — `closed_form_weights`/`gamma_closed_form` added
      to `tools/loglog.py`; `tools/tests/test_loglog.py` (first test file in the repo)
      checks all five weight identities (a)-(e) of Lemma "Elementary identities" for a
      spread of $(m,m_0)$, exact noiseless recovery, agreement with `gamma_all_points`
      on a consecutive grid, and rejection of a non-consecutive one. Verified via
      `python3 -m pytest tools/tests/`, all passing
- [ ] Classical Hill estimator (tail-index from one heavy-tailed sample) -- the
      thing originally requested under this name turned out to target a different
      problem than ours; resolved instead via the MLE above. True Hill estimator
      still not implemented/discussed further
- [ ] 0.3 CLT empirical check (fresh replicates only, per `tools/rng.py`)
- [x] ~~0.4 coverage calibration of the $\omega_1$/$a_1$/$\gamma$ error bars (done
      2026-08-22). **FOUND A REAL DEFECT**: every "95%" interval this repo had
      published was an 88% interval. `calibration/check_coverage.py` replays Experiment B's
      exact configuration (scales $8..256$, the real per-scale $n$, $R=5$) 2000 times
      against srw's known truth and counts interval hits; all six quantity/centre
      combinations came in at $0.877$--$0.891$ against a nominal $0.95$, and all six
      are calibrated ($0.946$--$0.955$) once the quantile is $t(R-1)=2.776$ instead of
      the normal's $1.960$. The cause is *only* the quantile: `se_ratio` (stated se
      over the estimates' actual scatter) is $0.94$--$1.03$, so the bar is the right
      size -- an sd from 5 points is noisy and downward-biased ($c_4(5)=0.940$) and
      $t(4)$ is exactly that correction. New `tools/coverage.py` (`coverage_test`,
      `coverage_multi` for scoring many quantities from one pass, `rescore` for
      re-asking at another level without re-running, `interval`,
      `wilson_score_interval`, `se_ratio`, `combine_se`, `consistency_threshold`).
      Three side findings: (a) the pooling-vs-averaging decision is confirmed at 2000
      trials -- $\hat a_1$ bias $-0.0155$ mean-of-fits vs $-0.0019$ pooled, 8x smaller;
      (b) the "mismatched pair" worry (centre from the pooled refit, width from the
      unpooled spread) is backwards -- pooling shrinks the centre's scatter, moving it
      *closer* to the stated se, `se_ratio` $0.870\to0.974$; (c) calibration is
      $n$-dependent and does not transfer -- below $n$-scale $\approx0.1$ the estimator
      itself fails ($(a_1,\omega_1)$ unidentified, $\hat a_1\approx-2\times10^{10}$ at
      $0.003$), so coverage must be re-checked before trusting an error bar at a
      smaller budget. The full-pipeline srw arm was dropped as unaffordable in the
      regime that works ($\approx160$ s/trial); the Gaussian planting is instead
      validated directly by `--arm planting` (one-sample KS of real srw
      $\overline Y_i$ against the planted normal, run at deliberately small $n$ since
      normality of a sample mean only improves with $n$ -- all six scales pass,
      observed sd within 2% of exact). Fix applied where an se becomes a *decision*:
      `src/report/plot_allocation.py`'s $|z|<2$ rule now uses `combine_se`'s
      Welch--Satterthwaite effective dof and cuts at $t(\mathrm{dof_{eff}})=2.111$;
      both existing verdicts are unchanged. Verified: `tools/tests/test_coverage.py`
      (33 cases -- an exactly-calibrated interval must measure 95%, a halved one and a
      biased one must each be caught and *distinguished*, `coverage_multi` must agree
      with `coverage_test` bit-for-bit on one seed, `rescore` must equal a fresh run at
      the new setting) and `tools/tests/test_check_coverage.py` (14 cases -- exact
      $\mathbb E|S_k|$ against brute-force enumeration, the parity staircase, the
      replay pooling the same way `allocation_table.py` does, the KS test shown to have
      teeth against a one-se shift). Still open from the original 0.4 wording: a
      *bootstrap* (as opposed to replicate-spread) estimator for these constants, and
      $\sigma_\infty^2$~~
- [ ] 0.5 Error-decay law under optimal allocation + Wilson CI coverage
- [x] ~~**No-leakage check** (`calibration/check_no_leakage.py`, done 2026-09-04) --
      the falsification test for the question this repo keeps having to answer: is any
      constant secretly hardcoded? On srw the estimates are *right*, which is exactly
      the problem, since $\gamma=1/2$, $\omega_1=1$, $a_1=-1/4$, $d=1$ are numbers a
      default can sit on (`tools/constants.py` documents the version of that bug this
      project shipped). So it PLANTS truths from a seeded generator that appears in no
      recipe or default, runs the real pipeline, and regresses recovered on planted.
      Two criteria: unbiasedness (within a multiplicity-corrected $t$ threshold, **or**
      to better than 1% of the truth -- `se` is sampling error only and a nonlinear fit
      has a systematic floor below it), and **responsiveness** (slope $=1\pm0.15$,
      $R^2\ge0.9$), which is the one that catches a leak: a hardcoded constant gives a
      flat line, while criterion 1 alone would be *fooled on srw*. Four arms -- `gamma`
      (the article's own eq. 523-526 estimator), `correction` (the real pilot ->
      `fit_correction`), `cost` ($d\in\{0.5,0.75,1,1.5,2\}$ against a new tunable spin
      burn in `models/synthetic.py`, which without it has $d=0$ and cannot exercise the
      cost machinery at all), and `srw` at $q\ne1/2$, scored against the **exact**
      $\mathbb E|S_k|$ so the estimator's own bias is subtracted rather than assumed
      small. **40 cells, all seven parameter checks pass**, slopes $1.000\pm0.015$,
      every $R^2\ge0.996$. And the negative control that makes that mean something:
      `--inject-leak omega1=1.0155` puts the literal old `FALLBACK_OMEGA1` back into
      the real fit and the check catches it -- slope $-0.000$, no se at all, 39-71%
      relative error -- while $\gamma$, $a_0$, $a_1$ stay green, so it *localizes* the
      leak. A failure is diagnosed as `flat` (a leak) or `unidentified at this budget`
      (a budget problem that says nothing either way -- stage 3.0's vacuous-test lesson
      made printable). Side finding, measured and **not** acted on: on a model whose declared cost
      is exact by construction, `_resolve_d` called `MISMATCH` on **13 of 40 probes
      (32%), and 17 of 50 at ten probes per cell** -- every one a false alarm. Cause: the se a single probe states for its
      own $\hat d$ is 2.4-4.4x smaller than the probe-to-probe spread of $\hat d$
      (both sources measure *within*-probe jitter), so `D_MISMATCH_Z = 3` really tests
      at $|z|\approx1.1$. The point estimate is fine -- mean $\hat d$ within 0.004 of
      truth at every exponent. Fix proposed in `plans/saverepo.md` stage 4: take
      `se(d)` from a few repeated probes, ~0.2 s each. The arm re-measures
      `mismatch_rate` on every run, so the fix is checkable.
      Verified: `tools/tests/test_check_no_leakage.py` (28 cases -- a hardcoded
      constant must fail, a hardcoded constant near the truth must still fail
      criterion 2 while passing 1, a constant offset must fail 1 and pass 2, the srw
      reference against the closed form) and `tools/tests/test_synthetic.py` (15 --
      the burn consumes no randomness, realizes its declared exponent, and stays under
      the overhead ceiling)~~

## Shared tools (built alongside Phase 0, as each is first needed)
- [ ] `tools/rng.py` — independent-stream seeding (ground rule 2); not yet needed since
      0.1 only draws one replicate per call — will extract once 0.3 needs many fresh
      independent replicates
- [x] ~~`tools/io.py` — metadata sidecar (seed, config, timing), fixed deterministic paths;
      kept local to `experiments/00_synthetic/generator.py` for now (one consumer so
      far) — extract to `tools/` once a second experiment needs the same pattern~~ —
      extracted as `tools/persistence.py` (not `tools/io.py`: that name would shadow
      the stdlib `io` module once `tools/` is on `sys.path`, breaking anything else
      imported afterward in the same process). `save_samples`/`load_samples`/
      `load_metadata`/`write_metadata`/`content_id`/`normalize_scales_n`, generic over
      any JSON-serializable `params` dict. `generator.py` refactored to import these
      instead of its own local copies (re-exports the names, so `plot_loglog.py`'s
      `from generator import load_metadata, load_samples, ...` needed no changes;
      content-hash payload shape kept byte-identical, so existing hash-named committed
      images stay valid). Second consumer: `experiments/01_srw/generate.py` (new) draws
      $n$ i.i.d. $|S_k|$ samples per scale via `srw()`, same recipe/output shape as
      `generator.py`; its own `experiments/01_srw/plot_loglog.py` (new) reuses
      `tools/loglog_plot.py` directly, deliberately *without* running
      `tools/loglog.py`'s $\hat\gamma$ estimators or a reference-curve overlay (no
      article-sanctioned closed form for SRW yet -- see `experiments/01_srw/README.md`
      "Sample generation" section). Verified: `tools/tests/test_persistence.py` (8
      cases), `experiments/01_srw/test_generate.py` (shape + `reproduce()` exact-match),
      full suite + both experiments' CLIs run end-to-end
- [x] ~~`tools/cost_model.py` — cost-model exponent $d$ estimator (article Assumption
      `cost_is_power_law`, $\mathrm{cost}(i)=i^d$); reuses `tools/loglog.py`'s OLS-slope
      machinery (same log-log-linear form as $\gamma$) behind a name-keyed registry
      (`COST_ESTIMATORS`) so alternative approaches can be added later. Validated two
      ways: `tools/tests/test_cost_model.py` on synthetic noiseless cost curves for a
      spread of $d$, and `experiments/01_srw/` (new `srw.py` + `measure_cost.py` +
      `test_cost_probe.py`) timing a genuinely $\Theta(k)$ simple-random-walk simulator
      -- recovers $\hat d\approx 0.90$--$1.09$ depending on how many small, overhead-
      dominated scales are dropped, comfortably inside the $[0.8,1.2]$ acceptance band
      around the known ground truth $d=1$. This SRW use is separate from -- and does not
      unblock -- Phase 1's still-blocked gamma-estimation ladder (see `experiments/01_srw/README.md`)~~
- [x] ~~`tools/allocation.py` — budget allocation rule + cost accounting (now unblocked
      from a "how do we get $d$" standpoint, but not started)~~ — `optimal_allocation`
      (Proposition `prop:opt`, eq. 945-946) and `total_cost` (Lemma `lem:budget`'s
      closed-form geometric-sum cost). Discretization (the theorem treats $n$, $m_0$ as
      continuous; an experiment needs integers) is not addressed by the article, so this
      was a real design decision, not a formula lookup: flooring both is provably safe
      (`total_cost` increasing in both $\Rightarrow$ cost $\le B$) whenever the continuous
      $n_{\mathrm{exact}}\ge1$; testing that invariant caught a real edge case -- at small
      $B$, $n_{\mathrm{exact}}<1$ and forcing $n=1$ would silently overspend the budget
      (e.g. $B=10$ costing 28). Fixed via an `integer_feasible` diagnostic flag
      (`n`/`m0`/`cost` are `None` when `False`), the same "diagnostic the caller must
      check, not a raise" pattern `gamma_mle`'s `trustworthy` already uses -- the
      continuous quantities ($\theta_1,\theta_2,\kappa$, $n_{\mathrm{exact}}$,
      $m_{0,\mathrm{exact}}$) stay well-defined and returned either way. Verified:
      `tools/tests/test_allocation.py` (15 cases) -- $\theta_1+d\theta_2=1$ exactly at the
      optimum, continuous allocation costs exactly $B$, discretized allocation never
      exceeds $B$ when feasible, the small-$B$ infeasibility case itself, parameter
      validation ($d,\omega_1>0$, $\rho>1$, $m\ge1$, $B\ge1$)
- [x] ~~Consolidate per-experiment scripts (user request, 2026-08-12): each experiment
      had grown its own `generate.py`/`measure_cost.py`/`plot_cost.py`/`plot_loglog.py`
      -- replaced with one shared copy of each in `tools/`, dispatching on a recipe's
      new `"model"` field via a `tools/models.py` registry (`ModelSpec`: `simulate`,
      optional `target_fn`/`true_gamma_key`). Model-specific code moved out of
      `experiments/*/`: `tools/model_synthetic.py` (was `generator.py`'s
      `SyntheticParams`/`NOISE_FAMILIES`/`mean_Y`), `tools/model_srw.py` (was
      `experiments/01_srw/srw.py`). `tools/plot_loglog.py` only runs `loglog.py`'s
      gamma-hat estimators when the dispatched model has a `target_fn` -- currently
      only `"synthetic"` -- preserving the deliberate SRW behavior without a special
      case in the driver. `tools/persistence.py` now nests each run under
      `<out_dir>/<tag>/{samples.npz,metadata.json}` (was flat `<tag>.npz`+`<tag>.json`)
      so `data/` stays navigable with dozens of runs; `write_metadata` also records
      `model`. Default `out_dir` for both `generate.py` and `measure_cost.py` is derived
      from the recipe file's own location (`<meta>.parent/data`), not the (no longer
      experiment-specific) script's location, so each experiment's runs still land
      under that experiment's own `data/`. Also (same request): `tools/tests/` is now
      gitignored -- kept on disk, run locally via `python3 -m pytest`, but not tracked
      in git and therefore absent from a fresh checkout or `EnterWorktree` worktree; all
      test files were consolidated there (`experiments/01_srw/test_*.py` deleted,
      content ported to `tools/tests/test_model_srw.py`/`test_generate.py`/
      `test_measure_cost.py`, plus new `test_models.py`). Verified: full local suite (49
      cases) passing, both experiments' generate/plot/measure_cost/plot_cost CLIs run
      end-to-end producing identical numbers to before the consolidation
- [x] ~~Three-way split, `tools`/`src`/`models` (user request, 2026-08-12): pulled the
      CLI drivers (`generate.py`, `plot_loglog.py`, `measure_cost.py`, `plot_cost.py`)
      out of `tools/` into a new `src/` -- "code called by other code" (`tools/`) vs.
      "code called directly" (`src/`), the user's own framing. Then pulled
      `tools/model_synthetic.py`/`tools/model_srw.py` out into their own new `models/`
      (`models/synthetic.py`/`models/srw.py`), with `tools/models.py` left behind as a
      pure importer/registry. That last move had a real self-collision risk: the new
      top-level package is named `models`, the same name as the file `tools/models.py`
      that needs to import from it -- `from models.srw import ...` from inside
      `tools/models.py` would resolve back to itself (already bound in
      `sys.modules["models"]` by whichever caller reached it via a bare `from models
      import ...`), not the sibling directory. Fixed by never importing the literal
      name `models` from within `tools/models.py`: it adds `models/` itself to
      `sys.path` and imports `srw`/`synthetic` as bare top-level names instead. Also
      caught and fixed a real pre-existing bug while touching this: `test_measure_cost.py`
      inserted the wrong directory onto `sys.path` (`Path(__file__).resolve().parent`,
      i.e. `tools/tests/` itself) and only passed when run as part of the full suite,
      because an earlier-collected test file happened to have already fixed `sys.path`
      as a side effect -- failed when run in isolation. Verified: full local suite (49
      cases) passing both together and with `test_measure_cost.py`/`test_srw.py` run in
      isolation; all four `src/` CLIs re-run end-to-end producing identical numbers
- [x] ~~Generalize the estimator comparison to every model, not just `"synthetic"`
      (user request, 2026-08-12): `src/report/plot_loglog.py`'s raw-data `plot.png` now always
      overlays the all-points OLS fit (solid line, $\hat\gamma$ in the legend) — needs
      no known ground truth, just the data itself — in addition to the known
      $\mathbb{E} Y_i$ curve (dashed) when a `target_fn` exists. `tools/loglog.py`'s
      `compare_methods` (all four estimators) now runs and writes `results.json`
      unconditionally, for every model, not gated on `target_fn` — comparing estimators
      against each other doesn't need a known truth, only comparing against one does;
      when `true_gamma` is unknown, an explicit "exploratory, not validated" note is
      printed instead of skipping the computation. The four-estimator comparison
      *chart* (`estimates.png`) is opt-in via a new `--estimates` flag, since unlike
      `results.json` it's a supplementary figure (ground rule 1). Also added
      `all_points.a0_hat` to `compare_methods`'s output (the OLS fit's intercept,
      exp'd) — needed to actually draw the fitted line, previously discarded. Verified:
      `tools/tests/test_loglog.py` (+2 cases — `a0_hat` recovery, `true_gamma`
      genuinely optional), both models' `plot_loglog.py --estimates` re-run end-to-end
      (SRW's four estimators agree closely around $\hat\gamma\approx0.5$, consistent
      with the classical $\sqrt{2k/\pi}$ asymptotic, without any `target_fn` being
      registered for it)
- [x] ~~Fix OOM on large-`n` SRW runs (user request, 2026-08-19): `experiments/01_srw/recipes/samples_huge.json`
      ($n=10^8$, scales up to $1024$) had to be killed for exhausting memory. Root cause: a
      single unblocked `srw(k, n, ...)` call drew one $(n,k)$ matrix (819 GiB at
      $k=1024,n=10^8$ with the old `int64` dtype) before `generate.py`'s loop ever regained
      control -- flushing already-*finished* scales at some memory threshold wouldn't have
      helped, since the very first over-budget scale never finishes. Fixed at two
      independent, complementary layers: `models/srw.py` now draws int8 steps in
      `(block_n, k)` blocks over the $n$ axis (not $k$ -- splitting the leading axis
      preserves numpy's row-major RNG draw order, so results are bit-identical to the
      unblocked path for the same seed at any block size; splitting $k$ would not have this
      property, see the module's docstring) bounded to a fixed byte budget regardless of how
      large $n$ or $k$ get; `src/generate/generate.py` streams any run whose total estimated size
      exceeds a byte budget straight to on-disk per-scale arrays
      (`tools/persistence.py`'s new `open_scale_writer`/`load_samples` fallback,
      `<tag>/samples/<scale>.npy` instead of one `<tag>/samples.npz`) in chunks, with a
      `psutil`-based backstop (new dependency) that shrinks the chunk size further if
      system memory hits 90% mid-run. Ordinary-sized runs are completely unaffected (same
      `samples.npz` output, unchanged code path). Verified: `tools/tests/test_srw.py` (+2
      cases -- `block_n` exact-equivalence with the unblocked path, a large-$(n,k)$ case
      that would be gigabytes unblocked), `tools/tests/test_persistence.py` (+2 cases --
      `open_scale_writer` round-trip, flat `samples.npz` takes precedence over a stray
      `samples/` dir), `tools/tests/test_generate.py` (+1 case -- chunked path matches the
      in-RAM path exactly for the same seed); full suite (56 cases) passing. Smoke-tested
      end-to-end at $n=2\times10^7$ (20x the already-working `larger_test.json`) -- RSS
      stayed a few GiB throughout, no flush warnings triggered, chunked output matched the
      in-RAM path exactly. `Huge_test.json` itself not re-run end-to-end this session (would
      take a long time) but is expected to complete without OOM now~~
- [x] ~~Make the cost probe measure cost rather than overhead, and speed up `srw` without
      flattening it (user request, 2026-08-20; `plans/three_experiment_ladder.md` §1).
      Context: the user wants enough samples for `estimates.png` to show a smooth
      $\hat\gamma_i\approx\gamma+a\,i^{-\omega_1}$ decay, which forces small scales -- but at
      small scales `cost_probe`/`time_measure` showed no power law, so the budget-allocation
      theorem couldn't be applied there. Diagnosed as **model misspecification, not timing
      noise**: over $k=2\dots1024$ the measured cost is affine, $\approx22\,\mu s +
      0.025\,\mu s\cdot k$, i.e. a fixed Python/NumPy dispatch overhead that doesn't scale
      with $k$ at all (100% of the measurement at $k=2$, 88% at $k=256$). Also confirmed the
      timing *aggregator* was never the problem -- min 0.884 / median 0.888 / iqmean 0.887 /
      mean 0.850 / q95 0.811 on the same data. Three changes: (1) `tools/cost_model.py` gains
      `estimate_cost_affine`, fitting $\mathrm{cost}(i)=a+b\,i^d$ in log space and reporting
      $a$ as a diagnostic -- this rescues the small-scale regime completely, taking
      `time_measure` from $\hat d=0.103$ to $\hat d=0.948$ and `cost_probe` to
      $\hat d=1.006$ against ground truth $d=1$; (2) an `AGGREGATORS` registry
      (min/median/mean/q95/iqmean, per-recipe, default `median` -- user's choice) plus
      `median_ci`, a distribution-free interval from the order statistics, which is the
      actual reason to prefer `median` over `min` (a minimum has no comparable interval);
      (3) `models/srw.py` swaps `rng.choice(..., p=)` for a float32-uniform draw, 4.4x
      faster (28.3 -> 6.6 µs/sample at $k=1024$; full suite 59s -> 15s). Two faster draws
      were tried and rejected: `rng.integers(0,2,dtype=int8)` (fastest, but numpy's
      bit-packing discards leftover bits per call, so row-blocking stops being exact --
      caught by the existing `block_n` invariance test, and it would have silently broken
      `generate.py`'s chunked path too), and `rng.binomial(k,q,size=n)` (~375x faster,
      distributionally identical, but constant-time per scale -- it would destroy the
      $\Theta(k)$ cost that makes `srw` a percolation stand-in and void Experiments A/C;
      user's call). Note the speedup made the *pure* $\hat d$ worse (0.88 -> 0.77): faster
      work against unchanged overhead, which is exactly the misspecification, and is why
      acceptance moved to the affine fit. Verified: `tools/tests/test_cost_model.py` (+8
      cases -- exact $(a,b,d)$ recovery on planted affine curves, the pure fit shown
      genuinely biased low on the same data, aggregator behaviour under a planted outlier,
      `median_ci` coverage measured empirically at 95.6% vs nominal 95% and its
      $1/\sqrt N$ shrinkage), `tools/tests/test_measure_cost.py` (+2 cases, acceptance
      moved to the affine $\hat d$); full suite 67 cases passing. Cross-check: the
      independent `drop_leading` local-slope diagnostic converges to 0.998, agreeing with
      the affine fit's 1.006 and the $\Theta(k)$ ground truth~~
- [x] ~~Record the exact ground truth for $Y_k=\lvert S_k\rvert$ (2026-08-20). While
      designing the $\omega_1$ experiment, found that
      $\mathbb{E}\lvert S_k\rvert=k\binom{k-1}{\lfloor(k-1)/2\rfloor}2^{-(k-1)}$ exactly --
      verified exhaustively against $2^{-k}\sum_j\binom kj\lvert2j-k\rvert$ for every
      $k=1..200$ and by Monte Carlo at $2\times10^6$ samples. Its expansion is
      $\sqrt{2/\pi}\,k^{1/2}\exp(-\frac14 k^{-1}+\frac1{24}k^{-3}+O(k^{-5}))$, i.e. exactly
      article eq. (232) with $a_0=\sqrt{2/\pi}$, $\gamma=1/2$, $\omega_1=1$, $a_1=-1/4$ --
      and the $k^{-2}$ term cancels identically, putting $\omega_2=3$, three orders below
      $\omega_1$, which makes this an unusually clean testbed for measuring $\omega_1$.
      Deliberately NOT wired into `tools/models.py` as a `target_fn`/`true_gamma_key`
      (user's decision D1/D2, 2026-08-20): stated as hand-checked acceptance criteria in
      `experiments/01_srw/README.md` instead, so the estimators are never handed the answer
      they are supposed to be measuring; and the article's `appendix-SimpleRandomWalk` is
      left untouched, since the user already has these derivations elsewhere~~
- [x] ~~Experiment A — the cost exponent $d$ (`plans/three_experiment_ladder.md` §2).
      **CLOSED 2026-09-04 (user's decision), with one of its two cross-checks run and
      the other deliberately dropped.** What A was for is a $d$ that can be trusted by
      the allocation, and $d$ now has two independent determinations that agree:
      the wall clock, via `estimate_cost_affine`'s $a + b\,i^d$ fit, and each model's
      own declared `cost_hint`, which for srw is exact by construction ($i$ steps per
      sample, no early exit). `src/estimate/measure_cost.py` scores one against the
      other on every run and `src/study/pilot.py` does the same inside a study
      (`_resolve_d`, `d_check` in `pilot.json`), so a disagreement is now a standing
      check rather than an experiment someone has to remember to run — measured
      2026-09-04 on a pilot ladder: $d = 0.9969 \pm 0.0586$ against a declared $1$.
      The **amortized/batched timing comparison is not run and will not be**: it was
      designed to separate per-call overhead from real work, and the affine fit
      already does that by fitting the overhead as a parameter ($a \approx 22\,\mu s$
      on this machine, reported as `overhead_share`). Batching would answer the same
      question by a second route at the cost of a second timing harness, and the two
      determinations already in place disagree by less than the clock's own noise~~
- [x] ~~Experiment B — measure $\omega_1$ (`plans/three_experiment_ladder.md` §3, done
      2026-08-20). **PASSED**: $\omega_1 = 1.0155 \pm 0.1050$ against the known $1$, alongside
      $\gamma = 0.5000 \pm 0.0003$, $a_1 = -0.2748 \pm 0.0597$, $a_0 = 0.7979 \pm 0.0017$ --
      all four within half a standard error -- over 5 independent replicates ($B=4\times10^{10}$
      each, scales $8..256$). New: `tools/correction.py` (two estimators: a direct fit of
      eq. (232)'s one-correction truncation, and a fit of how `gamma_drop_leading`'s bias
      decays), `src/estimate/estimate_omega1.py` (the driver, writes `<run_dir>/omega1.json`), and
      recipe-level allocation rules in `generate.py` (`"n": {"rule": ..., "budget": ...}`).
      Three findings changed the design mid-flight, each documented where it bites:
      (a) **the planned Neyman allocation was wrong.** It minimizes the variance of
      $\overline Y_i$, but $\omega_1$ lives in the *correction term*, whose size shrinks with
      $i$ -- so Neyman over-samples where the correction is already resolved and starves
      where it is buried (measured SNR 460 at $k=2$ down to 0.25 at $k=1024$). Replaced by
      `snr_allocation`, $n_i \propto i^{2\omega_1}$, i.e. INCREASING in $i$ -- the opposite
      trend. `neyman_allocation` is kept and tested, with a test asserting the two trend
      oppositely so they can never be silently conflated. (b) **the scale grid must not mix
      parities**: $\mathbb E|S_{2m-1}| = \mathbb E|S_{2m}|$ exactly, so the mean is a
      staircase; a $\rho=\sqrt2$ grid returns $\hat\omega_1 \approx 17.8$ on *exact*
      means, and the failure is silent (converges, small residual). Powers of 2 are safe.
      (c) **the window is a bias-variance tradeoff**: including $k=2$ caps $\hat\omega_1$
      at 0.959 no matter the sample size (the $\omega_2=3$ term is 4.2% of the $\omega_1$
      term there), while dropping small scales shrinks the signal -- hence $8..256$
      (ceiling 0.995). Also fixed a latent data-corruption bug found while running this:
      a rerun crossing the chunking threshold left the old layout in place, and
      `load_samples` prefers `samples.npz` over `samples/`, so a stale file silently
      shadowed the fresh run~~
- [x] ~~Experiment C — test Proposition `prop:opt`'s allocation (`plans/three_experiment_ladder.md`
      §4, done 2026-08-20). `src/budget/allocation_experiment.py` +
      `experiments/01_srw/recipes/sweep_allocation.json`. The planned single flat-$n$ control arm was
      generalized: `prop:opt` already fixes $n$ uniform, so what it really chooses is $m_0$, and
      the honest control is **every other $m_0$ at the same budget**. That also separates two
      claims a single-point measurement cannot distinguish. **RATE passes**: measured
      $\mathrm d\log\mathrm{RMSE}/\mathrm d\log B = -0.364$ at `prop:opt`'s own $m_0$
      ($-0.384$ at the best $m_0$) against the predicted $-\omega_1/(d+2\omega_1)=-1/3$.
      **POINT fails by a constant**: `prop:opt`'s $m_0$ is 3-4 too high at every budget
      (7 vs 3, 8 vs 5, 9 vs 6 at $B=10^7,10^8,10^9$), costing $2.18$, $2.18$, $2.39\times$ in
      RMSE. It is an offset, not a wrong trend -- the empirical argmin tracks
      $\theta_2\log_\rho B$ in slope (0.30 across five decades analytically, vs
      $\theta_2=1/3$) but sits $\approx3.3$ lower. Mechanism: `prop:opt` **over-corrects for
      bias** -- at the empirical optimum $|\mathrm{bias}|/\mathrm{sd} = 1.68/0.77/0.60$, the
      balance its own derivation argues for, but at the $m_0$ it names, $0.09/0.12/0.30$, i.e.
      bias driven far below the noise floor at the cost of samples. Confirmed independently by
      an exact calculation (article weights on the exact $\mathbb E|S_k|$, analytic sd from the
      half-normal CV) that draws no samples and predicts the same argmins and penalties. None of
      this contradicts the theorem, which is a rate result correct up to constants -- but the
      dropped constant costs a factor $\approx2.2$-$2.4$ in RMSE, i.e. $\approx10\times$ in
      budget, for anyone following the formula literally. The offset **is** derivable in
      closed form from $a_1$, the CV and $\|w\|$, and was: $\theta_2\log_\rho\kappa=-3.94$
      here, implemented as `allocation_constants`/`tuned_allocation`. Re-scored on the wide
      sweep ($10^4$--$10^9$, $R=40$, tag `allocation_wide`): the gap to the measured argmin is
      flat in $B$ (slope $-0.05$ per decade of $\log_\rho B$, mean gap $3.67$), confirming a
      pure constant rather than a wrong $\theta_2$; the tuned $m_0$ lands within one step of
      the argmin at all six budgets, for an RMSE penalty of $1.00$--$1.02\times$ against
      `prop:opt`'s $2.02$--$3.35\times$. Verified:
      `tools/tests/test_allocation_experiment.py` (13 cases -- ladder shape, budget arithmetic
      never overspends, replicate streams reproduce and are independent across cells,
      unaffordable cells marked skipped rather than faked, summary/rate machinery on planted
      inputs)~~
- [x] ~~`tools/wilson.py` — the article's Wilson interval, Theorem `thm:wilson`
      (eq. 720): the four-term bound $\mathcal B_{\mathrm{fs}}+\mathcal
      B_{\mathrm{good}}+\mathcal B_{\mathrm{bad}}+\Phi(\alpha)\sigma_{\mathrm{se}}$
      on $|\hat\beta-\beta|$, done 2026-08-24 **for $\gamma$ only** (user's scope call).
      That restriction is the theorem's, not ours: eq. (720) is a statement about
      $\hat\beta=\sum_k w_{k,m}\log\overline Y_{\rho^k}$ and says nothing about
      $\omega_1$ or $a_1$, which come from `correction.py`'s nonlinear fit that the
      article does not analyse. Why it was worth building rather than keeping the
      replicate interval: its $\sigma_{\mathrm{se}}=\sqrt{12\sigma_\infty^2/(nm^3)}$
      is a **closed form** in $\sigma_\infty^2$, estimable from the raw samples
      ($1.7\times10^8$ of them at $k=256$, relative error $\sim5\times10^{-5}$), so it
      needs no replicates and $\Phi(\alpha)=1.960$ is legitimate where the 5-replicate
      interval is forced to $t_4=2.776$. Verified against measurement: $\sigma_{\mathrm{se}}$
      predicts `gamma_closed_form`'s scatter to 1.1% ($4.313$ vs $4.267\times10^{-4}$),
      and $\mathcal B_{\mathrm{fs}}$ bounds its true bias by $1.60\times$ — correctly
      conservative. **The decisive comparison** (1500 trials, equal total budget, on the
      article's own estimator): the replicate interval covers $0.000/0.021/0.835/0.945/
      0.955$ at $m_0=2/4/6/8/10$ — it collapses on shallow ladders because it has no bias
      term at all and sits 8 half-widths off truth — while the Wilson bound covers
      $1.000/1.000/0.996/0.982/0.966$ everywhere and, once bias is negligible, is 20-29%
      **narrower** at the same budget. Also: `moment_bounds` estimates
      $\sigma_\infty^2$/$\sigma_{\max}^2$/$\Lambda$ from real samples, and
      `sigma_se_per_scale` generalises the fourth term to the non-uniform $n$ that
      Experiment B's snr allocation produces (eq. 720 assumes uniform $n$; substituting a
      mean $n$ there is wrong by a factor of ten). Terms whose constants we have not
      measured ($\mathcal B_{\mathrm{bad}}$ needs $\Lambda,\delta$; the $\omega_2$ piece
      needs $\phi^+$) are omitted only with a loud `complete=False` flag — a bound missing
      a term is not a bound. Verified: `tools/tests/test_wilson.py` (23 cases — each term
      against the equation as written, $\mathcal B_{\mathrm{fs}}$ shown to bound the exact
      bias, the bias/variance crossover in $m_0$, monotonicity, and that omitting a term
      is impossible to miss). Not covered: $\omega_1$/$a_1$ intervals, which still need
      replicates or `tools/bootstrap.py`~~ — note `tools/coverage.py`'s
      `wilson_score_interval` remains a **different object** (binomial score interval, for
      putting a CI on a measured coverage proportion)
- [ ] `tools/bootstrap.py` — resampling for constants
- [ ] **Make the Step 4 (A1) local-slope stage cheap** (Igor, 2026-11-10: "it should
      not take so much time"; fix later, the running studies were left to finish).
      Seen on `56_perc_tau_leath_pipeline` `tau_leath_d2_9h`/`d3_9h`: after the 9h
      autopilot budget was spent, `src/study/local_slope.py` ran for hours more
      (d2: est. ~7h, d3: ~3h) because every pilot mean ($n = 10^6$) is topped up to the
      final's $n_f$ (7.5M / 5.7M) at every scale up to 65536, per the equal-$n$ rule of
      2026-09-28. Its draws sit outside `--time`, and its printed prediction is wrong
      by ~2000× (3.2 s / 4.2 s predicted vs. hours), so nothing warns about the cost.
      At minimum: fix the prediction, and count the stage in the budget (or print its
      real cost before drawing). The equal-$n$ requirement itself stays (article
      Step 4, (A1), `main.tex` ~l. 2539) unless decided otherwise.

## Later phases (not started, not designed yet)
- [ ] Resolve open question: Bethe-lattice closed form (article appendix is an empty
      stub) — needed before Phase 4 can be designed. The **SRW** half of this is now
      settled for $Y_k=\lvert S_k\rvert$: exact $\mathbb{E} Y_k$, $\gamma=1/2$,
      $\omega_1=1$, $a_1=-1/4$, $\omega_2=3$, recorded as acceptance criteria in
      `experiments/01_srw/README.md` (article deliberately left untouched — user's D1)
- [ ] Phase 1 — SRW
- [ ] Phase 2 — RWRE (cross-check against `critical_exponents/estimators/log_log_plot.py`)
  - [x] ~~Model: `models/rwre.py`, `MODELS["rwre"]`. $Y_k=\lvert X_k\rvert$ for a walker
        on a 1-D SSEP at density $\alpha$, $P(\text{left}\mid\text{particle})=p$. The
        environment is a brick-wall parity sweep applied to *sites* (the stirring
        construction), so product Bernoulli$(\alpha)$ is **exactly** invariant at every
        time and the count is conserved per sample. Read, jump, then stir;
        $\gamma_{\rm eff} = $ `env_sweeps`$\cdot$`swap_prob`$/2 = 1$ by default;
        periodic window $W = 12\sqrt k$ with wrap error $\le1.5\times10^{-8}$.
        Verified: `tools/tests/test_rwre.py`, 34 cases — the frozen-lattice closed forms
        at $\alpha\in\{0,1\}$, a KS against `srw` at $p=1/2$, both exact symmetries
        ($\mathbb E X_k=0$; $\lvert X_k\rvert$ equal in law at $p$ and $1-p$),
        stirring's invariant measure and conservation law~~
  - [x] ~~Cost model: $\mathrm{cost}(i)=i\,W(i)$, $d=3/2$ **exactly** — the first
        non-integer $d$ here. Measured amortized ($n=64$, $k=512..4096$): $\hat d=1.4926$
        against the declared $1.4928$. The $n=1$ probe reads $1.195\pm0.030$ instead,
        because a vectorized model at $n=1$ is all per-call overhead; its own
        drop-leading ladder climbs $1.13\to1.28$ and says so~~
  - [x] ~~A2 — calibration at $p=1/2$ against `01_srw`'s four exact constants. **PASS**:
        $\omega_1=1.096\pm0.430$ (exact 1), $a_1=-0.281\pm0.165$ (exact $-1/4$),
        $\hat\gamma=0.5002\pm0.0022$ over $64..1024$ (exact $1/2$), $a_0=0.776$ against
        $\sqrt{2/\pi}=0.798$, cv $0.783$ against srw's $0.774$; two-sample KS against
        srw draws $p=0.76$ at $k=256$ and $p=0.87$ at $k=1024$~~
  - [x] ~~A4 — window: doubling `window_c` moves $\hat\gamma$ by less than 1 se. **PASS**
        ($0.13\sigma$, $0.4\sigma$, $1.0\sigma$ on the three windows). But the bound
        assumed DIFFUSIVE spread, and A5 says the spread is not diffusive: a ladder above
        $k\sim4000$ needs $W\propto k^{\hat\gamma}$, not $k^{1/2}$~~
  - [x] ~~A5 — the headline: **$\gamma>1/2$**. $\hat\gamma=0.5715\pm0.0033$ over
        $64..1024$ at $p=1/3$, $21\sigma$ above $1/2$, on the same ladder, budget,
        machine and estimator where $p=1/2$ gives $0.5002\pm0.0022$. The decisive
        evidence is the DIRECTION of the drop-leading ladder: at $p=1/2$ it descends to
        $1/2$ ($0.5088\to0.4964$) and at $p=1/3$ it climbs AWAY from it
        ($0.5631\to0.5794$), which a decaying correction cannot do. Caveats, both
        recorded: it is an effective exponent still rising at the top rung, and the
        eq. (720) interval is unusable because $\omega_1$ is unidentified here
        ($0.019\pm0.001$ with $a_1=+14.8$ — degenerate with $\log a_0$), so the runs
        were `--force`d and the quoted intervals are replicate scatter with no bias
        term~~
  - [x] ~~A6 — the sieve in $p$, one independent study per grid point. $p=1/2$ is the
        ONLY diffusive point on the grid, and the curve is NOT monotone: it peaks at
        $\hat\gamma\approx0.578$ near $p\approx0.30$ and comes back down to $0.558$ at
        $p=0$, the maximally trapping end. No critical $p$ is crossed — if
        Avena–Thomann's boundary is crossed it is in the environment RATE, which
        `env_sweeps` sweeps with no new code~~
  - [ ] The sieve in $\gamma_{\rm eff}$ (the axis Conjecture 3.5 is stated in), and a
        longer ladder with $W\propto k^{\hat\gamma}$ to tell a rising effective exponent
        from a settled one
  - [x] ~~GPU port: `models/rwre_gpu.py`, `MODELS["rwre_gpu"]` — one `RawKernel` launch
        per call, one CUDA block per sample with its window in shared memory, Philox
        per (sample, thread); `cost_hint`/`_check`/`window_width` imported. A CuPy
        port was launch-bound (~0.55 ms per step at any $n$) and was replaced.
        4,600–10,800× the CPU model. Verified: G1 KS + mean against `rwre` on 10 arms,
        G2 exact references (25/25); E1 $\hat d=1.390\pm0.044$, PASS, low for a measured
        reason (device cost $k\,(a+bW)$); G3 control $p=1/2$ end to end
        $\hat\gamma=0.50013\pm0.00021$, $\omega_1=0.988\pm0.100$, $a_1=-0.256\pm0.032$.
        `ModelSpec.latency_bound` + `cost_model._saturate` so `probe_batched` can time a
        serial-chain model. See `experiments/13_rwre_gpu/README.md`~~
  - [ ] `13_rwre_gpu` sieve: `sweep_p.py --tag 1h` over 02's grid, 1h per $p$, at
        `window_exponent = 3/4` ($W=12\lceil k^{3/4}\rceil$, $d=7/4$, $k\le2^{16}$; user,
        2026-09-24). Its $p=1/2$ arm is G3's real check: the 4-min smoke at 3/4 had
        $a_1$ at $2.4\sigma$
  - [ ] `15_rwre_linear_window` sieve: 13's sweep on $W=2k+100$ (`window_slope`,
        `window_offset`; user, 2026-09-30), $k\le49094$. L0–L4 PASS (bit-identical at
        the old windows, G1 on the new one, $p=1/2$ smoke $\hat\gamma=0.50019\pm0.00018$,
        cost $\hat d=1.933$ vs declared 1.941). Run `sweep_p.py --tag 1h` and compare
        with 13 $p$ by $p$
  - [ ] `18_rwre_gpu_lazy` (plans/rwre_gpu_lazy.md): phases A and B done,
        `models/rwre_gpu_lazy.py`, `layout` byte / bit (default), bit-identical;
        L0/L1a/L1/L2/L3 PASS, L4 measured. `cap` kept at $2^{15}$ cells (Igor, 2026-10-02).
        Bit layout: a $k=N=2^{20}$ rung measures ≈ 0.6 h (byte: ~1 day). C done:
        `MODELS["rwre_gpu_lazy"]`, no `cost_hint`. E1: $p=1/2$ PASS ($\hat d=1.0013$);
        $p=0,1/3$ give $\hat d\approx1.16$ against 1.53–1.56, because the clock counts
        4096-cell warp chunks (verified: +0.69 ns per chunk per step). Next: design
        the science run (the $\gamma$ ladder to $k=2^{20}$ per $p$)
  - [ ] The amplitude estimator with a standard error (invert `gamma_mle`'s Hessian):
        a **separate** task, since it modifies `tools/loglog.py`, with `01_srw` as the
        fixture where $a_0=\sqrt{2/\pi}$ and $\gamma=1/2$ are both exact
- [ ] ERW — the elephant random walk (Bercu, J. Phys. A 51 (2018) 015201)
  - [x] ~~Model: `models/erw.py`, `MODELS["erw"]`. $Y_k=\lvert S_k\rvert$; each step
        copies (w.p. `p`, **required**) or flips a uniformly chosen past step, first step
        fair. The literal eq. (2.1) rule, drawn up front as a random recursive tree and
        resolved by pointer doubling; keeps the blocking clause verbatim.
        $\mathrm{cost}(i)=i$, $d=1$ up to $\log\log i$. No `target_fn`: $\gamma=1/2$
        ($p<3/4$, eq. 3.5), $\sqrt{n\log n}$ ($p=3/4$, eq. 3.10), $2p-1$ ($p>3/4$,
        eqs. 3.11–3.12) are acceptance criteria for the experiment, not inputs. Verified:
        `tools/tests/test_erw.py`, 92 cases (exhaustive enumeration of eq. 2.1 at
        $k\le7$, the eq. 2.2 chain's exact law by DP, eq. A.3's second moment, a Markov
        reimplementation, `srw` at $p=1/2$, the contract), plus three broken samplers
        that each fail; `exercise_all.py`'s `sec_erw`, 16 checks. $n=1$ cost probe
        passed twice, $\hat d=1.093\pm0.029$ and $0.924\pm0.031$ — the small-$k$
        overhead does not reproduce between runs; see `models/README.md`~~
  - [x] ~~`experiments/11_erw/`: README with Bercu's per-regime truths and proposed
        criteria E1–E6, and example recipes — a demo, the cost probe, and one autopilot
        pilot per regime ($p=0.5$ control, $0.6$, $0.75$ critical, $0.9$), identical
        but for $p$ on $4..4096$. Checked: every recipe loads and resolves (122,129
        samples per rung, $d=1$ from `cost_hint`); one pilot replicate at $p=0.9$ ran
        in 36.8 s and read $\gamma=0.8011$ (indicative, no se); the demo reproduces
        $\hat\gamma=0.8024$ bit for bit~~
  - [x] ~~GPU port: `models/erw_gpu.py`, `MODELS["erw_gpu"]` — `_resolve` ported line for
        line to CuPy (float64 uniforms, int32 ancestors), cuRAND seeded from the
        driver's rng, `cost_hint`/`_check` imported. 0.5–0.6 ns/step, 52–73× the CPU
        model. Verified: `tools/tests/test_erw_gpu.py` (KS + mean vs `erw`, and
        `test_erw.py`'s exact references); E1 batched $\hat d=1.049\pm0.014$, PASS. See
        `experiments/12_erw_gpu/README.md`~~
  - [ ] `12_erw_gpu` G3: the E2/E6 arms end to end, GPU against CPU, once the grid below
        is decided
  - [x] ~~Urn sampler: `models/erw_urn_gpu.py`, `MODELS["erw_urn_gpu"]` (user,
        2026-09-28) — state $(m, U_m)$, one CUDA thread per sample, eq. (2.2)'s two
        coins in integers. 2.35 ps/step, ~240× `erw_gpu`. Verified:
        `tools/tests/test_erw_urn_gpu.py`, 62 passed (KS + mean vs `erw` and `erw_gpu`,
        `test_erw.py`'s exact references); E1 $\hat d=1.012\pm0.003$, PASS; G3 smoke at
        $p=0.9$, $\hat\gamma=0.80006\pm0.00004$. `sweep_p.py` caps the ladder so the final
        $n$ fills the device. See `experiments/14_erw_urn_gpu/README.md`~~
  - [ ] `14_erw_urn_gpu` sweep: `sweep_p.py --tag 1h --time 1h` over 12's grid
  - [ ] Pilot ladder for `14_erw_urn_gpu` (user): 4..4096 measures $d$ and throughput
        poorly for the urn (per-sample fixed cost dominates), so plans use ~half their
        time
  - [ ] Decide the $p$ grid, the ladder and the time per arm (user); run E2 first, then
        E4–E6; agree E5's criterion
  - [ ] Exact $\mathbb E\lvert S_k\rvert$ on the ladder by DP → the estimator at
        $n=\infty$, i.e. its finite-size bias alone (see the README's *Open*)
- [ ] Phase 3 — Percolation $\mathbb Z^d$, $d=2..6/7$, side-connected cluster
  - [x] ~~$d=2$ model: `models/percolation2d.py`, `MODELS["percolation2d"]`. $Y_i$ =
        open sites of an $i\times i$ box connected to the SOUTH side, at
        $p_c=0.59274605079210$, 4-connected (ground rule 7). No `target_fn`: $91/48$
        is an acceptance criterion, not an input. `anchor="origin"` exists only as the
        comparison arm. Verified: `tools/tests/test_percolation2d.py` — exact
        enumeration of $\mathbb{E}Y_i$ over all $2^{i^2}$ configurations at $i=2,3$, an
        independent flood fill on random critical lattices, $p\in\{0,1\}$, $i=1$,
        block-invariance, and $P(Y_i=0)=(1-p)^i$ exactly~~
  - [x] ~~$d=2$ cost model: affine $\hat d = 2.0285\pm0.0175$ vs the declared $2$
        ($+1.63\sigma$). **First rung where Assumption 7 is a measured geometric fact**,
        not a stated formula. See `experiments/03_percolation_zd/README.md`, P1~~
  - [x] ~~$d=2$ first $\hat d_f$: $1.9161$ (direct fit of eq. 232) / $1.9059$
        (bias-decay), vs $91/48=1.89583$. cv$(Y_i)$ flat at $\approx0.43$ across
        $i=8..512$, so Assumption 6 looks satisfied. P2~~
  - [x] ~~Side-vs-origin head to head at equal budget
        (`src/estimate/compare_observables.py`, P3)~~
  - [x] ~~Cylinder geometry (periodic in $x$), P4. Removes the two side walls, which
        are pure contamination for a south-anchored count: RMSE $3.7\times$ better at
        all points and $2.2\times$ at $m_0=2$, at $1.04\times$ the cost, and the
        $m_0=2$ cell becomes the **first in this project that is variance-dominated
        rather than bias-dominated**. Cost exponent unchanged ($\hat d = 1.978\pm0.039$
        against the declared 2), so the wrap-merge lands in the affine overhead~~
  - [ ] The cylinder's residual $+0.004$ bias in $\hat\gamma$ ($\approx7\sigma$) is now
        the leading error. It does **not** decay with $m_0$ over $8\le i\le512$ — the
        drop-leading ladder is flat at $\approx1.900$ — so a wider ladder is needed to
        tell a very slowly decaying correction from an amplitude effect the
        one-correction model cannot express
  - [ ] $\omega_1$ for $d=2$ is **unsettled**: on the box the two estimators give $0.33$
        and $0.38$ over $8\le i\le512$, against a literature $\Omega=72/91\approx0.79$;
        on the cylinder the bias-decay estimator does not converge at all, correctly,
        because the $\hat\gamma(m_0)$ sequence it fits is flat. Needs a wider ladder
        (to $i\sim4096$) and probably a two-correction fit before anything is claimed
  - [ ] Parallel generation: `generate.py` is single-threaded and this machine has 12
        threads; ground rule 2's spawned streams already make replicate-level fan-out
        safe and reproducible. Prerequisite for the wider ladder above ($31.7$ ms per
        sample at $i=1024$)
  - [ ] Wilson interval (eq. 720) on $\hat d_f$: needs $\omega_1$ first
  - [x] ~~$d\ge3$: a general-$d$ simulator. **Done, 2026-09-06**:
        `models/percolation_zd.py` and `models/percolation_tau_zd.py` are
        `percolation2d.py` / `percolation_tau.py` with the spatial dimension as a
        `params["dim"]`, bit-identical to their 2-D originals at `dim = 2`
        (`test_matches_percolation2d_bit_for_bit`,
        `test_matches_percolation_tau_bit_for_bit`). `cost_hint(i) = i**dim`, so
        Assumption 7's exponent $d$ *is* the dimension and one recipe field sweeps
        $d = 2\ldots6$. Experiments in `experiments/05_percolation_highd/`~~
  - [x] ~~**Ground rule 7's observable is a $d\le4$ statement.** Generalizing the 2-D
        derivation gives $\gamma_{\text{face}} = \max(d_f, d-1)$, because
        $\sum_h h^{-\beta/\nu}$ stops being dominated by $h\sim i$ once
        $\beta/\nu = d - d_f > 1$, i.e. from $d = 5$ on — so the face-connected count
        measures the trivial surface exponent $d-1$ there, not $d_f$.
        `anchor="face_far"` (the far half of the box only) restores $\gamma = d_f$ in
        every dimension and keeps Assumption 6. Measured at $4\times10^9$ sites:
        $\hat\gamma = 2.5295$ vs $d_f(3)=2.523$ and $3.0501$ vs $d_f(4)=3.045$
        (`face_far`), against $2.5591$ and $3.2102$ (`face`)~~
  - [x] ~~$\tau$ in $d=3$ (`models/percolation_tau_zd.py`): $\hat\tau = 2.1860$ / $2.1946$
        at $m_0 = 5,6$ against $\tau(3) = 1 + 3/d_f = 2.18906$, on an 8-rung ladder
        $s = 8\ldots1024$ at $4.3\times10^9$ sites. cv flat at $0.34$–$0.38$ (Assumption 6
        clean, and *quieter* than the 2-D run's $0.58$–$0.62$), both $\omega_1$ estimators
        available and agreeing to $0.03$. **The cluster-size ladder does not have the
        memory problem the $d_f$ ladder has**: $L(s)\propto s^{1/d_f}$, so eight rungs fit
        in every dimension up to 6~~
  - [x] ~~`DF_LOWER` is a design constant, demonstrated not asserted: two runs differing
        only in `box_exponent` ($1/d_f^- = 0.4049$ vs the 2-D model's $0.5$) agree on
        $\hat\tau$ to $0.003$ at $m_0\le3$, while the cv goes from flat ($0.384\to0.340$)
        to falling ($0.290\to0.148$) and the cost exponent from $1.21$ to $1.50$~~
  - [x] ~~**The origin anchor does not measure $d_f$** — a correction to
        `models/percolation2d.py`, `experiments/03_percolation_zd/README.md` and
        `PLAN.md` ground rule 7 (2026-09-06). $\mathbb E|C(0)\cap B_i|$ is the
        box-restricted susceptibility $i^{\gamma/\nu}=i^{d-2\beta/\nu}$ ($43/24$ in
        $d=2$, not $91/48$): the slip was writing $i^2\pi_1(i)$ as $i^{91/48}$ when it is
        $i^{43/24}$. P3's own origin arm measured $1.7593\ldots1.7955$, converging on
        $43/24$ — recorded at the time as an observable failing to converge. Confirmed at
        $d=3$: $1.995, 2.120, 1.865$ against $\gamma/\nu(3)=2.045$. No code changes; P3's
        conclusion (use the side anchor) is unchanged and strengthened~~
  - [x] ~~**`anchor="slab"` with `anchor_dim` $=k$** (Igor's proposal, 2026-09-06):
        the seed set's dimension as one knob, $k=0$ the centre site through
        $k=\mathrm{dim}$ every site. $\gamma(k)=k+\gamma/\nu$ below $\beta/\nu$, $d_f$
        on the plateau $\beta/\nu\le k\le d_f$, $k$ above it — so the plateau *measures*
        $d_f$ and its edges give $\beta/\nu$ and $d_f$. Verified: $k=0$ reproduces
        `origin` sample-for-sample by a different code path, $k=\mathrm{dim}$ gives
        $\gamma=\mathrm{dim}$ exactly, monotone in $k$, flood-fill agreement at
        $\mathrm{dim}=3$ for all geometries~~
  - [ ] **H7's full-budget sweep.** The prototype settles $\mathrm{dim}=3$ (the axis
        wins: bias $0.017$ vs the $k=2$ slab's $0.127$, and the zero fraction goes
        $0.698\to0.000$) and leaves $\mathrm{dim}=5$ open in two places — whether $k=1$
        really falls out of the plateau (errors are $\pm0.2$–$1.8$ there), and why $k=3$
        reads $\approx4.0$ where the derivation says $3.54$
  - [x] ~~A refused scale is a CEILING on the cost probe's climb, not a crash
        (`tools/cost_model.climb_to_target`, 2026-09-07). `autopilot` on
        `percolation_zd` at $\mathrm{dim}=3$ doubled to $i=2048$ — 80 GiB — and died at
        the probe after nine minutes of pilot replicates. The climb now stops at a
        refusal (`refused_at`), and if that leaves fewer than `PROBE_MIN_SCALES` rungs it
        fills DOWNWARD keeping what it already timed (`extended_down`) rather than
        restarting; a refusal on the way down too is a clear "not simulable at any useful
        scale". Three tests~~
  - [ ] **`SITES_PER_BUDGET_UNIT = 256` does not hold in high $\mathrm{dim}$.** The
        intent was that one allocation budget unit is $256$ lattice sites in every
        dimension (`box_factor` $=256^{1/\mathrm{dim}}$), so the recipe-writing rule needs
        no per-dimension footnote. `box_side`'s `ceil` defeats it: `box_factor` shrinks
        with $\mathrm{dim}$, so $L$ is small ($5$–$15$ at $\mathrm{dim}=6$) and the
        rounding is a large relative cost. Measured `cost_unit_ratio` on
        $s = 8\ldots1024$: $264, 277, 434, 413, \mathbf{1031}, 675$ at
        $\mathrm{dim} = 2\ldots7$ — good to $8\%$ at $\mathrm{dim}\le3$, a $4\times$
        under-estimate at $6$. Nothing downstream is wrong (`cost_unit_ratio` is exact for
        the ladder in hand and `plan.py` bisects on seconds), but a **hand-written
        `budget`** is: `samples_tau_d6.json` asks for what looks like $4\times10^{9}$
        sites and is $1.61\times10^{10}$. Either document "call `cost_unit_ratio` first"
        as the rule, or make `box_side` return a value the unit identity survives
  - [x] ~~**$\tau$ across $\mathrm{dim}=2\ldots8$ at equal budget** (H8, 2026-09-07):
        $8\times10^{9}$ lattice sites per dimension, same 7-rung ladder $s=8\ldots512$,
        same estimator. $\hat\tau$ is low everywhere and the error **peaks at the upper
        critical dimension**: $-0.69, -0.96, -1.34, -2.13, \mathbf{-3.00}, -1.62,
        \mathbf{-0.64}\%$ for $\mathrm{dim}=2\ldots8$ — log corrections at $d_c=6$,
        cleaner mean field above it, and $\mathrm{dim}=8$ within $0.64\%$ of the EXACT
        $5/2$. Every row bias-limited (drop-leading ladders still climbing; the
        statistical CIs exclude the truth everywhere). cv flat to $\pm7\%$ up to
        $\mathrm{dim}=6$ and falling at $7,8$~~
  - [x] ~~A reporting bug caught by that sweep: `dimension_table.py` derived
        $\tau = 1+\mathrm{dim}/d_f$, which **holds only below $d_c$** — printing $2.75$
        at $\mathrm{dim}=7$ and $3.00$ at $8$ where the answer is $5/2$, and inverting to
        a $\hat d_f$ of $5.39$ where the truth is $4$. `LITERATURE` now states $\tau$
        outright with a `hyperscaling` flag and suppresses $\hat d_f$ above $d_c$~~
  - [ ] **$\omega_1$ is unmeasurable above $\mathrm{dim}=5$ on this ladder.** The
        four-parameter fit of eq. (232) runs to the edge of its grid from $\mathrm{dim}=6$
        on ($a_1\sim10^{10}$, $\omega_1\approx13.9$, NOT CONVERGED) because the
        correction has not decayed at all over $s=8\ldots512$. Where it converges the
        values scatter ($0.603, 0.730, 0.205, 0.667$ at $\mathrm{dim}=2\ldots5$, with $4$
        an outlier) and no dimensional trend is claimed. Needs a wider ladder, which needs
        `plans/streaming_percolation.md`
  - [ ] $\tau$ at $\mathrm{dim}\ge6$, where $\tau = 5/2$ and $d_f = 4$ are **exact** --
        the first real (unplanted) process in this repo with a rational target.
        `samples_tau_d6.json` / `samples_tau_d7.json`; the $d=6$ run is ~$5.6\times10^9$
        sites and takes tens of minutes single-threaded
  - [ ] $\omega_1$ in $d\ge3$ has **only one estimator available**: a ladder short
        enough to fit in memory ($6$ rungs at $d=3$, $5$ at $d=4$, $4$ at $d=5$) leaves
        fewer than the 4 drop-leading windows `estimate_omega1.py`'s bias-decay fit
        needs, so it errors out and only the direct fit of eq. (232) reports. Two
        independent estimators disagreeing is what the 2-D rung used to catch a bad
        $\omega_1$; that check is gone above $d=2$ until the ladder can be widened
  - [ ] **The $p_c$ table above $d=5$ is not independently checked.**
        `src/estimate/check_criticality.py` PASSes at $d=3,4,5$ on the box (spanning
        drift $-0.030$, $-0.035$, $+0.065$ against controls at $\mp0.12$ or more) and
        is **inconclusive at $d=6$** ($+0.157$ against controls $-0.277/+0.233$): the
        spanning probability's own finite-size correction is large at the box sides
        $d=6$ can afford, and at and above the upper critical dimension flatness at
        $p_c$ stops being the right criterion. $p_c(6)$ and above rest on Mertens &
        Moore (2018) alone
  - [ ] **The cylinder is the wrong geometry for the criticality check in high $d$**,
        though it stays the right one for sampling: with $d-1$ periodic transverse
        directions the spanning probability at $p_c$ rises with $i$ (drift $+0.04$ at
        $d=3$, $+0.113$ at $d=4$, $+0.323$ at $d=5$) because more transverse channels
        get more chances. Run H0 on the box
  - [ ] The measured cost exponent falls increasingly short of the declared one as $d$
        grows — $2.934\pm0.016$ vs $3$, $3.809\pm0.030$ vs $4$, $4.620\pm0.042$ vs $5$
        (all PASS at the driver's 20% tolerance, the last flagged DISAGREE at
        $9.1\sigma$). The affordable probe ladder shrinks with $d$ while the fixed
        $\approx220\,\mu s$ dispatch overhead does not — it is 95% of the measurement
        at the bottom rung in $d=4$ — so the affine fit has a short lever arm.
        ~~Needs a probe that reaches higher, which needs the memory budget raised~~
        **The lever arm is not the cause** (2026-09-14). Measured on
        `percolation_zd` $\dim=5$, both windows placed above the overhead floor:
        $8..16$ costs $1.7$ s and gives $4.849\pm0.051$; $8..32$ costs $33.5$ s
        and gives $4.799\pm0.005$. Twenty times the compute moves $\hat d$ by
        $0.05$ and *away* from the declaration, so a wider window measures the
        same shortfall more precisely. The remaining candidate is the machine:
        cost per site is not constant in $i$ (on $\dim=3$ it is flat at
        $2.03\times10^{-8}$ s across $64..512$ and rises 14% at $i=1024$, where
        the working set leaves cache), so "the cost exponent" is a property of
        the scale range, and `cost_hint`'s $i^{\dim}$ is only its asymptote.
        Open question: is the high-$d$ shortfall the same cache effect running
        the other way (bigger boxes amortising better per site), and should
        `d_check` compare against a *range-local* declared exponent rather than
        the nominal one?
- [ ] Phase 4 — Percolation on hierarchical/Bethe graphs, exact recursion cross-check
- [ ] Phase 5 — Off-critical percolation: $\gamma_{\text{susc}}$, $\sigma$, $\tau$ from a
      ladder in the DISTANCE to $p_c$ (`prompts/gamma_exponent.tex`,
      `experiments/06_susceptibility/`)
  - [x] ~~Model: `models/percolation_susceptibility.py`,
        `MODELS["percolation_susceptibility"]`. $\varepsilon(x)=\varepsilon_0/x$,
        $p(x)=p_c-\varepsilon(x)$, so eq. (232)'s $\gamma$ IS $\gamma_{\text{susc}}$ and
        every estimator/allocation tool runs unmodified. One sample is one $L^{\dim}$
        torus with $Y=\sum_{\text{clusters}}s^{k+1}/(p L^{\dim})$, whose mean is
        $\mathbb{E}[|C(0)|^k\mid 0$ open$]$ **exactly** (deterministic denominator, no
        ratio bias), reusing `percolation_zd`'s draw/label/wrap merge. Verified:
        `tools/tests/test_percolation_susceptibility.py` (18 cases) -- reduction against
        an independent pure-Python flood fill, mean against exhaustive enumeration of all
        $2^9$ torus configurations, mean against the low-density lattice-animal series
        $S=p^{-1}\sum_A s^2p^s(1-p)^{t(A)}$, $p\to0$/$p=1$/block invariance/refusals~~
  - [x] ~~**The prompt's $p=p_c-1/2$ ladder does not exist above $\dim=2$**
        ($p_c=0.3116$ in $\dim 3$). `p_at` refuses rather than clips and names $p_c/2$~~
  - [x] ~~**The box side is declared, and $\nu_{\text{box}}$ vs $\nu$ is what matters.**
        $L/\xi\sim x^{\nu_{\text{box}}-\nu}$, so $\nu_{\text{box}}=\nu$ makes the
        finite-size bias a constant FACTOR (moves $a_0$, leaves $\gamma$). Measured
        (`calibrate_box.py`): the deficit is flat in $x$ at each `box_factor` --
        $-55\%$, $-18\%$, $-2\%$ at $1,2,4$ across $x=8,16,32$ -- i.e. **a $-55\%$ box is
        still an unbiased exponent measurement**. Replaces the prompt's
        "increase $L$ until $S$ stabilizes", which per sample is a data-dependent
        stopping rule (biased, and no cost knowable before the draw)~~
  - [x] ~~$\dim=2$ ladder $x=1..128$, $n=1500$, two moments. Assumption 6 clean (cv flat
        at $0.32$–$0.33$); Assumption 7 clean ($\hat d=2.6850\pm0.0223$ vs declared
        $2.6650$, $+0.9\sigma$). Uncorrected OLS is $-5.35\sigma$ on $\gamma_{\text{susc}}$;
        with the correction exponent DECLARED at $\omega_1=1$ (theory:
        $\Delta_1=\Omega\nu\approx1.05$, plus an analytic $x^{-1}$ background) all five
        land: $\gamma_{\text{susc}}=2.3916\pm0.0076$ vs $43/18$, $e_2=4.9105\pm0.0284$ vs
        $177/36$, $1/\sigma=2.5189\pm0.0296$ vs $91/36$, $\tau=2.0505\pm0.0124$ vs
        $187/91$, $d_f=1.9038\pm0.0224$ vs $91/48$ -- all within $0.4\sigma$~~
  - [x] ~~**Ratios survive what exponents do not.** $\tau$ and $d_f$ are right even from
        the UNCORRECTED fit ($z=+0.23,-0.23$) while both $e_1,e_2$ feeding them are
        $3$–$5\sigma$ low: the leading correction contaminates them in the same direction
        and cancels in $\tau=3-e_1/(e_2-e_1)$. An argument for
        `prompts/scaling_relations.tex`'s two-parameter fit over per-exponent ladders --
        and $d_f=1.893\pm0.014$ here came from **no simulation at $p_c$ at all**~~
  - [x] ~~**Re-done the article's way** (`data/article_faithful*`, 2026-09-15, Igor's
        request): `src/study/autopilot.py` on unmodified tools -- estimator eq. (523)-(526),
        $\omega_1,a_1,\mathrm{cv},d$ all MEASURED by the pilot, ladder and $n$ from
        `prop:opt`, interval eq. (720). Pilot passed both gates on $x=4..128$, $n=3000$,
        $R=5$: $\omega_1=0.5917\pm0.1092$, $a_1=1.0114\pm0.1925$, $d=2.7835\pm0.0280$.
        Run: $m_0=4$, $x=32..1024$, $n=57$, $R=5$, 3.0 h. **$\hat\gamma=2.3585$; eq. (720)
        gives $[2.148, 2.569]$ and the $t(4)$ interval $[2.313, 2.404]$, both covering
        $43/18$.** The result: the deficit $0.0304$ against a bias PREDICTED at $0.0317$
        before drawing -- ratio $0.96$, so eq. (720)'s bias term got the size and sign
        right from constants fitted on a shallower ladder~~
  - [x] ~~**Precision here is bought with $m_0$, not $n$.** `prop:opt` answers 268 h for
        $\mathrm{se}\le0.02$, correctly: $\omega_1=0.59$, $d=2.78$ give an error decay
        $B^{-0.149}$, so halving it costs $105\times$. Within reach the answer is
        bias-limited -- 2 h gives $0.0350$, 10 h gives $0.0324$. Machine wall measured:
        one sample at $x=1024$ is $1.7\times10^9$ sites, 35.7 s, **19.6 GiB** peak, and the
        allocation's preferred $x=2048,4096$ rungs are out of reach~~
  - [x] ~~**$\hat\omega_1=0.59$ vs $\Delta_1=1.055$: resolved** (`diagnostics/why_omega1.py`).
        It is an EFFECTIVE exponent. The ladder $x=4..128$ carries a second correction of
        the OPPOSITE sign ($a_1=+1.72$ at $x^{-1.055}$, $a_2=-1.91$ at $x^{-2.110}$), 26%
        of the first at $x=4$ and 0.7% at $x=128$, so the total correction decays more
        slowly than its leading term exactly where the signal is largest. Evidence: with
        $\gamma$ fixed the $a_0$-free difference diagnostic gives $0.81\pm0.10$, not
        $0.59$; the effective exponent climbs $0.605\to0.769$ as the window's bottom
        rises; two terms at the THEORETICAL exponents fit as well as one at a free
        exponent ($\chi^2/$dof $1.54$ vs $1.51$) and give $\hat\gamma=2.3963$ against
        $2.4241$; and **noiseless data built from $43/18$ plus those two corrections,
        fitted with the one-term truncation, returns $\hat\gamma=2.4147$,
        $\hat\omega_1=0.6119$** -- both pathologies from pure arithmetic. Not a box
        artifact (same fit at `box_factor` 4 and 8 agrees)~~
  - [x] ~~**Correction to `0ee1c98`**: the $x^{-1}$ term is NOT "the analytic background of
        $\chi(p)$" (that gives a relative $\varepsilon^\gamma\approx x^{-2.39}$). It is the
        NONLINEAR SCALING FIELD, $u=\varepsilon(1+b\varepsilon)$, giving
        $\varepsilon^{-\gamma}(1-\gamma b\varepsilon)$ -- nearly degenerate with
        $\Delta_1=1.055$ and not separable by this data~~
  - [ ] A high-accuracy ladder must start at $x\gtrsim32$ ($\varepsilon\lesssim0.016$),
        where the second correction is under 3% of the first and the one-term truncation
        of eq. (232) is safe. That is the expensive end -- the same wall as everything else
  - [ ] Arm B's $\omega_1$ was DECLARED, not measured: free, it runs to $20$–$50$ with a diverging
        covariance and `src/estimate/estimate_omega1.py` fails on this run. Identifying it
        needs $\varepsilon_0\approx1/16$ (the rungs below $x=8$ are not in the scaling
        regime: $\bar Y$/power-law is $1.49, 1.35, 1.17$ there) and $x\sim1024$, i.e.
        $\approx64\times$ this run
  - [x] ~~`box_factor` insensitivity arm (`gamma_susc_m1_bf4`, a QUARTER of the sites
        per sample): $\bar Y$ ratio flat across the ladder ($0.969$–$1.003$, every rung
        within $1.7\sigma$) and $\hat\gamma$ moves $+0.0049$ ($0.6\sigma$) corrected,
        $+0.0050$ uncorrected. `box_factor` is a cost knob, not an accuracy knob~~
  - [ ] $\dim=3$ / $\dim\ge6$ (where $\gamma_{\text{susc}}=1$, $1/\sigma=2$,
        $\tau=5/2$ are exact)
  - [x] ~~Exact box ladder for the susceptibility in d = 4 (`plans/exact_box_ladder.md`,
        2026-09-21). The x-ladder's $\lceil c\,x^{\nu_{\rm box}}\rceil$ gave each rung its own
        $c_x$, shifting rung $x$ by $G\log(c_x/c)$ (70$\sigma$ at $x=2$) and zig-zagging the
        $\omega_1$ pilot. `MODELS["percolation_susceptibility_L_gpu"]` indexes the ladder by
        the box side $L$ (GPU only, integer $L$, $L=2^k$): $L/x^{\nu_{\rm box}}=c$ exactly on
        every rung, cost $L^{\rm dim}$ exactly. Chosen: $c=8$, $\nu_{\rm box}=0.69$. No
        `ModelSpec` field: the tools report $\gamma_L$, $\omega_L$ and never learn $\nu_{\rm
        box}$. Verified: extraction bit-identical (38 digests), 63 model tests, audit section
        12/12; calibration (`calibrate_box.py`) gate PASS ($G(c{=}4)=0.202\pm0.006$ vs
        $0.162\pm0.023$) and $G(c\approx7)=0.005\pm0.014$; **pilot** ($L=8..128$): local
        slopes monotone, all 8 fits converge, $\omega_L=2.04\pm0.07$ ($3.3\%$)~~
  - [ ] Calibration findings not resolved: cost neutrality FAILS (c = 8 costs 1.5–1.8×
        c = 4 per unit precision); parity flagged at $2.5$–$3.3\sigma$ (2^k grid is all
        even; a $\sqrt2$ grid must use even $L$); below $c=5$ the secants differ across $x$
        ($\chi^2\approx10/2$)
  - [ ] $\omega_x=\nu_{\rm box}\omega_L=1.41\pm0.05$ vs the expected $\Delta_1\approx0.77$:
        not explained (an analytic $\varepsilon^1$ term would move a one-term fit; not tested)
  - [x] ~~**T3.3** `plan.py` did not know the ladder has a top: at `--m 5` it proposed
        $L=256$ at every budget (30–210 min), past int32 labels, and no flag reached the one
        legal ladder $8..128$. Fixed (`c604d5a`): `--max-scale` on `plan.py` and
        `autopilot.py` (`tuned_allocation(m0_max=)`, absent = 960 cases byte-identical) and a
        `run.py` pre-flight that draws one sample at the smallest and largest planned scale~~
  - [x] ~~**T4.2** $\gamma$ production on the exact ladder ($L=8..128$, 5 replicates,
        60 min, seed 2026092203): both gates pass without `--force`; $\hat\gamma_{\rm susc}=
        1.4495$, eq. (720) interval $[1.4217,1.4773]$ covers $1.430(6)$~~
  - [ ] **T6, reach past $L=128$.** The run is bias-limited: $B_{fs}=0.036$ of a $0.040$
        half-width in $\gamma_L$ (the realized bias is $+0.0195$ in $\gamma_{\rm susc}$, $3.2\times$
        the literature error) and a bigger budget buys nothing. Needs the streaming
        frontier sweep (`plans/streaming_percolation.md` §3) or general OLS weights for a
        $\sqrt2$ grid up to $L=181$; each its own plan
  - [ ] eq. (720)'s $\omega_2$ piece is missing (needs $\varphi_+$): the interval is a lower
        estimate of the true bound

## Publication housekeeping (companion repo for the article)

The repo is linked from the article (`main.tex` Section "Simulations" and Appendix
"Experiments"), so it must serve two readers: one checking the experiments the paper
reports, one adapting the pipeline to their own model. Decided with the user
(2026-11-24):
- `tools/tests/` stays local. These are our own sanity tests, not part of the published repo.
- Publish **recipes + small results**, not sample data and not a container. A reader
  checks the numbers from the committed results and reruns from the recipe if they want.
- Exploration experiments: choose a small set of interesting examples. The published
  repo separates *paper* experiments from *other (exploratory)* experiments. Which
  experiments go in is still open.

### P0 — before the article points here
- [x] ~~Commit the work in progress on `gpu-layers-explore` and merge it to `master`
      (`171242d`, pushed 2026-11-24)~~
- [ ] Tag `v1.0-article` once the P0 and P1 items below are done, archive the tag on
      Zenodo for a DOI, and cite the tag/DOI in the article instead of the bare GitHub URL
- [x] ~~`ARTICLE.md` (draft, 2026-11-24): every simulated figure and table → experiment →
      study → sampler → device → long-run seed, with the Step 1–5 → command map. Each
      article number was matched to its study's `answer.json`/`final.json`. Still
      missing from it: exact command chains and hardware (items below)~~
- [x] ~~Find the generator of every article figure. All found. The `rwre_p0.*_pipeline_*`
      figures are commented out in `main.tex`. `perc_exploration` is experiment 58's
      (the layered algorithm), not 51's (the stack)~~
- [x] ~~Copy `rwre_step.py` into the repo: `experiments/50_rwre_lazy_long_omega/plot_step.py`
      (2026-12-04; redraws the article's PDF pixel for pixel at 60 dpi). The article's copy
      in `images/` is untouched~~
- [x] ~~Commit the small results behind each article number (2026-12-04): all 34 studies in
      `experiments/<exp>/results/<study>/`, 2.4 MB. 54's `gsusc_d4` has no `local_slope.json`
      (`local_slope.py` was never run on it)~~
- [x] ~~`plan.py` stored `recipe_path` as an absolute path (`/impa/home/...`), which
      leaked the home directory and pointed nowhere in a clone. There `run.py` silently fell
      back to the pilot's recipe. Fixed (2026-11-24): `tools/artifacts.py`'s
      `repo_relative`/`resolve_repo_path`, used by plan.py, run.py, autopilot.py and pilot.py
      (`reused_from`). Absolute paths in older studies still resolve~~
- [x] ~~Rewrite the published files' absolute paths with `repo_relative`; no `/impa/home`
      left in `results/` (2026-12-04)~~
- [x] ~~Commit the command chain of every article study: `experiments/<exp>/results/README.md`
      (2026-12-04), quoted from the chain scripts, READMEs and logs, each with its source.
      Not recorded anywhere, so marked as such: the pilot and plan commands of 47, 51, 53
      and 61 (their settings are in `pilot.json`/`plan.json`), and the `--p` list of 14's
      first 2h sweep. READMEs of 47, 51 and 53 now name their article study.
      `write_artifact` records the command in every new file (`provenance.command`)~~
- [x] ~~Record the machine. Done for new runs: `write_artifact` stamps `provenance.machine`
      (CPU, logical CPUs, numba threads, GPU, CUDA runtime) and `provenance.versions`
      (2026-12-04). For the 34 article studies the host is in `results/README.md` where an
      experiment README names it; **not recorded** for 14 (all 21), 47, 51 and 53. The user
      does not remember them (2026-12-04): they stay "not recorded"~~
- [x] ~~Commit the accepted `*_final.json` recipe of every article run (all 34 tracked,
      checked 2026-11-24)~~
- [x] ~~State reproducibility honestly (2026-12-04, `ARTICLE.md` "Repeating a run"). CPU
      checked: replicate 1 of 51's `gsusc_d3_explore` and 56's `tau_leath_d2_9h` redrawn at
      their smallest scale on 4 threads (originals: 30) match all six stored summaries
      exactly. Found on the way: autopilot studies (28 of 34) draw their long run from child 1
      of the seed, so `run.py --seed S` alone drew other samples; added `run.py --spawn-key`.
      GPU not checked~~
- [x] ~~Map the article's Steps 1–5 to commands (`ARTICLE.md`, "How to read a row"):
      Step 5 is `report.py`'s `joint_refit`~~
- [x] ~~Map the checks A1–A6 to the article's assumptions: `ARTICLE.md`, "The checks of
      Step 4" (2026-12-04). (Ak) is the k-th assumption of Subsection "Definitions and
      assumptions". The article itself never says so: suggest tagging the six assumptions
      (A1)–(A6) in `main.tex`~~
- [x] ~~Add a `LICENSE` (MIT, everything) and a `CITATION.cff` (user, 2026-12-05).
      Add the DOI and `version` to `CITATION.cff` at the Zenodo step~~
- [x] ~~`derivations/` is local only (user, 2026-12-04; untracked in `6af65d4`, still in
      history). References replaced by the article's definitions or dropped (2026-12-04),
      except `plans/`, which moves out with the internal notes (P2):
      `tools/loglog.py`, `tools/wilson.py`, `tools/README.md`,
      `models/percolation_susceptibility_hybrid.py`, `CATALOG.md`, `PLAN.md`, the READMEs
      of experiments 00 and 61

### P1 — organize for the two readers
- [x] ~~Rewrite the top of `README.md` around two entry points, "Reproduce the paper"
      (→ `ARTICLE.md`) and "Use it on your own model" (→ tutorial). Drop the stale
      Status section ("all three experiments pass", models `srw`/`synthetic` only)~~
      (2026-12-05). "Use it on your own model" points to `models/README.md` and
      `src/study/README.md` until the tutorial exists
- [ ] Split `experiments/` into paper experiments and a curated set of exploratory
      examples, with an index (`experiments/README.md`) giving one line per experiment:
      question, model, status. First decide which exploratory experiments go in
- [x] ~~Tutorial "use it on your own model": a template `models/template.py` and a template
      recipe, which recipe fields matter (scales, ρ, n, R), `cost_hint`, running
      `autopilot.py`, reading the verdicts, what to do when a check fails. Promote the
      "Adding a model" section of `models/README.md`~~
      (2026-12-05): `TUTORIAL.md`, `models/template.py` (registered), recipe
      `experiments/template/recipes/samples_pilot.json`; checked with a 5 min autopilot run
      on purus, gamma = 0.50006 +- 0.00011
- [x] ~~Mark each `tools/models.py` registry entry as used in the article or exploratory~~
      (2026-12-05): `ModelSpec.role`, 7 article models (from the 34 studies' recipes),
      `template`, 18 exploratory
- [x] ~~Move `cupy-cuda12x` to `requirements-gpu.txt`. State the Python versions actually
      tested (3.10 here, 3.12 on the GPU hosts) instead of the 3.9.2 pin~~ (2026-12-05;
      3.12.3 from `.venv-py312/pyvenv.cfg`, which has every pin but `numba`)

### P2 — cleanup
- [ ] Remove stub/empty experiments (04, 28, 31–37, 40) and leftover recipes
      (`samples_autopilottest*`, `samples_finalTest`, `samples_huge`, …) from the published
      tree. List them for the user before deleting anything
- [ ] Rename `61_bached_perc_susc_hybrid` → `61_batched_…` (update every reference)
- [ ] Move internal working notes (`plans/`, this `TODO.md`, the working parts of
      `PLAN.md`) to `docs/dev/` or out of the published tree. Keep PLAN.md's
      object → article-equation table, which readers need
- [ ] Rewrite the READMEs' development-log passages ("this repo shipped that bug once",
      "user request, <date>") as neutral descriptions. Dated design decisions stay in docstrings
- [ ] Fix `CLAUDE.md`'s import rule (it says bare names; code uses `from tools.x import`)

### Acceptance
- [ ] Fresh clone of the tag on a clean machine: reproduce one cheap `ARTICLE.md` row by
      following it word for word, and get a toy model through the tutorial. Anything that
      breaks goes back on this list
