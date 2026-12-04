"""Step 3 of a study: execute the plan that was accepted.

Reads the recipe plan.py generated and draws it. Takes no scientific arguments
at all -- m0, n, the scale ladder and the replicate count all come from the
plan, which came from the constants, which came from the pilot. That chain is
the point: the numbers a run is sized by are never retyped, so they cannot
drift between the plan you approved and the run you got.

Two files, two jobs. `plan.json` is the DECISION -- the RMSE the allocation
should buy, the constants it was made from, the wall clock it should take --
and is what the run is reported against. `recipes/samples_<study>_final.json`
is the same allocation as an ordinary samples recipe, and is what is actually
drawn; `python3 src/generate/generate.py -meta <that file>` draws it too, with
no study machinery involved. What this driver adds over the bare generator is
replicates, on-the-fly summarizing, and the refusal to run at all until a plan
has been accepted.

Samples are summarized to (y_bar, sigma_log) per scale and NOT kept by
default. The plan can easily ask for 10^7 samples on each of 6 scales, which
is half a gigabyte per replicate, and nothing downstream needs the draws
themselves -- report.py works from the summaries, exactly as
estimate_omega1.py does. Pass --keep-samples when you want them on disk.

The summaries ARE checkpointed: after every replicate the ones drawn so far are
rewritten to `final_partial.json`, so a long run can be read before it ends
(`report.py --partial`) and a crash loses at most the replicate in progress.
They are a few numbers per scale, so this costs nothing in memory or disk --
it is the raw draws, not the summaries, that `reduce=` exists to discard.

CLI:
    python3 src/study/run.py --study mystudy --data-root experiments/01_srw/data
    python3 src/study/run.py --study mystudy --data-root ... --dry-run
    python3 src/study/run.py --study mystudy --data-root ... --close-partial
    python3 src/study/run.py --study mystudy --data-root ... --seed S --more 2
    python3 src/study/run.py --study mystudy --data-root ... --seed S --spawn-key 1

--close-partial ends a run that died mid-draw on the replicates it finished
(user, 2026-11-03: experiment 50's p=0.04 host went down after 3 of 5). It
draws nothing: `final_partial.json` becomes `final.json` as written, keeping
`replicates_planned` and its seeds, and is marked `"closed_partial": true`,
so report.py and everything downstream see a final run of fewer replicates.

--more K adds K replicates to a finished run on the same plan (user, 2026-11-18:
the d = 2 long runs of experiments 47 and 53 were planned at plan.py's default
of 3 replicates, the article's other runs have 5). It must be given the run's
own --seed and draws children R..R+K-1 of it (`tools/rng.py:spawn`'s skip), so
the result is the run one call for R+K replicates would have drawn.
`replicates_added` records it; the plan is left as it was accepted.

--spawn-key K redraws a long run that autopilot.py drew (user, 2026-12-04: the
companion repo must say how to repeat every article run). autopilot.py draws its
long run from child 1 of its --seed (`spawn(seed, 4)`: pilot, run, slopes, refit),
so its final.json records seeds {"entropy": S, "spawn_key": [1, k]}, and
`--seed S` alone would draw children [k] of S instead: other samples. `--seed S
--spawn-key 1` starts from that same child. The key is the final.json seeds'
spawn_key without its last entry.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
if str(ROOT) not in sys.path:    # run as a script: `tools.*`/`src.*`/`models.*`
    sys.path.insert(0, str(ROOT))   # resolve from the repo root, nowhere else

from tools.artifacts import (  # noqa: E402
    artifact_path, load_recipe, read_artifact, resolve_repo_path, write_artifact)
from tools import progress as P  # noqa: E402
from tools.rng import SeedSequence, seed_record, spawn  # noqa: E402
from tools.summary import replicate_summary, summarize_scale  # noqa: E402

from src.budget.allocation_table import human_time  # noqa: E402
from src.generate.generate import generate  # noqa: E402


#: The pre-flight's draws are thrown away, so their stream is a fixed one that
#: nothing else uses: it never touches a replicate's spawned seeds.
_PREFLIGHT_SEED = 0


def preflight(model: str, scales, params: dict) -> None:
    """One sample at the smallest and at the largest planned scale, before anything else.

    A plan can name a scale the model will not draw: a box past a label type's
    range, an allocation that slid the ladder up with the budget. The run draws
    the scales in ascending order, so without this the refusal comes at the top
    rung of the FIRST replicate, after every smaller rung was paid for, and on a
    long run that is hours in. Here it costs one sample, through the same
    `generate()` every draw uses, and the samples are discarded. It reads
    nothing about WHY a model refuses: whatever `simulate` raises is quoted.
    """
    for i in sorted({int(min(scales)), int(max(scales))}):
        try:
            generate(model, [i], 1, params, seed=_PREFLIGHT_SEED,
                     reduce=lambda y: None)
        except ValueError as err:
            raise SystemExit(
                f"the plan names scale {i}, and {model!r} refuses it:\n  {err}\n"
                f"nothing was drawn. If the ladder cannot go that high on this "
                f"machine, tell the planner: plan.py / autopilot.py --max-scale "
                f"<the largest scale the model can draw>.") from err


def execute(plan: dict, recipe: dict, sd: Path, *,
            seed=None, keep_samples=False, on_scale=None, on_scale_start=None,
            quiet=False, prior: dict | None = None, more: int = 0) -> dict:
    """Draw the plan's replicates; return the per-replicate summaries.

    The recipe says WHAT to draw (model, params) and the plan says HOW MUCH
    (scales, n, replicates) -- they agree by construction, since plan.py wrote
    the recipe from the plan. Each replicate gets its own spawned seed, and
    the seed is recorded, so any one of them can be redrawn alone.

    With `prior` (a finished final.json), draws `more` replicates after the
    prior's R, from children R.. of the same seed, and returns all R + more.
    """
    model, params = recipe["model"], recipe.get("params", {})
    scales, n, R = plan["scales"], plan["n"], plan.get("replicates", 1)
    preflight(model, scales, params)
    reps, seeds = [], []
    t_prior, skip = 0.0, 0
    if prior is not None:
        reps, seeds = list(prior["per_replicate"]), list(prior["seeds"])
        t_prior, skip = prior["elapsed_seconds"], len(reps)
        R = skip + more
    t0 = time.perf_counter()

    def result():
        return {"replicates": len(reps), "scales": scales, "n": n, "m0": plan["m0"],
                "rho": plan["rho"], "m": plan["m"], "model": model,
                "params": params, "per_replicate": reps, "seeds": seeds,
                "elapsed_seconds": t_prior + time.perf_counter() - t0,
                "samples_kept": bool(keep_samples),
                **({"replicates_added": more} if prior is not None else {})}

    for k, ss in enumerate(spawn(seed, R - skip, skip=skip), start=skip):
        if not quiet:
            P.say(f"  replicate {k + 1}/{R}  (n={n:,} x {len(scales)} scales) ...")
        t = time.perf_counter()
        if keep_samples:
            out = generate(model, scales, n, params, seed=ss,
                           out_dir=sd, tag=f"samples/rep{k}", on_scale=on_scale,
                           on_scale_start=on_scale_start)
            stats = {i: summarize_scale(out[i]) for i in scales}
        else:
            # reduce= collapses each scale inside generate() and frees the
            # draws immediately: a planned run is routinely hundreds of MB per
            # replicate, and nothing downstream reads the samples themselves.
            stats = generate(model, scales, n, params, seed=ss,
                             reduce=summarize_scale, on_scale=on_scale,
                             on_scale_start=on_scale_start)
        reps.append(replicate_summary(stats, scales))
        seeds.append(seed_record(ss))
        write_artifact(sd, "final_partial",
                       {**result(), "replicates_planned": R, "plan": plan},
                       produced_by="src/study/run.py")
        if not quiet:
            P.say(f"    replicate {k + 1}/{R} drawn in "
                  f"{time.perf_counter() - t:.1f}s")
    return result()


def _load_plan_recipe(plan: dict, sd: Path, study: str, data_root) -> dict:
    """The recipe the plan was accepted with.

    Since 2026-08-26 plan.py writes one and records its path. Studies planned
    before that have only pilot.json's copy of the pilot recipe, whose scales
    and n are the PILOT's -- wrong for a final run -- so only model and params
    are taken from it, exactly as this script used to do.
    """
    path = plan.get("recipe_path")
    if path and resolve_repo_path(path).exists():
        return load_recipe(resolve_repo_path(path), "samples")

    pilot_path = artifact_path(sd, "pilot")
    if not pilot_path.exists():
        raise SystemExit(
            f"the plan names no recipe and there is no pilot.json in {sd}, so\n"
            f"  nothing says what to draw. Re-accept the plan:\n"
            f"    python3 src/study/plan.py --study {study} "
            f"--data-root {data_root} --time <duration> --accept")
    pilot = json.loads(pilot_path.read_text())
    if "recipe" not in pilot:
        raise SystemExit(
            f"{pilot_path} has no 'recipe' -- it was not written by "
            f"src/study/pilot.py.\n  run.py needs the model and params the "
            f"pilot used.")
    if path:
        print(f"note: {path} is gone; falling back to the pilot's model/params",
              file=sys.stderr)
    return pilot["recipe"]


def _main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--study", required=True)
    p.add_argument("--data-root", type=Path, required=True)
    p.add_argument("--seed", type=int, default=None)
    p.add_argument("--spawn-key", type=int, nargs="+", default=None, metavar="K",
                   help="start from this child of --seed: final.json's seeds' "
                        "spawn_key without its last entry (1 for a run autopilot.py drew)")
    p.add_argument("--keep-samples", action="store_true",
                   help="persist the raw draws as well as the summaries. Off by "
                        "default: a planned run is often hundreds of MB per replicate "
                        "and nothing downstream reads them")
    p.add_argument("--dry-run", action="store_true",
                   help="print what would be drawn and stop")
    p.add_argument("--close-partial", action="store_true",
                   help="draw nothing: promote final_partial.json (the replicates a "
                        "run that died had finished) to final.json, marked as closed early")
    p.add_argument("--more", type=int, default=0,
                   help="add this many replicates to the finished run, on its plan; "
                        "needs the run's own --seed")
    p.add_argument("-v", "--verbose", action="store_true",
                   help="per-rung probe timings and per-scale draw sizes as well as the phase lines")
    a = p.parse_args(argv)
    P.set_verbose(a.verbose)
    if a.spawn_key is not None:
        if a.seed is None:
            p.error("--spawn-key needs --seed")
        a.seed = SeedSequence(a.seed, spawn_key=tuple(a.spawn_key))

    sd = Path(a.data_root) / a.study
    pj = artifact_path(sd, "plan")
    if not pj.exists():
        raise SystemExit(
            f"no plan.json in {sd}\n"
            f"  Accept a plan first:\n"
            f"    python3 src/study/plan.py --study {a.study} "
            f"--data-root {a.data_root} --time <duration> --accept")
    plan = json.loads(pj.read_text())

    if a.close_partial:
        partial = read_artifact(sd, "final_partial")
        if artifact_path(sd, "final").exists():
            raise SystemExit(f"{artifact_path(sd, 'final')} exists: that run finished")
        if partial["plan"] != plan:
            raise SystemExit(f"final_partial.json was drawn on a different plan than {pj}")
        result = {k: v for k, v in partial.items()
                  if k not in ("artifact", "created", "produced_by")}
        result["closed_partial"] = True
        write_artifact(sd, "final", result, produced_by="src/study/run.py --close-partial")
        print(f"closed {sd.name} on {result['replicates']} of "
              f"{result['replicates_planned']} replicate(s) -> {artifact_path(sd, 'final')}")
        return

    prior = None
    if a.more:
        prior = read_artifact(sd, "final")
        if prior["plan"] != plan:
            raise SystemExit(f"final.json was drawn on a different plan than {pj}")
        R0 = prior["replicates"]
        want = [seed_record(s) for s in spawn(a.seed, R0)]
        if a.seed is None or prior["seeds"] != want:
            raise SystemExit(f"--more needs the run's own --seed: final.json's seeds are "
                             f"{prior['seeds']}, --seed {a.seed} gives {want}")
        print(f"adding {a.more} replicate(s) to the {R0} in {artifact_path(sd, 'final')}")

    recipe = _load_plan_recipe(plan, sd, a.study, a.data_root)

    print(f"study      = {sd}")
    print(f"recipe     = {plan.get('recipe_path', '(from pilot.json)')}")
    print(f"model      = {recipe['model']}  params={recipe.get('params', {})}")
    print(f"plan       = m0={plan['m0']}  scales={plan['scales']}")
    print(f"             n={plan['n']:,} per scale x {plan.get('replicates', 1)}")
    print(f"expected   = {human_time(plan.get('total_seconds', plan['seconds']))}, "
          f"se(gamma) ~ {plan['rmse']:.4g} per replicate")
    if a.dry_run:
        print("\n--dry-run: nothing drawn.")
        return

    print(file=sys.stderr)
    result = execute(plan, recipe, sd, seed=a.seed,
                     keep_samples=a.keep_samples, prior=prior, more=a.more)
    result["plan"] = plan
    write_artifact(sd, "final", result, produced_by="src/study/run.py")

    got, want = result["elapsed_seconds"], plan.get("total_seconds")
    if a.more:    # the plan priced its own replicate count, not R + more
        want = plan["seconds"] * result["replicates"]
    print(f"\ndrew {result['replicates']} replicate(s) in {human_time(got)}"
          + (f"  (predicted {human_time(want)}, ratio {got / want:.2f}x)"
             if want else ""))
    print(f"output = {artifact_path(sd, 'final')}")
    print(f"\nnext: python3 src/study/report.py --study {a.study} "
          f"--data-root {a.data_root}")


if __name__ == "__main__":
    _main()
