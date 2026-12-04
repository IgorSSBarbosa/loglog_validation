"""One place that decides what a run directory's files are called.

The problem this solves. `result.json` was written by three different producers
-- measure_cost, allocation_experiment and verify_prediction -- with three
different schemas, and `results.json` by a fourth. Thirteen files on disk shared
the first name. Telling them apart meant duck-typing on a schema key
(`allocation_table.measured_cost_exponent` globbed result.json and kept only
files with an "affine" key) or hardcoding a directory name
(`measured_throughput` looked in `allocation/` specifically). Both work until
they don't: allocation_sweep and prediction_check BOTH carry a "cells" key, so
schema alone cannot separate them, and a renamed folder breaks the other.

The rule: a file is named for WHAT IT IS, not for what wrote it. `omega1.json`
was already the good pattern and is unchanged. Naming by producer instead --
`metadata_generate.json` -- couples data to a script name, and scripts move:
`src/generate.py` became `src/generate/generate.py` on 2026-08-25 while the data
it wrote in March stayed put. Data outlives code.

Provenance still matters, so `write_artifact` stamps it INSIDE the file
(`produced_by`, `created`), where it can carry the script, the recipe and the
time rather than just a name.

Legacy files are still readable: `read_artifact` falls back to the old name and
says so. `python3 tools/artifacts.py --migrate <root>` renames them in place.
"""

from __future__ import annotations

import json
import os
import platform
import sys
import time
import warnings
from pathlib import Path

#: kind -> filename. The single source of truth; nothing else hardcodes a name.
ARTIFACTS: dict[str, str] = {
    "samples_meta":     "samples_meta.json",      # was metadata.json
    "cost_probe":       "cost_probe.json",        # was result.json
    "allocation_sweep": "allocation_sweep.json",  # was result.json
    "prediction_check": "prediction_check.json",  # was result.json
    "gamma_estimates":  "gamma_estimates.json",   # was results.json
    "omega1":           "omega1.json",            # unchanged, already correct
    "coverage":         "coverage.json",          # check_coverage --json
    "pilot":            "pilot.json",             # src/study/pilot.py
    "plan":             "plan.json",              # src/study/plan.py
    "cost_refit":       "cost_refit.json",        # src/study/refit_cost.py -- eq. (cost)
                                                  # re-fitted on the planned window
    "final":            "final.json",             # src/study/run.py
    "final_partial":    "final_partial.json",     # src/study/run.py -- the replicates
                                                  # drawn so far, rewritten after each
                                                  # one; report.py --partial reads it
    "answer":           "answer.json",            # src/study/report.py -- gamma +/- se
    "autopilot":        "autopilot.json",         # src/study/autopilot.py -- the
                                                  # decisions taken between the
                                                  # four steps, and why
    "observable_comparison": "observable_comparison.json",
                                                  # src/estimate/compare_observables.py
                                                  # -- two observables, one budget
    "no_leakage":       "no_leakage.json",        # calibration/check_no_leakage.py
                                                  # -- planted truth vs recovered
    "box_calibration":  "box_calibration.json",   # experiments/09_percolation_susceptibility_gpu/
                                                  # calibrate_box.py -- S(p, L) vs the
                                                  # box side at fixed p, per (x, L) cell
    "criticality":      "criticality.json",       # src/estimate/check_criticality.py
                                                  # -- is the tabulated p_c the
                                                  # critical point? spanning
                                                  # probability vs box side
    "local_slope":      "local_slope.json",       # src/study/local_slope.py --
                                                  # consecutive-point slopes s_k
                                                  # below a finished study, and
                                                  # the cells drawn to fill them
    "theorem_scores":   "theorem_scores.json",    # calibration/score_theorems.py --
                                                  # eq. (583), eq. (720) and the
                                                  # prop:opt rate scored on an
                                                  # allocation_sweep; analysis only
    "theorem_scores_figure": "theorem_scores.png",  # the same, as QQ / RMSE(B) /
                                                    # coverage panels
    "omega_loglog":     "omega_loglog.json",      # src/estimate/omega_loglog.py --
                                                  # omega_1 from the loglog-log plot:
                                                  # pilot gamma_k vs the final's gamma-hat
    "omega_loglog_figure": "omega_loglog.png",    # the same: log-log and loglog-log panels
    "omega_windows":    "omega_windows.json",     # src/estimate/omega_windows.py --
                                                  # omega per window: slope of local
                                                  # slopes vs a 5-point LS fit
    "omega_windows_figure": "omega_windows.png",  # the same, omega-hat per window
    "omega_aic":        "omega_aic.json",         # src/estimate/omega_aic.py -- the
                                                  # AIC fit: (i_min, i_max, omega) of
                                                  # a + bk + c rho^(-omega k), AIC-cut
    "omega_aic_fit_figure": "omega_aic_fit.png",  # the same, the AIC-chosen range's
                                                  # fit on the log-log points
    "omega_aic_sweep":  "omega_aic_sweep.json",   # src/report/plot_aic_sweep.py --
                                                  # the AIC fit's omega, gamma over a
                                                  # sweep of one model parameter
    "omega_aic_sweep_figure": "omega_aic_sweep.png",  # the same, against the parameter
    "omega_loglog_top": "omega_loglog_top.json",  # experiments/19_rwre_lazy_omega/
                                                  # omega_loglog_top.py -- pilot-only
                                                  # variant, gamma-hat = top pair's slope
    "omega_loglog_top_figure": "omega_loglog_top.png",
    "protocol_arm":     "protocol_arm.json",      # src/budget/protocol_arm.py -- a
                                                  # published allocation drawn
                                                  # literally, scored with the
                                                  # log-log estimator
    "fixed_run_report": "fixed_run_report.json",  # experiments/47_perc_c1_largest_cluster/
                                                  # fixed_run.py -- Step 4 and the
                                                  # estimates on a long run drawn on a
                                                  # published (non-rho^k) allocation
}

#: old filename -> the kinds that ever used it, most specific first.
LEGACY: dict[str, tuple[str, ...]] = {
    "metadata.json": ("samples_meta",),
    "results.json":  ("gamma_estimates",),
    "result.json":   ("cost_probe", "prediction_check", "allocation_sweep"),
}


def _looks_like(kind: str, payload: dict) -> bool:
    """Schema signature, used ONLY to classify legacy files during migration.

    Deliberately not used at read time: once a file has its proper name, the
    name is the answer. These predicates exist because three producers shared
    `result.json`, and two of them (allocation_sweep, prediction_check) both
    carry "cells" -- so the discriminator has to be a key only one of them has.
    """
    keys = set(payload)
    if kind == "cost_probe":
        # both the current affine-fit format and the older d_hat-only one
        return "affine" in keys or {"elapsed_min", "d_hat"} <= keys
    if kind == "prediction_check":
        return "cells" in keys and "throughput" in keys
    if kind == "allocation_sweep":
        return "cells" in keys and "budgets" in keys
    if kind == "gamma_estimates":
        return "all_points" in keys or "two_point" in keys
    if kind == "criticality":
        return "spanning" in payload and "scales" in payload
    if kind == "samples_meta":
        return "scales" in keys and "n" in keys and "cells" not in keys
    if kind == "omega1":
        return "direct_fit" in keys and "per_replicate" not in keys
    if kind == "pilot":
        return "per_replicate" in keys
    return False


def classify(path) -> str | None:
    """Which kind a legacy file holds, or None if it cannot be told."""
    path = Path(path)
    candidates = LEGACY.get(path.name)
    if candidates is None:
        for kind, name in ARTIFACTS.items():
            if path.name == name:
                return kind
        return None
    try:
        payload = json.loads(path.read_text())
    except (ValueError, OSError):
        return None
    if not isinstance(payload, dict):
        return None
    if len(candidates) == 1:
        return candidates[0]
    for kind in candidates:
        if _looks_like(kind, payload):
            return kind
    return None


def artifact_path(run_dir, kind: str) -> Path:
    """Where `kind` lives in `run_dir`. Raises on an unknown kind."""
    if kind not in ARTIFACTS:
        raise ValueError(f"unknown artifact kind {kind!r}; known: {sorted(ARTIFACTS)}")
    return Path(run_dir) / ARTIFACTS[kind]


def _cpu_model() -> str:
    try:
        for line in Path("/proc/cpuinfo").read_text().splitlines():
            if line.startswith("model name"):
                return line.split(":", 1)[1].strip()
    except OSError:     # not Linux: fall through to what platform knows
        pass
    return platform.processor() or platform.machine()


def provenance() -> dict:
    """The command and machine behind an artifact (user, 2026-12-04).

    The article's time columns depend on the machine, and a reader repeating a
    run needs the exact command, so every artifact records both. Paths inside
    the repository are written relative to its root (`repo_relative`), so no home
    directory is published. The GPU is named only when cupy is already imported:
    a CPU run should not pay for importing it.
    """
    argv = [repo_relative(x) if os.sep in x and Path(x).exists() else x
            for x in sys.argv]
    if argv:
        argv[0] = repo_relative(sys.argv[0]) if sys.argv[0] else argv[0]
    versions = {"python": platform.python_version()}
    machine = {"cpu": _cpu_model(), "logical_cpus": os.cpu_count(),
               "os": f"{platform.system()} {platform.release()}"}
    for name in ("numpy", "numba", "scipy", "cupy"):
        mod = sys.modules.get(name)
        if mod is not None:
            versions[name] = getattr(mod, "__version__", "?")
    numba = sys.modules.get("numba")
    if numba is not None:
        machine["numba_threads"] = numba.get_num_threads()
    cupy = sys.modules.get("cupy")
    if cupy is not None:
        try:
            dev = cupy.cuda.runtime.getDeviceProperties(cupy.cuda.Device().id)
            machine["gpu"] = dev["name"].decode() if isinstance(dev["name"], bytes) else dev["name"]
            machine["cuda_runtime"] = cupy.cuda.runtime.runtimeGetVersion()
        except cupy.cuda.runtime.CUDARuntimeError:     # cupy installed, no device
            machine["gpu"] = "none"
    return {"command": argv, "machine": machine, "versions": versions}


def write_artifact(run_dir, kind: str, payload: dict, *,
                   produced_by: str | None = None, recipe=None) -> Path:
    """Write `payload` under the canonical name, stamping provenance inside it.

    `produced_by` should be the script's path relative to the repo root. It
    goes in the file rather than the filename precisely so that renaming the
    script later cannot make old data misleading.
    """
    path = artifact_path(run_dir, kind)
    path.parent.mkdir(parents=True, exist_ok=True)
    body = dict(payload)
    body.setdefault("artifact", kind)
    body.setdefault("created", time.strftime("%Y-%m-%dT%H:%M:%S"))
    if produced_by:
        body.setdefault("produced_by", produced_by)
    if recipe is not None:
        body.setdefault("recipe", str(recipe))
    body.setdefault("provenance", provenance())
    # Written aside and renamed into place: `final_partial` is read while a run
    # is still rewriting it (report.py --partial, from another host over NFS),
    # and a reader must see the old file or the new one, never half of either.
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    tmp.write_text(json.dumps(body, indent=2, sort_keys=True))
    os.replace(tmp, path)
    return path


def read_artifact(run_dir, kind: str, *, required: bool = True) -> dict | None:
    """Read `kind`, falling back to its legacy name with a warning.

    The warning is the point: a silent fallback would let a half-migrated
    `data/` look healthy right up until two producers' files collide again.
    """
    path = artifact_path(run_dir, kind)
    if path.exists():
        return json.loads(path.read_text())

    for old, kinds in LEGACY.items():
        if kind not in kinds:
            continue
        legacy = Path(run_dir) / old
        if not legacy.exists():
            continue
        if len(kinds) > 1 and classify(legacy) != kind:
            continue          # a different producer's file wearing the old name
        warnings.warn(
            f"{legacy} uses the legacy name {old!r}; expected "
            f"{ARTIFACTS[kind]!r}. Run: python3 tools/artifacts.py --migrate "
            f"<data root>", DeprecationWarning, stacklevel=2)
        return json.loads(legacy.read_text())

    if required:
        raise FileNotFoundError(
            f"no {kind} artifact in {run_dir} (looked for {ARTIFACTS[kind]!r}"
            + (f" and legacy {[k for k, v in LEGACY.items() if kind in v]}"
               if any(kind in v for v in LEGACY.values()) else "") + ")")
    return None


def find_artifacts(root, kind: str) -> list[Path]:
    """Every `kind` under `root`, by exact name -- no globbing plus guessing.

    This replaces `root.rglob("result.json")` followed by a schema test, which
    could not distinguish allocation_sweep from prediction_check at all.
    """
    root = Path(root)
    found = sorted(root.rglob(ARTIFACTS[kind]))
    if found:
        return found
    return [p for old, kinds in LEGACY.items() if kind in kinds
            for p in sorted(root.rglob(old)) if classify(p) == kind]


def migrate(root, *, dry_run: bool = False) -> list[tuple[Path, Path, str]]:
    """Rename every legacy artifact under `root` to its canonical name.

    Returns (old, new, status) per file. Never overwrites: a collision is
    reported and skipped, since two files claiming one name is the exact
    problem this module exists to end.
    """
    out = []
    root = Path(root)
    for old_name in LEGACY:
        for path in sorted(root.rglob(old_name)):
            kind = classify(path)
            if kind is None:
                out.append((path, path, "SKIP unrecognized schema"))
                continue
            target = path.with_name(ARTIFACTS[kind])
            if target.exists():
                out.append((path, target, "SKIP target exists"))
                continue
            if not dry_run:
                path.rename(target)
            out.append((path, target, "renamed" if not dry_run else "would rename"))
    return out


def _main(argv=None) -> None:
    import argparse

    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--migrate", type=Path, metavar="ROOT",
                   help="rename legacy artifacts under ROOT")
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--list", action="store_true", help="show the naming table")
    a = p.parse_args(argv)

    if a.list or not a.migrate:
        print(f"  {'kind':<18} {'filename':<26} was")
        was = {k: [o for o, ks in LEGACY.items() if k in ks] for k in ARTIFACTS}
        for kind, name in ARTIFACTS.items():
            print(f"  {kind:<18} {name:<26} {', '.join(was[kind]) or '(new)'}")
        if not a.migrate:
            return

    rows = migrate(a.migrate, dry_run=a.dry_run)
    print(f"\n{len(rows)} legacy file(s) under {a.migrate}:")
    for old, new, status in rows:
        arrow = "->" if old != new else "  "
        print(f"  {status:<24} {old} {arrow} {new.name if old != new else ''}")


if __name__ == "__main__":
    _main()


# --------------------------------------------------------------------------
# Recipes: the same problem on the INPUT side
# --------------------------------------------------------------------------
#
# Configs had drifted the same way run outputs had, and worse, because the
# names actively misled: `omega1_config.json` was a SAMPLES recipe, not an
# omega_1 config, and `time_measure.json` was a cost probe. Nothing in a name
# said which tool consumed it, and six files ended in `_config.json` while
# four did not.
#
# Same rule as artifacts -- named for what they are -- with one addition that
# matters more here than on the output side: a `kind` field INSIDE the file,
# checked on load. Passing a cost-probe recipe to allocation_experiment used to
# fail with a KeyError from somewhere deep in the sweep; now it fails
# immediately, saying what it got and what it wanted.

#: recipe kind -> (filename prefix, the tool that consumes it, required keys)
RECIPES: dict[str, tuple[str, str, tuple[str, ...]]] = {
    "samples":    ("samples", "src/generate/generate.py",
                   ("model", "scales", "n")),
    "samples_shared": ("samples", "src/generate/generate_shared.py",
                       ("model", "scales", "n_lattices")),
    "cost_probe": ("cost", "src/estimate/measure_cost.py",
                   ("model", "scales", "repeats")),
    "sweep":      ("sweep", "src/budget/allocation_experiment.py",
                   ("model", "budgets", "m0_values", "m", "rho")),
    "protocol":   ("protocol", "src/budget/protocol_arm.py",
                   ("model", "scales", "n", "replicates", "seed", "source")),
}


def recipe_kind(payload: dict) -> str | None:
    """Which recipe kind a config holds: its `kind` field, else its schema."""
    declared = payload.get("kind")
    if declared in RECIPES:
        return declared
    for kind, (_, _, required) in RECIPES.items():
        if set(required) <= set(payload):
            return kind
    return None


def load_recipe(path, expect: str) -> dict:
    """Read a recipe and refuse it if it is not of kind `expect`.

    The check is the reason this function exists. Recipes look alike -- they
    all start with `model` and `params` -- so a wrong one used to travel a long
    way before failing on a missing key, with a traceback that named the key
    rather than the mistake.
    """
    if expect not in RECIPES:
        raise ValueError(f"unknown recipe kind {expect!r}; known: {sorted(RECIPES)}")
    path = Path(path)
    payload = json.loads(path.read_text())
    got = recipe_kind(payload)
    if got != expect:
        _, tool, required = RECIPES[expect]
        got_tool = RECIPES[got][1] if got in RECIPES else "no known tool"
        raise ValueError(
            f"{path} is a {got or 'unrecognized'} recipe, but {tool} needs a "
            f"{expect!r} one.\n"
            f"  this file is consumed by: {got_tool}\n"
            f"  a {expect!r} recipe needs: {', '.join(required)}\n"
            f"  missing here: {', '.join(sorted(set(required) - set(payload))) or 'nothing'}")
    return payload


RECIPE_DIR = "recipes"


def default_out_dir(recipe_path) -> Path:
    """Where a driver writes when the caller gave no --out-dir.

    Always the *experiment's* `data/`, which since recipes moved into
    `experiments/<exp>/recipes/` is no longer the recipe's own sibling: the
    naive `recipe.parent / "data"` silently started writing to
    `experiments/01_srw/recipes/data/`, one level too deep. A loose recipe
    outside a `recipes/` folder still gets a sibling `data/`.
    """
    parent = Path(recipe_path).resolve().parent
    base = parent.parent if parent.name == RECIPE_DIR else parent
    return base / "data"


def recipes_dir(data_root) -> Path:
    """Where an experiment's recipes live, given its `data/`.

    The inverse of `default_out_dir`: that maps recipes/ -> data/, this maps
    data/ -> recipes/. Needed since src/study/plan.py started WRITING a recipe
    (the final run's), and a generated recipe belongs beside the hand-authored
    ones -- `generate.py -meta` then resolves its own output directory back to
    the same data/ the study lives in, with no --out-dir to remember.
    """
    root = Path(data_root).resolve()
    return root.parent / RECIPE_DIR


#: the repository root (this file is tools/artifacts.py)
REPO_ROOT = Path(__file__).resolve().parent.parent


def repo_relative(path) -> str:
    """`path` relative to the repository root when it lies inside it, else absolute.

    How study files record a path. An absolute one carried the local home
    directory into every published plan.json, and pointed nowhere in another
    clone, where run.py then fell back to the pilot's recipe without saying why.
    """
    p = Path(path).resolve()
    try:
        return p.relative_to(REPO_ROOT).as_posix()
    except ValueError:
        return str(p)


def resolve_repo_path(path) -> Path:
    """The inverse of `repo_relative`: a relative path is read from the repository
    root, not from the working directory. An absolute one (studies written before
    2026-11-24) is returned as it is."""
    return REPO_ROOT / Path(path)


def recipe_name(kind: str, name: str) -> str:
    """Canonical recipe filename: <prefix>_<name>.json, e.g. samples_omega1.json."""
    if kind not in RECIPES:
        raise ValueError(f"unknown recipe kind {kind!r}; known: {sorted(RECIPES)}")
    return f"{RECIPES[kind][0]}_{name}.json"
