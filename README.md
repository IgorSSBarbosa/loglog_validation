# loglog_validation

Simulations for the article **"The Log-Log Plot Technique"**. The article's theorems say
how much the log-log estimate $\hat\gamma$ of a scaling exponent costs and how accurate
it is; this repository checks that by simulation, and packages the procedure (pilot,
allocation, long run, checks) so it can be run on any model.

Every formula comes from the article, cited by equation number (`PLAN.md` has the
table), and no estimator is ever given the answer it measures.

## Two ways in

**Reproduce the paper.** Start with [`ARTICLE.md`](ARTICLE.md). It summarizes the
pipeline (Steps 1–5) and the files each step writes, says which folder holds each
part of the article (the Elephant Random Walk, percolation $\gamma$, $2-\tau$ and
$d_f$, the random walk in a dynamic environment), and shows how to check a number,
redraw a figure or draw a long run again. The published results of each study are in
`experiments/<exp>/results/<study>/`; the raw samples are not published.

**Use it on your own model.** A model is one Python file with a `simulate(i, n, params, rng)`
function, plus one entry in `tools/models.py`; no driver changes. Then one command
runs the whole pipeline within a time budget:

```bash
python3 src/study/autopilot.py -meta <your recipe>.json --study mystudy --time 2h
```

- [`TUTORIAL.md`](TUTORIAL.md): start here. Adding a model step by step, from the
  template `models/template.py` to reading the result and what to do when a check fails.
- [`models/README.md`](models/README.md), "Adding a model": the contract `simulate`
  must meet, and the recipe format.
- [`src/study/README.md`](src/study/README.md): what each step does, the verdicts it
  prints, and why a short pilot cannot determine $\omega_1$.
- `experiments/01_srw/`: the smallest complete example (simple random walk, known answer).

## Install

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

For the GPU models (`models/*_gpu.py`), which need an NVIDIA GPU with CUDA 12, install
`requirements-gpu.txt` instead: the same packages plus `cupy`. All other models run on
the CPU.

Run everything from the repository root. The versions are pinned. The code has been
run with these pins on Python 3.10.12 and on 3.12.3 (there without `numba`), and is
written to run on 3.9.

## Quickstart

On the simple random walk, where the answer is known ($\gamma = 1/2$):

```bash
D=experiments/01_srw/data

# all steps, deciding in between. --time is the total, pilot included
python3 src/study/autopilot.py -meta experiments/01_srw/recipes/samples_pilot.json \
        --study mystudy --time 2h

# -- or one step at a time, to read each verdict before spending more time --

# Step 1, pilot: measures d, omega1, a1, cv and this machine's throughput
python3 src/study/pilot.py -meta experiments/01_srw/recipes/samples_pilot.json \
        --study mystudy --replicates 3

# Step 2, allocation: proposes a plan and draws nothing; --accept writes it
python3 src/study/plan.py --study mystudy --data-root $D --time 90s
python3 src/study/plan.py --study mystudy --data-root $D --time 90s --accept

# Step 3, long run; Step 4, checks and estimate
python3 src/study/run.py    --study mystudy --data-root $D
python3 src/study/report.py --study mystudy --data-root $D
```

No constant is retyped between steps: the study folder carries them, each with its
error and its provenance. `plan.py` prints an error budget and a verdict on whether
the pilot is good enough to act on, then stops; accepting is a separate command.

`src/README.md` is the command reference, one section per driver. `CATALOG.md` lists
every module and function.

## How the code is organized

```mermaid
flowchart LR
    RCP["recipes/*.json<br/><i>kind + model + scales</i>"]

    subgraph generate["src/generate"]
        GEN["generate.py<br/><i>samples.npz</i>"]
    end

    subgraph estimate["src/estimate"]
        MC["measure_cost.py<br/><b>d</b> — cost exponent"]
        EO["estimate_omega1.py<br/><b>ω₁, a₁</b> — correction"]
    end

    subgraph budget["src/budget"]
        AT["allocation_table.py<br/><i>precision vs wall clock</i>"]
        AE["allocation_experiment.py<br/><i>sweep m₀ × B</i>"]
    end

    subgraph calib["calibration — checks on our own machinery"]
        CC["check_coverage.py<br/><i>are the error bars real?</i>"]
        VP["verify_prediction.py<br/><i>predicted vs real</i>"]
        NL["check_no_leakage.py<br/><i>is any constant hardcoded?</i>"]
    end

    subgraph study["src/study — the four-step workflow"]
        PI["pilot.py<br/><i>measure the constants</i>"]
        PN["plan.py<br/><i>propose, don't run</i>"]
        RN["run.py<br/><i>execute the plan</i>"]
        RP["report.py<br/><b>γ̂ ± error</b> + plot"]
        PI --> PN --> RN --> RP
    end

    subgraph report["src/report"]
        PL["plot_loglog.py<br/><b>γ̂</b> + plot.png"]
        PC["plot_cost.py"]
        PA["plot_allocation.py"]
    end

    RCP --> PI
    PN -. "writes the final recipe" .-> RCP
    RCP --> GEN --> PL
    PI -. calls .-> GEN
    RN -. calls .-> GEN
    RCP --> MC --> PC
    GEN --> EO
    MC -- d --> AT
    EO -- "ω₁, a₁, cv" --> AT
    AT --> VP
    AE --> PA
    EO -.under test.-> CC
    PI -.under test.-> NL

    classDef lib fill:#3b6ea522,stroke:#3b6ea5
    class RCP lib
```

Solid arrows carry data or measured constants. `src/` holds the pipeline drivers,
`calibration/` the drivers that check the pipeline itself, `tools/` the library code
they all import, and `models/` the simulators.

There is one sampler, `generate.py`. `pilot.py` and `run.py` do not draw samples
themselves; each calls it, and they differ only in what they do with the result
(measure the constants, or execute an accepted plan). `plan.py --accept` writes its
allocation out as an ordinary recipe, so the planned run is the same kind of thing as
any other run.

| layer | asks | reads | writes |
|---|---|---|---|
| `src/generate` | what does $Y_i$ look like? | a recipe | `samples.npz`, `samples_meta.json` |
| `src/estimate` | what are $d$, $\omega_1$, $a_1$, and is the stated $\pm$ honest? | samples | `cost_probe.json`, `omega1.json`, `coverage.json` |
| `src/budget` | how long must I run for a given precision? | those constants | `allocation_sweep.json` |
| `src/report` | what does it look like, and what is $\hat\gamma$? | any of the above | `gamma_estimates.json`, `plot.png` |
| `src/study` | **start here**: pilot → allocation → long run → report, carrying the constants | a recipe | `constants.json`, `answer.json`, `report.md` |
| `calibration/` | are the repository's own numbers honest (the $\pm$, the predicted run time), and is any constant hardcoded? | the pipeline itself | `coverage.json`, `prediction_check.json`, `no_leakage.json` |
| `tools/` | imported, never run: estimators, allocation rules, seeding, file I/O | | |
| `models/` | the simulators: random walks (simple, elephant, in a dynamic random environment), percolation on $\mathbb Z^d$, a planted synthetic generator | | |

### Where files go

- A **recipe** is an input. It lives in `experiments/<exp>/recipes/`, is named
  `<kind>_<name>.json` (`samples_pilot.json`, `sweep_wide.json`), and declares its
  `kind`, which the driver checks on load.
- A **run** writes one folder, `experiments/<exp>/data/<tag>/`, holding every file
  about that run. File names say what the file is (`tools/artifacts.py` defines them
  all). Which script wrote a file, and when, is recorded inside it; files written since
  2026-12-04 also record the command and the machine. `data/` is not published: the
  article's studies are copied, without their samples, into
  `experiments/<exp>/results/`.
- **Imports** are always written out in full — `from tools.loglog import ...`,
  `from src.generate.generate import ...`, `from models import srw` — never by bare
  name. Only the file you type on the command line puts the repo root on `sys.path`
  (two guarded lines, next to its `ROOT =`); `conftest.py` does the same for pytest, and
  nothing under `tools/` or `models/` touches the path at all. `PLAN.md`'s *Imports*
  section has the reasoning.

## Checks on the pipeline itself

```bash
# every public function and every CLI flag, once, in dependency order (~7 min)
python3 calibration/exercise_all.py

# is any constant secretly hardcoded? plant a truth and see if the answer follows (~75 s)
python3 calibration/check_no_leakage.py
python3 calibration/check_no_leakage.py --arms correction --inject-leak omega1=1.0155
```

`calibration/exercise_all.py` is the audit: it calls each function on its normal
inputs *and* on the degenerate ones, runs each driver across its flags, and
prints `PASS` / `FAIL` / `NOTE` — the last for behaviour that is as written but
worth a human's eye (a flag that does nothing, a message that misleads, an
unreachable branch).

`calibration/check_no_leakage.py` answers the other question: **is any constant
secretly hardcoded?** On srw the estimates are right, which is exactly the
problem — $\gamma=1/2$, $\omega_1=1$, $a_1=-1/4$, $d=1$ are numbers a default can
sit on, and this repo shipped that bug once. So it plants truths a seeded
generator draws (they appear in no recipe and no default), runs the real
pipeline, and regresses recovered on planted: a hardcoded constant gives a **flat
line**. The second command puts the old `FALLBACK_OMEGA1` back and confirms the
check catches it — because a check that has only ever passed is not evidence.

The unit tests (`tools/tests/`) are not published.

## License

MIT (`LICENSE`), for the code, the results and the text. To cite this repository, see
`CITATION.cff`.
