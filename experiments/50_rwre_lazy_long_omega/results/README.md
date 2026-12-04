# Results of experiment 50 used in the article

The random walk in a dynamic random environment appendix: the long runs at $p = 0.04$ and $p = 0.3$.

Each folder holds the small output files of one study (see `ARTICLE.md`, "The pipeline
and its files"): `pilot.json`, `constants.json`, `plan.json`, `final.json`, `answer.json`,
`local_slope.json` and `report.md`. The samples themselves are not published. Paths
inside them are relative to the repository root.

| study | sampler | scales | $n$ per scale | replicates | long-run seed | spawn key | drawn | wall clock | host |
|---|---|---|---|---|---|---|---|---|---|
| `long_p0.04_24h` | `rwre_gpu_lazy` | 262144..8388608 | 191,913 | 3, closed after 3 of 5 | `202611025000` | 1 | 2026-11-03 | 12.4 h | missouri |
| `long_p0.3_24h` | `rwre_gpu_lazy` | 262144..8388608 | 205,263 | 5 | `202611025001` | 1 | 2026-11-03 | 20.6 h | xingu |

`drawn` is the date of `final.json`; `answer.json` may be newer, when `report.py` was rerun
on the same draws after a change to the report. "spawn key" is what `run.py --spawn-key`
needs: the long run drew replicate $k$ from child `(key, k)` of the seed. Hosts: purus and xingu have an Intel Core i9-13900K and an NVIDIA RTX 5090; missouri and orinoco have an RTX 5090 (their CPU is not recorded).

## How the studies were run

Neither pilot gave a usable $\omega_1$, so both studies reuse a pilot built by `build_pilots.py` with $\omega_1$ from experiment 48 (this experiment's `README.md` explains why). Then, from this experiment's `run_p.sh`:

```bash
python3 experiments/50_rwre_lazy_long_omega/build_pilots.py --data-root experiments/50_rwre_lazy_long_omega/data
bash experiments/50_rwre_lazy_long_omega/run_p.sh 0.04 24h 202611025000 24h
bash experiments/50_rwre_lazy_long_omega/run_p.sh 0.3  24h 202611025001 24h
```

`run_p.sh` runs `autopilot.py --reuse-pilot data/pilot_p<p>_pool --time 24h --replicates 5 --max-scale 8388608 --seed <seed>`, then `plot_pipeline.py`.

The host of $p = 0.04$ went down during replicate 4. The run was closed on its 3 finished replicates:

```bash
python3 src/study/run.py --study long_p0.04_24h --data-root experiments/50_rwre_lazy_long_omega/data --close-partial
python3 src/study/report.py --study long_p0.04_24h --data-root experiments/50_rwre_lazy_long_omega/data
```

The figures: `plot_dynamics.py` and `plot_article.py --out <dir>` in this experiment (the latter also reads experiment 19's `n4e6` sweep).

## Drawing a long run again

`run.py` writes into the study's folder, so copy the folder to `data/` first:

```bash
D=experiments/50_rwre_lazy_long_omega/data
cp -r experiments/50_rwre_lazy_long_omega/results/<study> $D/
python3 src/study/run.py --study long_p0.04_24h --data-root $D --seed 202611025000 --spawn-key 1
python3 src/study/run.py --study long_p0.3_24h --data-root $D --seed 202611025001 --spawn-key 1
python3 src/study/report.py --study <study> --data-root $D
```

For `long_p0.04_24h` the plan asks for 5 replicates: a redraw makes all 5, and its first 3 are the published ones.
