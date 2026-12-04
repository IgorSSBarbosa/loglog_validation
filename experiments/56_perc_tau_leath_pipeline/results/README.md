# Results of experiment 56 used in the article

The percolation appendix: cluster-size exponent $2-\tau$ on $\mathbb Z^2$ and $\mathbb Z^3$ (Leath growth, CPU).

Each folder holds the small output files of one study (see `ARTICLE.md`, "The pipeline
and its files"): `pilot.json`, `constants.json`, `plan.json`, `final.json`, `answer.json`,
`local_slope.json` and `report.md`. The samples themselves are not published. Paths
inside them are relative to the repository root.

| study | sampler | scales | $n$ per scale | replicates | long-run seed | spawn key | drawn | wall clock | host |
|---|---|---|---|---|---|---|---|---|---|
| `tau_leath_d2_9h` | `percolation_tau_leath` | 2048..65536 | 7,542,414 | 5 | `2026111056` | 1 | 2026-11-10 | 7.3 h | purus |
| `tau_leath_d3_9h` | `percolation_tau_leath` | 8192..262144 | 5,714,618 | 5 | `2026111057` | 1 | 2026-11-10 | 8.7 h | missouri |

`drawn` is the date of `final.json`; `answer.json` may be newer, when `report.py` was rerun
on the same draws after a change to the report. "spawn key" is what `run.py --spawn-key`
needs: the long run drew replicate $k$ from child `(key, k)` of the seed. Hosts: purus and xingu have an Intel Core i9-13900K and an NVIDIA RTX 5090; missouri and orinoco have an RTX 5090 (their CPU is not recorded).

## How the studies were run

One `autopilot.py` call per study through this experiment's `run_study.sh`, from its `README.md`:

```bash
bash experiments/56_perc_tau_leath_pipeline/run_study.sh tau_leath_d2 9h 2026111056 9h --max-scale 16777216
bash experiments/56_perc_tau_leath_pipeline/run_study.sh tau_leath_d3 9h 2026111057 9h --max-scale 16777216
```

`run_study.sh` runs `autopilot.py -meta recipes/samples_<stem>.json --time 9h --replicates 5 --seed <seed>`, then `plot_pipeline.py`.

## Drawing a long run again

`run.py` writes into the study's folder, so copy the folder to `data/` first:

```bash
D=experiments/56_perc_tau_leath_pipeline/data
cp -r experiments/56_perc_tau_leath_pipeline/results/<study> $D/
python3 src/study/run.py --study tau_leath_d2_9h --data-root $D --seed 2026111056 --spawn-key 1
python3 src/study/run.py --study tau_leath_d3_9h --data-root $D --seed 2026111057 --spawn-key 1
python3 src/study/report.py --study <study> --data-root $D
```
