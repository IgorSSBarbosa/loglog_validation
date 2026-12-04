# Results of experiment 57 used in the article

The percolation appendix: cluster-size exponent $2-\tau$ on $\mathbb Z^4$ and $\mathbb Z^5$ (Leath growth, CPU).

Each folder holds the small output files of one study (see `ARTICLE.md`, "The pipeline
and its files"): `pilot.json`, `constants.json`, `plan.json`, `final.json`, `answer.json`,
`local_slope.json` and `report.md`. The samples themselves are not published. Paths
inside them are relative to the repository root.

| study | sampler | scales | $n$ per scale | replicates | long-run seed | spawn key | drawn | wall clock | host |
|---|---|---|---|---|---|---|---|---|---|
| `tau_leath_d4_9h` | `percolation_tau_leath` | 65536..2097152 | 2,843,688 | 5 | `2026111158` | 1 | 2026-11-11 | 8.4 h | purus |
| `tau_leath_d5_9h` | `percolation_tau_leath` | 524288..16777216 | 1,551,466 | 5 | `2026111159` | 1 | 2026-11-12 | 7.9 h | purus |

`drawn` is the date of `final.json`; `answer.json` may be newer, when `report.py` was rerun
on the same draws after a change to the report. "spawn key" is what `run.py --spawn-key`
needs: the long run drew replicate $k$ from child `(key, k)` of the seed. Hosts: purus and xingu have an Intel Core i9-13900K and an NVIDIA RTX 5090; missouri and orinoco have an RTX 5090 (their CPU is not recorded).

## How the studies were run

One `autopilot.py` call per study through this experiment's `run_study.sh`, one after the other (`queue.sh`):

```bash
bash experiments/57_perc_tau_leath_d4_d5/run_study.sh tau_leath_d4 9h 2026111158 9h --max-scale 16777216
bash experiments/57_perc_tau_leath_d4_d5/run_study.sh tau_leath_d5 9h 2026111159 9h --max-scale 16777216
```

## Drawing a long run again

`run.py` writes into the study's folder, so copy the folder to `data/` first:

```bash
D=experiments/57_perc_tau_leath_d4_d5/data
cp -r experiments/57_perc_tau_leath_d4_d5/results/<study> $D/
python3 src/study/run.py --study tau_leath_d4_9h --data-root $D --seed 2026111158 --spawn-key 1
python3 src/study/run.py --study tau_leath_d5_9h --data-root $D --seed 2026111159 --spawn-key 1
python3 src/study/report.py --study <study> --data-root $D
```
