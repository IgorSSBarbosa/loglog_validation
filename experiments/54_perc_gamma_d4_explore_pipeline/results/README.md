# Results of experiment 54 used in the article

The percolation appendix: susceptibility exponent $\gamma$ on $\mathbb Z^4$.

Each folder holds the small output files of one study (see `ARTICLE.md`, "The pipeline
and its files"): `pilot.json`, `constants.json`, `plan.json`, `final.json`, `answer.json`,
`local_slope.json` and `report.md`. The samples themselves are not published. Paths
inside them are relative to the repository root.

| study | sampler | scales | $n$ per scale | replicates | long-run seed | spawn key | drawn | wall clock | host |
|---|---|---|---|---|---|---|---|---|---|
| `gsusc_d4` | `percolation_susceptibility_explore` | 16..512 | 71,374,323 | 5 | `2026110810` | - | 2026-11-08 | 10.0 h | missouri |

`drawn` is the date of `final.json`; `answer.json` may be newer, when `report.py` was rerun
on the same draws after a change to the report. "spawn key" is what `run.py --spawn-key`
needs: the long run drew replicate $k$ from child `(key, k)` of the seed. Hosts: purus and xingu have an Intel Core i9-13900K and an NVIDIA RTX 5090; missouri and orinoco have an RTX 5090 (their CPU is not recorded).

## How the studies were run

From this experiment's `README.md`:

```bash
D=experiments/54_perc_gamma_d4_explore_pipeline/data
python3 src/study/pilot.py -meta experiments/54_perc_gamma_d4_explore_pipeline/recipes/samples_pilot.json \
    --study gsusc_d4 --data-root $D --replicates 5 --seed 2026110854
python3 src/study/plan.py --study gsusc_d4 --data-root $D --time 10h --replicates 5 \
    --max-scale 512 --throughput 314057929 --accept
python3 src/study/run.py --study gsusc_d4 --data-root $D --seed 2026110810
python3 src/study/report.py --study gsusc_d4 --data-root $D
```

`--throughput` is the pace measured on missouri, so 10 h is wall clock there. This study has no `local_slope.json`: `local_slope.py` was not run on it.

## Drawing a long run again

`run.py` writes into the study's folder, so copy the folder to `data/` first:

```bash
D=experiments/54_perc_gamma_d4_explore_pipeline/data
cp -r experiments/54_perc_gamma_d4_explore_pipeline/results/<study> $D/
python3 src/study/run.py --study gsusc_d4 --data-root $D --seed 2026110810
python3 src/study/report.py --study <study> --data-root $D
```
