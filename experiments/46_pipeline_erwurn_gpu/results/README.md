# Results of experiment 46 used in the article

The worked example of the article's Section "Simulations": every figure of that section comes from this one study.

Each folder holds the small output files of one study (see `ARTICLE.md`, "The pipeline
and its files"): `pilot.json`, `constants.json`, `plan.json`, `final.json`, `answer.json`,
`local_slope.json` and `report.md`. The samples themselves are not published. Paths
inside them are relative to the repository root.

| study | sampler | scales | $n$ per scale | replicates | long-run seed | spawn key | drawn | wall clock | host |
|---|---|---|---|---|---|---|---|---|---|
| `pipeline_p0.6_1h_missouri` | `erw_urn_gpu` | 32768..1048576 | 102,166,094 | 3 | `20261102` | 1 | 2026-10-29 | 26 min | missouri |

`drawn` is the date of `final.json`; `answer.json` may be newer, when `report.py` was rerun
on the same draws after a change to the report. "spawn key" is what `run.py --spawn-key`
needs: the long run drew replicate $k$ from child `(key, k)` of the seed. Hosts: purus and xingu have an Intel Core i9-13900K and an NVIDIA RTX 5090; missouri and orinoco have an RTX 5090 (their CPU is not recorded).

## How the studies were run

One `autopilot.py` call (pilot, allocation, long run, report), then the figures. From this experiment's `README.md`, "Commands":

```bash
D=experiments/46_pipeline_erwurn_gpu/data
python3 -u src/study/autopilot.py -meta experiments/46_pipeline_erwurn_gpu/recipes/samples_pipeline_p0.6.json \
    --study pipeline_p0.6_1h_missouri --data-root $D --time 1h --replicates 3 --seed 20261102 \
    --max-scale 268435456 --no-progress
python3 experiments/46_pipeline_erwurn_gpu/plot_pipeline.py --study $D/pipeline_p0.6_1h_missouri
python3 experiments/46_pipeline_erwurn_gpu/plot_aic.py --study $D/pipeline_p0.6_1h_missouri
```

`report.py` was rerun on the same draws after later changes to the report (`answer.json`'s date).

## Drawing a long run again

`run.py` writes into the study's folder, so copy the folder to `data/` first:

```bash
D=experiments/46_pipeline_erwurn_gpu/data
cp -r experiments/46_pipeline_erwurn_gpu/results/<study> $D/
python3 src/study/run.py --study pipeline_p0.6_1h_missouri --data-root $D --seed 20261102 --spawn-key 1
python3 src/study/report.py --study <study> --data-root $D
```
