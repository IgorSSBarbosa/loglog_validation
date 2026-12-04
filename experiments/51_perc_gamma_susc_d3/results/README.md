# Results of experiment 51 used in the article

The percolation appendix: susceptibility exponent $\gamma$ on $\mathbb Z^3$. This is not the study this experiment's `README.md` reports (`gsusc_d3_x4_4h`).

Each folder holds the small output files of one study (see `ARTICLE.md`, "The pipeline
and its files"): `pilot.json`, `constants.json`, `plan.json`, `final.json`, `answer.json`,
`local_slope.json` and `report.md`. The samples themselves are not published. Paths
inside them are relative to the repository root.

| study | sampler | scales | $n$ per scale | replicates | long-run seed | spawn key | drawn | wall clock | host |
|---|---|---|---|---|---|---|---|---|---|
| `gsusc_d3_explore` | `percolation_susceptibility_explore` | 64..2048 | 213,343 | 5 | `2026110381` | - | 2026-11-04 | 10.0 h | not recorded |

`drawn` is the date of `final.json`; `answer.json` may be newer, when `report.py` was rerun
on the same draws after a change to the report. "spawn key" is what `run.py --spawn-key`
needs: the long run drew replicate $k$ from child `(key, k)` of the seed. Hosts: purus and xingu have an Intel Core i9-13900K and an NVIDIA RTX 5090; missouri and orinoco have an RTX 5090 (their CPU is not recorded).

## How the studies were run

Pilot, then plan, then the long run, launched by hand; only the long run's commands were recorded.

- **Pilot and plan:** not recorded. `pilot.json` gives the recipe and `plan.json` the plan's settings.
- **Long run:** started with $n = 158{,}784$, then relaunched on 2026-11-04 with the accepted plan's $n = 213{,}343$ (`data/gsusc_d3_explore_run8.log`); the published run is the relaunch:

  ```bash
  D=experiments/51_perc_gamma_susc_d3/data
  python3 src/study/run.py --study gsusc_d3_explore --data-root $D --seed 2026110381
  python3 src/study/report.py --study gsusc_d3_explore --data-root $D
  ```

  The seed is the one `final.json` records.

## Drawing a long run again

`run.py` writes into the study's folder, so copy the folder to `data/` first:

```bash
D=experiments/51_perc_gamma_susc_d3/data
cp -r experiments/51_perc_gamma_susc_d3/results/<study> $D/
python3 src/study/run.py --study gsusc_d3_explore --data-root $D --seed 2026110381
python3 src/study/report.py --study <study> --data-root $D
```
