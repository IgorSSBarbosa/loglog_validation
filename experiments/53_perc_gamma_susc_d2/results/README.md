# Results of experiment 53 used in the article

The percolation appendix: susceptibility exponent $\gamma$ on $\mathbb Z^2$, batched observable.

Each folder holds the small output files of one study (see `ARTICLE.md`, "The pipeline
and its files"): `pilot.json`, `constants.json`, `plan.json`, `final.json`, `answer.json`,
`local_slope.json` and `report.md`. The samples themselves are not published. Paths
inside them are relative to the repository root.

| study | sampler | scales | $n$ per scale | replicates | long-run seed | spawn key | drawn | wall clock | host |
|---|---|---|---|---|---|---|---|---|---|
| `pilot_gsusc_d2_layers_batched` | `percolation_susceptibility_layers` | 64..2048 | 108 | 5, 3 + 2 added | `2026111764` | - | 2026-11-18 | 6.3 h | not recorded |

`drawn` is the date of `final.json`; `answer.json` may be newer, when `report.py` was rerun
on the same draws after a change to the report. "spawn key" is what `run.py --spawn-key`
needs: the long run drew replicate $k$ from child `(key, k)` of the seed. Hosts: purus and xingu have an Intel Core i9-13900K and an NVIDIA RTX 5090; missouri and orinoco have an RTX 5090 (their CPU is not recorded).

## How the studies were run

Pilot, then plan, then the long run, launched by hand.

- **Pilot and plan:** the commands were not recorded. `pilot.json` gives the recipe (`recipes/samples_pilot_gsusc_d2_layers_batched.json`, 5 replicates) and `plan.json` the plan's settings (`--throughput 7600000`, 3 replicates).
- **Long run, report, checks**, from `data/pilot_gsusc_d2_layers_batched_chain.sh`:

  ```bash
  D=experiments/53_perc_gamma_susc_d2/data
  python3 -u src/study/run.py --study pilot_gsusc_d2_layers_batched --data-root $D --seed 2026111764
  python3 -u src/study/report.py --study pilot_gsusc_d2_layers_batched --data-root $D
  python3 -u src/study/local_slope.py --study pilot_gsusc_d2_layers_batched --data-root $D --seed 2026111765
  python3 -u experiments/46_pipeline_erwurn_gpu/plot_pipeline.py --study $D/pilot_gsusc_d2_layers_batched
  ```

- **Two more replicates** (3 → 5, to match the article's other runs), from `data/more_d2_chain.sh`: the same four commands, with `run.py ... --seed 2026111764 --more 2`.

## Drawing a long run again

`run.py` writes into the study's folder, so copy the folder to `data/` first:

```bash
D=experiments/53_perc_gamma_susc_d2/data
cp -r experiments/53_perc_gamma_susc_d2/results/<study> $D/
python3 src/study/run.py --study pilot_gsusc_d2_layers_batched --data-root $D --seed 2026111764
python3 src/study/run.py --study pilot_gsusc_d2_layers_batched --data-root $D --seed 2026111764 --more 2
python3 src/study/report.py --study <study> --data-root $D
```
