# Results of experiment 47 used in the article

The percolation appendix: fractal dimension $d_f$ on $\mathbb Z^2$ and $\mathbb Z^3$ (largest cluster, GPU).

Each folder holds the small output files of one study (see `ARTICLE.md`, "The pipeline
and its files"): `pilot.json`, `constants.json`, `plan.json`, `final.json`, `answer.json`,
`local_slope.json` and `report.md`. The samples themselves are not published. Paths
inside them are relative to the repository root.

| study | sampler | scales | $n$ per scale | replicates | long-run seed | spawn key | drawn | wall clock | host |
|---|---|---|---|---|---|---|---|---|---|
| `pilot_c1_d2_n10m` | `percolation_c1_gpu` | 64..2048 | 1,242,215 | 5, 3 + 2 added | `2026111749` | - | 2026-11-18 | 2.1 h | not recorded |
| `pilot_c1_d3_n1m` | `percolation_c1_gpu` | 16..512 | 121,026 | 5 | `2026111848` | - | 2026-11-18 | 6.0 h | not recorded |

`drawn` is the date of `final.json`; `answer.json` may be newer, when `report.py` was rerun
on the same draws after a change to the report. "spawn key" is what `run.py --spawn-key`
needs: the long run drew replicate $k$ from child `(key, k)` of the seed. Hosts: purus and xingu have an Intel Core i9-13900K and an NVIDIA RTX 5090; missouri and orinoco have an RTX 5090 (their CPU is not recorded).

## How the studies were run

Pilot, then plan, then the long run, launched by hand.

- **Pilot** of `pilot_c1_d3_n1m`, from `data/pilot_c1_d3_n1m.sh`:

  ```bash
  python3 -u src/study/pilot.py -meta experiments/47_perc_c1_largest_cluster/recipes/samples_pilot_c1_d3_n1m.json \
      --study pilot_c1_d3_n1m --replicates 5
  ```

  The pilot of `pilot_c1_d2_n10m` was run the same way on `recipes/samples_pilot_c1_d2_n10m.json` (command not recorded).
- **Plan:** the commands were not recorded; `plan.json` holds the settings.
- **Long run, report, checks**, from `data/pilot_c1_d2_n10m_chain.sh` and `data/pilot_c1_d3_n1m_chain.sh`:

  ```bash
  D=experiments/47_perc_c1_largest_cluster/data
  python3 -u src/study/run.py --study pilot_c1_d2_n10m --data-root $D --seed 2026111749
  python3 -u src/study/report.py --study pilot_c1_d2_n10m --data-root $D
  python3 -u src/study/local_slope.py --study pilot_c1_d2_n10m --data-root $D --seed 2026111750
  python3 -u experiments/46_pipeline_erwurn_gpu/plot_pipeline.py --study $D/pilot_c1_d2_n10m
  # pilot_c1_d3_n1m: the same, with --seed 2026111848 and local_slope --seed 2026111849
  ```

- **Two more replicates** for `pilot_c1_d2_n10m` (3 → 5), from experiment 53's `data/more_d2_chain.sh`: the same four commands, with `run.py ... --seed 2026111749 --more 2`.

## Drawing a long run again

`run.py` writes into the study's folder, so copy the folder to `data/` first:

```bash
D=experiments/47_perc_c1_largest_cluster/data
cp -r experiments/47_perc_c1_largest_cluster/results/<study> $D/
python3 src/study/run.py --study pilot_c1_d2_n10m --data-root $D --seed 2026111749
python3 src/study/run.py --study pilot_c1_d2_n10m --data-root $D --seed 2026111749 --more 2
python3 src/study/run.py --study pilot_c1_d3_n1m --data-root $D --seed 2026111848
python3 src/study/report.py --study <study> --data-root $D
```
