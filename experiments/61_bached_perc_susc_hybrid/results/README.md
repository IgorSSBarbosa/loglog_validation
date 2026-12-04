# Results of experiment 61 used in the article

The percolation appendix: susceptibility exponent $\gamma$ on $\mathbb Z^5$, batched observable, CPU and GPU together.

Each folder holds the small output files of one study (see `ARTICLE.md`, "The pipeline
and its files"): `pilot.json`, `constants.json`, `plan.json`, `final.json`, `answer.json`,
`local_slope.json` and `report.md`. The samples themselves are not published. Paths
inside them are relative to the repository root.

| study | sampler | scales | $n$ per scale | replicates | long-run seed | spawn key | drawn | wall clock | host |
|---|---|---|---|---|---|---|---|---|---|
| `gsusc_d5_batched_n1m` | `percolation_susceptibility_hybrid` | 128..4096 | 112,644 | 5, 3 + 2 added | `2026111661` | - | 2026-11-18 | 7.0 h | purus |

`drawn` is the date of `final.json`; `answer.json` may be newer, when `report.py` was rerun
on the same draws after a change to the report. "spawn key" is what `run.py --spawn-key`
needs: the long run drew replicate $k$ from child `(key, k)` of the seed. Hosts: purus and xingu have an Intel Core i9-13900K and an NVIDIA RTX 5090; missouri and orinoco have an RTX 5090 (their CPU is not recorded).

## How the studies were run

From this experiment's `README.md` and `data/gsusc_d5_batched_n1m_more_chain.sh`. The pilot and plan commands were not recorded verbatim; their settings were:

- **Pilot:** recipe `recipes/samples_gsusc_d5_batched_n1m.json`, 5 replicates, seed 2026111361, cost re-probed.
- **Plan:** `--time 10h --d 1.8636677795597638` (the batched cost exponent: experiment 60's raw $d$ plus `batch_exponent`), 3 replicates.
- **Long run, report, checks:**

  ```bash
  D=experiments/61_bached_perc_susc_hybrid/data
  python3 -u src/study/run.py --study gsusc_d5_batched_n1m --data-root $D --seed 2026111661
  python3 -u src/study/report.py --study gsusc_d5_batched_n1m --data-root $D
  python3 -u src/study/local_slope.py --study gsusc_d5_batched_n1m --data-root $D --seed 2026111662
  ```

- **Two more replicates** (3 → 5): the same commands with `run.py ... --seed 2026111661 --more 2`.

## Drawing a long run again

`run.py` writes into the study's folder, so copy the folder to `data/` first:

```bash
D=experiments/61_bached_perc_susc_hybrid/data
cp -r experiments/61_bached_perc_susc_hybrid/results/<study> $D/
python3 src/study/run.py --study gsusc_d5_batched_n1m --data-root $D --seed 2026111661
python3 src/study/run.py --study gsusc_d5_batched_n1m --data-root $D --seed 2026111661 --more 2
python3 src/study/report.py --study <study> --data-root $D
```
