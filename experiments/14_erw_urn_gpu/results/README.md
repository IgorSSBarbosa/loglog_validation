# Results of experiment 14 used in the article

The Elephant Random Walk appendix: one study per $p$, two hours each.

Each folder holds the small output files of one study (see `ARTICLE.md`, "The pipeline
and its files"): `pilot.json`, `constants.json`, `plan.json`, `final.json`, `answer.json`,
`local_slope.json` and `report.md`. The samples themselves are not published. Paths
inside them are relative to the repository root.

| study | sampler | scales | $n$ per scale | replicates | long-run seed | spawn key | drawn | wall clock | host |
|---|---|---|---|---|---|---|---|---|---|
| `sweep_p0.05_2h` | `erw_urn_gpu` | 8192..262144 | 1,943,205,696 | 3 | `202610311400` | 1 | 2026-11-01 | 2.2 h | not recorded |
| `sweep_p0.15_2h` | `erw_urn_gpu` | 8192..262144 | 1,948,782,955 | 3 | `202610311402` | 1 | 2026-11-01 | 2.2 h | not recorded |
| `sweep_p0.1_2h` | `erw_urn_gpu` | 8192..262144 | 1,933,880,609 | 3 | `202610311401` | 1 | 2026-11-01 | 3.0 h | not recorded |
| `sweep_p0.25_2h` | `erw_urn_gpu` | 16384..524288 | 1,019,980,078 | 3 | `202610311403` | 1 | 2026-11-01 | 2.2 h | not recorded |
| `sweep_p0.2_2h` | `erw_urn_gpu` | 8192..262144 | 873,032,749 | 3 | `18729442417724517007776518807298360528` | 1 | 2026-10-15 | 56 min | not recorded |
| `sweep_p0.35_2h` | `erw_urn_gpu` | 16384..524288 | 976,603,483 | 3 | `202610311404` | 1 | 2026-11-01 | 2.1 h | not recorded |
| `sweep_p0.3_2h` | `erw_urn_gpu` | 16384..524288 | 346,399,341 | 3 | `313294082553599930240445346426578684487` | 1 | 2026-10-15 | 42 min | not recorded |
| `sweep_p0.45_2h` | `erw_urn_gpu` | 32768..1048576 | 513,919,544 | 3 | `202610311405` | 1 | 2026-11-01 | 2.1 h | not recorded |
| `sweep_p0.4_2h` | `erw_urn_gpu` | 8192..262144 | 639,588,223 | 3 | `86642809936569147804583196764930489165` | 1 | 2026-10-15 | 41 min | not recorded |
| `sweep_p0.55_2h` | `erw_urn_gpu` | 32768..1048576 | 479,817,600 | 3 | `202610311406` | 1 | 2026-11-01 | 2.0 h | not recorded |
| `sweep_p0.5_2h` | `erw_urn_gpu` | 16384..524288 | 440,251,670 | 3 | `231350868116599947770232765833748242043` | 1 | 2026-10-15 | 54 min | not recorded |
| `sweep_p0.65_2h` | `erw_urn_gpu` | 524288..16777216 | 31,515,624 | 3 | `202610311407` | 1 | 2026-11-01 | 2.0 h | not recorded |
| `sweep_p0.6_2h` | `erw_urn_gpu` | 65536..2097152 | 74,521,894 | 3 | `130390443380176446595532203513909619517` | 1 | 2026-10-15 | 35 min | not recorded |
| `sweep_p0.725_2h` | `erw_urn_gpu` | 4194304..134217728 | 1,445,696 | 3 | `308474024117050983585185524709565981859` | 1 | 2026-10-15 | 44 min | not recorded |
| `sweep_p0.75_2h` | `erw_urn_gpu` | 8388608..268435456 | 715,146 | 3 | `220133050324798733011077753885227403609` | 1 | 2026-10-15 | 42 min | not recorded |
| `sweep_p0.775_2h` | `erw_urn_gpu` | 4194304..134217728 | 1,523,686 | 3 | `245016123105541329762693281681067704189` | 1 | 2026-10-15 | 45 min | not recorded |
| `sweep_p0.7_2h` | `erw_urn_gpu` | 4194304..134217728 | 1,981,781 | 3 | `46924049959556765079563375254726492849` | 1 | 2026-10-15 | 59 min | not recorded |
| `sweep_p0.85_2h` | `erw_urn_gpu` | 2097152..67108864 | 7,633,510 | 3 | `202610311408` | 1 | 2026-11-01 | 2.0 h | not recorded |
| `sweep_p0.8_2h` | `erw_urn_gpu` | 4194304..134217728 | 1,364,796 | 3 | `267243965295085181000397022863118454730` | 1 | 2026-10-15 | 41 min | not recorded |
| `sweep_p0.95_2h` | `erw_urn_gpu` | 65536..2097152 | 259,598,830 | 3 | `202610311409` | 1 | 2026-11-01 | 2.1 h | not recorded |
| `sweep_p0.9_2h` | `erw_urn_gpu` | 131072..4194304 | 42,937,695 | 3 | `60654767957214335027162632351927290636` | 1 | 2026-10-15 | 40 min | not recorded |

`drawn` is the date of `final.json`; `answer.json` may be newer, when `report.py` was rerun
on the same draws after a change to the report. "spawn key" is what `run.py --spawn-key`
needs: the long run drew replicate $k$ from child `(key, k)` of the seed. Hosts: purus and xingu have an Intel Core i9-13900K and an NVIDIA RTX 5090; missouri and orinoco have an RTX 5090 (their CPU is not recorded).

## How the studies were run

Every study is one `autopilot.py` call made by `sweep_p.py`, which also sets `--max-scale` (see the script's docstring).

- $p = 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.725, 0.75, 0.775, 0.8, 0.9$: drawn first, by `sweep_p.py --tag 2h --time 2h` without `--seed`, so numpy drew the seed; `final.json` and the table above record it. The exact `--p` list of each call was not recorded.
- $p = 0.05, 0.1, 0.15, 0.25, 0.35, 0.45, 0.55, 0.65, 0.85, 0.95$: added later, one at a time, by this experiment's `run_p.sh`:

  ```bash
  bash experiments/14_erw_urn_gpu/run_p.sh <p> 2h <seed>
  ```

The figures, from this experiment's `README.md`:

```bash
D=experiments/14_erw_urn_gpu/data
for s in $(ls $D | grep -E '^sweep_p[0-9.]+_2h$'); do
  python3 src/estimate/omega_loglog.py --study $s --data-root $D; done
python3 experiments/14_erw_urn_gpu/plot_sweep.py --tag 2h --omega-loglog --article <out dir>
python3 experiments/14_erw_urn_gpu/plot_paths.py
```

## Drawing a long run again

`run.py` writes into the study's folder, so copy the folder to `data/` first:

```bash
D=experiments/14_erw_urn_gpu/data
cp -r experiments/14_erw_urn_gpu/results/<study> $D/
python3 src/study/run.py --study sweep_p0.05_2h --data-root $D --seed 202610311400 --spawn-key 1
python3 src/study/run.py --study sweep_p0.15_2h --data-root $D --seed 202610311402 --spawn-key 1
python3 src/study/run.py --study sweep_p0.1_2h --data-root $D --seed 202610311401 --spawn-key 1
python3 src/study/run.py --study sweep_p0.25_2h --data-root $D --seed 202610311403 --spawn-key 1
python3 src/study/run.py --study sweep_p0.2_2h --data-root $D --seed 18729442417724517007776518807298360528 --spawn-key 1
python3 src/study/run.py --study sweep_p0.35_2h --data-root $D --seed 202610311404 --spawn-key 1
python3 src/study/run.py --study sweep_p0.3_2h --data-root $D --seed 313294082553599930240445346426578684487 --spawn-key 1
python3 src/study/run.py --study sweep_p0.45_2h --data-root $D --seed 202610311405 --spawn-key 1
python3 src/study/run.py --study sweep_p0.4_2h --data-root $D --seed 86642809936569147804583196764930489165 --spawn-key 1
python3 src/study/run.py --study sweep_p0.55_2h --data-root $D --seed 202610311406 --spawn-key 1
python3 src/study/run.py --study sweep_p0.5_2h --data-root $D --seed 231350868116599947770232765833748242043 --spawn-key 1
python3 src/study/run.py --study sweep_p0.65_2h --data-root $D --seed 202610311407 --spawn-key 1
python3 src/study/run.py --study sweep_p0.6_2h --data-root $D --seed 130390443380176446595532203513909619517 --spawn-key 1
python3 src/study/run.py --study sweep_p0.725_2h --data-root $D --seed 308474024117050983585185524709565981859 --spawn-key 1
python3 src/study/run.py --study sweep_p0.75_2h --data-root $D --seed 220133050324798733011077753885227403609 --spawn-key 1
python3 src/study/run.py --study sweep_p0.775_2h --data-root $D --seed 245016123105541329762693281681067704189 --spawn-key 1
python3 src/study/run.py --study sweep_p0.7_2h --data-root $D --seed 46924049959556765079563375254726492849 --spawn-key 1
python3 src/study/run.py --study sweep_p0.85_2h --data-root $D --seed 202610311408 --spawn-key 1
python3 src/study/run.py --study sweep_p0.8_2h --data-root $D --seed 267243965295085181000397022863118454730 --spawn-key 1
python3 src/study/run.py --study sweep_p0.95_2h --data-root $D --seed 202610311409 --spawn-key 1
python3 src/study/run.py --study sweep_p0.9_2h --data-root $D --seed 60654767957214335027162632351927290636 --spawn-key 1
python3 src/study/report.py --study <study> --data-root $D
```
