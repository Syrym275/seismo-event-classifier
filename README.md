# Quake or Blast: Seismic Event Classifier for Central Asia

Given the recording of a seismic event at one station, decide whether it was an **earthquake** or an **explosion**
(mostly mining blasts). We also test whether a model pretrained on data from the US Pacific Northwest (PNW) helps in
Central Asia, where labeled data is scarcer.

- **Input:** 90 s of ground motion, 3 components (Z, N, E), 50 Hz. No location, depth, time or magnitude, because
  those give the answer away through catalog conventions instead of the signal.
- **Output:** probability of explosion per station, averaged over stations for each event.

## Data
| Dataset | Traces | Events | Explosion share (events) |
|---|---|---|---|
| Central Asia 2019-2023 (built from the ISC catalog and FDSN archives) | 88,276 | 37,942 | 34% |
| US Pacific Northwest (subset of PNW-ML, for pretraining) | 64,949 | 32,257 | 15% |

Split by year, so an event is never in two splits: **train 2019-2021, validation 2022, test 2023**.
The datasets are too large for GitHub (7.8 GB) and are shared separately. Put them in the repository folder:
```
data/asia_2019/dataset/{metadata.csv, waveforms.hdf5}     (same for 2020-2023)
data/pnw/pnw_pretrain/{metadata.csv, waveforms.hdf5}
```

## Results (test year 2023, ROC-AUC, mean +/- std over 3 seeds)
| Model | Event level | Trace level |
|---|---|---|
| CNN from scratch | 0.935 +/- 0.002 | 0.916 +/- 0.006 |
| CNN, PNW pretraining (set C), then fine-tuning | 0.935 +/- 0.004 | 0.914 +/- 0.010 |
| CNN, self-supervised pretraining, then fine-tuning | 0.928 +/- 0.004 | 0.904 +/- 0.004 |
| Gradient boosting on 36 physics features (1 run) | 0.920 | 0.889 |
| CNN trained on PNW only, no Asia data (set C) | 0.742 +/- 0.008 | 0.719 +/- 0.012 |

Event-level ROC-AUC when only part of the Asia training events is used:

| Share of Asia training events | Scratch | PNW pretraining | Self-supervised |
|---|---|---|---|
| 5% | 0.867 | **0.886** | 0.868 |
| 10% | 0.885 | **0.894** | 0.873 |
| 25% | 0.910 | 0.906 | 0.907 |
| 50% | 0.925 | 0.926 | 0.916 |
| 100% | 0.935 | 0.935 | 0.928 |

**What we see so far:** PNW pretraining helps when there are few local labels and makes no difference with the full
training set. All tables are in `results_spark/analysis/`.

**Limitations:** the same stations (and probably the same mines) appear in training and test years, so performance in
new regions is not tested yet. Labels come from agency catalogs and many are marked "suspected". Mining blasts are
recorded farther away than earthquakes, so we also report results per distance band.

## Code
| File | What it does |
|---|---|
| `sd_common.py` | shared loading, splits, preprocessing and metrics (use it for every new model) |
| `train_cnn.py` | CNN: scratch, PNW pretraining, fine-tuning, data fractions, seeds |
| `ssl_pretrain.py` | self-supervised (SimCLR) pretraining on Asia waveforms |
| `run_overnight.sh`, `run_heavy.sh` | run the experiment batches on a GPU machine |
| `analyze_results.py` | summary tables from a results folder |
| `download_asia.py` | builds one year of the Central Asia dataset: ISC events, station choice, FDSN download, 90 s cut at 50 Hz |
| `check_asia_dataset.py` | quality checks for one year of the Asia dataset |
| `eda_dataset.py` | analysis of labels, metadata, features and drift; writes the tables in `eda/` |
| `show_example.py` | prints one real event with its traces |
| `baseline_classic.py` | 36 physics features, P/S rule, logistic regression and gradient boosting; trace, event and distance-band evaluation |
| `pnw/analyze_pnw_metadata.py`, `pnw/compare_pnw_asia.py` | PNW metadata analysis and comparison with Central Asia |
| `pnw/pnw_pretrain_analysis.py`, `pnw/extract_pnw_subset.py` | select pretraining sets A-E and extract P-aligned waveforms in the Asia format |
| `pnw/compat_out/`, `pnw/pretrain_out/` | saved PNW comparison and candidate-selection tables; see [PNW guide](pnw/README.md) for reproduction |

## How to run
```
pip install -r requirements.txt
python train_cnn.py scratch --quick          # small test
python train_cnn.py all --seeds 0,1,2        # scratch + pretraining and fine-tuning for all PNW sets
python ssl_pretrain.py                       # self-supervised pretraining
python train_cnn.py ft_SSL --seeds 0,1,2
python analyze_results.py results
```
Results are written to `results/<experiment>/`. Finished experiments are skipped; use `--force` to repeat them.

## Contributing
Work on your own branch and open a pull request to `main`. Put each new model in its own file, and load data and compute
metrics with `sd_common.py` so that results stay comparable. Choose models on 2022; use 2023 only for the final score.

## Project timeline
Development started in November 2026. The code was moved to GitHub in December, so earlier steps are not in the commit
history.

| Date (2026) | Step |
|---|---|
| 22-25 Nov | PNW data analysis, comparison with Asia, 5 pretraining sets extracted |
| 28-30 Nov | Central Asia dataset for 2019-2023 built and checked |
| 3 Dec | Classic baseline; first CNN, pretraining and fine-tuning runs |
| 4-5 Dec | 3 seeds, self-supervised pretraining, learning curves, earthquake undersampling |
| 7 Dec | Analysis of labels, metadata and features |

**Next:** comparison with the published QuakeXNet model, error analysis, API service.

## Data sources
- ISC Bulletin, International Seismological Centre
- FDSN archives (EarthScope, GFZ), networks II, IU, KC, KR, KZ, CK
- PNW-ML: Ni et al. (2023)
- Tools: ObsPy, SeisBench, PyTorch, scikit-learn
