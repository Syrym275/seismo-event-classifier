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

## Results (test year 2023)
Event-level ROC-AUC, mean +/- std over 3 seeds. Two versions of the test labels are shown, see "Label problem" below.

| Model | Catalog labels | Without the 2 problem months | Trace level, catalog labels |
|---|---|---|---|
| **Waveform CNN + spectrogram CNN, averaged** | **0.942 +/- 0.001** | **0.969** | **0.933 +/- 0.003** |
| Waveform CNN from scratch | 0.935 +/- 0.002 | 0.958 | 0.916 +/- 0.006 |
| Waveform CNN, PNW pretraining (set C), then fine-tuning | 0.935 +/- 0.004 | 0.956 | 0.914 +/- 0.010 |
| Spectrogram CNN from scratch | 0.931 +/- 0.003 | 0.960 | 0.922 +/- 0.004 |
| Waveform CNN, self-supervised pretraining, then fine-tuning | 0.928 +/- 0.004 | 0.950 | 0.904 +/- 0.004 |
| Gradient boosting on 36 physics features (1 run) | 0.920 | 0.942 | 0.889 |
| Waveform CNN trained on PNW only, no Asia data (set C) | 0.742 +/- 0.008 | 0.757 | 0.719 +/- 0.012 |

The combined model reaches a balanced accuracy of 0.90 and an F1 score of 0.89 for explosions (catalog labels, threshold
chosen on 2022).

![Model comparison](figures/08_model_comparison.png)

### Label problem in January and December 2023
The catalog very likely misses many mine blasts in two months of the test year. In December 2023, 109 events labeled
"earthquake" within 15 km of known mines happened by day (8:00-20:00) and only 3 at night, while the number of labeled
blasts fell from about 200 to 55. Real earthquakes do not follow working hours. The other 58 months of 2019-2023 look
normal. This explains most of the score drop from 2022 (0.980) to 2023 (0.942).

We noticed the problem through the model's most confident errors, but the rule that finds the months (near a mine and in
working hours) uses no model output. **The scores with catalog labels stay our main result**; the second column shows how
much the labels matter. Code: `label_audit.py`.

![Label audit](figures/07_label_audit.png)

### Regions the model has never seen
We removed one region from training and tested on it. The control was trained on the same number of events, with the
region included. Waveform CNN from scratch, event-level ROC-AUC without the 2 problem months:

| Region | Region included | Region never seen |
|---|---|---|
| Kyrgyzstan | 0.944 | 0.774 |
| Tajikistan (only 36 explosions) | 0.705 | 0.647 |
| Kazakhstan | 0.884 | 0.551 |
| Northern Xinjiang | 0.958 | 0.451 |

**The model needs local training data.** In a new region it loses much of its skill, with or without PNW pretraining.
Gradient boosting fails there too (0.65 on average).

### Adapting to a new region
The waveform CNN that never saw a region, fine-tuned on labeled events of that region (mean of 3 runs, without the 2 problem
months). Code: `adapt_region.py`.

| Region | Never seen | 100 events | 300 events | 1,000 events | All events |
|---|---|---|---|---|---|
| Kyrgyzstan | 0.774 | 0.864 | 0.888 | 0.934 | 0.966 |
| Northern Xinjiang | 0.451 | 0.890 | 0.943 | 0.952 | 0.966 |
| Kazakhstan | 0.551 | 0.868 | 0.873 | 0.895 | 0.903 |
| Tajikistan | 0.647 | 0.612 | 0.711 | 0.774 | 0.876 |
| Average | 0.606 | 0.808 | 0.854 | 0.889 | 0.928 |
| Average, new model on the same events | | 0.777 | 0.817 | 0.884 | 0.943 |

Starting from our model helps a little when there are few local events. With all events a new model is as good or better.

### When does PNW pretraining help?
Event-level ROC-AUC when only part of the Asia training events is used (catalog labels):

| Share of Asia training events | Scratch | PNW pretraining | Self-supervised |
|---|---|---|---|
| 5% | 0.867 | **0.886** | 0.868 |
| 10% | 0.885 | 0.894 | 0.873 |
| 25% | 0.910 | 0.906 | 0.907 |
| 50% | 0.925 | 0.926 | 0.916 |
| 100% | 0.935 | 0.935 | 0.928 |

The table shows the mean of 3 runs. When the predictions of the 3 runs are averaged first, the gain at 5% is +0.013 (95%
interval +0.007 to +0.018). At 10% and above the interval includes zero, so the gain could be chance. Four other ways to
fine-tune (smaller learning rate, frozen or slower early layers, only the last layer) were not better.

### Limitations
- The model does not transfer to new regions, and the same stations and mines appear in training and test years.
- Labels come from agency catalogs, and nearly all are marked "suspected". Besides the two problem months, single labels in
  any year may be wrong.
- Events below magnitude 2 are the hardest.
- Mining blasts are recorded farther away than earthquakes, so we also report results per distance band.

All tables are in `results_spark/analysis/` and `results_spark3/analysis/`, all figures in `figures/`.

## Code
| File | What it does |
|---|---|
| `sd_common.py` | shared loading, splits, preprocessing and metrics (use it for every new model) |
| `train_cnn.py` | CNN training: scratch, PNW pretraining, fine-tuning modes, data fractions, seeds, unseen regions |
| `spec_model.py` | the spectrogram CNN |
| `ssl_pretrain.py` | self-supervised (SimCLR) pretraining on Asia waveforms |
| `run_overnight.sh`, `run_heavy.sh`, `run_batch3.sh` | run the experiment batches on a GPU machine |
| `analyze_results.py`, `analyze_batch3.py` | summary tables from a results folder |
| `ensemble_threshold.py` | threshold and metrics of the combined model |
| `label_audit.py` | finds months with missing blast labels |
| `pipeline.py` | one script from an event to a decision, and monthly monitoring |
| `service.py`, `web/`, `Dockerfile`, `docker-compose.yml` | the pipeline as an API with a web page, in a container |
| `models/`, `demo_events/` | the two trained networks and the example events of the service |
| `adapt_region.py`, `region_classic.py` | adaptation to new regions, gradient boosting on new regions |
| `compress_test.py` | size and quality with fewer bits per weight |
| `more_models.py`, `run_batch4.sh` | further network types and ablations (experimental, not fully evaluated) |
| `figures/` | all figures, the scripts that draw them and a guide |
| `download_asia.py` | builds one year of the Central Asia dataset: ISC events, station choice, FDSN download, 90 s cut at 50 Hz |
| `check_asia_dataset.py` | quality checks for one year of the Asia dataset |
| `eda_dataset.py` | analysis of labels, metadata, features and drift; writes the tables in `eda/` |
| `show_example.py` | prints one real event with its traces |
| `baseline_classic.py` | 36 physics features, P/S rule, logistic regression and gradient boosting; trace, event and distance-band evaluation |
| `pnw/analyze_pnw_metadata.py`, `pnw/compare_pnw_asia.py` | PNW metadata analysis and comparison with Central Asia |
| `pnw/pnw_pretrain_analysis.py`, `pnw/extract_pnw_subset.py` | select pretraining sets A-E and extract P-aligned waveforms in the Asia format |
| `pnw/compat_out/`, `pnw/pretrain_out/` | saved PNW comparison and candidate-selection tables; see [PNW guide](pnw/README.md) for reproduction |

## Service: API and web page
```
docker compose up --build        # then open http://localhost:8000
```
Without Docker: `pip install -r requirements-service.txt`, then `uvicorn service:app --port 8000`.

| Address | Purpose |
|---|---|
| `GET /` | web page: choose an event, see the decision |
| `POST /predict` | time, latitude, longitude, depth -> earthquake, blast or sent to an analyst |
| `GET /latest` | newest events in our regions (EMSC) |
| `GET /history` | last answers of the service |
| `GET /health`, `GET /docs` | status and API description |

A new event takes about 10 to 30 seconds, because its recordings are downloaded first. The three real examples on the page
also work offline. The service runs on one computer, handles one event at a time and has no login, so it is not meant for the
public internet.

## How to run
```
pip install -r requirements.txt
python train_cnn.py scratch --quick          # small test
python train_cnn.py all --seeds 0,1,2        # scratch + pretraining and fine-tuning for all PNW sets
python ssl_pretrain.py                       # self-supervised pretraining
python train_cnn.py ft_SSL --seeds 0,1,2
python train_cnn.py spec_scratch --seeds 0,1,2                 # spectrogram CNN
python train_cnn.py scratch --holdout kz,kg,xj,tj --seeds 0,1,2   # unseen regions; add --control for the control
python analyze_results.py results
```
The prediction pipeline uses the two trained networks in `models/`. `monitor` also needs the test predictions of the training
runs, which are shared separately:
```
python pipeline.py latest --count 1      # newest event in our regions
python pipeline.py predict --time 2023-06-22T07:24:52 --lat 49.956 --lon 78.682
python pipeline.py monitor               # compare predictions with catalog labels, month by month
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
| 19 Dec | Unseen regions, fine-tuning modes, spectrogram CNN |
| 23 Dec | Combined model evaluated, label problem found, figures |
| 25 Dec | Prediction pipeline with monitoring, adaptation to new regions, compression test |
| 26 Dec | API and web page, deployed locally with Docker |

**Next:** comparison with the published QuakeXNet model, automatic retraining.

## Data sources
- ISC Bulletin, International Seismological Centre
- FDSN archives (EarthScope, GFZ), networks II, IU, KC, KR, KZ, CK
- PNW-ML: Ni et al. (2023)
- Tools: ObsPy, SeisBench, PyTorch, scikit-learn
