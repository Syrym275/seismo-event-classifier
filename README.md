# Quake or Blast: Seismic Event Classifier for Central Asia

Was it an **earthquake** or an **explosion** in a mine? Our model decides from the ground motion alone, in under 30 seconds after
it gets an event. When it is not sure, it sends the event to an analyst.

| | |
|---|---|
| **Dataset, built by us** | 88,276 recordings of 37,942 events in Central Asia, 2019-2023 |
| **Models trained** | **303** (277 neural networks, 26 simple models), [listed one by one](docs/all_models.csv) |
| **Final model** | the average of a waveform CNN and a spectrogram CNN |
| **Score on a later year (2023)** | ROC-AUC **0.942**, balanced accuracy 0.90, F1 0.89. Baseline with physics features: 0.920 |
| **Working system** | API, web page and explanations, in Docker |

**Everything we tried and why most of it is not in the final model: [docs/EXPERIMENTS.md](docs/EXPERIMENTS.md)**

## Where to find what
| Topic | Place |
|---|---|
| Problem, relevance, related work, novelty | [below](#problem-and-relevance) |
| Data sources, collection, preprocessing | [Data](#data), `download_asia.py`, `sd_common.py`, `eda/`, [pnw/README.md](pnw/README.md) |
| Algorithms and why we chose them | [Method](#method), [docs/EXPERIMENTS.md](docs/EXPERIMENTS.md) |
| Results, limitations | [Results](#results), [Limitations](#limitations-and-next-steps) |
| System design, from prediction to decision | [System](#system) |
| Charts | [figures/](figures/README.md) |
| Failed ideas, unfinished work, reasons | [docs/EXPERIMENTS.md](docs/EXPERIMENTS.md) |
| Who did what | [Team](#team) |

## Try it without the dataset
```
docker compose up --build        # then open http://localhost:8000
```
Three real events are included and also work offline. Without Docker: `pip install -r requirements-service.txt`, then
`uvicorn service:app --port 8000`. Tests: `python -m unittest discover tests`.

## Problem and relevance
Seismic stations record earthquakes, but also thousands of blasts in mines: about 6,000 per year in Kazakhstan alone [1]. Both can
look alike, and mining companies do not always report their blasts, so analysts have to tell them apart [2].

- **Safety:** blasts that are counted as earthquakes distort the maps that show how dangerous a region is.
- **Security:** a hidden nuclear test must be told apart from an ordinary blast.
- **Work of analysts:** clear events can be labeled automatically, so that people look at the unclear ones.

### Related work
| Study | Region | Method | Result |
|---|---|---|---|
| Linville et al. 2019 [3] | Utah, USA | CNN and recurrent network | over 98% agreement with analysts |
| Tang et al. 2020 [4] | Tianshan | support vector machine | over 99% accuracy |
| Kong et al. 2022 [5] | tested on new regions | neural network with physics features | better in new regions than deep learning alone |
| Kharita et al. 2025 [6] | US Pacific Northwest | CNNs, random forest | over 92% accuracy, 4 classes |
| **This project** | Central Asia | two CNNs, averaged | 0.942 ROC-AUC on a later year |

The scores use different data, classes and tests, so they cannot be ranked directly.

### What is new
Neural networks for this task already exist, so we do not claim a new type of model. New are:
1. **A labeled dataset for Central Asia**, built from public sources. We found no public one that is ready for machine learning.
2. **A measured answer to when foreign data helps:** 5 US data sets, 5 ways to fine-tune, self-supervised pretraining.
3. **Strict tests:** a later year, regions the model has never seen with a control of the same size, 3 runs for each network setting.
4. **A problem in the official catalog:** two months of 2023 very likely contain wrong labels.

## Data
| Dataset | Recordings | Events | Explosions (events) |
|---|---|---|---|
| Central Asia 2019-2023, from the ISC catalog and FDSN archives | 88,276 | 37,942 | 34% |
| US Pacific Northwest, part of PNW-ML, for pretraining | 64,949 | 32,257 | 15% |

- **One example:** one event at one station, 90 s, 3 directions, 50 values per second.
- **Split by year:** train 2019-2021, validation 2022, test 2023. An event is never in two parts.
- **Preprocessing:** drop recordings with gaps or missing directions, filter to 1-20 Hz, divide by the maximum.
- **Not used as input:** location, depth, time, magnitude. Depth alone separates the classes with 0.83, because of how the
  catalog is filled in. A model would learn that instead of the signal.

The datasets are too large for GitHub (7.8 GB) and are shared separately. `download_asia.py` rebuilds the Central Asia dataset from
the public archives. Folder layout:
```
data/asia_2019/dataset/{metadata.csv, waveforms.hdf5}     (same for 2020-2023)
data/pnw/pnw_pretrain/{metadata.csv, waveforms.hdf5}
```

## Method
| Model | Input | Role |
|---|---|---|
| Gradient boosting | 36 physics features: ratios of P wave, S wave and noise in 4 frequency bands | baseline |
| Waveform CNN, 6 residual blocks, 1.7 million parameters | the signal itself | half of the final model |
| Spectrogram CNN, 4 residual blocks, 1.0 million parameters | the signal as frequencies over time | half of the final model |

**Why CNNs?** The S wave arrives at a different time in every recording, and a sliding filter finds a pattern wherever it is. We did
not finish our tests of recurrent networks and transformers, so we do not claim that they are worse.

**Metric:** ROC-AUC per event. It needs no threshold and does not depend on the share of explosions, which changes from year to
year. Plain accuracy would mislead, because 66% of our events are earthquakes. All thresholds were chosen on 2022.

![Networks](figures/29_network_architecture.png)

## Results
ROC-AUC per event on the test year 2023, mean +/- standard deviation of 3 runs:

| Model | Catalog labels | Without the 2 problem months |
|---|---|---|
| **Waveform CNN + spectrogram CNN, averaged (final)** | **0.942 +/- 0.001** | **0.969** |
| The same with US pretraining | 0.942 +/- 0.001 | 0.967 |
| Waveform CNN from scratch | 0.935 +/- 0.002 | 0.958 |
| Waveform CNN, US pretraining, then fine-tuning | 0.935 +/- 0.004 | 0.956 |
| Spectrogram CNN from scratch | 0.931 +/- 0.003 | 0.960 |
| Waveform CNN, self-supervised pretraining, then fine-tuning | 0.928 +/- 0.004 | 0.950 |
| Gradient boosting on 36 physics features (1 run) | 0.920 | 0.942 |
| Logistic regression on 36 physics features (1 run) | 0.755 | 0.778 |
| Waveform CNN trained on US data only | 0.742 +/- 0.008 | 0.757 |

![Model comparison](figures/08_model_comparison.png)

1. **Two views are better than one.** Without either network the score falls by 0.008 to 0.010.
2. **US data helps only when local data is scarce:** 0.886 against 0.867 with 5% of our training events, no difference with all.
3. **The model needs local data.** In a region it has never seen, the waveform CNN falls to 0.61 on average. After fine-tuning on 100
   local events it reaches 0.81, on all local events 0.93.
4. **Two months of the test year very likely have wrong labels.** In December 2023, 109 "earthquakes" near mines happened by day and
   3 at night, and real earthquakes do not follow working hours. This explains most of the drop from 2022 (0.980) to 2023. The
   score with the catalog labels (0.942) stays our main result.

Details, tables and the ideas that did not work: [docs/EXPERIMENTS.md](docs/EXPERIMENTS.md).

![All trained models](figures/39_all_models.png)

## System
![System architecture](figures/32_system_architecture.png)

**From prediction to decision.** Below 0.22 the event is labeled earthquake, above 0.96 explosion, and in between it goes to an analyst.
On 2023 without the two problem months, about 65 of 100 events were labeled automatically, and 2 of these 65 were wrong. Events
outside our regions or without a usable signal always go to an analyst.

| Address | Purpose |
|---|---|
| `GET /` | web page: choose an event, see the decision and why it was made |
| `POST /predict` | time, latitude, longitude, depth -> earthquake, blast or sent to an analyst |
| `GET /explain/{event_id}` | which parts of the signal decided? Hides them one by one |
| `GET /latest` | newest events in our regions (EMSC) |
| `GET /history` | last answers of the service |
| `GET /health`, `GET /docs` | status and API description |

A new event takes about 10 to 30 seconds, because its recordings are downloaded first. `pipeline.py monitor` compares the predictions
with later catalog labels, month by month. The service runs on one computer, handles one event at a time and has no login, so
it is not meant for the public internet.

## Limitations and next steps
- **New regions:** the model needs labeled local events first. The same stations and mines appear in training and test years.
- **Labels:** they come from agency catalogs, and nearly all are marked "suspected". Single labels in any year may be wrong.
- **Small events:** below magnitude 2 the score is lowest (0.91 against 0.98 at magnitude 2.5-3.5, without the 2 problem months).
- **Distance:** mining blasts are recorded farther away than earthquakes, so we also report results per distance band.
- **Next:** finish the tests of other network types, compare with the published QuakeXNet model, retrain automatically.

## Team
The main ideas and decisions came from the whole team: the research question, the split by year, the choice of the final model and
the tests on new regions. The work was divided into three parts:

| Member | Part | Files |
|---|---|---|
| [Dias-git](https://github.com/Dias-git) | Central Asia dataset: collection from ISC and FDSN, cleaning, quality checks, analysis of labels, shortcuts and drift | `download_asia.py`, `check_asia_dataset.py`, `eda_dataset.py`, `show_example.py`, `eda/` |
| [Yersaiyn01](https://github.com/Yersaiyn01) | US data: analysis, comparison with Asia, 5 pretraining sets, extraction with tests. Baseline: 36 physics features, P/S rule, logistic regression, gradient boosting | `pnw/`, `baseline_classic.py`, `tests/test_baseline.py` |
| [Syrym275](https://github.com/Syrym275) | Shared code, neural networks, pretraining and fine-tuning experiments, evaluation, label audit, pipeline, service | `sd_common.py`, `train_cnn.py`, `spec_model.py`, `ssl_pretrain.py`, `label_audit.py`, `pipeline.py`, `service.py`, `figures/` |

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
| `explain.py` | why did the networks decide like this? Hides parts of a recording and measures the change |
| `models/`, `demo_events/` | the two trained networks and the example events of the service |
| `adapt_region.py`, `region_classic.py` | adaptation to new regions, gradient boosting on new regions |
| `compress_test.py` | size and quality with fewer bits per weight |
| `more_models.py`, `run_batch4.sh` | further network types and ablations (training started, not evaluated) |
| `make_model_table.py` | one row for each of the 303 trained models: `docs/all_models.csv` |
| `tests/` | tests of the baseline, the API and the explanations |
| `figures/` | all figures, the scripts that draw them and a guide |
| `download_asia.py` | builds one year of the Central Asia dataset: ISC events, station choice, FDSN download, 90 s cut at 50 Hz |
| `check_asia_dataset.py` | quality checks for one year of the Asia dataset |
| `eda_dataset.py` | analysis of labels, metadata, features and drift; writes the tables in `eda/` |
| `show_example.py` | prints one real event with its traces |
| `baseline_classic.py` | 36 physics features, P/S rule, logistic regression and gradient boosting; trace, event and distance-band evaluation |
| `pnw/analyze_pnw_metadata.py`, `pnw/compare_pnw_asia.py` | PNW metadata analysis and comparison with Central Asia |
| `pnw/pnw_pretrain_analysis.py`, `pnw/extract_pnw_subset.py` | select pretraining sets A-E and extract P-aligned waveforms in the Asia format |
| `pnw/compat_out/`, `pnw/pretrain_out/` | saved PNW comparison and candidate-selection tables; see [PNW guide](pnw/README.md) for reproduction |

All tables are in `results_spark/analysis/`, `results_spark3/analysis/` and `results_adapt/`.

## Repeat the training
Needs the datasets and a GPU. The code consists of scripts, there are no notebooks.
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
| 28 Dec | Explanations on the web page, list of all experiments and models |

## Sources
**Data:** ISC Bulletin, International Seismological Centre. FDSN archives (EarthScope, GFZ), networks II, IU, KC, KR, KZ, CK.
PNW-ML: Ni et al. (2023), Seismica. **Tools:** ObsPy, SeisBench, PyTorch, scikit-learn, FastAPI, Docker.

1. Aristova, Sokolova, Velikanov (2022). Induced seismicity in the areas of coal deposits of Eastern Kazakhstan (in Russian). Bulletin of the Institute of Seismology, NAS KR, 2(20).
2. Mikhailova, Sokolova, Poleshko (2020). Historical and modern seismicity of the Semipalatinsk Test Site. Izvestiya, Atmospheric and Oceanic Physics, 56(8).
3. Linville, Pankow, Draelos (2019). Deep learning models augment analyst decisions for event discrimination. Geophysical Research Letters, 46.
4. Tang, Zhang, Wen (2020). Support vector machine classification of seismic events in the Tianshan orogenic belt. JGR Solid Earth.
5. Kong et al. (2022). Combining deep learning with physics based features in explosion-earthquake discrimination. arXiv:2203.06347
6. Kharita et al. (2025). Exploration of machine learning methods to seismic event discrimination in the Pacific Northwest. arXiv:2510.23795
