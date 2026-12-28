# Experiments: everything we tried, and what we decided

The README shows the final result. This page shows the work behind it: **303 trained models**, what each group of
experiments asked, what came out, and why most of it is not part of the final model.

- One row per model: [all_models.csv](all_models.csv), made by `make_model_table.py`
- Summary tables: [results_spark/analysis](../results_spark/analysis), [results_spark3/analysis](../results_spark3/analysis),
  [results_adapt/summary.csv](../results_adapt/summary.csv)

![All trained models](../figures/39_all_models.png)

**How to read the scores.** Unless stated otherwise: ROC-AUC per event on the test year 2023 with the catalog labels, mean of 3
training runs with different random starts. "Clean months" means without January and December 2023, where the catalog misses
many blast labels (section 9). Averaging two networks was also better on the validation year 2022: 0.980 against 0.975 for the
waveform CNN alone. With US pretraining the average is equally good there (0.980), so we took the simpler version without it.

## 1. The count
| Group | Models | Question |
|---|---|---|
| Our data only | 9 | How good is a CNN without any foreign data? |
| US data only | 18 | Does a US model work here as it is? |
| US data, then ours | 30 | Does pretraining on US data help? Which US data, and which way to fine-tune? |
| Self-supervised, then ours | 3 | Can signals without labels replace US labels? |
| Self-supervised encoder | 1 | the pretrained network of the row above |
| Part of the training data (5-50%) | 66 | When is foreign data useful? |
| Fewer earthquakes in training | 6 | Does balancing the classes help? |
| Region tests | 72 | Does the model work in a region it has never seen? (48 CNNs, 24 gradient boosting) |
| Adaptation to a region | 96 | How many local events are enough? |
| Simple models | 2 | logistic regression and gradient boosting on physics features |
| **Total** | **303** | 277 neural networks and 26 simple models |

180 of the CNNs come from the main training batches, 96 from the adaptation runs. The logged training time of the 180 CNNs and
the self-supervised encoder is 13.8 GPU hours. Not counted: the P/S rule (nothing is trained), averages of two networks,
models after weight rounding, quick tests of the code, and the three unfinished network types in section 4.

## 2. In the final model
| Choice | Evidence | Why we kept it |
|---|---|---|
| Waveform CNN | 0.935 against 0.920 for gradient boosting | learns its own features from the signal |
| Spectrogram CNN | 0.931 alone | sees the same signal as frequencies over time |
| **Average of both** | **0.942**, clean months 0.969 | Without the spectrogram CNN the score falls by 0.010, without the waveform CNN by 0.008 (clean months). Both parts are needed |
| Two limits (0.22 and 0.96) instead of one threshold | about 65 of 100 events are labeled automatically, 2 of them wrong (clean months) | unclear events go to an analyst |
| Training on our data only | same score as with US pretraining | the simpler way to the same result |

![Ablation](../figures/35_ablation.png)

## 3. Tried and measured, but not in the final model
| # | Idea | Result | Decision and reason |
|---|---|---|---|
| 1 | **P/S rule**, the classic one-feature method | 0.671 | Not used. One ratio is not enough at these distances |
| 2 | **Logistic regression** on 36 physics features | 0.755 | Not used. The classes cannot be separated by a weighted sum of the features |
| 3 | **Gradient boosting** on 36 physics features | 0.920 | Kept as the baseline. Strong and quick, but below the CNNs |
| 4 | Gradient boosting **added** to the two CNNs | +0.001 (clean months) | Not used. A third model and 36 features for almost no gain |
| 5 | **US model without local data** | waveform CNN 0.724-0.742 (5 US sets), spectrogram CNN 0.829 (1 set) | Not used. A US model does not work here as it is |
| 6 | **US pretraining, then fine-tuning**, 5 US sets | 0.932-0.935 for the waveform CNN, 0.942 for the average of two | Not used. No gain with all our data. It helps when local data is scarce: 0.886 against 0.867 with 5% of the events |
| 7 | **Four other ways to fine-tune**: smaller learning rate, slower early layers, frozen early layers, last layer only | 0.928, 0.928, 0.927, 0.810 | Not used. Standard fine-tuning was better (0.935), so the method is not the reason why US data does not help |
| 8 | **Self-supervised pretraining** (SimCLR) on our signals | 0.928 | Not used. Slightly worse than training from scratch |
| 9 | **Fewer earthquakes** in training (60% kept) | 0.930 from scratch, 0.935 with US pretraining | Not used. No gain, because the loss already weights the classes |
| 10 | **Smaller learning rate** from scratch | 0.928 | Not used, worse |
| 11 | **Only the nearest station** instead of the average | -0.002 (clean months) | We keep the average. The difference is small |
| 12 | **8 bits per weight** instead of 32 | 2.8 MB instead of 11.0 MB, same score | Not needed yet. 11 MB is already small. Useful for a device at a station |

### When US data helps (rows 6 and 8)
| Share of our training events | From scratch | US pretraining | Self-supervised |
|---|---|---|---|
| 5% | 0.867 | **0.886** | 0.868 |
| 10% | 0.885 | 0.894 | 0.873 |
| 25% | 0.910 | 0.906 | 0.907 |
| 50% | 0.925 | 0.926 | 0.916 |
| 100% | 0.935 | 0.935 | 0.928 |

When the predictions of the 3 runs are averaged first, the gain at 5% is +0.013 (95% interval +0.007 to +0.018). From 10% on
the interval includes zero, so the gain could be chance.

![Learning curve](../figures/20_learning_curve.png)

## 4. Started but not finished
We do not use these for any claim.

| Idea | Status | Reason |
|---|---|---|
| **CNN + recurrent network, CNN + transformer, CNN + physics features** (`more_models.py`) | the code works and training was started, but it was stopped before 3 runs were done, and nothing was evaluated | We used the remaining time for the adaptation runs, which answer a more important question. So we cannot say that these networks are worse |
| **Ablation of training choices**: no filter, no augmentation, vertical direction only, no class weights (`train_cnn.py --ablate`) | code only | same reason |
| **Comparison with the published QuakeXNet model** | not done | It is not included in our version of SeisBench and needs its own setup |
| **Automatic retraining** | not built | It needs confirmed new labels, which arrive many months later. `pipeline.py monitor` shows when the quality falls |
| **A public server** | not done | The service has no login, so it only runs locally in Docker |

## 5. Left out on purpose
| Input or step | How well it separates the classes | Why we do not use it |
|---|---|---|
| Depth from the catalog | 0.83 alone | 96-98% of explosions are written as 0 km. The model would learn how the catalog is filled in |
| Time of day | 0.74 alone | Mines blast in working hours. Useful for an analyst, but a night blast or a day earthquake would be judged by the clock |
| Distance to the station | 0.67 alone | Blasts are recorded farther away in our data. We report the score per distance band instead |
| Location, magnitude | - | same reason: they describe the place and the catalog, not the signal |
| Correcting the wrong labels of 2023 | - | We cannot prove the type of a single event. The catalog labels stay our main result (0.942) |

![Shortcuts](../figures/06_shortcuts.png)

## 6. New regions
We removed one region from training and tested there. The control had the same number of training events, with the region
included. Clean months, mean of 3 runs:

| Model | Region | Kazakhstan | Kyrgyzstan | N. Xinjiang | Tajikistan | Average |
|---|---|---|---|---|---|---|
| Waveform CNN | included | 0.884 | 0.944 | 0.958 | 0.705 | 0.873 |
| Waveform CNN | never seen | 0.551 | 0.774 | 0.451 | 0.647 | 0.606 |
| Waveform CNN with US pretraining | included | 0.893 | 0.956 | 0.960 | 0.801 | 0.903 |
| Waveform CNN with US pretraining | never seen | 0.537 | 0.800 | 0.612 | 0.720 | 0.667 |
| Gradient boosting | included | 0.897 | 0.939 | 0.911 | 0.817 | 0.891 |
| Gradient boosting | never seen | 0.518 | 0.738 | 0.641 | 0.712 | 0.652 |

**No model works well in a region it has never seen.** Tajikistan has only 36 explosions in the test year, so its numbers are
uncertain.

### Adaptation: how many local events are enough?
The waveform CNN that never saw a region, fine-tuned on labeled events of that region. Clean months, mean of 3 runs:

| Region | Never seen | 100 events | 300 events | 1,000 events | All events |
|---|---|---|---|---|---|
| Kyrgyzstan | 0.774 | 0.864 | 0.888 | 0.934 | 0.966 |
| Northern Xinjiang | 0.451 | 0.890 | 0.943 | 0.952 | 0.966 |
| Kazakhstan | 0.551 | 0.868 | 0.873 | 0.895 | 0.903 |
| Tajikistan | 0.647 | 0.612 | 0.711 | 0.774 | 0.876 |
| Average | 0.606 | 0.808 | 0.854 | 0.889 | 0.928 |
| Average, new model on the same events | | 0.777 | 0.817 | 0.884 | 0.943 |

100 local events are enough for 0.86 or more in three of four regions. In Tajikistan they contain only one explosion. Starting
from our model helps a little when there are few local events. With all events a new model is as good or better.

## 7. What the models look at
- **Gradient boosting (SHAP):** mostly the share of 1-2 Hz in the S wave, and sideways motion.
- **CNNs (hiding parts of the signal):** the waveform CNN depends most on 1-4 Hz, the spectrogram CNN on 4-20 Hz. They use
  different information, which fits with the gain from averaging them.
- **Single events:** the web page hides parts of a recording one by one, fills them with background noise and shows how the
  answer changes (`explain.py`).

![What the networks need](../figures/27_what_networks_need.png)

## 8. Building the dataset: problems and solutions
| Problem | Solution |
|---|---|
| Stations are listed in the archive but have no recordings | ask up to 6 stations and all sensor types, keep the best 3: about 92% of the events got a recording |
| Different sampling rates in one recording | keep 40 Hz and above, resample to 50 Hz |
| Sensors that do not point north and east | rotate with the station orientation |
| Broken answers from the catalog server, lost connections | repair and retry, every step can be continued |
| Recordings with gaps, missing directions or flat signals | dropped and checked again by `check_asia_dataset.py` |
| One data center was offline, so network CK is almost missing | not solved, a limitation of the dataset |

## 9. Wrong labels in the test year
In December 2023, 109 events labeled "earthquake" within 15 km of known mines happened by day (8:00-20:00) and only 3 at night,
while the number of labeled blasts fell from about 200 to 55. January shows the same pattern, the other 58 months of 2019-2023
do not. Real earthquakes do not follow working hours.

We noticed the problem through the model's most confident errors, but the rule that finds the months uses no model output. Our
first explanation for the lower score of 2023 was that the data had changed over time. That was wrong: without the two months
the final model reaches 0.969 instead of 0.942, close to 0.980 in 2022. Code: `label_audit.py`.

![Label audit](../figures/07_label_audit.png)

## Columns of all_models.csv
| Column | Meaning |
|---|---|
| `id` | name of the run; `_s1` and `_s2` are repetitions with another random start |
| `group`, `model`, `trained_on`, `change` | what was tested |
| `share_of_training_events` | 1.0 = all; empty for adaptation runs, where `change` gives the number of local events |
| `region`, `tested_on` | the region of a region test or adaptation run, and where the score was measured |
| `epochs`, `minutes` | logged passes over the data and training time |
| `best_val_auc_recording` | best validation score per recording; for `pre_` runs measured on US data |
| `test_auc_event` | ROC-AUC per event on 2023, catalog labels |
| `test_auc_event_without_jan_dec` | the same without the two problem months |
| `final_model` | `yes` for the two networks in `models/` |

Scores of region tests and adaptation runs are measured inside one region, so they cannot be compared with the other groups.
