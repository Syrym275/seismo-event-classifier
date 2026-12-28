# Figures

38 images, 1920 x 1080, white background. Overview: `contact_sheet.png`.

**Colors:** red = explosion, black = earthquake, blue = the point of the chart, gray = comparison. Networks: orange = waveform CNN, green = spectrogram CNN, blue = both combined.

**Two versions of the test labels.** The catalog misses many blast labels in January and December 2023 (figure 07).
- *Catalog labels*: the 2023 test year as it is. This is the official score (combined model: 0.942 ROC-AUC).
- *Without the 2 problem months*: a check of how much the broken labels matter (0.969).

Each image says at the bottom which version it uses. We noticed the problem through the model's most confident errors, but the rule that finds the months uses no model output. Say this openly.

**Pick** = my suggestion: S = slides, R = report, - = backup for questions.

| File | What it shows | Requirement | Pick |
|---|---|---|---|
| 01_classes_by_year | class mix per year and the split | Data | R |
| 02_map | all events on a map | Data | - (the slides have an interactive one) |
| 03_distance | blasts are recorded farther away | Data | R |
| 04_clock | blasts follow working hours | Relevance, data | S |
| 05_look_alike | earthquake and blast side by side, with spectrograms | Problem | S R |
| 06_shortcuts | catalog columns we did not use | Methodology | R |
| 07_label_audit | two months with missing blast labels | Results, limitations | **S R** |
| 08_model_comparison | main models, one scale | Results | **S R** |
| 09_error_steps | errors from the simplest to the best model | Results | S (simpler than 08) |
| 10_roc_and_pr | ROC and precision-recall curves | Results, metrics | R |
| 11_confusion_matrix | right and wrong decisions | Results | **S R** |
| 12_scores | how sure the model is | Results | - |
| 13_calibration | can the probabilities be trusted | Results | R |
| 14_metrics_table | all models, all metrics | Results | R |
| 15_label_effect | 2022, 2023, 2023 without the 2 months | Results | S R |
| 16_automatic_share | accuracy against the share labeled automatically | System logic | R |
| 17_hundred_events | what happens to 100 events | System logic, value | **S** |
| 18_by_event_type | share recognized per event type | Results | - |
| 19_unseen_region | training without one region | Limitations | **S R** |
| 20_learning_curve | when US data helps | Novelty, results | **S R** |
| 21_finetuning | five ways to fine-tune | Results | R |
| 22_by_distance | score by distance | Results | R |
| 23_hard_cases | signal quality, magnitude, stations | Limitations | R |
| 24_error_map | where the errors are | Limitations | - |
| 25_feature_effects | SHAP values of gradient boosting | Feature engineering | R |
| 26_feature_map | t-SNE of what the CNN learned | Limitations (explains 19) | S R |
| 27_what_networks_need | what each network relies on | Results (explains why combining works) | S R |
| 28_training | training curves | Methodology | R |
| 29_network_architecture | both networks | Methodology | **S R** |
| 30_all_experiments | the 183 scored runs before the adaptation tests; 39 shows all 303 | Results | - |
| 31_right_and_wrong | four real recordings | Results | - |
| 32, 33 | system architecture, data flow (exported from the slides) | System design (mandatory) | **R** |
| 35_ablation | what each part of the model adds | Results | **S R** |
| 36_size_and_quality | the model with fewer bits per weight | Backup | R |
| 37_split | training, validation and test years | Methodology | **S R** |
| 38_simple_idea | the model for people outside ML | Methodology | **S** |
| 39_all_models | all 303 trained models, exported from the slides | Results | S |

## Rebuild
Run from the project folder. The scripts need the datasets and the full result folders, which are not on GitHub.
```
python label_audit.py            # finds the problem months
python figures/rescore.py        # scores of all runs on both label versions
python figures/compute.py embed  # also: occlude, shap
python figures/data_figs.py
python figures/result_figs.py
python figures/model_figs.py
python figures/extra_figs.py     # 36 needs: python compress_test.py
python figures/sheet.py
```

## Practices we followed
- Show precision-recall next to ROC when classes are uneven: Saito and Rehmsmeier 2015, PLoS ONE, doi 10.1371/journal.pone.0118432
- Show how accuracy changes when the model may pass unclear cases on: Geifman and El-Yaniv 2017, arXiv 1705.08500
- Compare with simple baselines, repeat training with several seeds, give intervals, check calibration, analyze errors
- One message per chart, stated in the title, with colors that stay readable for color-blind people
