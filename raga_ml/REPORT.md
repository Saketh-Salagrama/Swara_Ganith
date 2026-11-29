# Swara Ganith: raga and Sa recognition with machine learning

**Task.** Given a recording, predict (1) the tonic *Sa* (one of 12 pitch classes) and (2) the *raga* (one of 30 note-set classes). The earlier system was a hand-built rule/likelihood model. This project replaces hand-tuned weights with learned models and measures them properly.

## Mathematical formulation

* **Pitch classes live in the cyclic group Z12.** Transposing a recording by k semitones rotates its 12-bin pitch-class histogram `h` by k. For a candidate Sa `t`, the *Sa-aligned* feature is `rot(h, t)`. A raga is then a pattern on the aligned histogram, independent of the key. The Sa scorer uses the **same weights for all 12 candidates** (weight sharing, like a circular 1-D convolution), so it is transposition-equivariant by construction.
* **Rule-based baseline (Bayesian).** For raga r with allowed notes S_r, `P(note d | r) = 0.9 w_d / sum(w)` for d in S_r (Sa and Pa upweighted) and `0.1/(12-|S_r|)` outside. The log-likelihood of a histogram is `sum_d n_d log P(d | r)`. Posterior over candidates is `softmax(30 * loglik)`; the temperature 30 was chosen so that the printed percentage matched observed accuracy (calibration).
* **Learned models.** Sa: binary classifier on 12 rotated candidate rows per clip, prediction `argmax_t P(Sa=t | f_t)`. Raga: multi-class classifier on `[rot(h,Sa), rot(presence,Sa), rot(low,Sa), rot(end,Sa), loglik-score vector]` (the "graph of scores" for all 30 ragas).
* **Combining the two by the law of total probability:** `P(raga | x) = sum_t P(raga | x, Sa=t) P(Sa=t | x)`, so an uncertain Sa spreads probability instead of committing to one wrong key.
* **Evaluation.** Accuracy with 95% bootstrap confidence intervals, macro precision/recall/F1, top-3 accuracy, confusion matrices, 5-fold cross-validation, learning curve, and expected calibration error (ECE).

## Data

No labelled real raga recordings were available, so I wrote a domain-randomised synthetic generator (`synth.py`): random melody walks on each raga with Sa/vadi/Pa emphasis and rarely-used notes, vibrato and gamaka oscillation, glides, 4 to 11 harmonics with random spectral slope, optional tanpura or sustained drone (Pa, Ma or Ni string), reverb, noise and tuning offsets. Features come from the same spectral-peak extractor used in the web page (`common.py` is a numpy port; outputs matched the JavaScript to 4 decimals).

* **Train:** 2,100 clips (70 per raga). **Test A:** 600 clips from the same distribution. **Test B:** 600 clips from a *shifted* distribution (more noise, more reverb, weaker drones, steeper timbres, Pa-heavy, notes often missing). Test B measures robustness to distribution shift.

## Results

### Sa detection (accuracy, 95% CI)

| Method | Test A | Test B |
|---|---|---|
| Rule: note-fit only | 58.2% (54-62) | 42.7% (39-47) |
| Rule: fit + clues (web app v1) | 63.8% (60-68) | 38.7% (35-42) |
| Logistic Regression | 84.7% (82-87) | 63.2% (59-67) |
| Random Forest | 84.3% (82-87) | 64.3% (61-68) |
| Gradient Boosting | 89.2% (87-92) | 71.2% (67-75) |
| Neural net (MLP) | 87.7% (85-90) | 67.0% (63-71) |

### Raga given the true Sa (oracle), accuracy and macro-F1

| Method | Test A acc | Test A F1 | Test B acc | Test B F1 |
|---|---|---|---|---|
| Rule: max likelihood (web app) | 61.3% (58-65) | 0.63 | 27.2% (24-31) | 0.27 |
| Logistic Regression | 76.7% (73-80) | 0.77 | 46.5% (42-50) | 0.46 |
| SVM (RBF) | 75.7% (72-79) | 0.75 | 44.8% (41-49) | 0.45 |
| Random Forest | 80.2% (77-84) | 0.80 | 45.0% (41-49) | 0.45 |
| Gradient Boosting | 79.3% (76-83) | 0.79 | 43.5% (40-48) | 0.44 |
| Neural net (MLP) | 78.7% (75-82) | 0.79 | 48.7% (44-53) | 0.49 |

### End to end, Sa unknown (the real use case)

| Pipeline | Test A acc | top-3 | macro-P | macro-R | macro-F1 | Test B acc | Test B F1 |
|---|---|---|---|---|---|---|---|
| Rule-based (web app v1) | 42.7% (39-47) | 0% | 0.50 | 0.43 | 0.43 | 16.3% (13-19) | 0.16 |
| Random Forest + ML Sa (argmax Sa) | 71.0% (68-75) | 83% | 0.72 | 0.71 | 0.71 | 35.7% (32-40) | 0.36 |
| Random Forest + ML Sa (marginalised over Sa) | 71.0% (67-74) | 87% | 0.72 | 0.71 | 0.71 | 35.7% (32-40) | 0.36 |
| Gradient Boosting + ML Sa (argmax Sa) | 71.0% (68-75) | 85% | 0.72 | 0.71 | 0.71 | 35.0% (31-39) | 0.35 |
| Gradient Boosting + ML Sa (marginalised over Sa) | 71.3% (68-75) | 88% | 0.73 | 0.71 | 0.71 | 34.8% (31-39) | 0.35 |
| Logistic Regression + ML Sa (argmax Sa) | 69.0% (65-73) | 85% | 0.70 | 0.69 | 0.69 | 37.0% (33-41) | 0.37 |
| Logistic Regression + ML Sa (marginalised over Sa) | 68.5% (65-72) | 89% | 0.70 | 0.69 | 0.69 | 37.3% (34-41) | 0.37 |

**Deployed in the web page** (two 60-tree random forests, marginalised over Sa): Test A 66.8% (63-70), Test B 29.2% (26-33). Calibration error (ECE) of the best pipeline: 0.109.

### 5-fold cross-validation on the training set (mean, std)

| Model | CV accuracy |
|---|---|
| Sa / Logistic Regression | 82.7% ± 0.8 |
| Sa / Random Forest | 83.8% ± 1.2 |
| Sa / Gradient Boosting | 86.7% ± 1.4 |
| Sa / Neural net (MLP) | 84.8% ± 1.6 |
| Raga / Logistic Regression | 74.1% ± 1.1 |
| Raga / SVM (RBF) | 73.7% ± 2.0 |
| Raga / Random Forest | 76.9% ± 1.8 |
| Raga / Gradient Boosting | 77.6% ± 1.1 |
| Raga / Neural net (MLP) | 76.0% ± 1.5 |

### Key findings

1. **Learning beats hand-tuning.** With the Sa unknown, the best learned pipeline reached 71% (Test A) and 36% (Test B), against 43% and 16% for the rule-based method.
2. **Most errors start with the Sa.** Raga accuracy given the true Sa is much higher than end to end, so Sa detection is the bottleneck. Gradient boosting was best at Sa (89% / 71%).
3. **Marginalising over Sa did not help here** (71.0% vs 71.0% for argmax on Test A). A principled idea that gives no gain is still a result worth reporting.
4. **Distribution shift hurts every model.** Test B accuracy is roughly half of Test A. The deployed 60-tree forests are smaller than the evaluated 300-tree ones and lose some accuracy; that was a deliberate size trade-off for running in a web page.
5. **Probabilities are only roughly calibrated** (see the calibration figure and ECE above).

## Figures

![Confusion matrix, Test A](figures/confusion_testA.png)
![Confusion matrix, Test B](figures/confusion_testB.png)
![End-to-end accuracy by pipeline](figures/pipeline_accuracy.png)
![Per-raga F1](figures/per_class_f1.png)
![Calibration](figures/calibration.png)
![Random-forest feature importance](figures/feature_importance.png)
![Learning curve](figures/learning_curve.png)

## What went wrong first (kept on purpose)

1. **Label bug found by a sanity check.** My first run showed the rule-based method scoring 2.3% on raga identification when handed the true Sa, which is about chance. A correct method cannot do that. The generator built the melody on MIDI note 46+Sa but the drone on 48+Sa, so the "true Sa" labels were off by two semitones, and the ML models had silently learned the offset. Fixing it and adding `sanity_check.py` (the baseline must beat chance by a wide margin before any training) is now part of the pipeline.
2. **Hand-tuned clues overfit my own synthetic data.** An earlier Sa heuristic (drone presence, lowest note, final note) looked good on my synthetic clips but flipped a correct real answer (Bhairav, Sa = D) to a wrong one (Chakravakam, Sa = A). Learned models trained on randomised data and tested on a shifted set are a more honest check than tuning weights by hand.
3. **Distribution shift is large.** Accuracy drops from Test A to Test B for every model. That gap, not the Test A number, is the realistic warning for real recordings.

## Limitations

* All numbers are on **synthetic** audio. Real-recording accuracy is unmeasured until labelled real samples exist. The web page has a "Copy this labelled sample" tool, and `eval_real.py` scores those samples.
* The features are a pitch-class histogram plus presence/low/end statistics. They contain **no note order or phrases**, so ragas with identical notes are merged and some ragas with similar notes will always be confused. Phrase-aware features (pitch-contour transitions, arohana/avarohana) would need a melody tracker and are the natural next step, likely with a sequence model (1-D CNN or LSTM) trained on real labelled audio.
* Class labels are note sets, not full raga identities.

## Future enhancements

1. **Real labelled recordings.** Collect about 50 to 200 recordings (vocal and instrumental, at least 3 performers per raga) with labels from an independent source such as album notes or a teacher, never from the app itself. Hold out about 30% split by performer, score them with `eval_real.py`, then retrain with real data.
2. **Phrase-aware features.** Add note-transition counts and melody-contour statistics so ragas with identical notes can be separated by how the notes move.
3. **Deep learning.** A 1-D CNN or LSTM over the pitch contour, or a pretrained melody tracker such as CREPE, trained on a free GPU (for example Google Colab). This needs many hours of labelled real audio first.
4. **More ragas** and a language-model raga explainer (the only natural NLP extension).

## Reproduce

```
python sanity_check.py      # labels must make the baseline beat chance
python build_dataset.py     # ~12 min on one CPU core
python train_eval.py        # models, figures, results.json, model_export.json
python make_report.py       # this file
python integrate.py         # embed the forests in the web page
node js_parity.js           # JS predictions equal the Python models
```