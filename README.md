# IS755 knee MRI demo (Streamlit)

A small website that takes one knee study (24 MRI slices + the radiology report) and predicts 12 findings
with the **fusion model** (image + text):
ACL, MCL, Medial Meniscus, Lateral Meniscus, Medial OA, Lateral OA, PF OA, Effusion, Synovitis, Baker's, Contusion, Fracture.

## Run

Python 3.10 or newer. In a terminal opened in this `demo` folder:

```
pip install -r requirements.txt
streamlit run app.py
```

The browser opens at http://localhost:8501. The first run takes a few seconds to load the models; everything runs on the CPU.
(Optional: make a virtual environment first with `python -m venv .venv` and `.venv\Scripts\activate`.)

## Using it

- **Demo study (input folder)**: `input/study01` is already loaded (a gold-58 test study: ACL and Contusion). Click **Run model**.
  The expert labels are shown next to the predictions.
- **Upload my own study**: upload 24 slice images (names containing `sagittal`/`coronal`, e.g. `sagittal_01.png` ... `coronal_12.png`)
  or one `.npy` array of shape (24, 224, 224), and paste the report or upload it as `.txt`.

## What the model is

The fusion model from `knee-fusion-eval` v4:

| Part | Model | Where it comes from |
|---|---|---|
| Image | DenseNet121, 24 channels (12 sagittal + 12 coronal slices, 224x224), average of the 5 fold models, plus a left-right flip | Fold weights saved by Kaggle notebook `knee-image-baseline` **version 19** (DenseNet121, lr 1e-3, 12 epochs; the best image model by mean fold AUC, 0.7842) |
| Text | TF-IDF (character 3-5 grams + word 1-2 grams) + linear SVM (C=0.2, balanced), average of 5 fold models | Refit with the exact settings, data and folds of `knee-fusion-eval` (Sachin's LinearSVC) |
| Fusion | Each score is turned into its percentile rank among the training studies' out-of-fold scores; fusion = 0.15 x image rank + 0.85 x text rank | `knee-fusion-eval` v4 (weight chosen on out-of-fold data) |
| Yes/no | One cutoff per finding, chosen on out-of-fold predictions (max F1 against the mined labels) | `knee-fusion-eval` v4 |

The 58 gold studies were never used for training, the weight or the cutoffs.

Notes:
- The fusion score (0-1) is a ranking score, not a calibrated probability.
- The text goes through the project's multilingual regex filter (removes impression/diagnosis wording). The earlier LLM scrub
  step (Qwen2.5-3B) needs a GPU and is not run here. The demo study comes with `report_scrubbed.txt` (the LLM-scrubbed text
  the project used), so its predictions match the notebooks exactly.
- The app does not read raw DICOM files. Images must be prepared like the project's cache (`knee-prep-cache`): 12 slices from
  the middle 70% of the sagittal series and 12 from the coronal series, clipped to the 1st-99th intensity percentile,
  resized to 224x224, right knees flipped.

## Files

```
app.py              the website
knee_models.py      loading the models, prediction, fusion (same formulas as the notebooks)
report_filter.py    the regex report filter, copied from knee-text-tfidf-logistic
requirements.txt
models/             5 image fold weights (DenseNet121, fp16, ~14 MB each), 5 SVM text fold models (text_foldN.npz),
                    OOF reference scores for image and SVM (oof_reference.npz), config.json (weight, cutoffs), image_card.json
input/study01/      images/sagittal_01..12.png, images/coronal_01..12.png, report.txt (original), report_scrubbed.txt, labels.json
```

## Check that was done

On the demo study the app's fusion scores match the notebook output (image max difference about 1.4e-4, text and fusion below 1e-4)
and every yes/no decision is identical (11 / 12 findings agree with the expert labels; the only miss is Effusion, a false yes).
