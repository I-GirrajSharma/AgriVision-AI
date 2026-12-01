# AgriVision AI

**Smarter Crop Health. Better Agricultural Decisions.**

AgriVision AI is a crop-disease detection system built with deep learning. You upload a photo of a plant leaf. A convolutional neural network trained on the PlantVillage dataset identifies the crop and checks whether the leaf is healthy or shows a known disease. The app then shows educational information about that disease.

> This is an academic demonstration (B.Tech CSE – AIML minor project). It is not a substitute for diagnosis by an agricultural expert.

---

## Project status

| Phase | Content | Status |
|---|---|---|
| 1 | Project setup, configuration, environment | ✅ Done |
| 2 | Dataset download, analysis, preprocessing | ✅ Done |
| 3 | Custom CNN + MobileNetV2 training & evaluation | ✅ Done (MobileNetV2: 97.96% test accuracy) |
| 4 | Prediction engine + disease knowledge base | ✅ Done |
| 5 | SQLite prediction history | ✅ Done |
| 6 | Streamlit frontend (6 pages) | ✅ Done |
| 7 | Integration & testing | ✅ Done ([test report](docs/TESTING.md)) |
| 8 | Report & presentation material | Not included (technical docs: README, [ARCHITECTURE](docs/ARCHITECTURE.md), [TESTING](docs/TESTING.md), [experiments](experiments/README.md)) |

The full architecture is described in [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md).

---

## Installation (Windows + VS Code)

### 1. Install Python 3.12
Download it from <https://www.python.org/downloads/> and tick **"Add python.exe to PATH"**.
Use Python **3.11 or 3.12**. TensorFlow 2.19 does not support 3.13 or newer.

> Keep the project in a short path such as `C:\Users\<you>\Desktop\AgriVision_AI`. TensorFlow has very
> deeply nested files, and Windows rejects paths longer than 260 characters (see Troubleshooting).

### 2. Open the project in VS Code
`File → Open Folder → AgriVision_AI`, then open a terminal with ``Ctrl + ` ``.

### 3. Create and activate a virtual environment
```powershell
py -3.12 -m venv venv
venv\Scripts\activate
```
If PowerShell blocks the activation script, run this once:
```powershell
Set-ExecutionPolicy -Scope CurrentUser -ExecutionPolicy RemoteSigned
```
In VS Code, press `Ctrl+Shift+P`, choose **Python: Select Interpreter**, and pick `venv\Scripts\python.exe`.

### 4. Install dependencies
```powershell
pip install -r requirements.txt
```

### 5. Verify the environment
```powershell
python -m utils.env_check
```
Every library should show `PASS`. Warnings about the dataset and trained model are expected until Phases 2 and 3.

### 6. Start the app
Double-click **`run_app.bat`**, or run `streamlit run app.py` in the activated terminal.
The browser opens at <http://localhost:8501>. **No internet is needed** to run the app: the model,
fonts, icons and charts are all local. Internet is only needed once, for `pip install` and, if you
retrain, the ImageNet weights.

### Troubleshooting

| Problem | Cause and fix |
|---|---|
| `pip install` fails with `OSError ... No such file or directory ... tensorflow\include\...` and a hint about *Long Path support* | The project folder is too deep (path > 260 characters). Move it to a shorter path, delete `venv`, and install again. Or enable long paths: run `reg add HKLM\SYSTEM\CurrentControlSet\Control\FileSystem /v LongPathsEnabled /t REG_DWORD /d 1 /f` as administrator, then restart. |
| `venv\Scripts\activate` is blocked | Run `Set-ExecutionPolicy -Scope CurrentUser -ExecutionPolicy RemoteSigned` once. |
| VS Code underlines imports as "not installed" | VS Code is using another Python. `Ctrl+Shift+P` → **Python: Select Interpreter** → `venv\Scripts\python.exe`. |
| A page shows red "Failed to fetch dynamically imported module" boxes | The browser failed to download one of Streamlit's own script files (seen once during testing, not reproducible). Press `F5` to reload the page. |
| Disease Detection says "No trained model yet" | `model\trained_model.keras` is missing. Copy it from the training computer or run Phase 3. |
| The library shows grey placeholders instead of leaf photos | The dataset is not on this computer. This is expected on a demo laptop; everything else works. |

---

## Running scripts

Always run commands **from the project root** and use `python -m package.module`. This lets every script import `config.py`:

```powershell
python -m model.analyze_dataset      # Phase 2
python -m model.train_cnn            # Phase 3
streamlit run app.py                 # Phase 6
```

## Configuration

All settings are in [config.py](config.py). You can override machine-specific values with environment variables instead of editing code:

| Variable | Purpose | Default |
|---|---|---|
| `AGRIVISION_DATASET_DIR` | where the PlantVillage class folders are | `dataset/raw` |
| `AGRIVISION_DB_PATH` | SQLite file location | `prediction_history.db` |
| `AGRIVISION_BATCH_SIZE` | training batch size | `32` |
| `AGRIVISION_MAX_PER_CLASS` | cap images per class for a quick test run (0 = all) | `0` |

Example (PowerShell):
```powershell
$env:AGRIVISION_DATASET_DIR = "D:\datasets\PlantVillage"
```

---

## Dataset (Phase 2)

PlantVillage on Kaggle: <https://www.kaggle.com/datasets/emmarex/plantdisease>
Original repository: <https://github.com/spMohanty/PlantVillage-Dataset>

1. Sign in to Kaggle, open the link above and click **Download**.
2. Extract the zip into `dataset/raw/`. The folder nesting doesn't matter, because class folders are found automatically.
3. Run the pipeline:

```powershell
python -m model.analyze_dataset    # scan, de-duplicate, summarise, draw charts
python -m model.split_dataset      # stratified 70/15/15 split + class_names.json
python -m model.preprocessing      # verify tf.data pipeline, preview augmentation
python -m pytest                   # run the test-suite
```

**Note on the Kaggle download:** it contains a complete second copy of every image in `PlantVillage/PlantVillage/`, plus a few genuine duplicates. `analyze_dataset` removes duplicates by **MD5 content hash**, so identical images can't end up in both the training and test sets. Source files are never deleted.

Generated files:

| File | Content |
|---|---|
| `dataset/dataset_info.json` | totals, classes, crops, imbalance, split counts |
| `dataset/processed/image_manifest.csv` | every unique, valid image |
| `dataset/processed/{train,val,test}.csv` | the split |
| `dataset/processed/corrupted_images.csv` | rejected files with reason |
| `dataset/processed/duplicate_images.csv` | skipped duplicates |
| `model/class_names.json` | label index → class / crop / disease |
| `evaluation/dataset/*.png` | class & crop distribution, samples, augmentation preview |

The dataset is **not** committed to Git.

---

## Model training & evaluation (Phase 3)

```powershell
# 1. Smoke tests: about 1 minute each, proves the code runs (outputs go to model/saved_models/quick/)
python -m model.train_cnn --quick
python -m model.train_mobilenet --quick
python -m model.evaluate_model --quick

# 2. Full training
python -m model.train_mobilenet      # ~1 hour on a Core Ultra 5 125H CPU
python -m model.train_cnn            # ~1–2 hours (early stopping usually ends it sooner)

# 3. Evaluate on the unseen test set, compare, deploy the best model
python -m model.evaluate_model
```

| Model | Idea | Parameters |
|---|---|---|
| Custom CNN | 4 conv blocks + stride-2 stem, trained from scratch | ~0.47 M |
| MobileNetV2 | ImageNet-pretrained base + new head; stage 1 frozen, stage 2 fine-tunes the top layers | ~2.4 M |

* **Model selection uses the validation set only.** That covers checkpointing, early stopping, and choosing which model to deploy (highest validation macro-F1; if the two are within 0.5 points, the smaller model wins). The test set is used once, for the final report.
* Class weights compensate for the imbalance between classes (Potato healthy has 152 images, Yellow Leaf Curl Virus 3,208).
* Outputs: `evaluation/<model>/` holds the accuracy/loss graphs, confusion matrix, classification report, metrics and per-image test predictions. `evaluation/model_comparison.{json,png}` holds the comparison. `model/trained_model.keras` (saved without optimizer state) is the model the app uses.

**Results (run 2, test set of 3,094 unseen images):**

| Model | Accuracy | Macro F1 | Size | CPU latency |
|---|---|---|---|---|
| Custom CNN | 95.93% | 95.88% | 1.87 MB | 16 ms/img |
| MobileNetV2 (deployed) | 97.96% | 97.61% | 9.81 MB | 95 ms/img |

See [experiments/README.md](experiments/README.md) for run 1 and what changed between runs.

**No GPU / too slow?** Use [notebooks/AgriVision_Colab_Training.ipynb](notebooks/AgriVision_Colab_Training.ipynb). It runs the same scripts on a free Colab GPU with the same data split.

---

## Prediction engine (Phase 4)

```powershell
python -m model.predict path\to\leaf.jpg another.png
```

```
upload -> validate (size ≤ 10 MB, .jpg/.png, real JPEG/PNG content, ≥ 64 px)
       -> leaf-colour check (≥ 3 % green/yellow/brown pixels)
       -> same preprocessing as training -> MobileNetV2 -> softmax
       -> decision:  ≥ 70 % ok  |  40–70 % low confidence (warning)  |  < 40 % rejected
```

| Status | Meaning | Shown to the user |
|---|---|---|
| `ok` | top probability ≥ 70 % | diagnosis + top-3 + disease information |
| `low_confidence` | 40–70 % | diagnosis with an amber warning to confirm with an expert |
| `rejected` | < 40 %, or not leaf-coloured | no diagnosis; advice to retake the photo |
| `invalid` | not a usable image file | the validation error |

**Measured on the 3,094 test images** (full engine, from file bytes; [evaluation/confidence_analysis.json](evaluation/confidence_analysis.json)):

| Status | Images | Accuracy |
|---|---|---|
| ok | 3,053 (98.7%) | 98.66% |
| low_confidence | 41 (1.3%) | 46.34% |
| rejected | 0 | — |

The warning appears exactly where the model is unreliable. The leaf-colour threshold (3 %) was calibrated on the 17,530 train and validation images, and none of them falls below it.

**Disease information** lives in [disease_info/diseases.json](disease_info/diseases.json) (all 15 classes: pathogen, symptoms, favourable conditions, spread, prevention, general management, look-alikes). It is educational only. It contains **no pesticide names or doses**; a test enforces this and refers users to local experts.

**Limitations:** the model knows only pepper, potato and tomato leaves photographed like PlantVillage (single leaf, plain background). A leaf of another crop passes the colour check and gets a pepper, potato or tomato label, usually with low confidence. Field photos will score lower than the test set.

---

## Prediction history database (Phase 5)

`prediction_history.db` (SQLite) is created automatically the first time it is needed. Change its location with `AGRIVISION_DB_PATH`. It is excluded from Git.

| Function ([database/prediction_history.py](database/prediction_history.py)) | Purpose |
|---|---|
| `save_prediction(result, image_name, image_bytes)` | saves the result, top-3, a 256 px thumbnail and the SHA-256 of the file |
| `get_predictions(HistoryFilter(...), limit, offset)` / `count_predictions` | search (disease, crop, file name), filter by crop, status, healthy/diseased and date range, with pagination |
| `delete_prediction(id)` / `clear_history("DELETE")` | clearing everything requires the word `DELETE` as confirmation |
| `export_csv(filters)` | CSV of the (filtered) history |
| `get_statistics()` | dashboard numbers, computed only from saved records (an empty database shows zeros) |

Security: every query uses `?` placeholders (tests try SQL-injection strings). `%` and `_` in searches match literally. Uploaded file names are reduced to the bare name. CSV cells starting with `= + - @` are neutralised so that they cannot run as Excel formulas. Invalid uploads are never saved.

---

## Web app (Phase 6)

```powershell
streamlit run app.py
```

It opens at http://localhost:8501. Stop it with `Ctrl + C` in the terminal.

| Page | What it shows | Data source |
|---|---|---|
| Overview | scan counts, healthy vs diseased, 30-day activity, detected diseases, recent scans, model summary | prediction history + evaluation files |
| Disease Detection | crop choice → upload → result, confidence, top-3 chart, disease information | model + `diseases.json` |
| Disease Library | all 15 classes with example images, filter and search | `diseases.json` + dataset |
| Prediction History | filters, table with thumbnails, record details, delete, CSV export, clear all | SQLite |
| Model Performance | metrics, CNN vs MobileNetV2, training curves, confusion matrix, per-class results, confidence check, dataset | `evaluation/`, `dataset_info.json` |
| About | purpose, pipeline, technology, limitations, disclaimer | — |

**Safety features on the detection page**
* **Crop check:** the user selects the crop. If the model predicts a different crop, a red "Crop mismatch" warning replaces the confident badge.
* **Other plant:** choosing it blocks the analysis, because the model would force a wrong answer.
* Low-confidence results get an amber warning; images that are rejected or not leaves get no diagnosis.

**Design: "field lab report".** The app looks like an agronomy field notebook crossed with a lab instrument: serif headings (Fraunces) for an editorial feel, monospace (IBM Plex Mono) for data such as report numbers, timestamps and confidence, and hairline rules instead of identical boxes. The Overview hero uses a topographic contour pattern generated in code ([assets/contours.svg](assets/contours.svg)), with a headline written from the real statistics. The detection result is a diagnosis report: the specimen photo in a scan frame, and a confidence gauge that shows the 40 % / 70 % decision zones. The library is a grid of specimen cards with a detail dialog. The fonts are bundled in [static/fonts/](static/fonts/) (SIL Open Font License, licence files included), so the app looks identical **without internet**. This was tested with all external requests blocked. Charts use the same palette, checked for colour-blind separation. Pages are in `views/` (not `pages/`), and all user-supplied text is HTML-escaped.

