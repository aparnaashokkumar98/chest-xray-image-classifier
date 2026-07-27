# Chest X-Ray Pneumonia Classifier

A production-structured deep learning pipeline that classifies chest X-rays as **NORMAL** or
**PNEUMONIA**, deployed as a FastAPI inference service with a web UI and **Grad-CAM
explainability** — the model doesn't just say what it thinks, it shows where it looked.

> ⚠️ **Educational/portfolio project.** Not a medical device. Not validated for clinical use.
> See [`models/model_card.json`](#model-card) (generated after training) for documented
> limitations.

## Project Screenshot

![Project Screenshot](Screenshot.png)

## Why this project

Built to demonstrate an end-to-end applied ML workflow: data preprocessing → transfer learning
→ evaluation with clinically-relevant metrics → explainability → containerized deployment →
a usable interface for testing predictions. Each piece is meant to mirror how this would
actually ship, not just how it would look in a notebook.

## Architecture

```
                     ┌─────────────────────┐
   X-ray image  ───▶ │   FastAPI  /predict │ ───▶ prediction + confidence
   (JPEG/PNG)        │   DenseNet121 model  │      + Grad-CAM heatmap overlay
                     │   (transfer learned) │
                     └─────────┬───────────┘
                               │
                     ┌─────────▼───────────┐
                     │   static/index.html  │  <- drag/drop web UI, same container
                     └──────────────────────┘
```

- **Model**: DenseNet121 (ImageNet-pretrained backbone, fine-tuned) — the same architecture
  family used in [CheXNet](https://arxiv.org/abs/1711.05225), a well-cited reference model for
  this exact task.
- **Training**: two-phase transfer learning (frozen backbone → full fine-tune), weighted
  sampling to correct class imbalance, early stopping on validation loss.
- **Evaluation**: accuracy, precision/recall/F1, ROC-AUC, confusion matrix, and — since this is
  a screening task where missing a real case is worse than a false alarm — **sensitivity
  (recall on PNEUMONIA)** is reported explicitly rather than buried in a classification report.
- **Explainability**: Grad-CAM overlay returned alongside every prediction, both in the
  notebook and in the deployed API, using the same implementation in both places.
- **Serving**: FastAPI, Dockerized, non-root container user, health check endpoint, model
  weights mounted as a volume (not baked into the image) so the model can be retrained/updated
  independently of the application code.

## Repository structure

```
chest-xray-classifier/
├── notebooks/
│   └── chest_xray_training.ipynb   # preprocessing, training, evaluation, Grad-CAM, export
├── app/
│   ├── main.py                     # FastAPI app: /health, /predict, serves static UI
│   ├── model.py                    # model architecture + Grad-CAM (shared w/ notebook)
│   ├── inference.py                # inference-time preprocessing (must match training)
│   └── schemas.py                  # API request/response models
├── static/                         # web UI (drag-drop upload, prediction + heatmap display)
│   ├── index.html
│   ├── style.css
│   └── script.js
├── tests/
│   └── test_api.py                 # API contract tests (mocked model, no weights needed)
├── models/                         # trained weights + model_card.json land here (gitignored)
├── .github/workflows/ci.yml        # lint + test + Docker build/smoke-test on every push
├── Dockerfile
├── docker-compose.yml
├── requirements-api.txt            # lean deps for the production image
└── requirements-dev.txt            # full deps incl. notebook/training tools
```

## Getting started

### 1. Get the data

Download [Chest X-Ray Images (Pneumonia)](https://www.kaggle.com/datasets/paultimothymooney/chest-xray-pneumonia)
from Kaggle and arrange it as:

```
data/
├── train/{NORMAL,PNEUMONIA}/
├── val/{NORMAL,PNEUMONIA}/
└── test/{NORMAL,PNEUMONIA}/
```

### 2. Train the model

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements-dev.txt
jupyter notebook notebooks/chest_xray_training.ipynb
```

Run all cells. This produces:
- `models/densenet121_chestxray.pth` — trained weights
- `models/model_card.json` — metrics + documented limitations
- `models/training_history.json` — loss/accuracy curves per epoch

### 3. Run the API + web UI locally (without Docker)

```bash
pip install -r requirements-api.txt
uvicorn app.main:app --reload
```

Open `http://localhost:8000` — drag in an X-ray image, get a prediction with a Grad-CAM overlay.

### 4. Run with Docker

```bash
docker compose up --build
```

The `models/` directory is mounted as a read-only volume into the container, so the image
itself stays lean and the model can be swapped/retrained without rebuilding.

Visit `http://localhost:8000`. Check `http://localhost:8000/health` to confirm the model
loaded (`"model_loaded": true`) — if you see `false`, the container started before you'd
placed a trained checkpoint in `models/`.

### 5. Run tests

```bash
pip install pytest httpx ruff
ruff check app/ tests/
pytest tests/ -v
```

Tests validate the API contract (request/response shapes, error handling, status codes)
against a fresh untrained model, so CI doesn't need a committed multi-MB checkpoint. Model
*quality* (accuracy/recall/AUC) is validated separately in the notebook against a held-out
test set.

## API

**`GET /health`**
```json
{"status": "ok", "model_loaded": true, "device": "cpu"}
```

**`POST /predict`** — multipart form upload, field name `file` (JPEG/PNG, max 10MB)
```json
{
  "predicted_class": "PNEUMONIA",
  "confidence": 0.94,
  "probabilities": {"NORMAL": 0.06, "PNEUMONIA": 0.94},
  "gradcam_overlay_base64": "iVBORw0KG...",
  "disclaimer": "Educational/portfolio demonstration only. Not a medical device. Not validated for clinical use."
}
```

## Model card

Generated at `models/model_card.json` after training. Documents architecture, exact
preprocessing/normalization used, test-set metrics, dataset source, and — importantly —
limitations: single-source dataset, no external validation, and how class-balance correction
during training affects real-world predictive value. Publishing limitations alongside metrics
is standard practice for any model card and something worth pointing to directly in an
interview.

## What I'd improve next

Being upfront about this in the README (and being ready to discuss it) reads better than
pretending the project is finished:
- Multi-site external validation (this dataset is single-source and pediatric)
- Model calibration (raw softmax confidence isn't a true probability without calibration)
- Batch inference endpoint for throughput testing
- Model versioning/registry instead of a single mounted `.pth` file
- Authentication on the API before any real-world exposure

## License

MIT — see `LICENSE`. Dataset license/terms are governed separately by the original Kaggle/
Mendeley Data source; review those before any redistribution of the data itself.
