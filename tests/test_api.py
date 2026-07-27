"""
API tests.

These deliberately avoid depending on a real trained checkpoint (~30MB+, not something
you commit to git or want CI to need). Instead we monkeypatch the model with a tiny
untrained instance -- this validates the API contract (request/response shape, error
handling, status codes) independently of model quality, which is exactly what CI should
check. Model *quality* is validated separately in the training notebook via held-out
test metrics, not here.
"""
import io

import pytest
import torch
from fastapi.testclient import TestClient
from PIL import Image

import app.main as main_module
from app.model import GradCAM, build_model, get_gradcam_target_layer


@pytest.fixture(scope="module", autouse=True)
def stub_model():
    """Replace the real (untrained-at-test-time) model with a fresh, small, CPU model
    so the API can be exercised without needing a real checkpoint file."""
    device = torch.device("cpu")
    model = build_model(num_classes=2, pretrained=False)
    model.to(device)
    model.eval()

    main_module._model = model
    main_module._device = device
    main_module._gradcam = GradCAM(model, get_gradcam_target_layer(model))
    yield
    main_module._model = None


@pytest.fixture
def client():
    return TestClient(main_module.app)


def _fake_image_bytes(fmt="JPEG", size=(224, 224)) -> bytes:
    img = Image.new("RGB", size, color=(120, 120, 120))
    buf = io.BytesIO()
    img.save(buf, format=fmt)
    buf.seek(0)
    return buf.read()


def test_health_ok(client):
    resp = client.get("/health")
    assert resp.status_code == 200
    body = resp.json()
    assert body["status"] == "ok"
    assert body["model_loaded"] is True


def test_predict_returns_valid_response(client):
    img_bytes = _fake_image_bytes()
    resp = client.post(
        "/predict",
        files={"file": ("test.jpg", img_bytes, "image/jpeg")},
    )
    assert resp.status_code == 200
    body = resp.json()

    assert body["predicted_class"] in {"NORMAL", "PNEUMONIA"}
    assert 0.0 <= body["confidence"] <= 1.0
    assert set(body["probabilities"].keys()) == {"NORMAL", "PNEUMONIA"}
    assert abs(sum(body["probabilities"].values()) - 1.0) < 1e-3
    assert isinstance(body["gradcam_overlay_base64"], str) and len(body["gradcam_overlay_base64"]) > 0


def test_predict_rejects_bad_content_type(client):
    resp = client.post(
        "/predict",
        files={"file": ("test.txt", b"not an image", "text/plain")},
    )
    assert resp.status_code == 415


def test_predict_rejects_corrupted_image(client):
    resp = client.post(
        "/predict",
        files={"file": ("test.jpg", b"\xff\xd8\xff\x00garbage", "image/jpeg")},
    )
    assert resp.status_code == 400


def test_predict_without_loaded_model_returns_503(client):
    main_module._model = None
    resp = client.post(
        "/predict",
        files={"file": ("test.jpg", _fake_image_bytes(), "image/jpeg")},
    )
    assert resp.status_code == 503
