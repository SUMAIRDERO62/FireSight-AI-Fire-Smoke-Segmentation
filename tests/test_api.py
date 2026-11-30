from io import BytesIO

import pytest
from fastapi.testclient import TestClient
from PIL import Image

from app.backend.main import app
from app.backend.firesight_api.models import model_registry
from app.backend.firesight_api.models.model_registry import ModelLoadError


client = TestClient(app)
API_PREFIX = "/api/v1"


def png_upload():
    buffer = BytesIO()
    Image.new("RGB", (10, 10), (255, 255, 255)).save(
        buffer,
        format="PNG",
    )
    return {
        "file": (
            "image.png",
            buffer.getvalue(),
            "image/png",
        )
    }


def test_health_endpoint():
    response = client.get(f"{API_PREFIX}/health")

    assert response.status_code == 200

    data = response.json()
    assert data["success"] is True
    assert data["application"] == "FireSight AI"
    assert data["status"] in {"healthy", "degraded"}
    assert set(data["models"]) == {"unet", "yolo11-seg"}

    for model_status in data["models"].values():
        assert "loaded" in model_status
        assert "checkpoint_available" in model_status
        assert "error" in model_status


def test_models_endpoint_lists_both_supported_models():
    response = client.get(f"{API_PREFIX}/models")

    assert response.status_code == 200

    data = response.json()
    assert data["success"] is True
    assert {
        model["id"] for model in data["models"]
    } == {"unet", "yolo11-seg"}


def test_prediction_returns_service_unavailable_when_model_loading_fails(
    monkeypatch,
):
    def fail_model_loading():
        raise FileNotFoundError("Missing test checkpoint.")

    monkeypatch.setitem(
        model_registry.MODEL_LOADERS,
        "unet",
        fail_model_loading,
    )
    monkeypatch.setattr(model_registry, "_models", {})
    monkeypatch.setattr(model_registry, "_model_errors", {})

    response = client.post(
        f"{API_PREFIX}/predict",
        data={"model_name": "unet"},
        files=png_upload(),
    )

    assert response.status_code == 503
    assert response.json()["detail"] == (
        "Requested model is currently unavailable."
    )


def test_model_registry_wraps_loader_failure_with_chained_error(
    monkeypatch,
):
    cause = RuntimeError("Checkpoint could not be deserialized.")

    def fail_loader():
        raise cause

    with monkeypatch.context() as scoped:
        scoped.setitem(model_registry.MODEL_LOADERS, "unet", fail_loader)
        scoped.setattr(model_registry, "_models", {})
        scoped.setattr(model_registry, "_model_errors", {})

        with pytest.raises(ModelLoadError) as raised:
            model_registry.get_model("unet")

    assert raised.value.__cause__ is cause


def test_prediction_runtime_error_returns_internal_server_error(monkeypatch):
    def fail_inference(image, model_name):
        raise RuntimeError("Internal tensor shape details.")

    monkeypatch.setattr(
        "app.backend.firesight_api.api.v1.controllers.prediction_controller.predict_image",
        fail_inference,
    )

    response = client.post(
        f"{API_PREFIX}/predict",
        data={"model_name": "unet"},
        files=png_upload(),
    )

    assert response.status_code == 500
    assert response.json()["detail"] == (
        "Prediction failed due to an internal error."
    )
    assert "tensor shape" not in response.json()["detail"]


def test_prediction_rejects_unsupported_model():
    response = client.post(
        f"{API_PREFIX}/predict",
        data={"model_name": "unknown"},
        files=png_upload(),
    )

    assert response.status_code == 400
    assert "Unsupported model" in response.json()["detail"]


def test_prediction_rejects_unsupported_upload():
    response = client.post(
        f"{API_PREFIX}/predict",
        data={"model_name": "unet"},
        files={"file": ("notes.txt", b"not an image", "text/plain")},
    )

    assert response.status_code == 400
    assert "Unsupported image extension" in response.json()["detail"]


def test_prediction_returns_successful_mocked_result(monkeypatch):
    result_id = "a" * 32
    classes = {
        "fire": {
            "detected": True,
            "pixel_count": 12,
            "coverage_percent": 12.0,
        },
        "smoke": {
            "detected": False,
            "pixel_count": 0,
            "coverage_percent": 0.0,
        },
    }
    prediction = {
        "model": "unet",
        "image_width": 10,
        "image_height": 10,
        "processing_time_seconds": 0.125,
        "classes": classes,
    }
    stored = {}

    def fake_predict_image(image, model_name):
        assert image.size == (10, 10)
        assert model_name == "unet"
        return prediction

    def fake_store_prediction(original_image, prediction):
        stored["image_size"] = original_image.size
        stored["prediction"] = prediction
        return {"result_id": result_id}

    monkeypatch.setattr(
        "app.backend.firesight_api.api.v1.controllers.prediction_controller.predict_image",
        fake_predict_image,
    )
    monkeypatch.setattr(
        "app.backend.firesight_api.api.v1.controllers.prediction_controller.store_prediction",
        fake_store_prediction,
    )

    response = client.post(
        f"{API_PREFIX}/predict",
        data={"model_name": "unet"},
        files=png_upload(),
    )

    assert response.status_code == 200
    assert response.json() == {
        "success": True,
        "message": "Segmentation completed successfully.",
        "result_id": result_id,
        "model": "unet",
        "image": {"width": 10, "height": 10},
        "processing_time_seconds": 0.125,
        "classes": classes,
        "results": {
            "overlay": f"/api/v1/results/{result_id}/overlay",
            "fire_mask": f"/api/v1/results/{result_id}/fire-mask",
            "smoke_mask": f"/api/v1/results/{result_id}/smoke-mask",
        },
    }
    assert stored == {"image_size": (10, 10), "prediction": prediction}


def test_result_metadata_endpoint_returns_saved_metadata(monkeypatch):
    result_id = "b" * 32
    saved_result = {
        "result_id": result_id,
        "metadata": {"model": "unet", "image_width": 10},
        "result_directory": "unused",
    }
    monkeypatch.setattr(
        "app.backend.firesight_api.api.v1.controllers.result_controller.retrieve_prediction",
        lambda requested_id: saved_result,
    )

    response = client.get(f"{API_PREFIX}/results/{result_id}")

    assert response.status_code == 200
    assert response.json() == {"success": True, **saved_result}


def test_result_artifact_routes_return_saved_images(monkeypatch, tmp_path):
    result_id = "c" * 32
    artifacts = {
        "overlay": "overlay.png",
        "fire-mask": "fire_mask.png",
        "smoke-mask": "smoke_mask.png",
        "original": "original.png",
    }
    for filename in artifacts.values():
        (tmp_path / filename).write_bytes(filename.encode())

    monkeypatch.setattr(
        "app.backend.firesight_api.api.v1.controllers.result_controller.retrieve_prediction",
        lambda requested_id: {"result_directory": str(tmp_path)},
    )

    for route, filename in artifacts.items():
        response = client.get(
            f"{API_PREFIX}/results/{result_id}/{route}"
        )
        assert response.status_code == 200
        assert response.headers["content-type"] == "image/png"
        assert response.content == filename.encode()


def test_result_endpoints_return_404_for_missing_records_and_artifacts(
    monkeypatch,
    tmp_path,
):
    result_id = "d" * 32

    def missing_result(_result_id):
        raise FileNotFoundError("Prediction result not found.")

    monkeypatch.setattr(
        "app.backend.firesight_api.api.v1.controllers.result_controller.retrieve_prediction",
        missing_result,
    )
    assert (
        client.get(f"{API_PREFIX}/results/{result_id}").status_code
        == 404
    )
    assert (
        client.get(
            f"{API_PREFIX}/results/{result_id}/overlay"
        ).status_code
        == 404
    )

    monkeypatch.setattr(
        "app.backend.firesight_api.api.v1.controllers.result_controller.retrieve_prediction",
        lambda requested_id: {"result_directory": str(tmp_path)},
    )
    missing_artifact = client.get(
        f"{API_PREFIX}/results/{result_id}/fire-mask"
    )
    assert missing_artifact.status_code == 404
