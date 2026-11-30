
"""Image prediction endpoint."""

import logging
from io import BytesIO

from fastapi import APIRouter, File, Form, HTTPException, UploadFile
from PIL import Image

from ....models.model_registry import ModelLoadError
from ....services.prediction_service import predict_image
from ....services.result_service import store_prediction
from ....utils.image_validation import validate_image

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/predict", tags=["Prediction"])


@router.post("")
async def predict(
    file: UploadFile = File(...),
    model_name: str = Form("unet"),
):
    """Upload an image and run fire/smoke segmentation."""

    try:
        image_bytes = await file.read()

        image = validate_image(
            image_bytes=image_bytes,
            filename=file.filename or "",
            content_type=file.content_type,
        )

        prediction = predict_image(
            image=image,
            model_name=model_name,
        )

        saved = store_prediction(
            original_image=image,
            prediction=prediction,
        )

        return {
            "success": True,
            "message": "Segmentation completed successfully.",
            "result_id": saved["result_id"],
            "model": prediction["model"],
            "image": {
                "width": prediction["image_width"],
                "height": prediction["image_height"],
            },
            "processing_time_seconds": prediction[
                "processing_time_seconds"
            ],
            "classes": prediction["classes"],
            "results": {
                "overlay": f"/api/v1/results/{saved['result_id']}/overlay",
                "fire_mask": f"/api/v1/results/{saved['result_id']}/fire-mask",
                "smoke_mask": f"/api/v1/results/{saved['result_id']}/smoke-mask",
            },
        }

    except ValueError as exc:
        raise HTTPException(
            status_code=400,
            detail=str(exc),
        ) from exc

    except ModelLoadError as exc:
        raise HTTPException(
            status_code=503,
            detail="Requested model is currently unavailable.",
        ) from exc

    except Exception as exc:
        logger.exception("Prediction request failed.")
        raise HTTPException(
            status_code=500,
            detail="Prediction failed due to an internal error.",
        ) from exc

    finally:
        await file.close()
