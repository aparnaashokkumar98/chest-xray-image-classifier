from pydantic import BaseModel, Field


class PredictionResponse(BaseModel):
    predicted_class: str = Field(..., description="NORMAL or PNEUMONIA")
    confidence: float = Field(..., description="Softmax probability of the predicted class")
    probabilities: dict[str, float] = Field(..., description="Full class -> probability map")
    gradcam_overlay_base64: str = Field(
        ..., description="Base64-encoded PNG: original image with Grad-CAM heatmap overlay"
    )
    disclaimer: str = (
        "Educational/portfolio demonstration only. Not a medical device. "
        "Not validated for clinical use."
    )


class HealthResponse(BaseModel):
    status: str
    model_loaded: bool
    device: str
