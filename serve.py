from fastapi import FastAPI, UploadFile, File, HTTPException
from PIL import Image
import io
import tempfile
from pathlib import Path

from predict import predict_image

app = FastAPI()

@app.get("/health")
async def health_check():
    return {"status": "ok"}

@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    image_bytes = await file.read()

    try:
        Image.open(io.BytesIO(image_bytes)).verify()
    except Exception:
        raise HTTPException(
            status_code=400,
            detail="Invalid image file."
        )

    with tempfile.TemporaryDirectory() as temp_dir:
        temp_image_path = Path(temp_dir) / "uploaded_image"
        temp_image_path.write_bytes(image_bytes)

        prediction, confidence = predict_image(temp_image_path)

    return {
        "filename": file.filename,
        "prediction": prediction,
        "confidence": confidence
    }