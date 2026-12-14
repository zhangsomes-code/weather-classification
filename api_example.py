"""最小 HTTP 接口示例（FastAPI），用于把天气分类模型包成服务。

    pip install fastapi uvicorn python-multipart
    uvicorn api_example:app --host 127.0.0.1 --port 8000

    curl -F "file=@test.jpg" http://127.0.0.1:8000/predict
"""
import numpy as np
import cv2
from fastapi import FastAPI, File, UploadFile
from fastapi.responses import JSONResponse

from predict_improved import predict_with_confidence

app = FastAPI(title="Weather Classification API")


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    data = await file.read()
    img = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        return JSONResponse(status_code=400, content={"error": "invalid image"})
    try:
        result = predict_with_confidence(img)
        return {"filename": file.filename, **result}
    except Exception as e:
        return JSONResponse(status_code=500, content={"error": str(e)})
