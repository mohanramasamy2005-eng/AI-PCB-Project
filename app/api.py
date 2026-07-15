import os
from pathlib import Path

import cv2
import numpy as np
from fastapi import FastAPI, File, UploadFile
from ultralytics import YOLO

BASE_DIR = Path(__file__).resolve().parent.parent
MODEL_DIR = BASE_DIR / 'models'
MODEL_FILE = MODEL_DIR / 'best.onnx'

MODEL_DIR.mkdir(parents=True, exist_ok=True)

if MODEL_FILE.exists():
    model = YOLO(str(MODEL_FILE))
else:
    print(f"[WARN] Model file not found: {MODEL_FILE}")
    print("[INFO] Loading pretrained YOLOv8n fallback model instead.")
    model = YOLO('yolov8n.pt')
    try:
        model.export(format='onnx', project=str(MODEL_DIR), name='best')
        print(f"[INFO] Exported fallback ONNX model to {MODEL_FILE}")
    except Exception as exc:
        print(f"[WARN] Could not export fallback ONNX model: {exc}")

app = FastAPI()

@app.post('/predict')
async def predict(file: UploadFile = File(...)):
    contents = await file.read()
    np_img = np.frombuffer(contents, np.uint8)
    image = cv2.imdecode(np_img, cv2.IMREAD_COLOR)
    if image is None:
        return {'error': 'Invalid image upload'}

    results = model(image)
    boxes = results[0].boxes.xyxy.tolist()
    classes = results[0].boxes.cls.tolist()
    scores = results[0].boxes.conf.tolist()
    return {'boxes': boxes, 'classes': classes, 'scores': scores}
