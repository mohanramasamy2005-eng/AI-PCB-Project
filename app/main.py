import os
from pathlib import Path

import cv2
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

cap = cv2.VideoCapture(0)

while True:
    ret, frame = cap.read()
    if not ret:
        break
    results = model(frame)
    annotated_frame = results[0].plot()
    cv2.imshow('Defect Detection', annotated_frame)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
