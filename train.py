import os
from ultralytics import YOLO

os.makedirs('models', exist_ok=True)


model = YOLO('yolov8n.pt')
model.train(data='data/data.yaml', epochs=50, imgsz=416)
model.export(format='onnx', project='models', name='best')
print('Exported ONNX model to models/best.onnx')
