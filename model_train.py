from ultralytics import YOLO
import torch

if __name__ == "__main__":
    model = YOLO('yolov8x.pt')
    results = model.train(data='C:\engprak\data\data.yaml', augment=True,
                          device='cuda:0', imgsz=1280, epochs=30, batch=8, workers=8, seed=10)
