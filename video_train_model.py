from ultralytics import YOLO
import torch

if __name__ == "__main__":
    model = YOLO('C:/engprak/data/video_for_model/best.pt')
    results = model.train(data='C:/engprak/data/video_for_model/data.yaml', augment=True,
                          device='cuda:0', imgsz=640, epochs=50, batch=8, workers=8, seed=10)
