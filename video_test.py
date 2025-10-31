from ultralytics import YOLO
import numpy as np
import cv2

model = YOLO("C:/engprak/runs/detect/video_train/weights/best.pt")
video_path = "C:/engprak/data/video_2025-10-24_18-31-36.mp4"
cap = cv2.VideoCapture(video_path)
fps = cap.get(cv2.CAP_PROP_FPS)
width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
fourcc = cv2.VideoWriter_fourcc(*'mp4v')
out = cv2.VideoWriter('out.mp4', fourcc, fps, (width, height))

while cap.isOpened():
    success, frame = cap.read()
    if not success:
        print("Конец видео")
        break
    results = model(frame)
    if results[0].boxes is not None:
        boxes = results[0].boxes.xyxy.cpu()
        annotated_frame = frame
        x1, y1, x2, y2 = boxes[0]
        cv2.rectangle(annotated_frame, (int(x1), int(y1)), (int(x2),
                      int(y2)), color=(255, 0, 0), thickness=5)
        cv2.imshow("YOLOv8 Tracking", annotated_frame)
        out.write(annotated_frame)
    else:
        cv2.imshow("YOLOv8 Tracking", frame)
        out.write(frame)
    if cv2.waitKey(1) == 27:
        break

cap.release()
out.release()
cv2.destroyAllWindows()
