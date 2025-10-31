import cv2
from ultralytics import YOLO
from patched_yolo_infer import (
    MakeCropsDetectThem,
    CombineDetections,
    visualize_results_usual_yolo_inference,
    visualize_results,
)
img_path = 'C://engprak//Снимок экрана 2025-10-31 181525.png'
img = cv2.imread(img_path)

element_crops = MakeCropsDetectThem(
    image=img,
    model_path=YOLO(
        'C:/engprak/runs/detect/30 epoch augment true/weights/best.pt'),
    segment=False,
    show_crops=False,
    shape_x=600,
    shape_y=600,
    overlap_x=50,
    overlap_y=50,
    conf=0.5,
    iou=0.7,
    classes_list=0,
)

result = CombineDetections(element_crops, nms_threshold=0.05)

visualize_results_usual_yolo_inference(
    img,
    model=YOLO('C:/engprak/runs/detect/30 epoch augment true/weights/best.pt'),
    imgsz=640,
    conf=0.5,
    iou=0.7,
    thickness=8,
    show_boxes=True,
    show_class=False,
    axis_off=False
)
