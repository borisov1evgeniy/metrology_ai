import cv2
video_path = "C:/engprak/data/video_2025-10-24_18-31-36.mp4"
cap = cv2.VideoCapture(video_path)
fps = cap.get(cv2.CAP_PROP_FPS)
width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

number_frame = 0
second = 0
while cap.isOpened():
    number_frame += 1
    success, frame = cap.read()
    if not success:
        print("Конец видео")
        break
    if number_frame >= second*fps:
        second += 3
        img_path = f"C:/engprak/data/video_not_label_data/frame_{int(second/3)}.jpg"
        cv2.imwrite(img_path, frame)


cv2.destroyAllWindows()
