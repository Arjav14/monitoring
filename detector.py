import cv2
from ultralytics import YOLO


class HumanDetector:
    def __init__(self, model_path="yolov8n.pt"):
        self.model = YOLO(model_path)

    def detect_person(self, frame, roi):
        x1, y1, x2, y2 = roi
        roi_frame = frame[y1:y2, x1:x2]

        results = self.model(roi_frame, verbose=False)[0]

        for box in results.boxes:
            cls = int(box.cls[0])
            if cls == 0:  # person
                return True

        return False