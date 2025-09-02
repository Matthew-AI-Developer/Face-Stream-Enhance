import cv2
import mediapipe as mp
from typing import List, Tuple
import numpy as np

class FaceDetector:
    def __init__(self, min_detection_confidence: float = 0.5):
        self.face_detection = mp.solutions.face_detection.FaceDetection(
            model_selection=1,
            min_detection_confidence=min_detection_confidence)

    def detect_faces(self, image: np.ndarray) -> List[Tuple[int, int, int, int]]:
        h, w, _ = image.shape
        results = self.face_detection.process(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
        boxes = []
        if results.detections:
            for d in results.detections:
                b = d.location_data.relative_bounding_box
                boxes.append((
                    int(b.xmin * w),
                    int(b.ymin * h),
                    int(b.width * w),
                    int(b.height * h)))
        return boxes

if __name__ == '__main__':
    detector = FaceDetector()
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("Cam Error")
        exit()

    while True:
        success, frame = cap.read()
        if not success:
            print("Read Error")
            break

        faces = detector.detect_faces(frame)

        for (x, y, w, h) in faces:
            cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 2)

        cv2.imshow("Face Test", frame)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()