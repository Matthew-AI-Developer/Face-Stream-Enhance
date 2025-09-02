import cv2
import numpy as np
from models.face_detector import FaceDetector
from models.face_enhancer import FaceEnhancer

class FrameProcessor:
    def __init__(self, face_detector: FaceDetector, face_enhancer: FaceEnhancer):
        self.face_detector = face_detector
        self.face_enhancer = face_enhancer

    def process_frame(self, frame: np.ndarray) -> np.ndarray:
        face_boxes = self.face_detector.detect_faces(frame)
        output_frame = frame.copy()

        for (x, y, w, h) in face_boxes:
            padding_w = int(w * 0.2)
            padding_h = int(h * 0.2)
            
            x1 = max(0, x - padding_w)
            y1 = max(0, y - padding_h)
            x2 = min(frame.shape[1], x + w + padding_w)
            y2 = min(frame.shape[0], y + h + padding_h)

            cropped_face = frame[y1:y2, x1:x2]

            if cropped_face.size == 0:
                continue

            enhanced_face = self.face_enhancer.enhance_face(cropped_face)
            resized_enhanced_face = cv2.resize(enhanced_face, (x2 - x1, y2 - y1))
            output_frame[y1:y2, x1:x2] = resized_enhanced_face
            
        return output_frame

if __name__ == '__main__':
    try:
        detector = FaceDetector()
        enhancer = FaceEnhancer()
        processor = FrameProcessor(detector, enhancer)
    except Exception as e:
        print(f"Init Error: {e}")
        exit()

    image_path = 'test_group_photo.jpg'
    input_image = cv2.imread(image_path)

    if input_image is None:
        print(f"Read Error: '{image_path}' not found.")
        exit()
    
    result_frame = processor.process_frame(input_image)
    combined_view = np.concatenate((input_image, result_frame), axis=1)

    cv2.imshow('Original vs. Processed', combined_view)
    cv2.waitKey(0)
    cv2.destroyAllWindows()