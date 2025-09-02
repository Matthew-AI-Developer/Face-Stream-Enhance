import cv2
import argparse
import time
from utils.camera import Camera
from models.face_detector import FaceDetector
from models.face_enhancer import FaceEnhancer
from Core.processor import FrameProcessor

def main(camera_index: int):
    try:
        camera = Camera(camera_index)
        detector = FaceDetector(min_detection_confidence=0.6)
        enhancer = FaceEnhancer()
        processor = FrameProcessor(detector, enhancer)

    except Exception as e:
        print(f"Init Error: {e}")
        return

    fps_start = time.time()
    fps_frames = 0
    
    try:
        while camera.is_opened():
            success, frame = camera.read()
            if not success:
                print("Frame Read Error")
                break

            fps_frames += 1
            if time.time() - fps_start >= 1:
                fps = fps_frames
                fps_start = time.time()
                fps_frames = 0

            processed_frame = processor.process_frame(frame)
            cv2.imshow("Live Refiner", processed_frame)

            if cv2.waitKey(1) & 0xFF == ord('q'):
                break
    
    finally:
        camera.release()
        cv2.destroyAllWindows()

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="Live AI Refiner")
    parser.add_argument('--camera', type=int, default=0, help='Camera index.')
    args = parser.parse_args()
    main(camera_index=args.camera)