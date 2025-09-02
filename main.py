import cv2
import argparse
import time
import os
import numpy as np
import threading

from utils.camera import Camera
from models.face_detector import FaceDetector
from models.face_enhancer import FaceEnhancer
from Core.processor import FrameProcessor

latest_frame_to_process = None
latest_processed_frame = None
frame_lock = threading.Lock()
stop_event = threading.Event()

def process_frames_background(processor):
    global latest_frame_to_process, latest_processed_frame
    
    while not stop_event.is_set():
        frame_to_process = None
        with frame_lock:
            if latest_frame_to_process is not None:
                frame_to_process = latest_frame_to_process
                latest_frame_to_process = None

        if frame_to_process is not None:
            processed = processor.process_frame(frame_to_process)
            with frame_lock:
                latest_processed_frame = processed
        else:
            time.sleep(0.01)

def main(camera_index: int):
    global latest_frame_to_process, latest_processed_frame

    os.makedirs('saved_images', exist_ok=True)

    try:
        camera = Camera(device_index=camera_index)
        detector = FaceDetector(min_detection_confidence=0.6)
        enhancer = FaceEnhancer()
        processor = FrameProcessor(face_detector=detector, face_enhancer=enhancer)

    except Exception as e:
        print(f"Init Error: {e}")
        return

    processor_thread = threading.Thread(target=process_frames_background, args=(processor,), daemon=True)
    processor_thread.start()

    try:
        while True:
            success, frame = camera.read()
            if not success:
                break

            with frame_lock:
                if latest_frame_to_process is None:
                    latest_frame_to_process = frame.copy()

            display_frame = frame
            with frame_lock:
                if latest_processed_frame is not None:
                    display_frame = latest_processed_frame
            
            guide_text = "'S' Save | 'Q' Quit"
            text_x, text_y = 10, 30
            cv2.putText(display_frame, guide_text, (text_x, text_y), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1, cv2.LINE_AA)

            cv2.imshow("Live Refiner", display_frame)

            key = cv2.waitKey(1) & 0xFF
            
            if key == ord('q'):
                break
            
            elif key == ord('s'):
                filename = f"saved_images/capture_{int(time.time())}.png"
                cv2.imwrite(filename, display_frame)

    finally:
        stop_event.set()
        camera.release()
        cv2.destroyAllWindows()

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="Live AI Refiner")
    parser.add_argument('--camera', type=int, default=0, help='Camera index.')
    args = parser.parse_args()
    main(camera_index=args.camera)