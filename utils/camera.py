import cv2

class Camera:
    def __init__(self, device_index=0):
        self.cap = cv2.VideoCapture(device_index)
        if not self.cap.isOpened():
            raise IOError(f"Cam Error: {device_index}")

    def is_opened(self):
        return self.cap.isOpened()

    def read(self):
        return self.cap.read()

    def release(self):
        if self.cap:
            self.cap.release()
            
    def __del__(self):
        self.release()

if __name__ == '__main__':
    try:
        camera = Camera(0)
    except IOError as e:
        print(e)
        exit()

    while camera.is_opened():
        success, frame = camera.read()
        if not success:
            print("Frame Read Error")
            break

        cv2.imshow("Camera Test", frame)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break
            
    camera.release()
    cv2.destroyAllWindows()