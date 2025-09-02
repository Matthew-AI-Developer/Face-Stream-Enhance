import cv2
import numpy as np
from gfpgan import GFPGANer

class FaceEnhancer:
    def __init__(self, model_path='GFPGANv1.4.pth', upscale=2, bg_upsampler=None):
        self.restorer = GFPGANer(
            model_path=model_path,
            upscale=upscale,
            arch='clean',
            channel_multiplier=2,
            bg_upsampler=bg_upsampler)
        
    def enhance_face(self, face_image: np.ndarray) -> np.ndarray:
        _, restored_faces, _ = self.restorer.enhance(
            face_image,
            has_aligned=False,
            only_center_face=True)
        
        if restored_faces:
            return restored_faces[0]
        return face_image

if __name__ == '__main__':
    try:
        enhancer = FaceEnhancer()
    except Exception as e:
        print(f"Init Error: {e}")
        exit()

    image_path = 'test_face.jpg'
    original_image = cv2.imread(image_path)

    if original_image is None:
        print(f"Read Error: '{image_path}' not found.")
        exit()
        
    enhanced_image = enhancer.enhance_face(original_image)
    h, w, _ = original_image.shape
    enhanced_image = cv2.resize(enhanced_image, (w, h))
    combined_image = np.concatenate((original_image, enhanced_image), axis=1)

    cv2.imshow("Original vs. Enhanced", combined_image)
    cv2.waitKey(0)
    cv2.destroyAllWindows()