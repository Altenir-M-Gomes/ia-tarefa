import cv2
import mediapipe as mp
from google.colab.patches import cv2_imshow
import cv2
import mediapipe as mp
import numpy as np

mp_face = mp.solutions.face_detection
mp_drawing = mp.solutions.drawing_utils

def detectar_faces(imagem: np.ndarray) -> np.ndarray:
    """
    Detecta rostos em uma imagem OpenCV e desenha retângulos ao redor deles.

    Args:
        imagem (np.ndarray): Imagem BGR (OpenCV), formato (altura, largura, 3), dtype=uint8.

    Returns:
        np.ndarray: Mesma imagem com retângulos desenhados ao redor dos rostos.
    """
    if imagem is None or not isinstance(imagem, np.ndarray):
        raise ValueError("A imagem fornecida deve ser um np.ndarray válido.")

    # Converter BGR -> RGB (MediaPipe usa RGB)
    imagem_rgb: np.ndarray = cv2.cvtColor(imagem, cv2.COLOR_BGR2RGB)
    
    with mp_face.FaceDetection(model_selection=0, min_detection_confidence=0.5) as detector:
        results = detector.process(imagem_rgb)
        if results.detections:
            for det in results.detections:
                mp_drawing.draw_detection(imagem, det)
    
    return imagem
