import cv2
import mediapipe as mp
import numpy as np
import streamlit as st

mp_face = mp.solutions.face_detection
mp_drawing = mp.solutions.drawing_utils


def detectar_faces_marcadas(imagem: np.ndarray) -> np.ndarray:
    """
    Detecta faces e desenha bounding boxes na imagem original.
    Retorna a imagem com as marcações.
    """
    if imagem is None or not isinstance(imagem, np.ndarray):
        raise ValueError("A imagem fornecida deve ser um np.ndarray válido.")

    imagem_rgb: np.ndarray = cv2.cvtColor(imagem, cv2.COLOR_BGR2RGB)

    with mp_face.FaceDetection(model_selection=0, min_detection_confidence=0.5) as detector:
        results = detector.process(imagem_rgb)

        if results.detections:
            for det in results.detections:
                mp_drawing.draw_detection(imagem, det)

    return imagem


def recortar_faces(imagem: np.ndarray) -> list[np.ndarray]:
    """
    Detecta faces e retorna uma lista com cada face recortada.
    """
    if imagem is None or not isinstance(imagem, np.ndarray):
        raise ValueError("A imagem fornecida deve ser um np.ndarray válido.")

    imagem_rgb: np.ndarray = cv2.cvtColor(imagem, cv2.COLOR_BGR2RGB)
    faces = []

    with mp_face.FaceDetection(model_selection=0, min_detection_confidence=0.5) as detector:
        results = detector.process(imagem_rgb)

        if results.detections:
            for det in results.detections:
                bbox = det.location_data.relative_bounding_box
                h, w, _ = imagem.shape

                x_min = int(bbox.xmin * w)
                y_min = int(bbox.ymin * h)
                box_width = int(bbox.width * w)
                box_height = int(bbox.height * h)

                x_min = max(0, x_min)
                y_min = max(0, y_min)
                x_max = min(w, x_min + box_width)
                y_max = min(h, y_min + box_height)

                face = imagem[y_min:y_max, x_min:x_max]
                faces.append(face)

    return faces


# --- Configuração do Streamlit ---
st.set_page_config(
    page_title="Face detection and cut",
    page_icon="📝",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.title("AI Image detection and cut 🤖✍️")
st.subheader("Upload Your Images")

uploaded_file = st.file_uploader("Escolha uma imagem", type=["jpg", "jpeg", "png"])

if uploaded_file is not None:
    file_bytes = np.asarray(bytearray(uploaded_file.read()), dtype=np.uint8)
    imagem = cv2.imdecode(file_bytes, 1)

    # Imagem com marcações
    imagem_faces = detectar_faces_marcadas(imagem.copy())
    st.image(cv2.cvtColor(imagem_faces, cv2.COLOR_BGR2RGB), caption="Imagem com marcações", channels="RGB")

    # Faces recortadas
    faces = recortar_faces(imagem)
    if faces:
        st.subheader("Faces recortadas")
        for i, face in enumerate(faces):
            st.image(cv2.cvtColor(face, cv2.COLOR_BGR2RGB), caption=f"Face {i+1}", channels="RGB")
    else:
        st.warning("Nenhuma face detectada!")
