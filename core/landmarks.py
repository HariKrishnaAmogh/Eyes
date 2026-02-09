import cv2
import mediapipe as mp
import numpy as np

class FaceLandmarks:
    def __init__(self, min_detection_confidence=0.6, min_tracking_confidence=0.6):
        self.mp_face_mesh = mp.solutions.face_mesh
        self.face_mesh = self.mp_face_mesh.FaceMesh(
            static_image_mode=False,
            max_num_faces=5,
            refine_landmarks=True,
            min_detection_confidence=min_detection_confidence,
            min_tracking_confidence=min_tracking_confidence
        )

    def extract(self, frame):
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = self.face_mesh.process(rgb)
        landmarks_all = []

        if results.multi_face_landmarks:
            for face_landmarks in results.multi_face_landmarks:
                coords = []
                h, w, _ = frame.shape
                for lm in face_landmarks.landmark:
                    coords.append((int(lm.x * w), int(lm.y * h)))
                landmarks_all.append(coords)

        return landmarks_all
