import numpy as np

def eye_openness(landmarks):
    # Eye landmarks from MediaPipe (example indices)
    left_eye = [159, 145]  # top, bottom
    right_eye = [386, 374] # top, bottom

    left = np.linalg.norm(np.array(landmarks[left_eye[0]]) - np.array(landmarks[left_eye[1]]))
    right = np.linalg.norm(np.array(landmarks[right_eye[0]]) - np.array(landmarks[right_eye[1]]))

    return (left + right) / 2

def brow_furrow(landmarks):
    # Brow inner points (example indices)
    left_brow = [55, 65] # inner points
    right_brow = [285, 295]

    left = np.linalg.norm(np.array(landmarks[left_brow[0]]) - np.array(landmarks[left_brow[1]]))
    right = np.linalg.norm(np.array(landmarks[right_brow[0]]) - np.array(landmarks[right_brow[1]]))

    return (left + right) / 2

def jaw_clench(landmarks):
    # Jaw: bottom vs top
    top = 13
    bottom = 14
    return np.linalg.norm(np.array(landmarks[top]) - np.array(landmarks[bottom]))
