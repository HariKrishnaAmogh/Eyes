import cv2
import numpy as np
from collections import deque
from core.face_detection import FaceDetector
from core.tracking import CentroidTracker
from core.landmarks import FaceLandmarks
from core.feature_extraction import eye_openness, brow_furrow, jaw_clench

WINDOW_SIZE = 10  # frames to smooth
GRAPH_HEIGHT = 50
GRAPH_WIDTH = 80

# Helper: normalize feature to 0-1
def normalize(value, min_val, max_val):
    value = max(min_val, min(max_val, value))
    return (value - min_val) / (max_val - min_val)

# Draw full face structure
def draw_full_face_structure(frame, landmarks):
    line_color = (255, 255, 0)  # Cyan
    features = {
        "jaw": list(range(0, 17)),
        "left_eyebrow": [70, 63, 105],
        "right_eyebrow": [300, 293, 334],
        "left_eye": [33, 133, 159, 145],
        "right_eye": [362, 263, 386, 374],
        "nose_bridge": [1, 2, 98, 327],
        "mouth_outer": [78, 308, 82, 87, 14, 13, 311, 402],
        "mouth_inner": [78, 95, 88, 178, 87, 14, 317, 402]
    }
    for points in features.values():
        for i in range(len(points)-1):
            p1 = landmarks[points[i]]
            p2 = landmarks[points[i+1]]
            if p1 and p2:
                cv2.line(frame, (int(p1[0]), int(p1[1])), (int(p2[0]), int(p2[1])), line_color, 1)

# Draw vertical stress bar and numeric stress value
def draw_stress_bar(frame, landmarks, stress_score, bar_height=100, bar_width=10, offset=20):
    max_x = max([int(p[0]) for p in landmarks if p])
    min_y = min([int(p[1]) for p in landmarks if p])
    max_y = max([int(p[1]) for p in landmarks if p])
    y_center = (min_y + max_y) // 2

    top = (max_x + offset, y_center - bar_height // 2)
    bottom = (max_x + offset, y_center + bar_height // 2)

    # Determine color
    if stress_score < 33:
        color = (0, 255, 0)
    elif stress_score < 66:
        color = (0, 255, 255)
    else:
        color = (0, 0, 255)

    # Background
    cv2.rectangle(frame, (top[0]-bar_width//2, top[1]), (bottom[0]+bar_width//2, bottom[1]), (50,50,50), -1)
    # Filled bar
    fill_height = int(bar_height * (stress_score / 100))
    fill_top = bottom[1] - fill_height
    cv2.rectangle(frame, (top[0]-bar_width//2, fill_top), (bottom[0]+bar_width//2, bottom[1]), color, -1)
    # Numeric value
    cv2.putText(frame, f"{int(stress_score)}%", (top[0]-bar_width, top[1]-5),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)

# Draw mini real-time stress graph above bar
def draw_stress_graph(frame, landmarks, history):
    if not history:
        return
    max_x = max([int(p[0]) for p in landmarks if p])
    min_y = min([int(p[1]) for p in landmarks if p])
    max_y = max([int(p[1]) for p in landmarks if p])
    y_center = (min_y + max_y) // 2

    top_left = (max_x + 30, y_center - GRAPH_HEIGHT // 2 - 60)
    num_points = len(history)
    if num_points < 2:
        return

    scaled_points = [int(GRAPH_HEIGHT * (s / 100)) for s in history]
    for i in range(1, num_points):
        pt1 = (top_left[0] + int(GRAPH_WIDTH*(i-1)/(WINDOW_SIZE-1)), top_left[1] + GRAPH_HEIGHT - scaled_points[i-1])
        pt2 = (top_left[0] + int(GRAPH_WIDTH*i/(WINDOW_SIZE-1)), top_left[1] + GRAPH_HEIGHT - scaled_points[i])
        cv2.line(frame, pt1, pt2, (0, 255, 255), 1)

# Multi-face stress dashboard
def draw_dashboard(frame, stress_dict):
    x_start, y_start = frame.shape[1]-150, 10
    cv2.rectangle(frame, (x_start-5, y_start-5), (frame.shape[1]-10, y_start + 20 + 20*len(stress_dict)), (50,50,50), -1)
    cv2.putText(frame, "ID  Stress%", (x_start, y_start+15), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200,200,200), 1)
    for idx, (object_id, stress) in enumerate(stress_dict.items()):
        color = (0,255,0) if stress<33 else (0,255,255) if stress<66 else (0,0,255)
        cv2.putText(frame, f"{object_id}   {int(stress)}%", (x_start, y_start + 35 + 20*idx),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)

# Stress heatmap overlay on key facial regions
def draw_stress_heatmap(frame, landmarks, stress_score):
    alpha = 0.4  # transparency
    if stress_score < 33:
        color = (0, 255, 0)
    elif stress_score < 66:
        color = (0, 255, 255)
    else:
        color = (0, 0, 255)
    color = tuple([int(c*alpha) for c in color])

    jaw_pts = np.array([landmarks[i] for i in range(0,17) if landmarks[i]], np.int32)
    if jaw_pts.size > 0:
        cv2.fillPoly(frame, [jaw_pts], color)
    left_brow = np.array([landmarks[i] for i in [70,63,105] if landmarks[i]], np.int32)
    right_brow = np.array([landmarks[i] for i in [300,293,334] if landmarks[i]], np.int32)
    if left_brow.size > 0 and right_brow.size > 0:
        forehead_pts = np.vstack((left_brow, right_brow[::-1]))
        cv2.fillPoly(frame, [forehead_pts], color)

def main():
    cap = cv2.VideoCapture(0)
    detector = FaceDetector()
    tracker = CentroidTracker()
    landmark_extractor = FaceLandmarks()
    feature_history = {}
    stress_history = {}

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        faces = detector.detect(frame)
        objects = tracker.update(faces)
        landmarks_all = landmark_extractor.extract(frame)
        stress_dict = {}

        for object_id, (centroid, landmarks) in enumerate(zip(objects.values(), landmarks_all)):
            x, y = centroid

            draw_full_face_structure(frame, landmarks)

            eye = eye_openness(landmarks)
            brow = brow_furrow(landmarks)
            jaw = jaw_clench(landmarks)

            if object_id not in feature_history:
                feature_history[object_id] = deque(maxlen=WINDOW_SIZE)
                stress_history[object_id] = deque(maxlen=WINDOW_SIZE)
            feature_history[object_id].append({"eye": eye, "brow": brow, "jaw": jaw})

            history = feature_history[object_id]
            avg_eye = sum(f["eye"] for f in history)/len(history)
            avg_brow = sum(f["brow"] for f in history)/len(history)
            avg_jaw = sum(f["jaw"] for f in history)/len(history)

            norm_eye = 1 - normalize(avg_eye, 5, 9)
            norm_brow = normalize(avg_brow, 5, 12)
            norm_jaw = normalize(avg_jaw, 10, 20)
            stress_score = (0.4*norm_eye + 0.35*norm_brow + 0.25*norm_jaw) * 100
            stress_score = max(0, min(100, stress_score))
            stress_dict[object_id] = stress_score
            stress_history[object_id].append(stress_score)

            min_x = min([int(p[0]) for p in landmarks if p])
            min_y = min([int(p[1]) for p in landmarks if p])
            cv2.putText(frame, f"ID {object_id}", (min_x, min_y - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)

            draw_stress_bar(frame, landmarks, stress_score)
            draw_stress_graph(frame, landmarks, stress_history[object_id])
            draw_stress_heatmap(frame, landmarks, stress_score)

            cv2.circle(frame, (x, y), 4, (0, 255, 0), -1)

        draw_dashboard(frame, stress_dict)
        cv2.imshow("Eyes - Stress Tracker", frame)
        if cv2.waitKey(1) & 0xFF == 27:
            break

    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
