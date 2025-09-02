import os
import threading
import time
import cv2
import numpy as np
import mediapipe as mp
import math
import csv
from collections import deque
from datetime import datetime
from typing import Tuple, Deque, List, Dict, Any

try:
    from playsound import playsound
except Exception:
    playsound = None
try:
    import winsound
except Exception:
    winsound = None
from tensorflow.keras.models import load_model
import sys

# --- Konfigurasi & Path ---
SRC_DIR = os.path.dirname(__file__)
if SRC_DIR not in sys.path:
    sys.path.append(SRC_DIR)

MODEL_PATH = os.path.join(os.path.dirname(os.path.dirname(__file__)), 'models', 'drowsiness_model.h5')
ALARM_PATH = os.path.abspath(os.path.join(os.path.dirname(os.path.dirname(__file__)), 'assets', 'alarm.wav'))
LOG_FILE = 'drowsiness_log.csv'
IMG_SIZE: Tuple[int, int] = (224, 224)
FONT = cv2.FONT_HERSHEY_SIMPLEX


# --- Thresholds & Tuning ---
# CNN Model
THRESH_ON = 0.85
THRESH_OFF = 0.60
SMOOTH_ALPHA = 0.30
DROWSY_MIN_SEC = 2.0
ALARM_COOLDOWN_SEC = 5.0
# Yawn Detection
MAR_THRESH = 0.5  # Mouth Aspect Ratio threshold
YAWN_CONSEC_FRAMES = 20 # Consecutive frames to be considered a yawn
# Head Nod Detection
HEAD_NOD_PITCH_THRESH = -10 # Pitch degrees (negative is downward)
NOD_CONSEC_FRAMES = 5

# --- Helper Functions ---
def play_alarm_non_blocking(path: str):
    if playsound is not None and os.path.isfile(path):
        def _play():
            try: playsound(path)
            except Exception: pass
        threading.Thread(target=_play, daemon=True).start()
    elif winsound is not None:
        try: winsound.Beep(2000, 800)
        except Exception: pass

def preprocess_frame(frame: np.ndarray) -> np.ndarray:
    img = cv2.resize(frame, IMG_SIZE)
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    img = img.astype(np.float32) / 255.0
    return np.expand_dims(img, axis=0)

## NEW FUNCTION: Brightness Enhancement
def enhance_brightness(frame: np.ndarray) -> np.ndarray:
    """Enhances the brightness and contrast of a frame if it's too dark."""
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    h, s, v = cv2.split(hsv)
    
    # If the average brightness is below a threshold (e.g., 70), enhance contrast
    if np.mean(v) < 70:
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8,8))
        v_enhanced = clahe.apply(v)
        final_hsv = cv2.merge((h, s, v_enhanced))
        frame = cv2.cvtColor(final_hsv, cv2.COLOR_HSV2BGR)
    return frame

## PERBAIKAN: Fungsi grafik yang lebih tangguh (anti-keluar garis)
def draw_history_graph(frame: np.ndarray, history: Deque[float], width: int, height: int, thresh_on: float, thresh_off: float) -> None:
    """Menggambar grafik histori probabilitas di pojok kiri bawah frame."""
    x_start, y_start = 20, frame.shape[0] - height - 20
    overlay = frame.copy()
    cv2.rectangle(overlay, (x_start, y_start), (x_start + width, y_start + height), (20, 20, 20), -1)
    cv2.addWeighted(overlay, 0.6, frame, 0.4, 0, frame)

    # Hitung posisi Y untuk garis threshold
    y_on_raw = y_start + int(height * (1 - thresh_on))
    y_off_raw = y_start + int(height * (1 - thresh_off))
    
    ## TAMBAHAN: Pastikan garis tidak keluar dari kotak grafik
    y_on = int(np.clip(y_on_raw, y_start, y_start + height))
    y_off = int(np.clip(y_off_raw, y_start, y_start + height))

    # Gambar garis threshold
    cv2.line(frame, (x_start, y_on), (x_start + width, y_on), (0, 0, 255), 1, cv2.LINE_AA) # Merah
    cv2.line(frame, (x_start, y_off), (x_start + width, y_off), (0, 255, 255), 1, cv2.LINE_AA) # Kuning
    
    # Tampilkan teks di samping garis
    cv2.putText(frame, f"ON ({thresh_on:.2f})", (x_start + width + 5, y_on + 5), FONT, 0.4, (0, 0, 255), 1)
    cv2.putText(frame, f"OFF ({thresh_off:.2f})", (x_start + width + 5, y_off + 5), FONT, 0.4, (0, 255, 255), 1)

    # Siapkan titik-titik untuk digambar
    points = []
    if len(history) > 1:
        for i, val in enumerate(history):
            px = x_start + int(i * (width / (history.maxlen - 1)))
            py = y_start + height - int(val * height)
            points.append((px, py))

    # Gambar kurva probabilitas
    if len(points) > 1:
        cv2.polylines(frame, [np.array(points)], isClosed=False, color=(255, 255, 0), thickness=2)

def calculate_mar(landmarks) -> float:
    p_top = landmarks[13]
    p_bottom = landmarks[14]
    p_left = landmarks[61]
    p_right = landmarks[291]
    dist_vert = math.hypot(p_top.x - p_bottom.x, p_top.y - p_bottom.y)
    dist_horiz = math.hypot(p_left.x - p_right.x, p_left.y - p_right.y)
    return dist_vert / dist_horiz if dist_horiz > 0 else 0.0

def get_head_pose(landmarks, frame_shape) -> float:
    img_h, img_w = frame_shape
    face_3d = np.array([[0.0, 0.0, 0.0], [0.0, -330.0, -65.0], [-225.0, 170.0, -135.0], [225.0, 170.0, -135.0], [-150.0, -150.0, -125.0], [150.0, -150.0, -125.0]], dtype=np.float64)
    face_2d = np.array([(landmarks[1].x * img_w, landmarks[1].y * img_h), (landmarks[152].x * img_w, landmarks[152].y * img_h), (landmarks[263].x * img_w, landmarks[263].y * img_h), (landmarks[33].x * img_w, landmarks[33].y * img_h), (landmarks[287].x * img_w, landmarks[287].y * img_h), (landmarks[57].x * img_w, landmarks[57].y * img_h)], dtype=np.float64)
    focal_length = img_w
    cam_matrix = np.array([[focal_length, 0, img_w / 2], [0, focal_length, img_h / 2], [0, 0, 1]])
    _, rot_vec, _ = cv2.solvePnP(face_3d, face_2d, cam_matrix, np.zeros((4, 1)))
    rmat, _ = cv2.Rodrigues(rot_vec)
    p1 = np.array([1, 0, 0]); p2 = np.array([0, 1, 0]); p3 = np.array([0, 0, 1])
    v1 = np.dot(rmat, p1); v2 = np.dot(rmat, p2); v3 = np.dot(rmat, p3)
    pitch = math.atan2(v2[2], v3[2]) * 180 / math.pi
    return pitch

def log_event(writer, event_type: str, value: float):
    timestamp = datetime.now().strftime('%Y-%m-%d %H:%M:%S')
    writer.writerow([timestamp, event_type, f"{value:.2f}"])

def display_summary(start_time, events: List[Dict[str, Any]]):
    duration = time.monotonic() - start_time
    print("\n--- Session Summary ---")
    print(f"Total Duration: {int(duration // 60)} minutes {int(duration % 60)} seconds")
    if not events:
        print("No drowsiness events detected. Safe driving!")
        return
    print(f"Total Alerts Detected: {len(events)}")
    cnn_events = sum(1 for e in events if e['type'] == 'CNN_DROWSY')
    yawn_events = sum(1 for e in events if e['type'] == 'YAWN_DETECTED')
    nod_events = sum(1 for e in events if e['type'] == 'HEAD_NOD')
    print(f"  - Based on CNN Model: {cnn_events}")
    print(f"  - Based on Yawning: {yawn_events}")
    print(f"  - Based on Head Nod: {nod_events}")
    print(f"See details in the log file: {LOG_FILE}")
    print("----------------------\n")

## NEW FUNCTION: User Calibration
def calibrate_user(cap, model) -> Tuple[float, float]:
    """Runs a 10-second calibration to determine baseline CNN and Pitch."""
    print("[INFO] Starting calibration... Please look forward in an alert state for 10 seconds.")
    
    calibration_duration = 10  # seconds
    start_time = time.monotonic()
    
    prob_values = []
    pitch_values = []

    mp_face_mesh = mp.solutions.face_mesh
    with mp_face_mesh.FaceMesh(max_num_faces=1, refine_landmarks=True) as face_mesh:
        while time.monotonic() - start_time < calibration_duration:
            ret, frame = cap.read()
            if not ret: continue
            
            frame = cv2.flip(frame, 1)
            
            # Display calibration message
            remaining_time = calibration_duration - (time.monotonic() - start_time)
            cv2.putText(frame, f"CALIBRATING: {int(remaining_time)+1}s", (10, 30), FONT, 0.8, (0, 255, 255), 2)
            cv2.putText(frame, "Look forward (alert state)", (10, 60), FONT, 0.7, (0, 255, 255), 2)
            cv2.imshow('Drowsiness Detection', frame)
            cv2.waitKey(1)

            # Collect data
            inp = preprocess_frame(frame)
            prob_values.append(float(model.predict(inp, verbose=0)[0][0]))

            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            results = face_mesh.process(rgb_frame)
            if results.multi_face_landmarks:
                landmarks = results.multi_face_landmarks[0].landmark
                pitch_values.append(get_head_pose(landmarks, frame.shape[:2]))

    baseline_prob = np.mean(prob_values) if prob_values else 0.2
    baseline_pitch = np.mean(pitch_values) if pitch_values else 0.0
    
    print(f"[INFO] Calibration complete. Baseline Prob: {baseline_prob:.2f}, Baseline Pitch: {baseline_pitch:.2f}")
    time.sleep(2)
    return baseline_prob, baseline_pitch

# --- Main Function ---
def main():
    if not os.path.isfile(MODEL_PATH):
        print('[ERROR] Model not found:', MODEL_PATH)
        return

    print('[INFO] Loading model...')
    model = load_model(MODEL_PATH)

    mp_face_mesh = mp.solutions.face_mesh
    mp_drawing = mp.solutions.drawing_utils
    drawing_spec = mp_drawing.DrawingSpec(thickness=1, circle_radius=1, color=(0, 255, 0))

    print('[INFO] Opening webcam...')
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print('[ERROR] Could not open webcam.')
        return
        
    ## MODIFICATION: Run calibration
    baseline_prob, baseline_pitch = calibrate_user(cap, model)
    # Adjust thresholds based on calibration
    calibrated_nod_thresh = baseline_pitch + HEAD_NOD_PITCH_THRESH
    # The CNN threshold is the greater of the two: either a significant jump from baseline or a hardcoded minimum
    calibrated_thresh_on = max(baseline_prob + 0.5, THRESH_ON - 0.1) 
    print(f"[INFO] Calibrated thresholds set. CNN ON: >{calibrated_thresh_on:.2f}, NOD ON: <{calibrated_nod_thresh:.2f}")

    # Status variables
    alarm_on = False; smoothed_prob = None; drowsy_start_time = None
    last_alarm_time = 0.0; yawn_counter = 0; nod_counter = 0
    session_start_time = time.monotonic()
    
    # Optimization variables
    frame_counter = 0; SKIP_FRAMES = 5; last_prob_raw = 0.0
    
    prob_history = deque(maxlen=150)
    session_events = []

    with open(LOG_FILE, 'w', newline='') as f:
        csv_writer = csv.writer(f)
        csv_writer.writerow(['Timestamp', 'EventType', 'Value'])

        with mp_face_mesh.FaceMesh(max_num_faces=1, refine_landmarks=True, min_detection_confidence=0.5, min_tracking_confidence=0.5) as face_mesh:
            while True:
                ret, frame = cap.read()
                if not ret: break
                frame = cv2.flip(frame, 1)
                
                ## MODIFICATION: Apply brightness enhancement
                frame = enhance_brightness(frame)
                
                frame_counter += 1

                if frame_counter % SKIP_FRAMES == 0:
                    inp = preprocess_frame(frame)
                    prob_raw = float(model.predict(inp, verbose=0)[0][0])
                    last_prob_raw = prob_raw
                else:
                    prob_raw = last_prob_raw 

                if smoothed_prob is None: smoothed_prob = prob_raw
                else: smoothed_prob = (1.0 - SMOOTH_ALPHA) * smoothed_prob + SMOOTH_ALPHA * prob_raw
                prob_history.append(smoothed_prob)

                yawn_detected = False; head_nod_detected = False
                
                rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                results = face_mesh.process(rgb_frame)
                
                mar, pitch = 0.0, 0.0
                if results.multi_face_landmarks:
                    landmarks = results.multi_face_landmarks[0].landmark
                    
                    mar = calculate_mar(landmarks)
                    if mar > MAR_THRESH: yawn_counter += 1
                    else: yawn_counter = 0
                    if yawn_counter >= YAWN_CONSEC_FRAMES: yawn_detected = True

                    pitch = get_head_pose(landmarks, frame.shape[:2])
                    ## MODIFICATION: Use calibrated nod threshold
                    if pitch < calibrated_nod_thresh: nod_counter += 1
                    else: nod_counter = 0
                    if nod_counter >= NOD_CONSEC_FRAMES: head_nod_detected = True

                now = time.monotonic()
                ## MODIFICATION: Use calibrated CNN threshold
                cnn_drowsy = smoothed_prob >= calibrated_thresh_on

                if not alarm_on:
                    if (cnn_drowsy and drowsy_start_time is None) or yawn_detected or head_nod_detected:
                        if drowsy_start_time is None: drowsy_start_time = now

                    if drowsy_start_time is not None:
                        if (cnn_drowsy and (now - drowsy_start_time) >= DROWSY_MIN_SEC) or yawn_detected or head_nod_detected:
                            play_alarm_non_blocking(ALARM_PATH)
                            alarm_on = True
                            last_alarm_time = now
                            
                            if yawn_detected: event = {'type': 'YAWN_DETECTED', 'value': mar}
                            elif head_nod_detected: event = {'type': 'HEAD_NOD', 'value': pitch}
                            else: event = {'type': 'CNN_DROWSY', 'value': smoothed_prob}
                            
                            session_events.append(event)
                            log_event(csv_writer, event['type'], event['value'])
                else: 
                    if (now - last_alarm_time) >= ALARM_COOLDOWN_SEC and smoothed_prob <= THRESH_OFF:
                        alarm_on = False
                        drowsy_start_time = None
                        yawn_counter = 0
                        nod_counter = 0

                if not cnn_drowsy and not yawn_detected and not head_nod_detected:
                    drowsy_start_time = None
                
                if results.multi_face_landmarks:
                    mp_drawing.draw_landmarks(image=frame, landmark_list=results.multi_face_landmarks[0], connections=mp_face_mesh.FACEMESH_TESSELATION, landmark_drawing_spec=drawing_spec, connection_drawing_spec=drawing_spec)

                color = (0, 0, 255) if alarm_on or cnn_drowsy or yawn_detected or head_nod_detected else (0, 255, 0)
                cv2.putText(frame, f"CNN Prob: {smoothed_prob:.2f}", (10, 30), FONT, 0.7, color, 2)
                cv2.putText(frame, f"MAR: {mar:.2f}", (10, 60), FONT, 0.7, (255,255,0) if yawn_detected else color, 2)
                cv2.putText(frame, f"Pitch: {pitch:.2f}", (10, 90), FONT, 0.7, (255,255,0) if head_nod_detected else color, 2)
                if alarm_on:
                    cv2.putText(frame, 'DROWSINESS ALERT!', (10, 130), FONT, 1.0, (0, 0, 255), 3)

                draw_history_graph(frame, prob_history, width=300, height=100, thresh_on=calibrated_thresh_on, thresh_off=THRESH_OFF)

                cv2.imshow('Drowsiness Detection v3.0 - Calibrated', frame)
                key = cv2.waitKey(1) & 0xFF
                if key == ord('q'):
                    break
    
    cap.release()
    cv2.destroyAllWindows()
    display_summary(session_start_time, session_events)


if __name__ == "__main__":
    main()