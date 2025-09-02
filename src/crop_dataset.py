import os
import cv2
import mediapipe as mp

RAW_DIR = "data/raw"
CROP_DIR = "data/processed"
IMG_SIZE = (224, 224)

mp_face_mesh = mp.solutions.face_mesh

def crop_face(frame, landmarks):
    img_h, img_w = frame.shape[:2]
    xs = [int(l.x * img_w) for l in landmarks]
    ys = [int(l.y * img_h) for l in landmarks]
    x_min, x_max = max(min(xs) - 20, 0), min(max(xs) + 20, img_w)
    y_min, y_max = max(min(ys) - 20, 0), min(max(ys) + 20, img_h)
    face_img = frame[y_min:y_max, x_min:x_max]
    if face_img.size == 0:
        return None
    return cv2.resize(face_img, IMG_SIZE)

def process_folder(class_name):
    src_folder = os.path.join(RAW_DIR, class_name)
    dst_folder = os.path.join(CROP_DIR, class_name)
    os.makedirs(dst_folder, exist_ok=True)
    with mp_face_mesh.FaceMesh(static_image_mode=True, max_num_faces=1) as face_mesh:
        for fname in os.listdir(src_folder):
            if not fname.lower().endswith(('.jpg', '.jpeg', '.png', '.bmp')):
                continue
            img_path = os.path.join(src_folder, fname)
            img = cv2.imread(img_path)
            if img is None: continue
            results = face_mesh.process(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
            if results.multi_face_landmarks:
                landmarks = results.multi_face_landmarks[0].landmark
                cropped = crop_face(img, landmarks)
                if cropped is not None:
                    cv2.imwrite(os.path.join(dst_folder, fname), cropped)

if __name__ == "__main__":
    for class_name in os.listdir(RAW_DIR):
        if os.path.isdir(os.path.join(RAW_DIR, class_name)):
            print(f"Processing {class_name}...")
            process_folder(class_name)
    print("Selesai crop dataset!")