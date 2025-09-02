# train.py

import os
import tensorflow as tf
from tensorflow.keras.callbacks import ModelCheckpoint, EarlyStopping, ReduceLROnPlateau
import matplotlib.pyplot as plt
import pandas as pd

# Import dari file lain yang sudah kita buat
from model import build_cnn_model
from utils import load_split_dataset

# --- Konfigurasi Training ---
DATA_DIR = "data/processed"  # Sesuaikan dengan path ke folder 'drowsy' & 'not_drowsy'
MODEL_DIR = "models"
MODEL_PATH = os.path.join(MODEL_DIR, "drowsiness_model.h5")
IMG_HEIGHT = 224
IMG_WIDTH = 224
BATCH_SIZE = 32
EPOCHS = 50

# --- 1. Memuat Dataset ---
print("[INFO] Memuat dataset...")
train_ds, val_ds, class_names = load_split_dataset(
    DATA_DIR, IMG_HEIGHT, IMG_WIDTH, BATCH_SIZE
)

# --- 2. Membangun Model ---
print("[INFO] Membangun model CNN...")
model = build_cnn_model(input_shape=(IMG_HEIGHT, IMG_WIDTH, 3))

# --- 3. Compile Model ---
print("[INFO] Compiling model...")
model.compile(
    optimizer='adam',
    loss='binary_crossentropy',
    metrics=['accuracy']
)

model.summary()

# --- 4. Menyiapkan Callbacks ---
os.makedirs(MODEL_DIR, exist_ok=True)

callbacks = [
    EarlyStopping(monitor='val_loss', patience=10, restore_best_weights=True),
    ModelCheckpoint(filepath=MODEL_PATH, monitor='val_loss', save_best_only=True),
    ReduceLROnPlateau(monitor='val_loss', factor=0.2, patience=5)
]

# --- 5. Melatih Model ---
print("[INFO] Mulai training...")
history = model.fit(
    train_ds,
    validation_data=val_ds,
    epochs=EPOCHS,
    callbacks=callbacks
)

# --- 6. Visualisasi Hasil Training ---
print("[INFO] Membuat plot histori training...")

# Gunakan key yang benar sesuai Keras: 'accuracy', 'val_accuracy', 'loss', 'val_loss'
acc = history.history.get('accuracy', [])
val_acc = history.history.get('val_accuracy', [])
loss = history.history.get('loss', [])
val_loss = history.history.get('val_loss', [])

epochs_range = range(len(acc))

plt.figure(figsize=(12, 6))
plt.subplot(1, 2, 1)
plt.plot(epochs_range, acc, label='Training Accuracy')
plt.plot(epochs_range, val_acc, label='Validation Accuracy')
plt.legend(loc='lower right')
plt.title('Training and Validation Accuracy')

plt.subplot(1, 2, 2)
plt.plot(epochs_range, loss, label='Training Loss')
plt.plot(epochs_range, val_loss, label='Validation Loss')
plt.legend(loc='upper right')
plt.title('Training and Validation Loss')

plt.savefig('training_history.png')
plt.show()

# --- 7. Menyimpan Histori Training ke CSV ---
print("[INFO] Menyimpan histori training ke file CSV...")

# Konversi history object ke pandas DataFrame
hist_df = pd.DataFrame(history.history) 

# Tambahkan kolom epoch agar lebih mudah dibaca (epoch dimulai dari 0)
hist_df['epoch'] = list(range(len(hist_df)))

# Simpan ke file CSV
hist_df.to_csv('training_history.csv', index=False)

print(f"[SUCCESS] Histori training telah disimpan di training_history.csv")
print(f"[SUCCESS] Model terbaik telah disimpan di {MODEL_PATH}")
print("[INFO] Training selesai.")