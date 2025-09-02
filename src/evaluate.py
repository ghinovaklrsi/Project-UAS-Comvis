import tensorflow as tf
from tensorflow.keras.models import load_model
from sklearn.metrics import classification_report, confusion_matrix
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import ConfusionMatrixDisplay

# Path ke model dan data uji
MODEL_PATH = "models/drowsiness_model.h5"
TEST_DIR = "data/test"  # Buat folder test berisi drowsy & not_drowsy

IMG_HEIGHT = 224
IMG_WIDTH = 224
BATCH_SIZE = 32

# Load model
model = load_model(MODEL_PATH)

# Load test dataset
test_ds_raw = tf.keras.utils.image_dataset_from_directory(
    TEST_DIR,
    image_size=(IMG_HEIGHT, IMG_WIDTH),
    batch_size=BATCH_SIZE,
    shuffle=False
)
class_names = test_ds_raw.class_names  # Simpan class_names sebelum .map()
test_ds = test_ds_raw.map(lambda x, y: (tf.cast(x, tf.float32) / 255.0, y))

# Prediksi
y_true = np.concatenate([y.numpy() for x, y in test_ds])
y_pred_prob = model.predict(test_ds)
y_pred = (y_pred_prob > 0.5).astype(int).flatten()

# Evaluasi
report = classification_report(y_true, y_pred, target_names=class_names, output_dict=True)
conf_matrix = confusion_matrix(y_true, y_pred)

print("Classification Report:")
print(classification_report(y_true, y_pred, target_names=class_names))
print("Confusion Matrix:")
print(conf_matrix)

# Simpan classification report ke CSV
report_df = pd.DataFrame(report).transpose()
report_df.to_csv("classification_report.csv", index=True)

# Simpan confusion matrix ke CSV
conf_matrix_df = pd.DataFrame(conf_matrix, index=class_names, columns=class_names)
conf_matrix_df.to_csv("confusion_matrix.csv", index=True)

# Plot confusion matrix tanpa angka bawaan
disp = ConfusionMatrixDisplay(confusion_matrix=conf_matrix, display_labels=class_names)
fig, ax = plt.subplots(figsize=(5, 5))
disp.plot(ax=ax, cmap='Blues', colorbar=True, values_format='')  # include_values=False agar tidak double angka

# Hitung persentase
cm = conf_matrix.astype('float') / conf_matrix.sum(axis=1)[:, np.newaxis]

# Tambahkan angka dan persentase pada baris berbeda
for i in range(conf_matrix.shape[0]):
    for j in range(conf_matrix.shape[1]):
        count = conf_matrix[i, j]
        percent = cm[i, j]
        # ax.text(j, i-0.15, f"{count}", ha="center", va="center", color="black", fontsize=14, fontweight='bold')
        ax.text(j, i+0.18, f"({percent:.2f})", ha="center", va="center", color="black", fontsize=12)

plt.title("Confusion Matrix")
plt.xlabel("predicted label")
plt.ylabel("true label")
plt.tight_layout()
plt.savefig("confusion_matrix_plot.png")
plt.show()