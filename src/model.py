# model.py

import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Input, Conv2D, MaxPooling2D, Flatten, Dense, Dropout, BatchNormalization

def build_cnn_model(input_shape=(224, 224, 3)):
    """
    Membangun model CNN dengan teknik regularisasi sesuai materi kuliah.
    """
    model = Sequential([
        # Input Layer
        Input(shape=input_shape),
        
        # --- Blok Ekstraksi Fitur 1 ---
        Conv2D(32, (3, 3), padding='same', activation='relu'),
        BatchNormalization(), # Menstabilkan training [cite: 467]
        MaxPooling2D(pool_size=(2, 2)),
        
        # --- Blok Ekstraksi Fitur 2 ---
        Conv2D(64, (3, 3), padding='same', activation='relu'),
        BatchNormalization(),
        MaxPooling2D(pool_size=(2, 2)),
        
        # --- Blok Ekstraksi Fitur 3 ---
        Conv2D(128, (3, 3), padding='same', activation='relu'),
        BatchNormalization(),
        MaxPooling2D(pool_size=(2, 2)),
        
        # --- Blok Klasifikasi ---
        Flatten(),
        
        Dense(128, activation='relu'),
        Dropout(0.5), # Mencegah overfitting [cite: 387, 398]
        
        # Output Layer
        # Aktivasi sigmoid untuk klasifikasi biner [cite: 1965]
        Dense(1, activation='sigmoid') 
    ])
    
    return model