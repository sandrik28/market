import os
import json
import numpy as np
import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense, Dropout, BatchNormalization, \
    GlobalAveragePooling2D
from tensorflow.keras.callbacks import ModelCheckpoint

# --- НАСТРОЙКИ ---
IMG_SIZE = (128, 128)
BATCH_SIZE = 64
EPOCHS = 15  # Можно 15, если есть время
DATASET_DIR = 'dataset'
MODEL_DIR = 'models'
MODEL_PATH = os.path.join(MODEL_DIR, 'best_model.h5')
CLASS_NAMES_PATH = 'class_names.json'


def train():
    # 1. Проверки
    if not os.path.exists(DATASET_DIR):
        print(f"ОШИБКА: Папка {DATASET_DIR} не найдена!")
        return

    if not os.path.exists(MODEL_DIR):
        os.makedirs(MODEL_DIR)

    print("=== НАЧАЛО ОБУЧЕНИЯ МОДЕЛИ ===")

    # 2. Подготовка данных
    train_datagen = ImageDataGenerator(
        rescale=1. / 255,
        rotation_range=20,
        width_shift_range=0.2,
        height_shift_range=0.2,
        horizontal_flip=True,
        validation_split=0.2
    )

    print("Загрузка изображений...")
    train_gen = train_datagen.flow_from_directory(
        DATASET_DIR,
        target_size=IMG_SIZE,
        batch_size=BATCH_SIZE,
        class_mode='categorical',
        subset='training'
    )

    val_gen = train_datagen.flow_from_directory(
        DATASET_DIR,
        target_size=IMG_SIZE,
        batch_size=BATCH_SIZE,
        class_mode='categorical',
        subset='validation'
    )

    # Сохраняем названия классов для app.py
    class_names = list(train_gen.class_indices.keys())
    with open(CLASS_NAMES_PATH, 'w') as f:
        json.dump(class_names, f)
    print(f"Классы сохранены: {class_names}")

    # 3. Архитектура (ResNet-style для крутости)
    print("Построение архитектуры...")
    model = Sequential([
        # Block 1
        Conv2D(32, (3, 3), activation='relu', input_shape=(128, 128, 3)),
        BatchNormalization(),
        MaxPooling2D(2, 2),

        # Block 2
        Conv2D(64, (3, 3), activation='relu'),
        BatchNormalization(),
        MaxPooling2D(2, 2),

        # Block 3
        Conv2D(128, (3, 3), activation='relu'),
        BatchNormalization(),
        MaxPooling2D(2, 2),

        # Block 4
        Conv2D(256, (3, 3), activation='relu'),
        BatchNormalization(),
        MaxPooling2D(2, 2),

        # Classifier
        GlobalAveragePooling2D(),
        Dense(512, activation='relu'),
        Dropout(0.5),
        Dense(len(class_names), activation='softmax')
    ])

    model.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])

    # 4. Обучение
    checkpoint = ModelCheckpoint(MODEL_PATH, save_best_only=True, monitor='val_accuracy', mode='max')

    print("Запуск тренировки (это займет время)...")
    history = model.fit(
        train_gen,
        epochs=EPOCHS,
        validation_data=val_gen,
        callbacks=[checkpoint]
    )

    print(f"\nГОТОВО! Модель сохранена в: {MODEL_PATH}")
    print("Теперь можно запускать app.py")


if __name__ == "__main__":
    train()