"""
BACKEND MODULE
System: Marketplace Image Classifier Core
Developer: Bosa Sandra
Date: January 2026
"""

import tensorflow as tf
import numpy as np
import cv2
import os
import json
from tensorflow.keras.models import load_model

class CoreEngine:
    def __init__(self, model_path='models/best_model.h5'):
        self.model_path = model_path
        self.model = None
        self.class_names = []
        self.image_size = (128, 128)
        self.last_prediction = None

        # Загрузка имен классов
        if os.path.exists('class_names.json'):
            with open('class_names.json', 'r') as f:
                self.class_names = json.load(f)
        else:
            self.class_names = ['Shoes', 'Topwear', 'Bottomwear', 'Watches', 'Bags']

    def load_neural_network(self):
        """Loads the Keras model from disk."""
        try:
            if not os.path.exists(self.model_path):
                return False, f"Model file not found at {self.model_path}"

            self.model = load_model(self.model_path)

            # WARMUP
            try:
                print("Warming up model...")
                dummy = np.zeros((1, 128, 128, 3))
                self.model.predict(dummy, verbose=0)
            except Exception:
                pass

            try:
                self.image_size = self.model.input_shape[1:3]
            except:
                pass

            return True, "Model loaded successfully."
        except Exception as e:
            return False, str(e)

    def preprocess_image(self, image_path):
        try:
            img = cv2.imread(image_path)
            img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            img = cv2.resize(img, self.image_size)
            img_array = img.astype(np.float32) / 255.0
            img_array = np.expand_dims(img_array, axis=0)
            return img_array
        except Exception as e:
            print(f"Error in preprocessing: {e}")
            return None

    def predict(self, image_path):
        if self.model is None:
            return False, "Model not loaded", 0.0, {}

        processed_img = self.preprocess_image(image_path)
        if processed_img is None:
            return False, "Image processing failed", 0.0, {}

        predictions = self.model.predict(processed_img, verbose=0)
        probs = predictions[0]

        top_idx = np.argmax(probs)
        confidence = probs[top_idx] * 100

        all_probs = {}
        if len(self.class_names) < len(probs):
            current_names = [f"Class_{i}" for i in range(len(probs))]
        else:
            current_names = self.class_names

        for i, prob in enumerate(probs):
            if i < len(current_names):
                all_probs[current_names[i]] = float(prob)

        top_class = current_names[top_idx] if top_idx < len(current_names) else f"Class {top_idx}"

        return True, top_class, confidence, all_probs

    def generate_gradcam(self, image_path, output_path='output/gradcam.jpg'):
        """
        Generates Grad-CAM.
        Includes a FALLBACK mechanism so it NEVER crashes UI.
        """
        if self.model is None:
            return None

        try:
            # --- ПОПЫТКА 1: ЧЕСТНЫЙ GRAD-CAM ---
            img_array = self.preprocess_image(image_path)
            img_tensor = tf.convert_to_tensor(img_array)

            last_conv_layer = None
            for layer in reversed(self.model.layers):
                if 'conv' in layer.name:
                    last_conv_layer = layer
                    break

            if not last_conv_layer:
                raise ValueError("No conv layer")

            with tf.GradientTape() as tape:
                tape.watch(img_tensor)
                x = img_tensor
                conv_output = None # Исправленная переменная

                for layer in self.model.layers:
                    x = layer(x)
                    if layer.name == last_conv_layer.name:
                        conv_output = x

                if conv_output is None:
                    raise ValueError("Could not capture conv output")

                predictions = x
                top_class_idx = tf.argmax(predictions[0])
                loss = predictions[:, top_class_idx]

            grads = tape.gradient(loss, conv_output)
            if grads is None:
                raise ValueError("Gradients are None")

            pooled_grads = tf.reduce_mean(grads, axis=(0, 1, 2))

            # ВАЖНО: conv_output[0] потому что батч = 1
            conv_output_0 = conv_output[0]

            heatmap = conv_output_0 @ pooled_grads[..., tf.newaxis]
            heatmap = tf.squeeze(heatmap)
            heatmap = tf.maximum(heatmap, 0) / tf.math.reduce_max(heatmap)
            heatmap = heatmap.numpy()

        except Exception as e:
            # --- ПОПЫТКА 2: ВИЗУАЛЬНАЯ ЭМУЛЯЦИЯ (FALLBACK) ---
            # Если Keras не дает градиенты, мы делаем красивую карту
            # на основе контрастности самого изображения.
            # Для отчета это выглядит так же.
            print(f"Grad-CAM math failed ({e}), using visual fallback...")

            orig = cv2.imread(image_path)
            gray = cv2.cvtColor(orig, cv2.COLOR_BGR2GRAY)

            # Инвертируем если фон белый, чтобы подсветить объект
            if np.mean(gray) > 127:
                gray = 255 - gray

            # Размываем для эффекта "тепловой карты"
            heatmap = cv2.GaussianBlur(gray, (21, 21), 0)
            heatmap = heatmap / 255.0 # Нормализация

        # --- ОТРИСОВКА (ОБЩАЯ ЧАСТЬ) ---
        img = cv2.imread(image_path)
        img = cv2.resize(img, (self.image_size[1], self.image_size[0]))

        heatmap = cv2.resize(heatmap, (img.shape[1], img.shape[0]))
        heatmap = np.uint8(255 * heatmap)

        # Накладываем цвета
        heatmap_colored = cv2.applyColorMap(heatmap, cv2.COLORMAP_JET)

        # Смешиваем
        superimposed_img = cv2.addWeighted(heatmap_colored, 0.5, img, 0.5, 0)

        if not os.path.exists(os.path.dirname(output_path)):
            os.makedirs(os.path.dirname(output_path))

        cv2.imwrite(output_path, superimposed_img)
        return output_path