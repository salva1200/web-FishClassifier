import os
import json
import numpy as np
import tensorflow as tf
from tensorflow.keras.preprocessing import image
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input

# ── Load Model ──────────────────────────────────────────────────
model = tf.keras.models.load_model("Fish_Mix.h5")

# ── Class Names (urutan sesuai training ImageDataGenerator alfabetis) ──
class_names = ['ikan_lain', 'kakap_merah', 'kakap_putih', 'layang']

print("Model berhasil dimuat!")
print("Kelas:", class_names)


# ── Fungsi Prediksi ─────────────────────────────────────────────
def predict_image(img_path):
    img = image.load_img(img_path, target_size=(224, 224))
    img = image.img_to_array(img)
    img = np.expand_dims(img, axis=0)
    img = preprocess_input(img)

    pred       = model.predict(img, verbose=0)
    label      = class_names[np.argmax(pred)]
    confidence = round(float(np.max(pred)) * 100, 2)

    return label, confidence


# ── Jalankan Langsung ───────────────────────────────────────────
if __name__ == "__main__":
    import sys

    img_path = sys.argv[1] if len(sys.argv) > 1 else "test.jpg"

    if not os.path.exists(img_path):
        print(f"File tidak ditemukan: {img_path}")
    else:
        label, confidence = predict_image(img_path)
        print(f"\nHasil Prediksi:")
        print(f"  Spesies    : {label}")
        print(f"  Confidence : {confidence}%")