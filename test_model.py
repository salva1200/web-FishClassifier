import tensorflow as tf

model = tf.keras.models.load_model("Fish_Mix.h5")

print("Model berhasil dibaca!")
model.summary()