# =========================================================
# 1. Importación de librerías
# =========================================================
import tensorflow as tf
import tensorflow_datasets as tfds
import matplotlib.pyplot as plt
import numpy as np
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
import warnings
warnings.filterwarnings("ignore")

# =========================================================
# 2. Carga y preprocesamiento del dataset MNIST
# =========================================================
(ds_train, ds_test), ds_info = tfds.load(
    'mnist',
    split=['train[:80%]', 'train[80%:]'],
    as_supervised=True,
    with_info=True
)

def preprocessing(img, label):
    img = tf.image.resize(img, (28,28))
    img = tf.cast(img, tf.float32)/255.0
    return img, label

train_ds = ds_train.map(preprocessing).shuffle(1000).batch(32).prefetch(1)
test_ds = ds_test.map(preprocessing).batch(32).prefetch(1)

# =========================================================
# 3. Visualización de ejemplos
# =========================================================
for imgs, labels in train_ds.take(1):
    for i in range(6):
        plt.subplot(2, 3, i+1)
        plt.imshow(imgs[i].numpy().squeeze(), cmap='gray')
        plt.title(f"Etiqueta: {labels[i].numpy()}")
        plt.axis('off')
plt.suptitle("Ejemplos de imágenes del conjunto de entrenamiento")
plt.show()

# =========================================================
# 4. Definición del modelo CNN
# =========================================================
model = tf.keras.models.Sequential([
    tf.keras.layers.Conv2D(16, (3,3), activation='relu', input_shape=(28, 28,1)),
    tf.keras.layers.MaxPooling2D(),
    tf.keras.layers.Conv2D(32, (3,3), activation='relu'),
    tf.keras.layers.MaxPooling2D(),
    tf.keras.layers.Conv2D(64, (3,3), activation='relu'),
    tf.keras.layers.MaxPooling2D(),
    tf.keras.layers.Flatten(),
    tf.keras.layers.Dense(64, activation='relu'),
    tf.keras.layers.Dense(10, activation='softmax')
])

model.summary()  # Muestra la arquitectura

# =========================================================
# 5. Compilación y entrenamiento
# =========================================================
model.compile(optimizer='adam',
              loss='sparse_categorical_crossentropy',
              metrics=['accuracy'])

history = model.fit(train_ds, epochs=5, validation_data=test_ds)

# =========================================================
# 6. Gráfico de rendimiento
# =========================================================
plt.figure(figsize=(7,5))
plt.plot(history.history['accuracy'], label='Entrenamiento')
plt.plot(history.history['val_accuracy'], label='Validación')
plt.grid()
plt.legend()
plt.title("Evolución de la precisión del modelo CNN")
plt.xlabel("Épocas")
plt.ylabel("Precisión")
plt.show()

# =========================================================
# 7. Predicciones y visualización
# =========================================================
for imgs, labels in test_ds.take(1):
    preds = model.predict(imgs)
    for i in range(6):
        plt.subplot(2, 3, i+1)
        plt.imshow(imgs[i].numpy().squeeze(), cmap='gray')
        plt.title(f"Real: {labels[i].numpy()} | Pred: {np.argmax(preds[i])}")
        plt.axis('off')
plt.suptitle("Predicciones del modelo CNN")
plt.show()