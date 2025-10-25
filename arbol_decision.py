# -----------------------------------------------------
# Clasificación de dígitos manuscritos con Árbol de Decisión
# -----------------------------------------------------
import tensorflow as tf
from sklearn.tree import DecisionTreeClassifier, plot_tree
from sklearn.metrics import accuracy_score
import matplotlib.pyplot as plt
import numpy as np

(x_train, y_train), (x_test, y_test) = tf.keras.datasets.mnist.load_data()

# Preprocesamiento: normalizar y aplanar las imágenes
x_train_flat = x_train.reshape(-1, 28*28) / 255.0
x_test_flat = x_test.reshape(-1, 28*28) / 255.0

# Entrenar un árbol de decisión
tree = DecisionTreeClassifier(
    criterion='entropy',   # o 'gini'
    max_depth=20,          # limitar profundidad para evitar sobreajuste
    random_state=42
)
tree.fit(x_train_flat[:10000], y_train[:10000])  # usar subset por tiempo

# Evaluar rendimiento
y_pred = tree.predict(x_test_flat[:2000])
acc_tree = accuracy_score(y_test[:2000], y_pred)
print(f"\nPrecisión del Árbol de Decisión: {acc_tree:.4f}")

# Visualizar ejemplos de predicción
for i in range(6):
    plt.subplot(2,3,i+1)
    plt.imshow(x_test[i], cmap='gray')
    plt.title(f"Real: {y_test[i]} | Pred: {y_pred[i]}")
    plt.axis('off')
plt.suptitle("Predicciones del Árbol de Decisión")
plt.show()