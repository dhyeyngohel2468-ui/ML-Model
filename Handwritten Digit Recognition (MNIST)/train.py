
from pathlib import Path

import numpy as np
import tensorflow as tf
from keras.datasets import mnist
from keras.models import Sequential
from keras.layers import (
    Conv2D,
    MaxPooling2D,
    Flatten,
    Dense,
    Dropout
)
from keras.utils import to_categorical


# Configure project paths and model parameters
BASE_DIR = Path(__file__).resolve().parent
MODEL_DIR = BASE_DIR / "models"
MODEL_PATH = MODEL_DIR / "mnist_model.keras"

EPOCHS = 10
BATCH_SIZE = 64
NUM_CLASSES = 10

CLASS_NAMES = [
    "Zero",
    "One",
    "Two",
    "Three",
    "Four",
    "Five",
    "Six",
    "Seven",
    "Eight",
    "Nine"
]


# Load the MNIST training and testing datasets
print("\nLoading MNIST dataset...")

(x_train, y_train), (x_test, y_test) = mnist.load_data()

print("Training images:", x_train.shape)
print("Testing images:", x_test.shape)


# Reshape, normalize images and encode labels
print("\nPreprocessing dataset...")

x_train = x_train.reshape((60000, 28, 28, 1))
x_test = x_test.reshape((10000, 28, 28, 1))

x_train = x_train.astype("float32") / 255.0
x_test = x_test.astype("float32") / 255.0

y_train = to_categorical(y_train, NUM_CLASSES)
y_test = to_categorical(y_test, NUM_CLASSES)


# Build the convolutional neural network
print("\nBuilding CNN model...")

model = Sequential([
    Conv2D(
        32,
        (3, 3),
        activation="relu",
        input_shape=(28, 28, 1)
    ),

    MaxPooling2D((2, 2)),

    Conv2D(
        64,
        (3, 3),
        activation="relu"
    ),

    MaxPooling2D((2, 2)),

    Conv2D(
        64,
        (3, 3),
        activation="relu"
    ),

    Flatten(),

    Dense(128, activation="relu"),

    Dropout(0.5),

    Dense(NUM_CLASSES, activation="softmax")
])


# Compile the model using Adam optimizer and categorical crossentropy
model.compile(
    optimizer="adam",
    loss="categorical_crossentropy",
    metrics=["accuracy"]
)

model.summary()


# Train the model using the training dataset
print("\nStarting model training...")

history = model.fit(
    x_train,
    y_train,
    epochs=EPOCHS,
    batch_size=BATCH_SIZE,
    validation_split=0.2,
    verbose=1
)


# Evaluate model performance on the test dataset
print("\nEvaluating model on test dataset...")

test_loss, test_accuracy = model.evaluate(
    x_test,
    y_test,
    verbose=1
)

print("\n========== MODEL RESULTS ==========")
print(f"Test Loss: {test_loss:.4f}")
print(f"Test Accuracy: {test_accuracy * 100:.2f}%")


# Save the trained model in the models directory
MODEL_DIR.mkdir(parents=True, exist_ok=True)

model.save(MODEL_PATH)

print("\nModel saved successfully!")
print(f"Location: {MODEL_PATH}")


# Test the trained model on one sample image
print("\nTesting a sample prediction...")

sample_image = np.expand_dims(x_test[0], axis=0)

prediction = model.predict(sample_image, verbose=0)

predicted_class = int(np.argmax(prediction[0]))
confidence = float(np.max(prediction[0])) * 100

actual_class = int(np.argmax(y_test[0]))

print(f"Predicted Class: {CLASS_NAMES[predicted_class]}")
print(f"Confidence: {confidence:.2f}%")
print(f"Actual Class: {CLASS_NAMES[actual_class]}")

print("\nTraining process completed!")
