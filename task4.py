import os
import cv2
import numpy as np
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import classification_report

from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense, Dropout
from tensorflow.keras.utils import to_categorical
from tensorflow.keras.optimizers import Adam

from tqdm import tqdm

# ---------------- CONFIG ----------------
DATASET_PATH = "Dataset/leapGestRecog"
IMG_SIZE = 48          # ↓ reduced
EPOCHS = 10            # ↓ reduced
BATCH_SIZE = 32
SUBJECT_LIMIT = 3      # ↓ limit subjects
IMG_LIMIT = 30         # ↓ limit images
# ----------------------------------------

X = []
y = []

print("[INFO] Loading dataset (limited)...")

for subject in os.listdir(DATASET_PATH)[:SUBJECT_LIMIT]:
    subject_path = os.path.join(DATASET_PATH, subject)

    for gesture in os.listdir(subject_path):
        gesture_path = os.path.join(subject_path, gesture)

        for img_name in os.listdir(gesture_path)[:IMG_LIMIT]:
            img_path = os.path.join(gesture_path, img_name)
            img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
            img = cv2.resize(img, (IMG_SIZE, IMG_SIZE))

            X.append(img)
            y.append(gesture)

X = np.array(X, dtype="float32")
y = np.array(y)

print(f"[INFO] Total samples loaded: {len(X)}")

# Normalize & reshape
X = X.reshape(-1, IMG_SIZE, IMG_SIZE, 1) / 255.0

# Encode labels
le = LabelEncoder()
y_encoded = le.fit_transform(y)
y_cat = to_categorical(y_encoded)

print("[INFO] Classes:", le.classes_)

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y_cat, test_size=0.2, random_state=42, stratify=y_encoded
)

# ---------------- CNN MODEL ----------------
model = Sequential([
    Conv2D(32, (3,3), activation="relu", input_shape=(IMG_SIZE, IMG_SIZE, 1)),
    MaxPooling2D(2,2),

    Conv2D(64, (3,3), activation="relu"),
    MaxPooling2D(2,2),

    Flatten(),
    Dense(128, activation="relu"),
    Dropout(0.5),
    Dense(len(le.classes_), activation="softmax")
])

model.compile(
    optimizer=Adam(learning_rate=0.001),
    loss="categorical_crossentropy",
    metrics=["accuracy"]
)

model.summary()

print("[INFO] Training model...")
history = model.fit(
    X_train, y_train,
    epochs=EPOCHS,
    batch_size=BATCH_SIZE,
    validation_split=0.1
)

print("[INFO] Evaluating model...")
loss, acc = model.evaluate(X_test, y_test)
print(f"Test Accuracy: {acc:.4f}")

# Predictions & report
y_pred = model.predict(X_test)

print("\nClassification Report:\n")
print(classification_report(
    np.argmax(y_test, axis=1),
    np.argmax(y_pred, axis=1),
    target_names=le.classes_
))

# ---------------- PLOTS ----------------
plt.figure(figsize=(12,5))

plt.subplot(1,2,1)
plt.plot(history.history["accuracy"], label="Train Acc")
plt.plot(history.history["val_accuracy"], label="Val Acc")
plt.title("Accuracy")
plt.legend()

plt.subplot(1,2,2)
plt.plot(history.history["loss"], label="Train Loss")
plt.plot(history.history["val_loss"], label="Val Loss")
plt.title("Loss")
plt.legend()

plt.show()

# Save model
model.save("gesture_cnn_model.h5")
print("[INFO] Model saved as gesture_cnn_model.h5")

