import os
import json
import numpy as np
import tensorflow as tf
import matplotlib.pyplot as plt

from tensorflow.keras import layers, models
from tensorflow.keras.applications import MobileNetV2
from sklearn.metrics import classification_report, confusion_matrix


# ============================================================
# 1. REPRODUCIBILITY
# ============================================================

SEED = 42
tf.keras.utils.set_random_seed(SEED)


# ============================================================
# 2. CONFIGURATION
# ============================================================

IMG_SIZE = (224, 224)
BATCH_SIZE = 16

INITIAL_EPOCHS = 8
FINE_TUNE_EPOCHS = 8

NUM_CLASSES = 4

TRAIN_DIR = os.path.join("dataset", "Training")
TEST_DIR = os.path.join("dataset", "Testing")

MODEL_DIR = "model"
EVALUATION_DIR = "evaluation"

MODEL_PATH = os.path.join(
    MODEL_DIR,
    "neuroscan_ai_model.keras"
)

BEST_WEIGHTS_PATH = os.path.join(
    MODEL_DIR,
    "neuroscan_best.weights.h5"
)

CLASS_NAMES_PATH = os.path.join(
    MODEL_DIR,
    "class_names.json"
)

os.makedirs(MODEL_DIR, exist_ok=True)
os.makedirs(EVALUATION_DIR, exist_ok=True)


# ============================================================
# 3. CHECK DATASET
# ============================================================

if not os.path.exists(TRAIN_DIR):
    raise FileNotFoundError(
        f"Training dataset not found: {TRAIN_DIR}"
    )

if not os.path.exists(TEST_DIR):
    raise FileNotFoundError(
        f"Testing dataset not found: {TEST_DIR}"
    )


# ============================================================
# 4. LOAD TRAINING DATA
# ============================================================

print("\n==============================================")
print("Loading Training Dataset")
print("==============================================")

train_dataset = tf.keras.utils.image_dataset_from_directory(
    TRAIN_DIR,
    labels="inferred",
    label_mode="categorical",
    image_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    validation_split=0.20,
    subset="training",
    seed=SEED,
    shuffle=True
)


# ============================================================
# 5. LOAD VALIDATION DATA
# ============================================================

print("\n==============================================")
print("Loading Validation Dataset")
print("==============================================")

validation_dataset = tf.keras.utils.image_dataset_from_directory(
    TRAIN_DIR,
    labels="inferred",
    label_mode="categorical",
    image_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    validation_split=0.20,
    subset="validation",
    seed=SEED,
    shuffle=False
)


# ============================================================
# 6. LOAD TEST DATA
# ============================================================

print("\n==============================================")
print("Loading Testing Dataset")
print("==============================================")

test_dataset = tf.keras.utils.image_dataset_from_directory(
    TEST_DIR,
    labels="inferred",
    label_mode="categorical",
    image_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    shuffle=False
)


# ============================================================
# 7. CLASS NAMES
# ============================================================

class_names = train_dataset.class_names

print("\n==============================================")
print("Detected Classes")
print("==============================================")

for i, class_name in enumerate(class_names):
    print(f"{i}: {class_name}")

if len(class_names) != NUM_CLASSES:
    raise ValueError(
        f"Expected {NUM_CLASSES} classes, "
        f"but found {len(class_names)} classes."
    )

# Ensure testing folders use exactly the same class order.
if test_dataset.class_names != class_names:
    raise ValueError(
        "Training and testing class orders do not match.\n"
        f"Training: {class_names}\n"
        f"Testing:  {test_dataset.class_names}"
    )

with open(CLASS_NAMES_PATH, "w") as file:
    json.dump(class_names, file, indent=4)


# ============================================================
# 8. PERFORMANCE OPTIMIZATION
# ============================================================

AUTOTUNE = tf.data.AUTOTUNE

train_dataset = train_dataset.prefetch(AUTOTUNE)
validation_dataset = validation_dataset.prefetch(AUTOTUNE)
test_dataset = test_dataset.prefetch(AUTOTUNE)


# ============================================================
# 9. DATA AUGMENTATION
# ============================================================

data_augmentation = tf.keras.Sequential(
    [
        layers.RandomFlip("horizontal"),
        layers.RandomRotation(0.10),
        layers.RandomZoom(0.10),
        layers.RandomTranslation(
            height_factor=0.05,
            width_factor=0.05
        )
    ],
    name="data_augmentation"
)


# ============================================================
# 10. LOAD MOBILENETV2
# ============================================================

print("\n==============================================")
print("Loading MobileNetV2")
print("==============================================")

base_model = MobileNetV2(
    input_shape=(224, 224, 3),
    include_top=False,
    weights="imagenet"
)
base_model.trainable = False


# ============================================================
# 11. BUILD NEUROSCAN AI MODEL
# ============================================================

inputs = layers.Input(
    shape=(224, 224, 3),
    name="brain_mri_input"
)

x = data_augmentation(inputs)

# MobileNetV2 preprocessing is INSIDE the saved model.
x = tf.keras.applications.mobilenet_v2.preprocess_input(x)

# CNN feature extraction.
x = base_model(
    x,
    training=False
)

# IMPORTANT:
# Expose the feature map through an outer-model layer.
# This makes Grad-CAM reliably connected to model.inputs.
x = layers.Activation(
    "linear",
    name="mobilenetv2_features"
)(x)

x = layers.GlobalAveragePooling2D(
    name="global_average_pooling"
)(x)

x = layers.Dropout(
    0.30,
    name="dropout"
)(x)

outputs = layers.Dense(
    NUM_CLASSES,
    activation="softmax",
    name="classification_output"
)(x)

model = models.Model(
    inputs=inputs,
    outputs=outputs,
    name="NeuroScan_AI"
)


print("\n==============================================")
print("NeuroScan AI Architecture")
print("==============================================")

model.summary()


# ============================================================
# 12. COMPILE INITIAL MODEL
# ============================================================

model.compile(
    optimizer=tf.keras.optimizers.Adam(
        learning_rate=1e-4
    ),
    loss="categorical_crossentropy",
    metrics=["accuracy"]
)


# ============================================================
# 13. CALLBACKS
# ============================================================

checkpoint_callback = tf.keras.callbacks.ModelCheckpoint(
    filepath=BEST_WEIGHTS_PATH,
    monitor="val_accuracy",
    mode="max",
    save_best_only=True,
    save_weights_only=True,
    verbose=1
)

early_stopping_callback = tf.keras.callbacks.EarlyStopping(
    monitor="val_accuracy",
    mode="max",
    patience=3,
    restore_best_weights=True,
    verbose=1
)

reduce_lr_callback = tf.keras.callbacks.ReduceLROnPlateau(
    monitor="val_loss",
    factor=0.3,
    patience=2,
    min_lr=1e-7,
    verbose=1
)

callbacks = [
    checkpoint_callback,
    early_stopping_callback,
    reduce_lr_callback
]


# ============================================================
# 14. INITIAL TRAINING
# ============================================================

print("\n==============================================")
print("PHASE 1: Training Classification Head")
print("==============================================")

history_initial = model.fit(
    train_dataset,
    validation_data=validation_dataset,
    epochs=INITIAL_EPOCHS,
    callbacks=callbacks
)


# ============================================================
# 15. FINE-TUNING MOBILENETV2
# ============================================================

print("\n==============================================")
print("PHASE 2: Fine-Tuning MobileNetV2")
print("==============================================")

base_model.trainable = True

# Freeze earlier layers.
for layer in base_model.layers[:-30]:
    layer.trainable = False

# Keep Batch Normalization layers frozen.
for layer in base_model.layers:
    if isinstance(
        layer,
        tf.keras.layers.BatchNormalization
    ):
        layer.trainable = False

print("\nTrainable layers:")

for layer in base_model.layers:
    if layer.trainable:
        print(layer.name)

model.compile(
    optimizer=tf.keras.optimizers.Adam(
        learning_rate=1e-5
    ),
    loss="categorical_crossentropy",
    metrics=["accuracy"]
)

history_fine = model.fit(
    train_dataset,
    validation_data=validation_dataset,
    epochs=FINE_TUNE_EPOCHS,
    callbacks=callbacks
)


# ============================================================
# 16. LOAD GLOBAL BEST VALIDATION WEIGHTS
# ============================================================

print("\n==============================================")
print("Loading Best Validation Weights")
print("==============================================")

if os.path.exists(BEST_WEIGHTS_PATH):
    model.load_weights(BEST_WEIGHTS_PATH)
    print(
        f"Best weights loaded from: "
        f"{BEST_WEIGHTS_PATH}"
    )
else:
    print(
        "WARNING: Best weights file was not found. "
        "Using current model weights."
    )


# ============================================================
# 17. COMBINE TRAINING HISTORY
# ============================================================

accuracy = (
    history_initial.history["accuracy"]
    + history_fine.history["accuracy"]
)

val_accuracy = (
    history_initial.history["val_accuracy"]
    + history_fine.history["val_accuracy"]
)

loss = (
    history_initial.history["loss"]
    + history_fine.history["loss"]
)

val_loss = (
    history_initial.history["val_loss"]
    + history_fine.history["val_loss"]
)


# ============================================================
# 18. TRAINING ACCURACY / VALIDATION ACCURACY GRAPH
# ============================================================

plt.figure(figsize=(10, 6))

plt.plot(
    accuracy,
    label="Training Accuracy"
)

plt.plot(
    val_accuracy,
    label="Validation Accuracy"
)

plt.title(
    "NeuroScan AI - Training and Validation Accuracy"
)

plt.xlabel("Epoch")
plt.ylabel("Accuracy")
plt.legend()
plt.grid(True)
plt.tight_layout()

plt.savefig(
    os.path.join(
        EVALUATION_DIR,
        "accuracy_graph.png"
    )
)

plt.close()


# ============================================================
# 19. TRAINING LOSS / VALIDATION LOSS GRAPH
# ============================================================

plt.figure(figsize=(10, 6))

plt.plot(
    loss,
    label="Training Loss"
)

plt.plot(
    val_loss,
    label="Validation Loss"
)

plt.title(
    "NeuroScan AI - Training and Validation Loss"
)

plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.legend()
plt.grid(True)
plt.tight_layout()

plt.savefig(
    os.path.join(
        EVALUATION_DIR,
        "loss_graph.png"
    )
)

plt.close()


# ============================================================
# 20. FINAL TESTING
# ============================================================

print("\n==============================================")
print("FINAL TESTING")
print("==============================================")

test_loss, test_accuracy = model.evaluate(
    test_dataset,
    verbose=1
)

print(
    f"\nTesting Loss: {test_loss:.4f}"
)

print(
    f"Testing Accuracy: "
    f"{test_accuracy * 100:.2f}%"
)


# ============================================================
# 21. PREDICT TEST DATA
# ============================================================

print("\nGenerating predictions...")

predictions = model.predict(
    test_dataset,
    verbose=1
)

y_pred = np.argmax(
    predictions,
    axis=1
)

y_true = np.concatenate(
    [
        np.argmax(labels.numpy(), axis=1)
        for images, labels in test_dataset
    ]
)


# ============================================================
# 22. CLASSIFICATION REPORT
# ============================================================

print("\n==============================================")
print("CLASSIFICATION REPORT")
print("==============================================")

report = classification_report(
    y_true,
    y_pred,
    target_names=class_names,
    digits=4,
    zero_division=0
)

print(report)

with open(
    os.path.join(
        EVALUATION_DIR,
        "classification_report.txt"
    ),
    "w"
) as file:
    file.write(report)


# ============================================================
# 23. CONFUSION MATRIX
# ============================================================

cm = confusion_matrix(
    y_true,
    y_pred
)

print("\n==============================================")
print("CONFUSION MATRIX")
print("==============================================")

print(cm)

plt.figure(figsize=(8, 7))

plt.imshow(cm)

plt.title(
    "NeuroScan AI - Confusion Matrix"
)

plt.xlabel("Predicted Class")
plt.ylabel("Actual Class")

plt.xticks(
    range(len(class_names)),
    class_names,
    rotation=45
)

plt.yticks(
    range(len(class_names)),
    class_names
)

for i in range(len(class_names)):
    for j in range(len(class_names)):
        plt.text(
            j,
            i,
            cm[i, j],
            ha="center",
            va="center"
        )

plt.colorbar()
plt.tight_layout()

plt.savefig(
    os.path.join(
        EVALUATION_DIR,
        "confusion_matrix.png"
    )
)

plt.close()


# ============================================================
# 24. SAVE FINAL MODEL
# ============================================================

# Best validation weights were loaded above, so the saved
# model represents the best checkpoint selected by val_accuracy.
model.save(MODEL_PATH)


print("\n==============================================")
print("MODEL SAVED")
print("==============================================")

print(f"Model: {MODEL_PATH}")
print(f"Best weights: {BEST_WEIGHTS_PATH}")
print(f"Classes: {CLASS_NAMES_PATH}")


print("\n==============================================")
print("EVALUATION FILES")
print("==============================================")

print(
    "Accuracy graph: "
    "evaluation/accuracy_graph.png"
)

print(
    "Loss graph: "
    "evaluation/loss_graph.png"
)

print(
    "Confusion matrix: "
    "evaluation/confusion_matrix.png"
)

print(
    "Classification report: "
    "evaluation/classification_report.txt"
)

print("\n==============================================")
print("NEUROSCAN AI TRAINING COMPLETED")
print("==============================================")
