############################################################
# APPLE DISEASE CLASSIFIER
# MobileNetV2 + Transfer Learning
############################################################

import tensorflow as tf

from tensorflow.keras import layers
from tensorflow.keras import Model
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input
from sklearn.metrics import confusion_matrix, classification_report
import numpy as np

print("=" * 60)
print("TensorFlow Version :", tf.__version__)
print("=" * 60)

############################################################
# SETTINGS
############################################################

TRAIN_PATH = "PlantVillageDataset/train_val_test/train"
VAL_PATH = "PlantVillageDataset/train_val_test/val"
TEST_PATH = "PlantVillageDataset/train_val_test/test"

IMAGE_SIZE = (224, 224)
BATCH_SIZE = 16

INITIAL_EPOCHS = 8
FINE_TUNE_EPOCHS = 8

INITIAL_LR = 1e-4
FINE_TUNE_LR = 1e-5

SEED = 123



############################################################
# LOAD DATASETS
############################################################

print("\nLoading datasets...\n")

train_ds = tf.keras.utils.image_dataset_from_directory(
    TRAIN_PATH,
    image_size=IMAGE_SIZE,
    batch_size=BATCH_SIZE,
    shuffle=True,
    seed=SEED
)

val_ds = tf.keras.utils.image_dataset_from_directory(
    VAL_PATH,
    image_size=IMAGE_SIZE,
    batch_size=BATCH_SIZE,
    shuffle=False
)

test_ds = tf.keras.utils.image_dataset_from_directory(
    TEST_PATH,
    image_size=IMAGE_SIZE,
    batch_size=BATCH_SIZE,
    shuffle=False
)

############################################################
# CLASS NAMES
############################################################

class_names = train_ds.class_names
NUM_CLASSES = len(class_names)

print("\nClasses Found\n")

for i, name in enumerate(class_names):
    print(f"{i} : {name}")

############################################################
# SAVE LABELS
############################################################

with open("labels.txt", "w") as f:
    for label in class_names:
        f.write(label + "\n")

print("\nlabels.txt saved successfully.\n")

############################################################
# PERFORMANCE
############################################################

AUTOTUNE = tf.data.AUTOTUNE

train_ds = (
    train_ds
    .shuffle(1000)
    .cache()
    .prefetch(AUTOTUNE)
)

val_ds = (
    val_ds
    .cache()
    .prefetch(AUTOTUNE)
)

test_ds = (
    test_ds
    .cache()
    .prefetch(AUTOTUNE)
)

############################################################
# DATA AUGMENTATION
############################################################

data_augmentation = tf.keras.Sequential([
    layers.RandomFlip("horizontal"),
    layers.RandomRotation(0.20),
    layers.RandomZoom(0.20),
    layers.RandomContrast(0.20),
])

############################################################
# LOAD MOBILENETV2
############################################################

print("\nLoading MobileNetV2...\n")

base_model = MobileNetV2(
    input_shape=(224, 224, 3),
    include_top=False,
    weights="imagenet"
)

base_model.trainable = False

print("MobileNetV2 Loaded Successfully!\n")

############################################################
# BUILD MODEL
############################################################

inputs = tf.keras.Input(shape=(224, 224, 3))

x = data_augmentation(inputs)

x = preprocess_input(x)

x = base_model(x, training=False)

x = layers.GlobalAveragePooling2D()(x)

x = layers.Dropout(0.2)(x)

outputs = layers.Dense(
    NUM_CLASSES,
    activation="softmax"
)(x)

model = Model(inputs, outputs)

############################################################
# COMPILE STAGE 1
############################################################

model.compile(
    optimizer=tf.keras.optimizers.Adam(
        learning_rate=INITIAL_LR
    ),
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"]
)

print("\nModel Summary\n")

model.summary()

############################################################
# CALLBACKS (STAGE 1)
############################################################

checkpoint = tf.keras.callbacks.ModelCheckpoint(
    filepath="best_stage1.keras",
    monitor="val_accuracy",
    save_best_only=True,
    verbose=1
)

early_stop = tf.keras.callbacks.EarlyStopping(
    monitor="val_loss",
    patience=3,
    restore_best_weights=True
)

reduce_lr = tf.keras.callbacks.ReduceLROnPlateau(
    monitor="val_loss",
    factor=0.2,
    patience=2,
    verbose=1
)

############################################################
# STAGE 1 TRAINING
############################################################

print("\n" + "=" * 60)
print("STAGE 1 : TRAINING CLASSIFIER")
print("=" * 60)

history_stage1 = model.fit(
    train_ds,
    validation_data=val_ds,
    epochs=INITIAL_EPOCHS,
    callbacks=[
        checkpoint,
        early_stop,
        reduce_lr
    ]
)

############################################################
# LOAD BEST STAGE 1 MODEL
############################################################

print("\nLoading Best Stage 1 Model...\n")

model = tf.keras.models.load_model("best_stage1.keras")

############################################################
# FIND MOBILENETV2
############################################################

base_model = None

for layer in model.layers:
    if isinstance(layer, tf.keras.Model):
        if "mobilenet" in layer.name.lower():
            base_model = layer
            break

if base_model is None:
    raise RuntimeError("MobileNetV2 not found!")

print("Found:", base_model.name)

############################################################
# FINE TUNING
############################################################

print("\nUnfreezing MobileNetV2...\n")

base_model.trainable = True

# Freeze early layers
fine_tune_at = 80

for layer in base_model.layers[:fine_tune_at]:
    layer.trainable = False

for layer in base_model.layers[fine_tune_at:]:
    layer.trainable = True

trainable_layers = sum(
    layer.trainable for layer in base_model.layers
)

print("Trainable Layers:", trainable_layers)

############################################################
# COMPILE FOR FINE TUNING
############################################################

model.compile(
    optimizer=tf.keras.optimizers.Adam(
        learning_rate=FINE_TUNE_LR
    ),
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"]
)

############################################################
# CALLBACKS (FINE TUNING)
############################################################

fine_checkpoint = tf.keras.callbacks.ModelCheckpoint(
    filepath="best_finetuned.keras",
    monitor="val_accuracy",
    save_best_only=True,
    verbose=1
)

fine_early_stop = tf.keras.callbacks.EarlyStopping(
    monitor="val_loss",
    patience=3,
    restore_best_weights=True
)

fine_reduce_lr = tf.keras.callbacks.ReduceLROnPlateau(
    monitor="val_loss",
    factor=0.2,
    patience=2,
    verbose=1
)

############################################################
# STAGE 2 TRAINING
############################################################

print("\n" + "=" * 60)
print("STAGE 2 : FINE TUNING")
print("=" * 60)

history_stage2 = model.fit(
    train_ds,
    validation_data=val_ds,
    epochs=FINE_TUNE_EPOCHS,
    callbacks=[
        fine_checkpoint,
        fine_early_stop,
        fine_reduce_lr
    ]
)

############################################################
# LOAD BEST MODEL
############################################################

print("\nLoading Best Fine-Tuned Model...\n")

model = tf.keras.models.load_model(
    "best_finetuned.keras"
)

print("Best model loaded successfully.")

############################################################
# TEST EVALUATION
############################################################

print("\n" + "=" * 60)
print("EVALUATING MODEL ON TEST SET")
print("=" * 60)

loss, accuracy = model.evaluate(test_ds)

print("\nTest Accuracy :", round(accuracy * 100, 2), "%")
print("Test Loss     :", round(loss, 4))

############################################################
# SAMPLE PREDICTIONS
############################################################

print("\nSample Predictions\n")

for images, labels in test_ds.take(1):

    predictions = model.predict(images, verbose=0)

    predicted = tf.argmax(predictions, axis=1)

    total = min(10, len(images))

    for i in range(total):

        print("-" * 40)
        print("Actual     :", class_names[int(labels[i])])
        print("Predicted  :", class_names[int(predicted[i])])
        print("Confidence :", f"{100 * tf.reduce_max(predictions[i]):.2f}%")

############################################################
# CONFUSION MATRIX
############################################################

print("\nGenerating Confusion Matrix...\n")

y_true = []
y_pred = []

for images, labels in test_ds:

    predictions = model.predict(images, verbose=0)

    predicted = np.argmax(predictions, axis=1)

    y_true.extend(labels.numpy())
    y_pred.extend(predicted)

cm = confusion_matrix(y_true, y_pred)

print("Confusion Matrix\n")
print(cm)

############################################################
# CLASSIFICATION REPORT
############################################################

print("\nClassification Report\n")

print(
    classification_report(
        y_true,
        y_pred,
        target_names=class_names,
        digits=4
    )
)

############################################################
# CONVERT TO TFLITE
############################################################

print("\nConverting to TensorFlow Lite...\n")

converter = tf.lite.TFLiteConverter.from_keras_model(model)

converter.optimizations = [tf.lite.Optimize.DEFAULT]

tflite_model = converter.convert()

with open("cropdoctor_model.tflite", "wb") as f:
    f.write(tflite_model)

print("TensorFlow Lite model saved.")

############################################################
# FINAL SUMMARY
############################################################

print("\n" + "=" * 60)
print("TRAINING COMPLETED SUCCESSFULLY")
print("=" * 60)

print(f"Classes               : {NUM_CLASSES}")
print(f"Final Test Accuracy   : {accuracy * 100:.2f}%")
print(f"Saved Model           : best_finetuned.keras")
print(f"TFLite Model          : cropdoctor_model.tflite")
print(f"Labels File           : labels.txt")

print("=" * 60)


