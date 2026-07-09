import tensorflow as tf

# Load the already-trained model
model = tf.keras.models.load_model("best_finetuned.keras")

# Print model information
print("Model loaded successfully")
print("Input shape :", model.input_shape)
print("Output shape:", model.output_shape)

# Load the test dataset
test_ds = tf.keras.utils.image_dataset_from_directory(
    "PlantVillageDataset/train_val_test/test",
    image_size=(224, 224),
    batch_size=16,
    shuffle=False
)

# Evaluate the saved model
loss, accuracy = model.evaluate(test_ds, verbose=1)

print("\nSaved model accuracy:", accuracy)
model.summary()