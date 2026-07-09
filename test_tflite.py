import cv2
import numpy as np
import tensorflow as tf
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input

# Load labels
with open("labels.txt") as f:
    labels = [line.strip() for line in f]

# Load TFLite model
interpreter = tf.lite.Interpreter(model_path="cropdoctor_model.tflite")
interpreter.allocate_tensors()

input_details = interpreter.get_input_details()
output_details = interpreter.get_output_details()

# Change this to your test image
IMAGE_PATH = "PlantVillageDataset/train_val_test/test/Pepper__bell___Bacterial_spot/0c99cb45-b4e0-4ade-bba5-fab3b678f0bb___JR_B.Spot 8912.JPG"

# Read image
image = cv2.imread(IMAGE_PATH)

if image is None:
    raise Exception("Image not found")

image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
image = cv2.resize(image, (224, 224))
image = image.astype(np.float32)
image = preprocess_input(image)
image = np.expand_dims(image, axis=0)

# Run inference
interpreter.set_tensor(input_details[0]["index"], image)
interpreter.invoke()

output = interpreter.get_tensor(output_details[0]["index"])[0]

print("\nTop Predictions\n")

top5 = np.argsort(output)[::-1][:5]

for i in top5:
    print(f"{labels[i]:40} {output[i]*100:.2f}%")