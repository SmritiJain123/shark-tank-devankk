import cv2
import numpy as np
import tensorflow as tf
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input


class CropClassifier:

    ############################################################
    # INITIALIZE MODEL
    ############################################################

    def __init__(
        self,
        model_path="cropdoctor_model.tflite",
        labels_path="labels.txt"
    ):

        self.interpreter = tf.lite.Interpreter(
            model_path=model_path
            
        )
        print("Loading model:", model_path)
        self.interpreter.allocate_tensors()

        self.input_details = self.interpreter.get_input_details()
        self.output_details = self.interpreter.get_output_details()

        with open(labels_path, "r") as f:
            self.labels = [
                line.strip()
                for line in f
            ]

    ############################################################
    # PREPROCESS IMAGE
    ############################################################

    def preprocess(self, image_path):

        image = cv2.imread(image_path)

        if image is None:
            raise FileNotFoundError(
            f"Unable to read image:\n{image_path}"
        )

        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        image = cv2.resize(image, (224, 224))
        image = image.astype(np.float32)
        # REMOVE preprocess_input()
        image = np.expand_dims(image, axis=0)
        return image

    ############################################################
    # PREDICT
    ############################################################

    def predict(self, image_path):

        image = self.preprocess(image_path)

        self.interpreter.set_tensor(
            self.input_details[0]["index"],
            image
        )

        self.interpreter.invoke()

        output = self.interpreter.get_tensor(
            self.output_details[0]["index"]
        )[0]

        print(output)

        index = np.argmax(output)

        confidence = float(output[index])

        print("\nPrediction Probabilities\n")

        top3 = np.argsort(output)[-3:][::-1]

      
        sorted_idx = np.argsort(output)[::-1]

        print("\nAll Predictions\n")

        for i in sorted_idx:
            print(f"{i:2d}  {self.labels[i]:40} {output[i]*100:.2f}%")

        if confidence < 0.40:

            return (
                "Unknown Disease",
                confidence
            )

        return (
            self.labels[index],
            confidence
        )