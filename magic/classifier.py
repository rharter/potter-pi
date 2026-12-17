import json
import numpy as np
import tensorflow as tf

class NoOpSpellClassifier:
    def predict(self, wand_pattern) -> {int: Any} | None:
        return None

class SpellClassifier:
    """
    The Spell Classifier contains TensorFlow model information for classifying spells.
    """

    def __init__(self, model_filename, classes_filename):
        self.model = self.load_model(model_filename)
        self.classes = self.load_classes(classes_filename)

    def predict(self, wand_pattern):
        predictions = self.model.predict(wand_pattern)
        predicted_label_index = np.argmax(predictions[0])
        return self.classes[predicted_label_index]

    def load_model(self, filename):
        """
        Load TensorFlow model (.h5).
        """

        model = tf.keras.models.load_model(filename)
        model.summary()

        return model

    def load_classes(self, filename):
        """
        Load class labels & indices from a JSON file.
        """
        
        with open(filename) as json_data:
            classes = json.load(json_data)

            # Convert keys to ints
            classes = {int(key): value for key, value in classes.items()}

        return classes