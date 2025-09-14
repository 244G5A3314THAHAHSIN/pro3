import tkinter as tk
from tkinter import messagebox
import numpy as np
from PIL import Image, ImageDraw, ImageOps
import tensorflow as tf
import os

class HandwrittenDigitRecognizer:
    def __init__(self, root):
        self.root = root
        self.root.title("Handwritten Digit Recognizer")

        # Create a canvas to draw on
        self.canvas = tk.Canvas(self.root, width=280, height=280, bg='white')
        self.canvas.grid(row=0, column=0, padx=10, pady=10)

        # Prepare a PIL image to match the canvas
        self.image = Image.new("L", (280, 280), 255)
        self.draw = ImageDraw.Draw(self.image)

        # Buttons
        self.predict_button = tk.Button(self.root, text="Predict", command=self.predict)
        self.predict_button.grid(row=1, column=0, pady=5)

        self.clear_button = tk.Button(self.root, text="Clear", command=self.clear_canvas)
        self.clear_button.grid(row=2, column=0, pady=5)

        # Bind mouse drag to drawing
        self.canvas.bind("<B1-Motion>", self.paint)

        # Load or train the model
        self.model = self.load_or_train_model()

    def paint(self, event):
        x1, y1 = (event.x - 12), (event.y - 12)
        x2, y2 = (event.x + 12), (event.y + 12)
        self.canvas.create_oval(x1, y1, x2, y2, fill='black', outline='black')
        self.draw.ellipse([x1, y1, x2, y2], fill='black')

    def clear_canvas(self):
        self.canvas.delete("all")
        self.draw.rectangle([0, 0, 280, 280], fill="white")

    def preprocess_and_predict(self):
    """Preprocess the drawn image and make a prediction."""
    # Resize and convert to grayscale
    img = self.image.resize((28, 28), Image.Resampling.LANCZOS)
    img = ImageOps.grayscale(img)

    # Invert: MNIST digits are white on black
    img = ImageOps.invert(img)

    # Convert to NumPy array and normalize
    img_array = np.array(img) / 255.0

    # Reshape for model input
    img_array = img_array.reshape(1, 28, 28)  # ← important fix

    # Predict using the model
    prediction = self.model.predict(img_array)
    predicted_label = np.argmax(prediction)

    # Display the result
    messagebox.showinfo("Prediction", f"Predicted Digit: {predicted_label}")


    def load_or_train_model(self):
        model_path = "digit_model.h5"

        if os.path.exists(model_path):
            return tf.keras.models.load_model(model_path)
        else:
            print("Training new model...")
            (x_train, y_train), (x_test, y_test) = tf.keras.datasets.mnist.load_data()
            x_train, x_test = x_train / 255.0, x_test / 255.0

            model = tf.keras.Sequential([
                tf.keras.layers.Flatten(input_shape=(28, 28)),
                tf.keras.layers.Dense(128, activation='relu'),
                tf.keras.layers.Dense(10, activation='softmax')
            ])

            model.compile(optimizer='adam',
                          loss='sparse_categorical_crossentropy',
                          metrics=['accuracy'])

            model.fit(x_train, y_train, epochs=5, validation_data=(x_test, y_test))
            model.save(model_path)
            return model

# Run the app
if __name__ == "__main__":
    root = tk.Tk()
    app = HandwrittenDigitRecognizer(root)
    root.mainloop()

