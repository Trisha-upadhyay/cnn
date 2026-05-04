from flask import Flask, render_template, request
import numpy as np
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing import image
import os

app = Flask(__name__)

# Load your trained model
model = load_model("tumor_model.h5")

# Define image size (change if your model uses different size)
IMG_SIZE = (224, 224)

# Class labels (edit according to your model)
classes = ["No Tumor", "Tumor"]

def predict_image(img_path):
    img = image.load_img(img_path, target_size=IMG_SIZE)
    img_array = image.img_to_array(img)
    img_array = np.expand_dims(img_array, axis=0)
    img_array = img_array / 255.0  # normalize

    prediction = model.predict(img_array)

    # If binary classification
    if prediction.shape[1] == 1:
        result = "Tumor" if prediction[0][0] > 0.5 else "No Tumor"
    else:
        result = classes[np.argmax(prediction)]

    return result

@app.route("/", methods=["GET", "POST"])
def index():
    if request.method == "POST":
        if "file" not in request.files:
            return "No file uploaded"

        file = request.files["file"]

        if file.filename == "":
            return "No selected file"

        file_path = os.path.join("static", file.filename)
        file.save(file_path)

        result = predict_image(file_path)

        return render_template("index.html", prediction=result, img_path=file_path)

    return render_template("index.html", prediction=None)

if __name__ == "__main__":
    app.run(debug=True)