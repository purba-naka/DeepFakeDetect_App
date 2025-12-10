import os
from flask import Flask, render_template, request, jsonify
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing import image
import numpy as np

app = Flask(__name__)

# Load model
model = load_model("model_deepfake_final4.keras")

IMG_SIZE = (224, 224)

def predict_image(img_path):
    img = image.load_img(img_path, target_size=IMG_SIZE)
    img_array = image.img_to_array(img)
    img_array = np.expand_dims(img_array, axis=0) / 255.0

    
    pred = float(model.predict(img_array)[0][0]) 

    
    if pred > 0.5:  
        label = "REAL"
        fake_prob = pred * 100 
    else:           
        label = "FAKE"
        fake_prob = (1 - pred) * 100 

    return label, float(fake_prob)


@app.route("/", methods=["GET"])
def index():
    return render_template("index.html")


@app.route("/predict", methods=["POST"])
def predict():
    if "file" not in request.files:
        return jsonify({"error": "No file uploaded"})

    file = request.files["file"]

    # Save file
    filepath = "uploaded.jpg"
    file.save(filepath)

    label, prob = predict_image(filepath)

    return jsonify({
        "label": label,
        "fake_probability": prob
    })


if __name__ == "__main__":
    app.run(debug=True)
