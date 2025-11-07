from flask import Flask, request, jsonify
from flask_cors import CORS
import tensorflow as tf
from PIL import Image
import numpy as np
import io

app = Flask(__name__)
CORS(app)

# Load  CNN model
model = tf.keras.models.load_model('bone_cancer_cnn.h5')

def preprocess_image(image_bytes):
    img = Image.open(io.BytesIO(image_bytes)).convert('RGB')
    img = img.resize((224, 224))       
    img_array = np.array(img) / 255.0  # Normalize
    img_array = np.expand_dims(img_array, axis=0)  # Shape: (1, 224, 224, 3)
    return img_array

@app.route('/predict', methods=['POST'])
def predict():
    if 'image' not in request.files:
        return jsonify({'error': 'No image uploaded'}), 400
    file = request.files['image']
    img_bytes = file.read()
    input_data = preprocess_image(img_bytes)
    print("Shape before prediction:", input_data.shape)  # Debug line
    preds = model.predict(input_data)
    # Adapting logic for 2 output classes
    # Example: preds[0] = [prob_non_cancer, prob_cancer]
    label_idx = np.argmax(preds[0])
    prediction = 'Cancerous' if label_idx == 1 else 'Non-Cancerous'
    confidence = float(preds[0][label_idx])
    return jsonify({'prediction': prediction, 'confidence': confidence})

if __name__ == '__main__':
    app.run(debug=True, port=5000)
