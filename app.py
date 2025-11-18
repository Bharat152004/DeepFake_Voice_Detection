import os
import numpy as np
import librosa
import tensorflow as tf
from tensorflow.keras.preprocessing.sequence import pad_sequences
from flask import Flask, request, jsonify, render_template

app = Flask(__name__)

model = None
max_length = 56293

# Try to load the model, provide error if not found
try:
    model = tf.keras.models.load_model('./model/new_lstm_model.h5')
    print("✓ Model loaded successfully")
except FileNotFoundError:
    print("✗ ERROR: Model file not found at ./model/new_lstm_model.h5")
    print("Please train the model first using the notebook: deepfake_audio_detection.ipynb")
except Exception as e:
    print(f"✗ ERROR loading model: {e}")

def preprocess_audio(audio_path,max_length):
    audio,sr = librosa.load(audio_path,sr=None)
    mfccs = librosa.feature.mfcc(y=audio,sr=sr,n_mfcc=13).T
    padded_mfccs = pad_sequences([mfccs], maxlen=max_length, dtype='float32', padding='post', truncating='post')
    return padded_mfccs

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    if model is None:
        return jsonify({'error': 'Model not loaded. Please train the model first using the notebook.'}), 500
    
    if 'audio' not in request.files:
        return jsonify({'error': 'No audio or voice file provided'}), 400

    audio = request.files['audio']
    audio_path = os.path.join('uploads', audio.filename)
    audio.save(audio_path)

    padded_sample = preprocess_audio(audio_path, max_length)
    prediction = model.predict(padded_sample)
    predicted_class = np.argmax(prediction, axis=1)[0]
    confidence = float(prediction[0][predicted_class])

    result = "FAKE" if predicted_class == 1 else "REAL"
    return jsonify({'prediction': result, 'confidence': confidence})

if __name__ == '__main__':
    if not os.path.exists('uploads'):
        os.makedirs('uploads')
    app.run(debug=True)