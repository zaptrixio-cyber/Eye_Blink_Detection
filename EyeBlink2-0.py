# -*- coding: utf-8 -*-
"""
Standalone script for Real/Fake video classification based on eye blinks.

This script includes the full model architecture and loads pre-trained weights
to perform classification. It processes a single video file to detect eye blinks,
extracts sequences of blink frames, and uses the defined CNN+LSTM model to
classify the video as 'REAL' or 'FAKE'.

To run this script:
1.  Make sure you have all the required libraries installed:
    pip install tensorflow opencv-python dlib imutils numpy
2.  Download the dlib shape predictor model from:
    http://dlib.net/files/shape_predictor_68_face_landmarks.dat.bz2
3.  Ensure you have your trained model weights file (e.g., a .keras or .h5 file).
4.  Update the paths for `SHAPE_PREDICTOR_PATH` and `MODEL_WEIGHTS_PATH` below.
5.  Run the script from your terminal:
    python your_script_name.py --video /path/to/your/video.mp4
"""

# Import necessary libraries
import os
import cv2
import dlib
import imutils
import numpy as np
import argparse
from scipy.spatial import distance as dist
from imutils import face_utils
import tensorflow as tf
from tensorflow.keras.applications import Xception
from tensorflow.keras.layers import (Input, TimeDistributed, GlobalAveragePooling2D, 
                                     LSTM, Dropout, Dense)
from tensorflow.keras.models import Model

# --- Constants and Configuration ---
# ‼️ IMPORTANT: Update these paths before running ‼️
SHAPE_PREDICTOR_PATH = "/path/to/your/shape_predictor_68_face_landmarks.dat"
MODEL_WEIGHTS_PATH = "/path/to/your/cnn+LSTM_EAR-2_resume_final.keras" # Path to your saved .keras or .h5 weights file

# Model and Preprocessing settings
IMG_SIZE = (160, 160)
SEQ_LEN = 10
BLINK_THRESH = 0.45 # Threshold for Eye Aspect Ratio (EAR)
SUCC_FRAME = 2      # Number of consecutive frames below threshold to count as a blink

# --- Model Architecture ---
def create_model(sequence_length=SEQ_LEN, img_size=IMG_SIZE):
    """
    Defines and builds the CNN+LSTM model architecture.
    """
    print("Building model architecture...")
    # Use Xception as the CNN base for feature extraction
    cnn_base = Xception(
        weights="imagenet", 
        include_top=False, 
        input_shape=(*img_size, 3)
    )
    # Freeze the layers of the pre-trained base
    cnn_base.trainable = False

    # Define the sequential input
    seq_input = Input(shape=(sequence_length, *img_size, 3))

    # Wrap the CNN base in a TimeDistributed layer to apply it to each frame of the sequence
    x = TimeDistributed(cnn_base)(seq_input)
    
    # Flatten the features for each frame before feeding to the LSTM
    x = TimeDistributed(GlobalAveragePooling2D())(x)
    
    # LSTM layer to process the sequence of features
    x = LSTM(128)(x)
    
    # Dropout for regularization
    x = Dropout(0.3)(x)
    
    # Final classification layer
    out = Dense(1, activation="sigmoid")(x)

    # Compile the model
    model = Model(seq_input, out)
    model.compile(
        optimizer="adam", 
        loss="binary_crossentropy", 
        metrics=["accuracy"]
    )
    
    print("Model architecture built successfully.")
    return model

# --- Helper Functions ---
def calculate_EAR(eye):
    """
    Calculates the Eye Aspect Ratio (EAR) for a given set of eye landmarks.
    """
    y1 = dist.euclidean(eye[1], eye[5])
    y2 = dist.euclidean(eye[2], eye[4])
    x1 = dist.euclidean(eye[0], eye[3])
    if x1 == 0:
        return 0.0
    return (y1 + y2) / x1

def preprocess_frame(frame):
    """
    Resizes and normalizes a single frame for model prediction.
    """
    if frame is None:
        return None
    frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    resized_frame = cv2.resize(frame_rgb, IMG_SIZE)
    return resized_frame.astype(np.float32) / 255.0

# --- Core Processing Function ---
def process_and_predict_video(video_path, shape_predictor, model):
    """
    Processes a video to detect blinks, creates sequences of blink frames,
    and predicts whether the video is real or fake using the loaded model.
    """
    print(f"Starting processing for video: {os.path.basename(video_path)}...")

    detector = dlib.get_frontal_face_detector()
    (L_start, L_end) = face_utils.FACIAL_LANDMARKS_IDXS["left_eye"]
    (R_start, R_end) = face_utils.FACIAL_LANDMARKS_IDXS["right_eye"]

    cam = cv2.VideoCapture(video_path)
    if not cam.isOpened():
        print("Error: Could not open video file.")
        return

    count_frame = 0
    all_blink_frames = []
    blink_frame_buffer = []

    while True:
        ret, frame = cam.read()
        if not ret:
            break

        frame = imutils.resize(frame, width=640)
        (frame_h, frame_w) = frame.shape[:2]
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = detector(gray)

        if len(faces) > 0:
            face = faces[0]  # Assume one face
            shape = shape_predictor(gray, face)
            shape = face_utils.shape_to_np(shape)

            lefteye = shape[L_start:L_end]
            righteye = shape[R_start:R_end]

            all_eye_landmarks = np.concatenate((lefteye, righteye))
            (x, y, w, h) = cv2.boundingRect(all_eye_landmarks)
            padding = 15
            eye_crop = frame[max(0, y - padding):min(frame_h, y + h + padding), 
                             max(0, x - padding):min(frame_w, x + w + padding)]

            avg_EAR = (calculate_EAR(lefteye) + calculate_EAR(righteye)) / 2.0

            if avg_EAR < BLINK_THRESH:
                count_frame += 1
                if eye_crop.size > 0:
                    blink_frame_buffer.append(eye_crop)
            else:
                if count_frame >= SUCC_FRAME:
                    all_blink_frames.extend(blink_frame_buffer)
                count_frame = 0
                blink_frame_buffer = []

    cam.release()
    print(f"Blink detection complete. Found {len(all_blink_frames)} frames across all blinks.")

    if len(all_blink_frames) < SEQ_LEN:
        print(f"Warning: Only {len(all_blink_frames)} blink frames were detected. "
              f"Need at least {SEQ_LEN} to form a sequence. Cannot predict.")
        return

    processed_frames = [preprocess_frame(f) for f in all_blink_frames if f is not None]

    sequences = []
    for i in range(len(processed_frames) - SEQ_LEN + 1):
        seq = processed_frames[i:i + SEQ_LEN]
        sequences.append(seq)
    
    if not sequences:
        print("Warning: Could not build any sequences from the detected frames. Prediction aborted.")
        return

    sequences_np = np.array(sequences)
    print(f"Successfully built {len(sequences_np)} sequences for prediction.")

    predictions = model.predict(sequences_np, verbose=0).ravel()
    avg_confidence = float(np.mean(predictions))
    final_class = "REAL" if avg_confidence >= 0.5 else "FAKE"

    print("\n" + "="*34)
    print("   Final Video Classification   ")
    print("="*34)
    print(f"🎬 Predicted Class: {final_class}")
    print(f"📈 Confidence Score: {avg_confidence:.4f}")
    print("(Closer to 1.0 is REAL, closer to 0.0 is FAKE)")
    print("="*34 + "\n")

# --- Main Execution Block ---
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Classify a video as REAL or FAKE based on eye blinks.")
    parser.add_argument("--video", type=str, required=True, help="Path to the input video file.")
    args = parser.parse_args()

    # Validate file paths
    if not os.path.exists(args.video):
        print(f"Error: Video file not found at '{args.video}'")
    elif not os.path.exists(SHAPE_PREDICTOR_PATH):
        print(f"Error: dlib shape predictor not found at '{SHAPE_PREDICTOR_PATH}'")
    elif not os.path.exists(MODEL_WEIGHTS_PATH):
        print(f"Error: Model weights file not found at '{MODEL_WEIGHTS_PATH}'")
    else:
        try:
            # 1. Build the model architecture
            model = create_model()
            
            # 2. Load the pre-trained weights into the architecture
            print(f"Loading trained weights from: {MODEL_WEIGHTS_PATH}")
            model.load_weights(MODEL_WEIGHTS_PATH)
            print("Weights loaded successfully.")
            
            # 3. Load the dlib shape predictor
            shape_predictor = dlib.shape_predictor(SHAPE_PREDICTOR_PATH)
            
            # 4. Run the main processing and prediction pipeline
            process_and_predict_video(args.video, shape_predictor, model)

        except Exception as e:
            print(f"An unexpected error occurred: {e}")