import cv2
import base64
import os
import tempfile

def capture_image():
    """
    Accesses the system webcam using OpenCV and captures a single frame.
    Note: For a web-based Gradio app, it's better to use Gradio's webcam component.
    This function is provided for a local system-based fallback if needed, 
    but we will primarily use Gradio's input in the main app.
    """
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        return None, "Error: Could not access the webcam."
    
    ret, frame = cap.read()
    cap.release()
    
    if not ret:
        return None, "Error: Could not capture image from webcam."
    
    return frame, None

def encode_image_from_path(image_path):
    """Encode an image file to base64 string."""
    try:
        with open(image_path, "rb") as image_file:
            return base64.b64encode(image_file.read()).decode('utf-8')
    except Exception as e:
        print(f"Error encoding image: {e}")
        return None

def process_and_cleanup(image_path):
    """Process image and ensure it's deleted afterwards for privacy."""
    try:
        encoded = encode_image_from_path(image_path)
        if os.path.exists(image_path):
            os.remove(image_path)
        return encoded
    except Exception as e:
        print(f"Cleanup error: {e}")
        return None
