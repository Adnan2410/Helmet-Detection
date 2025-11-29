from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.image import img_to_array
import cv2
import numpy as np
import time

# Load model
print("\n[INFO] Loading trained model...")
model = load_model('helmet_detector_final.h5')

# Initialize detectors
head_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
profile_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_profileface.xml')
upper_body_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_upperbody.xml')

# Prediction smoothing buffer
prediction_buffer = []
BUFFER_SIZE = 12  # Average over last 12 predictions

def smooth_predictions(new_prediction):
    """Smooth predictions over time to prevent flickering"""
    global prediction_buffer
    
    prediction_buffer.append(new_prediction)
    
    # Keep only last BUFFER_SIZE predictions
    if len(prediction_buffer) > BUFFER_SIZE:
        prediction_buffer.pop(0)
    
    # Return weighted average (more weight to recent)
    if len(prediction_buffer) > 0:
        weights = np.linspace(0.5, 1.0, len(prediction_buffer))
        weights = weights / weights.sum()
        smoothed = np.average(prediction_buffer, axis=0, weights=weights)
        return smoothed
    
    return new_prediction

def detect_helmet_realtime():
    """Real-time helmet detection"""
    
    cap = cv2.VideoCapture(1)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    
    print("\n[INFO] Starting video stream... Press 'q' to quit")
    
    # For FPS calculation
    fps_start_time = time.time()
    fps = 0
    frame_count = 0
    
    # Last known detection (for stability when helmet covers face)
    last_detection = None
    no_detection_count = 0
    
    while True:
        ret, frame = cap.read()
        if not ret:
            print("[ERROR] Failed to grab frame")
            break
        
        # Calculate FPS
        frame_count += 1
        if frame_count >= 30:
            fps = 30 / (time.time() - fps_start_time)
            fps_start_time = time.time()
            frame_count = 0
        
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        
        # Enhance contrast for better detection
        gray = cv2.equalizeHist(gray)
        
        # Detect heads/bodies using multiple cascades with more lenient parameters
        frontal_faces = head_cascade.detectMultiScale(gray, 1.1, 4, minSize=(50, 50))
        profile_faces = profile_cascade.detectMultiScale(gray, 1.1, 4, minSize=(50, 50))
        upper_bodies = upper_body_cascade.detectMultiScale(gray, 1.05, 3, minSize=(80, 80))
        
        # Combine all detections
        all_detections = list(frontal_faces) + list(profile_faces) + list(upper_bodies)
        
        # Remove overlapping boxes (simple NMS)
        detections = []
        for (x, y, w, h) in all_detections:
            is_duplicate = False
            for (x2, y2, w2, h2) in detections:
                # Check overlap
                if abs(x - x2) < 50 and abs(y - y2) < 50:
                    is_duplicate = True
                    break
            if not is_duplicate:
                detections.append((x, y, w, h))
        
        # If no detection but we had one recently, use last known position
        if len(detections) == 0:
            no_detection_count += 1
            if last_detection is not None and no_detection_count < 20:
                detections = [last_detection]
        else:
            no_detection_count = 0
            last_detection = detections[0]  # Remember first detection
        
        # Process each detection
        for (x, y, w, h) in detections:
            # Expand bounding box to capture full head region (including helmet)
            margin_x = int(w * 0.3)  # Increased margin
            margin_y = int(h * 0.5)  # Increased margin
            
            x1 = max(0, x - margin_x)
            y1 = max(0, y - margin_y)
            x2 = min(frame.shape[1], x + w + margin_x)
            y2 = min(frame.shape[0], y + h + margin_y)
            
            # Extract ROI
            roi = frame[y1:y2, x1:x2]
            
            if roi.size == 0:
                continue
            
            # Preprocess
            roi_resized = cv2.resize(roi, (224, 224))
            roi_array = img_to_array(roi_resized) / 255.0
            roi_array = np.expand_dims(roi_array, axis=0)
            
            # Predict
            prediction = model.predict(roi_array, verbose=0)[0]
            
            # Apply smoothing to prevent flickering
            smoothed_prediction = smooth_predictions(prediction)
            
            helmet_prob = smoothed_prediction[0]
            no_helmet_prob = smoothed_prediction[1]
            
            # Use higher confidence threshold to prevent rapid switching
            if helmet_prob > 0.65:
                label = f"Helmet: {helmet_prob*100:.1f}%"
                color = (0, 255, 0)
            elif no_helmet_prob > 0.65:
                label = f"No Helmet: {no_helmet_prob*100:.1f}%"
                color = (0, 0, 255)
            else:
                # Show analyzing when uncertain
                label = f"Analyzing... H:{helmet_prob*100:.0f}% NH:{no_helmet_prob*100:.0f}%"
                color = (0, 165, 255)
            
            # Draw bounding box
            cv2.rectangle(frame, (x1, y1), (x2, y2), color, 3)
            
            # Draw label background
            label_size = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.7, 2)[0]
            cv2.rectangle(frame, (x1, y1 - label_size[1] - 15), 
                         (x1 + label_size[0] + 10, y1), color, -1)
            
            # Draw label text
            cv2.putText(frame, label, (x1 + 5, y1 - 8),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
            
            # Draw detection box (original cascade detection)
            cv2.rectangle(frame, (x, y), (x + w, y + h), (255, 255, 0), 2)
        
        # Display FPS
        cv2.putText(frame, f"FPS: {fps:.1f}", (10, 30),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        
        # Display number of detections
        cv2.putText(frame, f"Detections: {len(detections)}", (10, 60),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        
        cv2.imshow('Helmet Detection', frame)
        
        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'):
            break
        elif key == ord('r'):
            # Reset smoothing buffer
            prediction_buffer.clear()
            last_detection = None
            print("[INFO] Reset detection buffer")
    
    cap.release()
    cv2.destroyAllWindows()
    print("\n[INFO] Stream stopped")

# Run detection
if __name__ == "__main__":
    detect_helmet_realtime()









# from tensorflow.keras.models import load_model
# from tensorflow.keras.preprocessing.image import img_to_array
# import cv2
# import numpy as np

# # Load model
# print("\n[INFO] Loading trained model...")
# model = load_model('helmet_detector_final.h5')

# # Get class indices (you need to check what order they are)
# # Usually: 0=helmet, 1=no_helmet OR 0=no_helmet, 1=helmet
# # We'll determine this from the training output above

# # Initialize detectors
# head_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
# profile_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_profileface.xml')
# upper_body_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_upperbody.xml')

# def detect_helmet_realtime():
#     """Real-time helmet detection"""
    
#     cap = cv2.VideoCapture(0)
#     cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
#     cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    
#     print("\n[INFO] Starting video stream... Press 'q' to quit")
    
#     # For FPS calculation
#     fps_start_time = 0
#     fps = 0
#     frame_count = 0
    
#     while True:
#         ret, frame = cap.read()
#         if not ret:
#             print("[ERROR] Failed to grab frame")
#             break
        
#         # Calculate FPS
#         frame_count += 1
#         if frame_count >= 30:
#             fps = 30 / (time.time() - fps_start_time)
#             fps_start_time = time.time()
#             frame_count = 0
        
#         gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        
#         # Detect heads/bodies using multiple cascades
#         frontal_faces = head_cascade.detectMultiScale(gray, 1.15, 5, minSize=(50, 50))
#         profile_faces = profile_cascade.detectMultiScale(gray, 1.15, 5, minSize=(50, 50))
#         upper_bodies = upper_body_cascade.detectMultiScale(gray, 1.1, 3, minSize=(80, 80))
        
#         # Combine all detections
#         all_detections = list(frontal_faces) + list(profile_faces) + list(upper_bodies)
        
#         # Remove overlapping boxes (simple NMS)
#         detections = []
#         for (x, y, w, h) in all_detections:
#             is_duplicate = False
#             for (x2, y2, w2, h2) in detections:
#                 # Check overlap
#                 if abs(x - x2) < 50 and abs(y - y2) < 50:
#                     is_duplicate = True
#                     break
#             if not is_duplicate:
#                 detections.append((x, y, w, h))
        
#         # Process each detection
#         for (x, y, w, h) in detections:
#             # Expand bounding box to capture full head region
#             margin_x = int(w * 0.3)
#             margin_y = int(h * 0.4)
            
#             x1 = max(0, x - margin_x)
#             y1 = max(0, y - margin_y)
#             x2 = min(frame.shape[1], x + w + margin_x)
#             y2 = min(frame.shape[0], y + h + margin_y)
            
#             # Extract ROI
#             roi = frame[y1:y2, x1:x2]
            
#             if roi.size == 0:
#                 continue
            
#             # Preprocess
#             roi_resized = cv2.resize(roi, (224, 224))
#             roi_array = img_to_array(roi_resized) / 255.0
#             roi_array = np.expand_dims(roi_array, axis=0)
            
#             # Predict
#             prediction = model.predict(roi_array, verbose=0)[0]
            
#             # Determine label based on class indices
#             # Check your training output: {'helmet': 0, 'no_helmet': 1} or vice versa
#             class_idx = np.argmax(prediction)
#             confidence = prediction[class_idx] * 100
            
#             if class_idx == 0:  # Adjust based on your class_indices
#                 label = f"Helmet: {confidence:.1f}%"
#                 color = (0, 255, 0)
#             else:
#                 label = f"No Helmet: {confidence:.1f}%"
#                 color = (0, 0, 255)
            
#             # Draw bounding box
#             cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
            
#             # Draw label background
#             label_size = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)[0]
#             cv2.rectangle(frame, (x1, y1 - label_size[1] - 10), 
#                          (x1 + label_size[0], y1), color, -1)
            
#             # Draw label text
#             cv2.putText(frame, label, (x1, y1 - 5),
#                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        
#         # Display FPS
#         cv2.putText(frame, f"FPS: {fps:.1f}", (10, 30),
#                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        
#         # Display number of detections
#         cv2.putText(frame, f"Detections: {len(detections)}", (10, 60),
#                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        
#         cv2.imshow('Helmet Detection', frame)
        
#         if cv2.waitKey(1) & 0xFF == ord('q'):
#             break
    
#     cap.release()
#     cv2.destroyAllWindows()
#     print("\n[INFO] Stream stopped")

# # Import time for FPS calculation
# import time

# # Run detection
# if __name__ == "__main__":
#     detect_helmet_realtime()

