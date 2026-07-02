import os
import time
import cv2
import easyocr
import numpy as np
import threading

# Configuration
stream_url = "" # RTSP URL here
rotate_video = True

# Threading shared state
latest_frame = None
ocr_results = [] # Bounding boxes, detected text and confidence
state_lock = threading.Lock()
running = True

# Initialize EasyOCR Reader
reader = easyocr.Reader(["en"], gpu=True) # GPU can accelerate Optical Character Recognition (OCR) since OCR rely heavily on ML.
                                          # It uses neural networks to detect regions of interest and draw bounding boxes around
                                          # symbols, and runs another model like ResNet for text recognition.

def ocr_worker():
    """Background worker that continuously processes the latest frame for OCR"""
    global ocr_results, running
    print("OCR background thread started.")
    
    while running:
        frame_to_process = None
        
        # Safely copy the latest frame
        with state_lock:
            if latest_frame is not None:
                frame_to_process = latest_frame.copy()
        
        if frame_to_process is not None:
            try:
                # Perform OCR on the frame
                results = reader.readtext(frame_to_process, detail=1, paragraph=False)
                
                # Safely update results
                with state_lock:
                    ocr_results = results
            except Exception as e:
                print(f"Error in background OCR thread: {e}")
        
        # Small delay to prevent high CPU utilization and control processing rate
        time.sleep(0.1)

# Start background OCR thread
ocr_thread = threading.Thread(target=ocr_worker, daemon=True)
ocr_thread.start()

# Start camera stream capture
cap = cv2.VideoCapture(stream_url)
cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

print("Starting video capture loop. Press 'Esc' or 'q' to quit.")

try:
    while True:
        success, frame = cap.read()
        if not success:
            print("Not reading frames")
            break

        if rotate_video:
            frame = cv2.rotate(frame, cv2.ROTATE_90_COUNTERCLOCKWISE)

        # Safely update latest frame for the background thread, and fetch the most recent OCR results
        with state_lock:
            latest_frame = frame.copy()
            current_results = ocr_results.copy()

        # Draw the OCR results on the current frame
        for bounding_box, text, confidence in current_results:
            # Filter out empty or very low confidence text
            if text.strip() == "" or confidence < 0.15:
                continue

            points = np.array(bounding_box, dtype=np.int32)
            cv2.polylines(frame, [points], isClosed=True, color=(0, 255, 0), thickness=2)

            x = int(min(point[0] for point in bounding_box))
            y = int(min(point[1] for point in bounding_box))

            # Format text label
            label = f"{text} ({confidence:.0%})"
            cv2.putText(frame, label, (x, max(y - 10, 25)), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2, cv2.LINE_AA)

        # Downscale frame for display if it exceeds maximum width
        display_frame = frame.copy()
        maximum_width = 900
        if display_frame.shape[1] > maximum_width:
            scale = maximum_width / display_frame.shape[1]
            display_frame = cv2.resize(
                display_frame,
                None,
                fx=scale,
                fy=scale,
                interpolation=cv2.INTER_AREA,
            )

        cv2.imshow("Live OCR - Threaded", display_frame)

        # Break the loop if 'esc' (27) or 'q' is pressed
        key = cv2.waitKey(1) & 0xFF
        if key == 27 or key == ord("q"):
            break
finally:
    # Cleanup
    running = False
    cap.release()
    cv2.destroyAllWindows()
    print("Video capture stopped and window closed.")
