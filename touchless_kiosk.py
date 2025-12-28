import cv2
import torch
import pyautogui

# 1. Load Custom Gesture Model
# Classes: 0: point, 1: open_palm, 2: fist
model = torch.hub.load('ultralytics/yolov5', 'custom', path='models/gesture_v5.pt')

# Screen dimensions for mapping
SCREEN_W, SCREEN_H = pyautogui.size()

def run_kiosk_interface():
    cap = cv2.VideoCapture(0)
    
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret: break
        
        # 2. Inference
        results = model(frame)
        df = results.pandas().xyxy[0] # Get detections as a dataframe
        
        if not df.empty:
            # Focus on the most confident hand detection
            hand = df.iloc[0]
            x_center = (hand['xmin'] + hand['xmax']) / 2
            y_center = (hand['ymin'] + hand['ymax']) / 2
            
            # 3. Coordinate Mapping
            # Convert normalized camera coordinates (0-1) to screen pixels
            mouse_x = int((x_center / frame.shape[1]) * SCREEN_W)
            mouse_y = int((y_center / frame.shape[0]) * SCREEN_H)
            
            # 4. Action Execution
            if hand['name'] == 'point':
                pyautogui.moveTo(mouse_x, mouse_y, _pause=False)
            elif hand['name'] == 'fist':
                pyautogui.click()
                
        cv2.imshow('Kiosk Vision', results.render()[0])
        if cv2.waitKey(1) == ord('q'): break

    cap.release()

if __name__ == "__main__":
    run_kiosk_interface()