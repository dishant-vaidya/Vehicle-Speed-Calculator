import cv2
import numpy as np
from ultralytics import YOLO

VIDEO_PATH = "vehicle_pass_video.mp4" 
DISTANCE_METERS = 10  # Real distance between the vertical lines

# Positions for 1280 width (Adjust these if your lines are too far apart or video resolution is different)
LINE_X1 = 300 
LINE_X2 = 980
FRAME_HEIGHT = 720 


# Model load
model = YOLO("yolov8n.pt")
cap = cv2.VideoCapture(VIDEO_PATH)

# Tracking data variables
car_entry_data = {}  # {track_id: {"time": t, "start_x": x}}
car_speeds = {}      # {track_id: speed_value}

window_name = "Speed Detection (Press ESC to Quit)"

while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        # Loop video or break
        break

    # Get current timestamp in seconds
    current_time = cap.get(cv2.CAP_PROP_POS_MSEC) / 1000.0

    # Run YOLO with PERSISTENT tracking
    results = model.track(frame, persist=True, verbose=False)[0]

    # Check if any objects were detected/tracked
    if results.boxes.id is not None:
        boxes = results.boxes.xyxy.cpu().numpy()
        ids = results.boxes.id.cpu().numpy().astype(int)
        clss = results.boxes.cls.cpu().numpy().astype(int)

        for box, track_id, cls in zip(boxes, ids, clss):
            if cls == 2:  # Class 2 is 'car'
                x1, y1, x2, y2 = map(int, box)
                
                # Calculate center points for the red dot
                cx = int((x1 + x2) / 2)
                cy = int((y1 + y2) / 2)

                # 1. DRAW BOX & RED DOT
                cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
                cv2.circle(frame, (cx, cy), 8, (0, 0, 255), -1)

                # 2. SPEED LOGIC (Entry)
                # If car is near either line and not yet "timed", start the clock
                if track_id not in car_entry_data:
                    if (LINE_X1 - 20 < cx < LINE_X1 + 20) or (LINE_X2 - 20 < cx < LINE_X2 + 20):
                        car_entry_data[track_id] = {"time": current_time, "start_x": cx}
                
                # 3. SPEED LOGIC (Exit/Calculation)
                elif track_id not in car_speeds:
                    start_info = car_entry_data[track_id]
                    start_x = start_info["start_x"]
                    elapsed_time = current_time - start_info["time"]

                    # Determine if it crossed from L->R or R->L
                    crossed_l_to_r = (start_x < LINE_X1 and cx > LINE_X2)
                    crossed_r_to_l = (start_x > LINE_X2 and cx < LINE_X1)

                    if (crossed_l_to_r or crossed_r_to_l) and elapsed_time > 0.1:
                        speed_mps = DISTANCE_METERS / elapsed_time
                        car_speeds[track_id] = speed_mps * 3.6

                # 4. DISPLAY SPEED
                if track_id in car_speeds:
                    speed_val = car_speeds[track_id]
                    cv2.putText(frame, f"{int(speed_val)} km/h", (x1, y1 - 15),
                                cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 255), 3)

    # Draw the vertical timing lines
    cv2.line(frame, (LINE_X1, 0), (LINE_X1, FRAME_HEIGHT), (255, 0, 0), 3)
    cv2.line(frame, (LINE_X2, 0), (LINE_X2, FRAME_HEIGHT), (255, 0, 0), 3)

    cv2.imshow(window_name, frame)

    # EXIT LOGIC: Press ESC or click the "X" button
    key = cv2.waitKey(1)
    if (key & 0xFF == 27) or (cv2.getWindowProperty(window_name, cv2.WND_PROP_VISIBLE) < 1):
        break

cap.release()
cv2.destroyAllWindows()