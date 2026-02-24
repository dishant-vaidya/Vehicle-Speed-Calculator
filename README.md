# Vehicle Speed Calculator

![Python](https://img.shields.io/badge/Python-3.8+-blue.svg)
![YOLOv8](https://img.shields.io/badge/Model-YOLOv8-green.svg)
![OpenCV](https://img.shields.io/badge/Library-OpenCV-orange.svg)

A computer vision application that estimates the speed of moving vehicles in video streams. The system uses the **YOLOv8** (You Only Look Once) object detection model for vehicle tracking and calculates speed based on the time taken to travel between two user-defined virtual lines.



## 1. Key Features
* **Vehicle Tracking:** Uses YOLOv8's native tracker to maintain vehicle IDs across frames.
* **Bidirectional Detection:** Calculates speed for vehicles moving both Left-to-Right and Right-to-Left.
* **Dynamic Overlay:** Displays a bounding box, a centroid tracking dot, and the calculated speed (km/h) directly on the video.
* **Customizable Geometry:** Easily adjust the distance constant and line positions to match your specific camera setup.

## 2. How It Works
The system follows a three-step process:
1.  **Detection:** YOLOv8 identifies objects of the class `car`.
2.  **Tracking:** Each car is assigned a unique `track_id`.
3.  **Speed Calculation:** * A timestamp $t_1$ is recorded when the vehicle center $C_x$ crosses `LINE_X1`.
    * A timestamp $t_2$ is recorded when it crosses `LINE_X2`.
    * Speed is calculated as:
    $$Speed = \left( \frac{Distance}{|t_2 - t_1|} \right) \times 3.6$$

## 3. Run and Use The Project
1. **Clone the repository:**
   ```bash
   git clone [https://github.com/dishant-vaidya/Vehicle-Speed-Calculator.git](https://github.com/dishant-vaidya/Vehicle-Speed-Calculator.git)
   cd Vehicle-Speed-Calculator
   ```
2. **Install Dependencies**
```
   pip install ultralytics opencv-python numpy
```
3. **Model Download**
The script is configured to use ```yolov8n.pt``` (the nano version for high speed). It will automatically download the weights from Ultralytics on the first execution.
4. **Run The Script**
```python vehicle_speed_calculator.py```
4. **Configure**
You can modify the following parameters in the ```vehicle_speed_calculator.py``` file to fit your specific use case:
- ```DISTANCE_METERS``` : The actual distance (in meters) between the two blue timing lines.
- ```LINE_X1 / LINE_X2``` : The horizontal pixel coordinates for the timing gates.
- ```cls == 2``` : The COCO class index for 'car'. Change to 3 for motorcycles or 7 for trucks.
- ```model``` : Change ```yolov8n.pt``` to ```yolov8s.pt``` or ```yolov8m.pt``` for higher accuracy at the cost of processing speed.


   