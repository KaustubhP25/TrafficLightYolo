import cv2
from ultralytics import YOLO


def get_color(imgrti):
    hsv = cv2.cvtColor(imgrti, cv2.COLOR_BGR2HSV)
    red_mask = cv2.inRange(hsv, (0, 120, 70), (10, 255, 255)) + cv2.inRange(hsv, (170, 120, 70), (180, 255, 255))
    green_mask = cv2.inRange(hsv, (40, 40, 40), (90, 255, 255))
    yellow_mask = cv2.inRange(hsv, (15, 150, 150), (35, 255, 255))
    color_areas = {'Red': red_mask.sum(), 'Green': green_mask.sum(), 'Yellow': yellow_mask.sum()}
    return max(color_areas, key=color_areas.get)


# Load image
img = cv2.imread('sample.jpeg')

# Load YOLOv8 model (trained for traffic lights or use general for test)
model = YOLO('yolov8n.pt')

results = model(img)

detected_colors = []

for r in results:
    boxes = r.boxes.xyxy.cpu().numpy()
    classes = r.boxes.cls.cpu().numpy()

    traffic_light_indices = [i for i, c in enumerate(classes) if model.names[int(c)].lower() == 'traffic light']

    for idx, i in enumerate(traffic_light_indices, start=1):
        box = boxes[i]
        x1, y1, x2, y2 = map(int, box)
        roi = img[y1:y2, x1:x2]
        if roi.size == 0:
            detected_colors.append("Unknown")
            continue
        color = get_color(roi)
        detected_colors.append(color)

        # Draw box and number label
        cv2.rectangle(img, (x1, y1), (x2, y2), (0, 255, 0), 2)
        cv2.putText(img, f"{idx}", (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 0, 0), 2)

# Print colors information in output window
for idx, color in enumerate(detected_colors, start=1):
    print(f"Traffic Light {idx}: {color}")

cv2.imshow("Traffic Light Detection", img)
cv2.waitKey(0)
cv2.destroyAllWindows()
