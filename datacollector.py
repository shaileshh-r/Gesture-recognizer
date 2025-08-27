import cv2
import numpy as np
import os
from handtrackingmodule import handDetector

def convert_to_relative_coordinates(lmList):
    if not lmList:
        return []
    # Assume lmList is a list of tuples/lists: (id, x, y)
    # Use the wrist (id==0) as the pivot
    pivot = lmList[0][1], lmList[0][2]
    relative_coords = []
    for lm in lmList:
        x_rel = lm[1] - pivot[0]
        y_rel = lm[2] - pivot[1]
        relative_coords.extend([x_rel, y_rel])
    return np.array(relative_coords)

detector = handDetector()
cap = cv2.VideoCapture(0)

# Try to load existing data
if os.path.exists('gesture_data.npy') and os.path.exists('gesture_labels.npy'):
    data = list(np.load('gesture_data.npy', allow_pickle=True))
    labels = list(np.load('gesture_labels.npy', allow_pickle=True))
    print(f"Loaded {len(data)} existing samples.")
else:
    data = []
    labels = []

gesture_map = {'1': 'fist', '2': 'peace', '3': 'thumbs_up', '4': 'hello', '5': 'one', '6': 'three', '7': 'four', '8': 'rock'}

print("Press '1', '2', '3', ... to save a sample for the corresponding gesture. Press 'q' to quit.")

while True:
    success, img = cap.read()
    img = detector.findHands(img)
    lmList = detector.findPosition(img, draw=True)
    cv2.imshow("Collecting Data", img)
    key = cv2.waitKey(1) & 0xFF
    if chr(key) in gesture_map and lmList:
        landmark = convert_to_relative_coordinates(lmList)
        data.append(landmark)
        labels.append(gesture_map[chr(key)])
        print(f"Saved sample for {gesture_map[chr(key)]}. Total samples: {len(data)}")
    if key == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()

# Save combined data
np.save('gesture_data.npy', np.array(data, dtype=object))
np.save('gesture_labels.npy', np.array(labels))
print(f"Saved {len(data)} samples in total.")
