import cv2
import numpy as np
from handtrackingmodule import handDetector
from joblib import load

def convert_to_relative_coordinates(lmList):
    if not lmList:
        return []
    pivot = lmList[0][1], lmList[0][2]
    relative_coords = []
    for lm in lmList:
        x_rel = lm[1] - pivot[0]
        y_rel = lm[2] - pivot[1]
        relative_coords.extend([x_rel, y_rel])
    return np.array(relative_coords)

# Load data and train model
#data = np.load('gesture_data.npy', allow_pickle=True)
#labels = np.load('gesture_labels.npy', allow_pickle=True)
#data = np.array([d for d in data])
#labels = np.array(labels)
#knn = KNeighborsClassifier(n_neighbors=3)
#knn.fit(data, labels)

knn = load('gesture_knn_model.joblib')

threshold = 150

detector = handDetector()
cap = cv2.VideoCapture(0)

while True:
    success, img = cap.read()
    img = detector.findHands(img)
    lmList = detector.findPosition(img, draw=False)
    if lmList:
        landmark = convert_to_relative_coordinates(lmList)
        if landmark.shape[0] == knn._fit_X.shape[1]:
            distances, indices = knn.kneighbors([landmark])
            min_dist = distances[0][0]
            #print("Distance to neighbour: ",min_dist)
            if min_dist>threshold:
                gesture_text = "Unknown Gesture"
            else:
                prediction = knn.predict([landmark])[0]
                gesture_text = f"Gesture: {prediction}"
            cv2.putText(img, gesture_text, (10, 70),
                        cv2.FONT_HERSHEY_SIMPLEX, 2, (0,255,0), 3)
    cv2.imshow("Real-Time Gesture Recognition", img)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()

