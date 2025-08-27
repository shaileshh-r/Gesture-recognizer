import numpy as np
from sklearn.neighbors import KNeighborsClassifier
from joblib import dump

# Load data
data = np.load('gesture_data.npy', allow_pickle=True)
labels = np.load('gesture_labels.npy', allow_pickle=True)

# Ensure data is in array format
data = np.array([d for d in data])
labels = np.array(labels)

# Train KNN model
knn = KNeighborsClassifier(n_neighbors=3)
knn.fit(data, labels)

# Save the trained model if desired (optional, for larger projects)
dump(knn, 'gesture_knn_model.joblib')
