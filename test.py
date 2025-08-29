import cv2
import pickle
import os
from sklearn.neighbors import KNeighborsClassifier

# Define paths
current_dir = os.path.dirname(os.path.abspath(__file__))
data_dir = os.path.join(current_dir, "data")

names_path = os.path.join(data_dir, 'names.pkl')
faces_path = os.path.join(data_dir, 'faces_data.pkl')

# Ensure 'data' directory exists
if not os.path.exists(data_dir):
    print(f"Error: Data directory '{data_dir}' does not exist.")
    exit()

# Ensure the required files exist
if not os.path.exists(names_path) or not os.path.exists(faces_path):
    print(f"Error: Required files 'names.pkl' or 'faces_data.pkl' are missing in '{data_dir}'.")
    exit()

# Load Haarcascade classifier
facedetect = cv2.CascadeClassifier("haarcascade_frontalface_default.xml")
if facedetect.empty():
    print("Error: Could not load Haarcascade XML file.")
    exit()

# Load data
with open(names_path, 'rb') as w:
    LABELS = pickle.load(w)

# ✅ FIX: Convert structured labels (tuples) to flat strings
LABELS = [str(name[0]) if isinstance(name, tuple) else str(name) for name in LABELS]

with open(faces_path, 'rb') as f:
    FACES = pickle.load(f)

if len(FACES) != len(LABELS):
    min_len = min(len(FACES), len(LABELS))
    FACES = FACES[:min_len]
    LABELS = LABELS[:min_len]

# Initialize and train KNN classifier
knn = KNeighborsClassifier(n_neighbors=5)
knn.fit(FACES, LABELS)

# Start video capture
video = cv2.VideoCapture(0)

while True:
    ret, frame = video.read()
    if not ret:
        print("Error: Could not read frame from camera.")
        break

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    faces = facedetect.detectMultiScale(gray, 1.3, 5)

    for (x, y, w, h) in faces:
        crop_img = frame[y:y+h, x:x+w, :]
        resized_img = cv2.resize(crop_img, (50, 50)).flatten().reshape(1, -1)
        output = knn.predict(resized_img)

        # Draw bounding box and name
        cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 0, 255), 1)
        cv2.rectangle(frame, (x, y), (x + w, y + h), (50, 50, 255), 2)
        cv2.rectangle(frame, (x, y - 40), (x + w, y), (50, 50, 255), -1)
        cv2.putText(frame, str(output[0]), (x, y - 15), cv2.FONT_HERSHEY_COMPLEX, 1, (255, 255, 255), 1)

    cv2.imshow("Frame", frame)
    k = cv2.waitKey(1)
    if k == ord('q'):
        break

video.release()
cv2.destroyAllWindows()
