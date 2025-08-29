import cv2
import pickle
import os
import csv
import time
from datetime import datetime
from sklearn.neighbors import KNeighborsClassifier

# Define paths
current_dir = os.path.dirname(os.path.abspath(__file__))
data_dir = os.path.join(current_dir, "data")

names_path = os.path.join(data_dir, 'names.pkl')
faces_path = os.path.join(data_dir, 'faces_data.pkl')
background_path = os.path.join(data_dir, 'background.png')

# Ensure required paths exist
if not os.path.exists(names_path) or not os.path.exists(faces_path):
    print("Required files not found in /data.")
    exit()

# Load Haarcascade
facedetect = cv2.CascadeClassifier("haarcascade_frontalface_default.xml")
if facedetect.empty():
    print("Haarcascade not loaded.")
    exit()

# Load data
with open(names_path, 'rb') as w:
    LABELS = pickle.load(w)

# ✅ Convert structured labels to simple strings
LABELS = [str(name[0]) if isinstance(name, tuple) else str(name) for name in LABELS]

with open(faces_path, 'rb') as f:
    FACES = pickle.load(f)

# ✅ Truncate to equal lengths
if len(FACES) != len(LABELS):
    min_len = min(len(FACES), len(LABELS))
    FACES = FACES[:min_len]
    LABELS = LABELS[:min_len]

# Train KNN
knn = KNeighborsClassifier(n_neighbors=5)
knn.fit(FACES, LABELS)

# Load background image
imgBackground = cv2.imread(background_path)
if imgBackground is None:
    print("Could not load background image.")
    exit()

# Start video capture
video = cv2.VideoCapture(0)
COL_NAMES = ['NAME', 'TIME']

while True:
    ret, frame = video.read()
    if not ret:
        print("Failed to read from camera.")
        break

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    faces = facedetect.detectMultiScale(gray, 1.3, 5)

    for (x, y, w, h) in faces:
        crop_img = frame[y:y+h, x:x+w, :]
        resized_img = cv2.resize(crop_img, (50, 50)).flatten().reshape(1, -1)
        output = knn.predict(resized_img)

        ts = time.time()
        date = datetime.fromtimestamp(ts).strftime("%d-%m-%Y")
        timestamp = datetime.fromtimestamp(ts).strftime("%H:%M-%S")
        attendance = [str(output[0]), str(timestamp)]

        exist = os.path.isfile(f"Attendance/Attendance_{date}.csv")

        # Draw UI
        cv2.rectangle(frame, (x, y), (x + w, y + h), (50, 50, 255), 2)
        cv2.rectangle(frame, (x, y - 40), (x + w, y), (50, 50, 255), -1)
        cv2.putText(frame, str(output[0]), (x, y - 15), cv2.FONT_HERSHEY_COMPLEX, 1, (255, 255, 255), 1)

    # Overlay on background
    imgBackground[162:162 + 480, 55:55 + 640] = frame

    # Show
    cv2.imshow("Attendance System", imgBackground)

    key = cv2.waitKey(1)
    if key == ord('o'):
        time.sleep(1)
        os.makedirs("Attendance", exist_ok=True)  # ✅ Ensure folder exists
        path = f"Attendance/Attendance_{date}.csv"
        with open(path, 'a', newline='') as csvfile:

            writer = csv.writer(csvfile)
            if not exist:
                writer.writerow(COL_NAMES)
            writer.writerow(attendance)

    if key == ord('q'):
        break

video.release()
cv2.destroyAllWindows()
