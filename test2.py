import cv2
import pickle
import numpy as np
import os
from sklearn.neighbors import KNeighborsClassifier

# Paths for Haarcascade and Data Directory
facedetect = cv2.CascadeClassifier("haarcascade_frontalface_default.xml")
data_dir = r"C:\college\METAATARAKA\Facial recognition based attendance system\data"

if facedetect.empty():
    print("Error: Could not load Haarcascade XML file.")
    exit()

if not os.path.exists(data_dir):
    os.makedirs(data_dir)

names_path = os.path.join(data_dir, 'names.pkl')
faces_path = os.path.join(data_dir, 'faces_data.pkl')

# Initialize or Load Data
if not os.path.exists(names_path):
    names = []
    with open(names_path, 'wb') as f:
        pickle.dump(names, f)
else:
    with open(names_path, 'rb') as f:
        names = pickle.load(f)

if not os.path.exists(faces_path):
    faces = np.empty((0, 7500), dtype='uint8')  # Assuming (50,50,3) images flattened
    with open(faces_path, 'wb') as f:
        pickle.dump(faces, f)
else:
    with open(faces_path, 'rb') as f:
        faces = pickle.load(f)

# Input Name
name = input("Enter Your Name: ")

# Collect Face Data
video = cv2.VideoCapture(0)
faces_data = []
i = 0

while True:
    ret, frame = video.read()
    if not ret:
        print("Error: Could not read frame from camera.")
        break

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    detected_faces = facedetect.detectMultiScale(gray, 1.3, 5)

    for (x, y, w, h) in detected_faces:
        crop_img = frame[y:y+h, x:x+w, :]
        resized_img = cv2.resize(crop_img, (50, 50))
        if len(faces_data) < 60 and i % 10 == 0:  # Limit to 60 images
            faces_data.append(resized_img.flatten())
        i += 1
        cv2.putText(frame, str(len(faces_data)), (50, 50), cv2.FONT_HERSHEY_COMPLEX, 1, (50, 50, 255), 1)
        cv2.rectangle(frame, (x, y), (x + w, y + h), (50, 50, 255), 1)

    cv2.imshow("Frame", frame)
    k = cv2.waitKey(1)
    if k == ord('q') or len(faces_data) == 60:
        break

video.release()
cv2.destroyAllWindows()

faces_data = np.asarray(faces_data)

# Update Data
names += [name] * len(faces_data)
faces = np.vstack([faces, faces_data])

with open(names_path, 'wb') as f:
    pickle.dump(names, f)

with open(faces_path, 'wb') as f:
    pickle.dump(faces, f)

print("Face data collection complete. Starting recognition...")

# Train KNN Classifier
knn = KNeighborsClassifier(n_neighbors=5)
knn.fit(faces, names)

# Start Video Capture for Recognition
video = cv2.VideoCapture(0)
allowed_names = set([name])  # Only allow the name(s) collected in this session

while True:
    ret, frame = video.read()
    if not ret:
        print("Error: Could not read frame from camera.")
        break

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    detected_faces = facedetect.detectMultiScale(gray, 1.3, 5)

    for (x, y, w, h) in detected_faces:
        crop_img = frame[y:y+h, x:x+w, :]
        resized_img = cv2.resize(crop_img, (50, 50)).flatten().reshape(1, -1)

        try:
            output = knn.predict(resized_img)
            label = output[0] if output[0] in allowed_names else "Unknown"
        except:
            label = "Unknown"

        cv2.putText(frame, label, (x, y - 15), cv2.FONT_HERSHEY_COMPLEX, 1, (255, 255, 255) if label != "Unknown" else (0, 0, 255), 1)
        cv2.rectangle(frame, (x, y), (x + w, y + h), (50, 50, 255), 1)

    cv2.imshow("Frame", frame)
    k = cv2.waitKey(1)
    if k == ord('q'):
        break

video.release()
cv2.destroyAllWindows()
