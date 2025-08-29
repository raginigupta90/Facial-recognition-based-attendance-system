import cv2
import pickle
import numpy as np
import os

# Use a properly formatted file path
facedetect = cv2.CascadeClassifier("haarcascade_frontalface_default.xml")

# Check if the XML file loaded successfully
if facedetect.empty():
    print("Error: Could not load the Haarcascade XML file.")
    exit()

video = cv2.VideoCapture(0)
faces_data = []

i = 0

# Get user input for Name, Roll No, and Department
name = input("Enter Your Name: ")
roll_no = input("Enter Your Roll Number: ")
department = input("Enter Your Department: ")

# Print the entered details
print(f"Name: {name}")
print(f"Roll No: {roll_no}")
print(f"Department: {department}")

data_dir = 'data'
if not os.path.exists(data_dir):
    os.makedirs(data_dir)

while True:
    ret, frame = video.read()
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    faces = facedetect.detectMultiScale(gray, 1.3, 5)
    for (x, y, w, h) in faces:
        crop_img = frame[y:y+h, x:x+w, :]
        resized_img = cv2.resize(crop_img, (50, 50))
        if len(faces_data) <= 60 and i % 10 == 0:
            faces_data.append(resized_img)
        i = i + 1
        cv2.putText(frame, str(len(faces_data)), (50, 50), cv2.FONT_HERSHEY_COMPLEX, 1, (50, 50, 255), 1)
        cv2.rectangle(frame, (x, y), (x + w, y + h), (50, 50, 255), 1)
    
    cv2.imshow("Frame", frame)
    k = cv2.waitKey(1)
    if k == ord('q') or len(faces_data) == 60:
        break

video.release()
cv2.destroyAllWindows()

faces_data = np.asarray(faces_data)
faces_data = faces_data.reshape(60, -1)

names_file = os.path.join(data_dir, 'names.pkl')
faces_file = os.path.join(data_dir, 'faces_data.pkl')

if not os.path.exists(names_file):
    names = [(name, roll_no, department)] * 60
    with open(names_file, 'wb') as f:
        pickle.dump(names, f)
else:
    with open(names_file, 'rb') as f:
        names = pickle.load(f)
    names = names + [(name, roll_no, department)] * 60
    with open(names_file, 'wb') as f:
        pickle.dump(names, f)

if not os.path.exists(faces_file):
    with open(faces_file, 'wb') as f:
        pickle.dump(faces_data, f)
else:
    with open(faces_file, 'rb') as f:
        faces = pickle.load(f)
    faces = np.append(faces, faces_data, axis=0)
    with open(faces_file, 'wb') as f:
        pickle.dump(faces, f)
