**Facial Recognition Based Attendance System**

# Overview

This project is a Facial Recognition-Based Attendance System that automates the process of marking attendance using facial recognition technology. It captures live video through a webcam, detects and recognizes faces in real-time, and marks attendance automatically, eliminating the need for manual methods.

# Features

1.Real-time face detection and recognition.

2.Automatic attendance marking with timestamp.

3.Stores attendance in a CSV/Excel file for easy record keeping.

4.User-friendly interface for adding new faces to the database.

5.High accuracy with OpenCV and face recognition libraries.

# Technologies Used

1.Programming Language: Python

2.Libraries: OpenCV, face_recognition, NumPy, Pandas, datetime

3.Database: CSV/Excel-based storage (can be extended to SQL/NoSQL)

# Installation

Clone this repository:

git clone https://github.com/your-username/facial-recognition-attendance.git
cd facial-recognition-attendance


# Install dependencies:

pip install -r requirements.txt


Ensure a working webcam is connected to your system.

# Usage

Add images of individuals to the images/ folder with their names as filenames (e.g., John_Doe.jpg).

# Run the program:

python main.py


# The system will start the webcam, detect faces, and mark attendance automatically in attendance.csv.

Facial_Recognition_Attendance_System/
│
├── data/
│   ├── names.pkl                # Stores names/labels of users
│   ├── faces_data.pkl           # Stores face embeddings/data
│   ├── background.png           # Background image for attendance screen
│
├── Attendance/
│   ├── Attendance_*.csv         # Attendance logs generated daily
│
├── face_scripts/
│   ├── face.py                  # Basic camera test script
│   ├── face2.py                 # Detects face using Haarcascade, draws rectangle
│   ├── face3.py                 # Collects face data without labels
│   ├── face4.py                 # Collects labelled face data (name, roll no, dept)
│   ├── face5.py                 # Displays webcam feed and collects data with manual name entry
│
├── test_scripts/
│   ├── test.py                  # Real-time face recognition using pre-stored data
│   ├── test1.py                 # Recognition + data collection in one script
│   ├── test2.py                 # Upgraded version with anti-spoofing (redundant data filter)
│   ├── testt.py                 # Final working attendance system (marks attendance on pressing 'o')
│
├── gui/
│   ├── main.py                  # Main GUI application (login, logout, add user)
│
├── haarcascade_frontalface_default.xml  # Haarcascade model for face detection
├── requirements.txt             # Required libraries (OpenCV, sklearn, etc.)
├── README.md                    # Project overview and usage
└── venv/                        # Virtual environment (if used)


# Future Enhancements

1. Integration with cloud-based databases.

2. Multi-camera support for large classrooms.

3. Notification system via email or SMS.

4. Enhanced GUI with authentication features.

