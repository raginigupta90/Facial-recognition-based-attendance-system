import cv2

# Load the pre-trained Haar Cascade Classifier
facedetect = cv2.CascadeClassifier("haarcascade_frontalface_default.xml")

# Check if the XML file loaded successfully
if facedetect.empty():
    print("Error: Could not load the Haarcascade XML file.")
    exit()

# Initialize video capture
video = cv2.VideoCapture(0)

# Ask user for their name
user_name = input("Please enter your name: ")

while True:
    ret, frame = video.read()
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    
    # Detect faces in the frame
    faces = facedetect.detectMultiScale(gray, 1.3, 5)
    
    # Draw rectangle around detected faces and display the user's name
    for (x, y, w, h) in faces:
        cv2.rectangle(frame, (x, y), (x + w, y + h), (50, 50, 255), 1)
        
        # Display the name next to the detected face
        font = cv2.FONT_HERSHEY_SIMPLEX
        cv2.putText(frame, user_name, (x, y-10), font, 1, (255, 255, 255), 2, cv2.LINE_AA)
    
    # Display the video frame
    cv2.imshow("Frame", frame)
    
    # Check if 'q' is pressed to quit
    k = cv2.waitKey(1)
    if k == ord('q'):
        break

# Release the video capture and close all OpenCV windows
video.release()
cv2.destroyAllWindows()