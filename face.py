import cv2

# Initialize video capture
video = cv2.VideoCapture(0)

# Check if the camera opened successfully
if not video.isOpened():
    print("Error: Could not access the camera.")
    exit()

while True:
    ret, frame = video.read()
    
    # Check if a frame is captured successfully
    if not ret:
        print("Error: Could not read frame from the camera.")
        break

    # Display the frame
    cv2.imshow("Frame", frame)

    # Break the loop if 'q' is pressed
    k = cv2.waitKey(1)
    if k == ord('q'):
        break

# Release resources and close windows
video.release()
cv2.destroyAllWindows()
