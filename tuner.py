import cv2
import numpy as np

def nothing(x):
    pass

# 1. Setup the window and trackbars
cv2.namedWindow("HSV Tuner")
cv2.resizeWindow("HSV Tuner", 640, 240) # Resizing the trackbar window

# Create Trackbars for Lower and Upper ranges
# OpenCV H range is 0-179, S is 0-255, V is 0-255
cv2.createTrackbar("L - H", "HSV Tuner", 0, 179, nothing)
cv2.createTrackbar("L - S", "HSV Tuner", 50, 255, nothing) # Start at 50 (my suggestion)
cv2.createTrackbar("L - V", "HSV Tuner", 150, 255, nothing) # Start at 150

cv2.createTrackbar("U - H", "HSV Tuner", 35, 179, nothing) # Start at 35 (Yellow)
cv2.createTrackbar("U - S", "HSV Tuner", 255, 255, nothing)
cv2.createTrackbar("U - V", "HSV Tuner", 255, 255, nothing)

# 2. Load the video
cap = cv2.VideoCapture("videos/v.mp4") # Use your fixed mp4

# Read one frame to tune on
ret, frame = cap.read()
if not ret:
    print("Failed to read video")
    exit()

# Resize frame if it's too big to fit on screen
frame = cv2.resize(frame, (1080, 720)) 

while True:
    # 3. Convert to HSV
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)

    # 4. Get current positions of all trackbars
    l_h = cv2.getTrackbarPos("L - H", "HSV Tuner")
    l_s = cv2.getTrackbarPos("L - S", "HSV Tuner")
    l_v = cv2.getTrackbarPos("L - V", "HSV Tuner")

    u_h = cv2.getTrackbarPos("U - H", "HSV Tuner")
    u_s = cv2.getTrackbarPos("U - S", "HSV Tuner")
    u_v = cv2.getTrackbarPos("U - V", "HSV Tuner")

    # 5. Create the Mask based on current slider positions
    lower_range = np.array([l_h, l_s, l_v])
    upper_range = np.array([u_h, u_s, u_v])
    
    mask = cv2.inRange(hsv, lower_range, upper_range)

    # 6. Create a "Result" view
    # This shows the color ONLY where the mask is white. Everything else is black.
    result = cv2.bitwise_and(frame, frame, mask=mask)

    # Stack images for easy comparison (Original on top, Result on bottom)
    # Convert mask to 3 channels so we can stack it
    mask_3ch = cv2.cvtColor(mask, cv2.COLOR_GRAY2BGR)
    
    # Show side-by-side: Result (Color) | Mask (Black/White)
    stacked = np.hstack((result, mask_3ch))
    
    cv2.imshow("Result (Left) | Mask (Right)", stacked)

    # Press 'q' to print the values and exit
    key = cv2.waitKey(1)
    if key & 0xFF == ord('q'):
        print(f"\n--- YOUR TUNED VALUES ---")
        print(f"LOWER_COLOR = np.array([{l_h}, {l_s}, {l_v}])")
        print(f"UPPER_COLOR = np.array([{u_h}, {u_s}, {u_v}])")
        print("-------------------------")
        break
    
    # Press 'n' to go to the next frame (if the current frame has no flares)
    if key & 0xFF == ord('n'):
        ret, frame = cap.read()
        if ret:
            frame = cv2.resize(frame, (1080, 720))

cap.release()
cv2.destroyAllWindows()