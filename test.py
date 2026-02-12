from ultralytics import YOLO
from effects import mistoline
from loguru import logger
from utils import utils
import cv2

file_name = "putin"

cap = cv2.VideoCapture(f"videos/input/{file_name}.mp4")
play = True

predictions = [] # (class_name, track_id, (x1, x2, y1, y2))

cv2.namedWindow("res", cv2.WINDOW_NORMAL)
cv2.resizeWindow("res", 1280, 720)

while True:
    ret, frame = cap.read()
    if not ret:
        cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
        logger.info(f"Reached the end of the video.")
        continue

    mistoline.sketch_effect(frame)
    
    cv2.imshow("res", frame)
    if cv2.waitKey(1) & 0xFF == ord(' '):
        play = not play
    while not play:
        if cv2.waitKey(1) & 0xFF == ord(' '):
            play = not play
