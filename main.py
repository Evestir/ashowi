from loguru import logger
from utils import utils
import cv2

file_name = input("> File: ")
cap = cv2.VideoCapture(f"videos/{file_name}.mp4")
color = [255, 255, 255, 255]
play = True

predictions = [] # (class_name, track_id, (x1, x2, y1, y2))

cv2.namedWindow("res", cv2.WINDOW_NORMAL)
cv2.resizeWindow("res", 720, 1280)

while True:
    ret, frame = cap.read()
    if not ret:
        cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
        logger.info(f"Reached the end of the video.")
        continue

    flares = utils.detect_flares(frame)
    if flares:
        predictions.extend(flares)
    objects = utils.detect_objects(frame)
    if objects:
        predictions.extend(objects)
    
    if predictions:
        utils.draw_boxes(frame, predictions)
        utils.draw_lines(frame, predictions)
        utils.draw_skeletons(frame)
    predictions = []

    cv2.imshow("res", frame)
    if cv2.waitKey(1) & 0xFF == ord(' '):
        play = not play
    while not play:
        if cv2.waitKey(1) & 0xFF == ord(' '):
            play = not play
