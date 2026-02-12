from datetime import datetime
from ultralytics import YOLO
from options import Options
from effect import effects
from loguru import logger
from utils import utils
from tqdm import tqdm
from time import sleep
import cv2
import os

now = datetime.now()
formatted = now.strftime("_%m_%d_%H_%M")

NAME = "putin"
EFFECT = Options.CHARIFY
FILE_NAME = f"videos/input/{NAME}.mp4"
OUTPUT_FOLDER = "videos/output"

os.makedirs(OUTPUT_FOLDER, exist_ok=True)

model = YOLO("yolo11m.pt")
pose_model = YOLO("yolo11m-pose.pt")
cap = cv2.VideoCapture(FILE_NAME)

frame_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
frame_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
fps = int(cap.get(cv2.CAP_PROP_FPS))
frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

fourcc = cv2.VideoWriter_fourcc(*'mp4v')
output = os.path.join(OUTPUT_FOLDER, NAME + formatted + ".mp4") 
logger.info(f"Output At: {output}")
out = cv2.VideoWriter(output, fourcc, fps, (frame_width, frame_height))

for i in tqdm(range(frame_count)):
    ret, frame = cap.read()
    if not ret:
        logger.error(f"Something went wrong!")
        break
    
    if EFFECT == Options.BLOB_TRACK:
        effects.blob_track(frame)
    elif EFFECT == Options.CHARIFY:
        effects.charify(frame, "canny")
    out.write(frame)

cap.release()
out.release()
logger.info(f"Saved: {output}")