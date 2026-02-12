from ultralytics import YOLO
from collections import deque
from filters import filters
from loguru import logger
from colors import colors
import numpy as np
import hashlib
import random
import math
import cv2

Filters = filters()
FLARE_TEXT = ""
LINE_TYPE = cv2.LINE_AA
SKELETON_CONNECTIONS = [
    (5, 7), (7, 9),       # Left Arm
    (6, 8), (8, 10),      # Right Arm
    (11, 13), (13, 15),   # Left Leg
    (12, 14), (14, 16),   # Right Leg
    (5, 6),               # Shoulder line
    (11, 12),             # Hip line
    (5, 11), (6, 12)      # Body (Shoulders to Hips)
]

class Utils:
    def __init__(self, model, seg_model, pose_model):
        self.model = model
        self.seg_model = seg_model
        self.pose_model = pose_model
        self.flare_track_history = [] # (track_id, (center_x, center_y))
        self.airplane_deque = deque(maxlen=4)

    def detect_flares(self, frame):
        BRIGHTNESS_THRESHOLD = 235
        MIN_FLARE_AREA = 10
        MAX_FLARE_AREA = 800
        MARGIN = 10

        ret = []
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        blurred = cv2.GaussianBlur(gray, (5, 5), 0)
        _, mask = cv2.threshold(blurred, BRIGHTNESS_THRESHOLD, 255, cv2.THRESH_BINARY)
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        for contour in contours:
            area = cv2.contourArea(contour)
            if area < MIN_FLARE_AREA or area > MAX_FLARE_AREA:
                continue
            x, y, w, h = cv2.boundingRect(contour)
            x1, x2, y1, y2 = max(0, x - MARGIN), min(x + w + MARGIN, frame.shape[1]), max(0, y - MARGIN), min(y + h + MARGIN, frame.shape[0])
            ret.append((FLARE_TEXT, random.randint(1337, 65536), (x1, x2, y1, y2)))
        ret = self.track_flares(ret)
        return ret

    def track_flares(self, predictions):
        MAX_DISTANCE = 50
        MATCHES = 0
        trackers = []
        for prediction in predictions:
            match = False
            x1, x2, y1, y2 = prediction[2]
            c_x = (x1 + x2) // 2
            c_y = (y1 + y2) // 2
            for i in range(0, len(self.flare_track_history)):
                history = self.flare_track_history[i]
                a1, a2, b1, b2 = history[2]
                h_c_x = (a1 + a2) // 2
                h_c_y = (b1 + b2) // 2
                distance = math.hypot(c_x - h_c_x, c_y - h_c_y)
                if distance <= MAX_DISTANCE:
                    trackers.append((FLARE_TEXT, history[1], prediction[2]))
                    self.flare_track_history.pop(i)
                    match = True
                    # MATCHES += 1
                    break
            if not match:
                trackers.append(prediction)
        self.flare_track_history = trackers
        # logger.debug(f"Matches: {MATCHES}")
        return trackers

    def detect_objects(self, frame):
        ret = []
        results = self.model.track(frame, conf=0.1, persist=True, retina_masks=True, verbose = False)
        res = results[0] # Only a single frame, hence the first one in the array
        if res.boxes.id is not None:
            boxes = res.boxes.xyxy.cpu().numpy()
            track_ids = res.boxes.id.int().cpu().tolist()
            class_ids = res.boxes.cls.int().cpu().tolist()

            for box, track_id, class_id in zip(boxes, track_ids, class_ids):
                x1, y1, x2, y2 = box
                class_name = self.model.names[class_id]
                ret.append((class_name, track_id, (x1, x2, y1, y2)))
        return ret

    def detect_skeletons(self, frame, conf):
        results = self.pose_model(frame, conf=conf, verbose=False)
        res = results[0].keypoints.xy.cpu().numpy()
        return res

    def draw_boxes(self, frame, predictions):
        for prediction in predictions:
            cls = prediction[0]
            track_id = hashlib.md5(str(prediction[1]).encode()).hexdigest()[:6]
            x1, x2, y1, y2 = prediction[2]

            text = f"{cls}[{track_id}]"
            text_size = cv2.getTextSize(text, cv2.FONT_HERSHEY_COMPLEX_SMALL, 0.8, 1)
            text_x = ((x1 + x2) - text_size[0][0]) // 2
            if cls == "airplane":
                overlay = frame.copy()
                for item in self.airplane_deque:
                    a1, a2, b1, b2 = item[2]
                    cv2.rectangle(overlay, (int(a1), int(b1)), (int(a2), int(b2)), colors.white, 1, LINE_TYPE)
                cv2.addWeighted(overlay, 0.3, frame, 0.7, 0, frame)
                self.airplane_deque.append(prediction)

            Filters.apply_filter(frame, track_id, x1, x2, y1, y2)
            cv2.rectangle(frame, (int(x1), int(y1)), (int(x2), int(y2)), colors.white, 1, LINE_TYPE)
            cv2.putText(frame, text, (int(text_x), max(0, int(y1 - 5))), cv2.FONT_HERSHEY_COMPLEX_SMALL, 
                            fontScale=0.8, color=colors.white, thickness=1, lineType=LINE_TYPE)

    def draw_skeletons(self, frame):
        skeletons = self.detect_skeletons(frame, 0.3)
        if not skeletons.any():
            return
        
        overlay = frame.copy()
        for skeleton in skeletons:
            for idx1, idx2 in SKELETON_CONNECTIONS:
                x1, y1 = int(skeleton[idx1][0]), int(skeleton[idx1][1])
                x2, y2 = int(skeleton[idx2][0]), int(skeleton[idx2][1])

                if x1 != 0 and y1 != 0 and x2 != 0 and y2 != 0:
                    cv2.line(overlay, (x1, y1), (x2, y2), colors.white, 1, cv2.LINE_AA)

            for kp in skeleton:
                x, y = int(kp[0]), int(kp[1])
                if x != 0 and y != 0:
                    cv2.circle(overlay, (x, y), 4, colors.light_gray, 1, cv2.LINE_AA)
        cv2.addWeighted(overlay, 0.8, frame, 0.2, 0, frame)

    def draw_lines(self, frame, predictions):
        MAX_DIST = 250       # Pixels. If further than this, don't draw.
        MAX_CONNECTIONS = 2  # Max lines per object. Keeps it clean.
        MAX_AREA = 4000

        # 1. Extract all center points first to avoid recalculating loops
        centers = []
        for pred in predictions:
            x1, x2, y1, y2 = pred[2] # Adjust index based on your data structure
            area = (x2 - x1) * (y2 - y1)
            if area <= MAX_AREA:
                cx = int((x1 + x2) / 2)
                cy = int((y1 + y2) / 2)
                centers.append((cx, cy))

        
        # Track how many lines each point already has
        conn_counts = {i: 0 for i in range(len(centers))}

        # Use an overlay for transparency (keeps lines subtle)
        overlay = frame.copy()
        
        # 3. Loop through pairs (Mesh Topology)
        for i in range(len(centers)):
            for j in range(i + 1, len(centers)):
                
                # OPTIMIZATION: Stop checking if we hit connection limits
                if conn_counts[i] >= MAX_CONNECTIONS or conn_counts[j] >= MAX_CONNECTIONS:
                    continue

                pt1 = centers[i]
                pt2 = centers[j]

                # Calculate Distance
                dist = math.hypot(pt2[0] - pt1[0], pt2[1] - pt1[1])

                if dist < MAX_DIST:
                    # Increment connection counts
                    conn_counts[i] += 1
                    conn_counts[j] += 1

                    # --- VISUAL TRICK: FADE OUT ---
                    # Calculate intensity: Closer = 1.0 (Bright), Further = 0.0 (Invisible)
                    intensity = 1.0 - (dist / MAX_DIST)
                    
                    # If you just want solid lines, skip the alpha blending logic below
                    # and just use: cv2.line(frame, pt1, pt2, colors.white, 1, cv2.LINE_AA)
                    
                    # Draw on overlay
                    cv2.line(overlay, pt1, pt2, colors.white, 1, cv2.LINE_AA)
                    
                    # Apply specific alpha for this line (simulated by drawing on fresh overlay)
                    # For performance in Python, drawing all on one overlay and blending once is faster,
                    # but if you want per-line fading, we blend the overlay globally at the end.

        # 4. Blend Overlay (Global Transparency)
        # This makes ALL connecting lines semi-transparent (e.g., 30% visible)
        # This is the key to reducing "Noise"
        cv2.addWeighted(overlay, 0.5, frame, 0.5, 0, frame)

    def canny_charify(self, frame, primary_col, secondary_col):
            CHAR = '#'
            CONFIDENCE = 0.6
            FONT_SCALE = 0.8

            char_size = cv2.getTextSize(CHAR, cv2.FONT_HERSHEY_COMPLEX_SMALL, FONT_SCALE, 1)
            char_x = char_size[0][0]
            char_y = char_size[0][1]
            frame_h, frame_w = frame.shape[:2]
            solid_frame = np.zeros((frame_h, frame_w, 3), dtype=np.uint8)
            solid_frame[:] = secondary_col

            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            v = np.median(gray)
            sigma = 0.33
            upper = int(max(0, (1.0 - sigma) * v))
            lower = int(min(255, (1.0 - sigma) * v))
            canny = cv2.Canny(gray, lower, upper)
            can_vector = canny > 0

            char_vector = np.zeros((frame_h // char_y, frame_w // char_x), dtype=bool)
            ys, xs = np.where(can_vector)
            x_set = xs // char_x
            y_set = ys // char_y
            y, x = char_vector.shape
            mask = (y_set < y) & (x_set < x)

            char_vector[y_set[mask], x_set[mask]] = True

            gy, gx = np.where(char_vector)
            for i in range(len(gy)):
                pixel_x = gx[i] * char_x
                pixel_y = gy[i] * char_y
                
                final_y = pixel_y + char_y 

                cv2.putText(solid_frame, chr(random.randint(33, 126)), (pixel_x, final_y), cv2.FONT_HERSHEY_COMPLEX_SMALL, 
                            fontScale=FONT_SCALE, color=primary_col, thickness=1, lineType=LINE_TYPE)
            frame[:] = solid_frame

    def yolo_charify(self, frame, primary_col, secondary_col, CLASS_NAME):
        CHAR = '#'
        CONFIDENCE = 0.8
        FONT_SCALE = 0.6

        char_size = cv2.getTextSize(CHAR, cv2.FONT_HERSHEY_COMPLEX_SMALL, FONT_SCALE, 1)
        char_x = char_size[0][0]
        char_y = char_size[0][1]
        frame_h, frame_w = frame.shape[:2]
        solid_frame = np.zeros((frame_h, frame_w, 3), dtype=np.uint8)
        solid_frame[:] = secondary_col

        results = self.seg_model(frame, conf = CONFIDENCE, verbose = False)
        result = results[0]
        if result.masks is None:
            frame[:] = solid_frame
            return
        char_vector = np.zeros((frame_h // char_y, frame_w // char_x), dtype=bool)

        for points, box in zip(result.masks.xy, result.boxes):
            cls_id = int(box.cls[0])
            class_name = result.names[cls_id]
            if not class_name in CLASS_NAME:
                continue

            for i in range(0, len(points)):
                next_x, next_y = (0, 0)
                x, y = points[i]
                if i < len(points) - 1:
                    next_x, next_y = points[i + 1]
                else:
                    next_x, next_y = points[0]
                x = int(x)
                y = int(y)
                next_x = int(next_x)
                next_y = int(next_y)
                dx = next_x - x
                dy = next_y - y
                slope = 0
                if dx != 0:
                    slope = abs((dy) / (dx))
                def func(X):
                    return slope * X + (y - slope * x)
                
                m = min(x, next_x)
                M = max(x, next_x)
                if dx == 0:
                    m = min(y, next_y)
                    M = max(y, next_y)

                while m < M:
                    if dx == 0:
                        px = min(max(x // char_x - 1, 0), char_vector.shape[1] - 1)
                        py = min(max(m // char_y - 1, 0), char_vector.shape[0] - 1)
                        char_vector[py, px] = True
                    else:
                        px = min(max(m // char_x - 1, 0), char_vector.shape[1] - 1)
                        py = min(max(int(func(m)) // char_y - 1, 0), char_vector.shape[0] - 1)
                        char_vector[py, px] = True
                    m += 1

        pixels_to_draw = np.argwhere(char_vector)
        for point in pixels_to_draw:
            cv2.putText(solid_frame, chr(random.randint(33, 126)), (point[1] * char_x, point[0] * char_y), cv2.FONT_HERSHEY_COMPLEX_SMALL, 
                        fontScale=FONT_SCALE, color=primary_col, thickness=1, lineType=LINE_TYPE)
        frame[:] = solid_frame
    

model = YOLO("yolo11m.pt")
seg_model = YOLO("yolo11m-seg.pt")
pose_model = YOLO("yolo11m-pose.pt")
utils = Utils(model=model, seg_model=seg_model, pose_model=pose_model)
