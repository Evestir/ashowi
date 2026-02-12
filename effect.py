from utils import utils

class Effects():
    def __init__(self):
        pass

    def blob_track(self, frame):
        predictions = []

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

    def charify(self, frame, mode):
        if mode == "canny":
            utils.canny_charify(frame, (255, 255, 255), (215, 120, 0))
        elif mode == "yolo":
            utils.yolo_charify(frame, (255, 255, 255), (215, 120, 0), ["person", "tie"])

effects = Effects()