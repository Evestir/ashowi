import cv2

MIN_AREA = 200
MAX_AREA = 4000

class filters:
    def __init__(self):
        self.invert_list = ['a', 'b', '1']
        self.magnify_list = ['c', 'd', '2']
        self.heatmap_list = ['e', 'f', '3']

    def apply_filter(self, frame, track_id, x1, x2, y1, y2):
        area = abs((x1-x2)*(y1-y2))
        if MIN_AREA < area < MAX_AREA:
            last_char = track_id[-1]
            roi = frame[int(y1):int(y2), int(x1):int(x2)]
            if last_char in self.invert_list:
                frame[int(y1):int(y2), int(x1):int(x2)] = self.invert_roi(roi)
            elif last_char in self.heatmap_list:
                frame[int(y1):int(y2), int(x1):int(x2)] = self.heatmap_roi(roi)
            elif last_char in self.magnify_list:
                frame[int(y1):int(y2), int(x1):int(x2)] = self.magnify_roi(frame, int(x1), int(x2), int(y1), int(y2))

    def invert_roi(self, roi):
        inverted_roi = cv2.bitwise_not(roi)
        return inverted_roi
    
    def heatmap_roi(self, roi):
        roi_gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
        roi_thermal = cv2.applyColorMap(roi_gray, cv2.COLORMAP_HSV)
        return roi_thermal
    
    def magnify_roi(self, frame, x1, x2, y1, y2):
        FACTOR = 6

        frame_w, frame_h = frame.shape[:2]
        src_w = int((x2 - x1) / FACTOR)
        src_h = int((y2 - y1) / FACTOR)
        src_x1 = min(x1 + src_w, frame_w)
        src_y1 = min(y1 + src_h, frame_h)
        src_x2 = max(x2 - src_w, 0)
        src_y2 = max(y2 - src_h, 0)

        crop = frame[int(src_y1):int(src_y2), int(src_x1):int(src_x2)]
        magnified = cv2.resize(crop, (int(x2-x1), int(y2-y1)), interpolation=cv2.INTER_NEAREST)
        return magnified

