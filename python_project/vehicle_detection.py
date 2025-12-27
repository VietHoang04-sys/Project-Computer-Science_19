import cv2
from ultralytics import YOLO
import numpy as np

class VehicleDetector:
    def __init__(self, model_path, device='cpu', line_type='horizontal', line_position=None):
        """
        line_type: 'horizontal', 'vertical', 'custom'
        line_position:
            - horizontal: y-coordinate (default 1/4 từ dưới lên)
            - vertical: x-coordinate (default 1/2 chiều rộng)
            - custom: [(x1,y1),(x2,y2)]
        """
        self.device = device
        self.model = YOLO(model_path)
        self.classes_of_interest = ['car', 'truck', 'bus', 'motorbike']

        # Tracking đơn giản
        self.next_object_id = 0
        self.objects = {}  # {object_id: (cx, cy)}
        self.counted_ids = set()
        self.total_count = 0

        # Counting line
        self.line_type = line_type
        self.line_position = line_position  # sẽ xác định sau khi biết frame size
        self.custom_line = None  # dùng nếu line_type=='custom'

    def _update_tracks(self, detections):
        """Cập nhật tracking bằng centroid đơn giản."""
        new_objects = {}
        used_ids = set()

        for det in detections:
            x1, y1, x2, y2 = det['bbox']
            cls_name = det['class']
            cx = (x1 + x2) // 2
            cy = (y1 + y2) // 2

            # Tìm object cũ gần nhất
            min_dist = float('inf')
            min_id = None
            for object_id, (ox, oy) in self.objects.items():
                dist = np.sqrt((cx - ox) ** 2 + (cy - oy) ** 2)
                if dist < min_dist and object_id not in used_ids:
                    min_dist = dist
                    min_id = object_id

            if min_dist < 50:  # khoảng cách threshold
                new_objects[min_id] = (cx, cy)
                used_ids.add(min_id)
                det['id'] = min_id
            else:
                new_objects[self.next_object_id] = (cx, cy)
                det['id'] = self.next_object_id
                self.next_object_id += 1

        self.objects = new_objects
        return detections

    def _distance_point_to_line(self, px, py, line):
        """Khoảng cách từ điểm (px,py) tới line [(x1,y1),(x2,y2)]"""
        (x1, y1), (x2, y2) = line
        num = abs((y2 - y1)*px - (x2 - x1)*py + x2*y1 - y2*x1)
        den = np.sqrt((y2 - y1)**2 + (x2 - x1)**2)
        return num / (den + 1e-6)

    def process_frame(self, frame):
        """Nhận diện, vẽ bounding box, tracking, và đếm xe."""
        # Xác định line nếu chưa set
        if self.line_type == 'horizontal' and self.line_position is None:
            self.line_position = frame.shape[0] - frame.shape[0] // 4  # 1/4 từ dưới lên
        elif self.line_type == 'vertical' and self.line_position is None:
            self.line_position = frame.shape[1] // 2
        elif self.line_type == 'custom' and self.custom_line is None:
            # ví dụ custom line default
            self.custom_line = [(50,50),(frame.shape[1]-50, frame.shape[0]-50)]

        results = self.model(frame, verbose=False)
        detections = []

        # Lấy bbox, class, confidence
        for r in results:
            for box in r.boxes:
                cls_id = int(box.cls[0])
                cls_name = r.names[cls_id]
                if cls_name in self.classes_of_interest:
                    x1, y1, x2, y2 = map(int, box.xyxy[0])
                    confidence = float(box.conf[0])
                    detections.append({
                        'bbox': [x1, y1, x2, y2],
                        'class': cls_name,
                        'confidence': confidence
                    })

        # Cập nhật tracking
        detections = self._update_tracks(detections)

        counts = {cls: 0 for cls in self.classes_of_interest}

        # Vẽ bbox và đếm
        for det in detections:
            x1, y1, x2, y2 = det['bbox']
            cls_name = det['class']
            obj_id = det['id']

            # Vẽ bbox
            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
            label = f"{cls_name}-{obj_id} {det['confidence']:.2f}"
            cv2.putText(frame, label, (x1, y1 - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)

            # Vẽ centroid
            cx = (x1 + x2) // 2
            cy = (y1 + y2) // 2
            cv2.circle(frame, (cx, cy), 5, (0, 0, 255), -1)

            # Kiểm tra counting line
            if obj_id not in self.counted_ids:
                if self.line_type == 'horizontal':
                    if abs(cy - self.line_position) < 5:
                        self.counted_ids.add(obj_id)
                        self.total_count += 1
                elif self.line_type == 'vertical':
                    if abs(cx - self.line_position) < 5:
                        self.counted_ids.add(obj_id)
                        self.total_count += 1
                elif self.line_type == 'custom':
                    if self._distance_point_to_line(cx, cy, self.custom_line) < 5:
                        self.counted_ids.add(obj_id)
                        self.total_count += 1

            counts[cls_name] += 1

        counts['total'] = self.total_count

        # Vẽ counting line
        if self.line_type == 'horizontal':
            cv2.line(frame, (0, self.line_position), (frame.shape[1], self.line_position), (255, 0, 0), 2)
        elif self.line_type == 'vertical':
            cv2.line(frame, (self.line_position, 0), (self.line_position, frame.shape[0]), (255, 0, 0), 2)
        elif self.line_type == 'custom':
            cv2.line(frame, self.custom_line[0], self.custom_line[1], (255,0,0), 2)

        cv2.putText(frame, f"Total: {self.total_count}", (10, 50),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)

        return frame, counts
