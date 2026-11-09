from ultralytics import YOLO

# COCO IDs: car=2, motorcycle=3, bus=5, truck=7
VEHICLE_IDS = {2,3,5,7}

class VehicleDetector:
    def __init__(self, weights="yolov8n.pt", confidence=0.30, device=None):
        self.model = YOLO(weights)
        self.confidence = confidence
        self.device = device

    def detect(self, frame):
        result = self.model.predict(frame, conf=self.confidence,
                                    classes=list(VEHICLE_IDS),
                                    verbose=False, device=self.device)[0]
        output = []
        if result.boxes is None:
            return output
        for b in result.boxes:
            cls_id = int(b.cls.item())
            output.append({
                "box": tuple(map(int,b.xyxy[0].tolist())),
                "class": self.model.names.get(cls_id,str(cls_id)),
                "confidence": float(b.conf.item())
            })
        return output
