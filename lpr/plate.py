import cv2

class PlateDetector:
    """Optional custom YOLO plate detector; otherwise use contour-based proposals."""
    def __init__(self, weights=None, confidence=0.25):
        self.model = None
        self.confidence = confidence
        if weights:
            from ultralytics import YOLO
            self.model = YOLO(weights)

    def detect(self, frame, vehicle_box=None):
        if self.model is not None:
            result = self.model.predict(frame, conf=self.confidence, verbose=False)[0]
            found = []
            if result.boxes is not None:
                for b in result.boxes:
                    box = tuple(map(int,b.xyxy[0].tolist()))
                    if vehicle_box and not self._inside_vehicle(box,vehicle_box):
                        continue
                    found.append((float(b.conf.item()),box))
            return max(found,key=lambda x:x[0])[1] if found else None

        h,w = frame.shape[:2]
        if vehicle_box:
            x1,y1,x2,y2 = vehicle_box
            # Search lower-middle vehicle region, where plates are commonly located.
            rx1,rx2 = max(0,x1),min(w,x2)
            ry1,ry2 = max(0,y1+int((y2-y1)*0.35)),min(h,y2)
            roi = frame[ry1:ry2,rx1:rx2]
            ox,oy = rx1,ry1
        else:
            roi,ox,oy = frame,0,0
        if roi.size == 0:
            return None
        gray = cv2.cvtColor(roi,cv2.COLOR_BGR2GRAY)
        gray = cv2.bilateralFilter(gray,9,70,70)
        edges = cv2.Canny(gray,45,150)
        edges = cv2.morphologyEx(edges,cv2.MORPH_CLOSE,
            cv2.getStructuringElement(cv2.MORPH_RECT,(5,3)))
        contours,_ = cv2.findContours(edges,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
        rh,rw = gray.shape
        best,best_score = None,-1
        for c in contours:
            x,y,cw,ch = cv2.boundingRect(c)
            ratio = cw/max(ch,1)
            area = cw*ch
            if not (2.0 <= ratio <= 6.8) or cw < 22 or ch < 7:
                continue
            if area < max(90,rw*rh*0.0008):
                continue
            score = area*(1-min(abs(ratio-4.0)/5.0,0.8))
            if score > best_score:
                best_score=score
                best=(ox+x,oy+y,ox+x+cw,oy+y+ch)
        return best

    @staticmethod
    def _inside_vehicle(plate, vehicle):
        px1,py1,px2,py2=plate
        vx1,vy1,vx2,vy2=vehicle
        cx,cy=(px1+px2)/2,(py1+py2)/2
        return vx1<=cx<=vx2 and vy1<=cy<=vy2
