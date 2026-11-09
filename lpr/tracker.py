from dataclasses import dataclass, field
import math

@dataclass
class Track:
    track_id: int
    box: tuple
    center: tuple
    last_seen: float
    last_ocr: float = -1e9
    plate_text: str = ""
    plate_conf: float = 0.0
    trail: list = field(default_factory=list)

class CentroidTracker:
    def __init__(self, max_distance=100, timeout=2.5):
        self.max_distance = max_distance
        self.timeout = timeout
        self.tracks = {}
        self.next_id = 1

    @staticmethod
    def center(box):
        x1,y1,x2,y2 = box
        return ((x1+x2)//2,(y1+y2)//2)

    def update(self, boxes, now):
        unmatched = set(self.tracks)
        used = set()
        pairs = []
        for tid,tr in self.tracks.items():
            for i,b in enumerate(boxes):
                c = self.center(b)
                d = math.hypot(c[0]-tr.center[0],c[1]-tr.center[1])
                if d <= self.max_distance:
                    pairs.append((d,tid,i))
        for _,tid,i in sorted(pairs):
            if tid not in unmatched or i in used:
                continue
            unmatched.remove(tid)
            used.add(i)
            tr = self.tracks[tid]
            tr.box, tr.center, tr.last_seen = boxes[i], self.center(boxes[i]), now
            tr.trail.append(tr.center)
            tr.trail = tr.trail[-20:]
        for i,b in enumerate(boxes):
            if i not in used:
                tid = self.next_id
                self.next_id += 1
                c = self.center(b)
                self.tracks[tid] = Track(tid,b,c,now,trail=[c])
        for tid in list(unmatched):
            if now-self.tracks[tid].last_seen > self.timeout:
                del self.tracks[tid]
        return list(self.tracks.values())
