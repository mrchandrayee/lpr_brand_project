import argparse, csv, json, time
from pathlib import Path
from collections import deque
import cv2
from .vehicle import VehicleDetector
from .plate import PlateDetector
from .ocr import PlateReader
from .tracker import CentroidTracker
from .overlay import draw_roi,draw_panel

def build_parser():
    p=argparse.ArgumentParser(description="LPR vehicle and license plate recognition")
    p.add_argument("--source",required=True,help="Video path or webcam index, e.g. 0")
    p.add_argument("--config",default="config.json")
    p.add_argument("--vehicle-model",default="yolov8n.pt")
    p.add_argument("--plate-model",default=None,help="Custom license-plate YOLO weights")
    p.add_argument("--output",default="runs/lpr")
    p.add_argument("--device",default=None)
    p.add_argument("--show",action="store_true")
    return p

def run(args):
    cfg=json.loads(Path(args.config).read_text(encoding="utf-8"))
    source=int(args.source) if str(args.source).isdigit() else args.source
    cap=cv2.VideoCapture(source)
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open source: {args.source}")
    fps=cap.get(cv2.CAP_PROP_FPS) or 25.0
    w=int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)) or 640
    h=int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)) or 480
    out=Path(args.output); out.mkdir(parents=True,exist_ok=True)
    writer=cv2.VideoWriter(str(out/"annotated.mp4"),
        cv2.VideoWriter_fourcc(*"mp4v"),fps,(w,h))
    vehicles=VehicleDetector(args.vehicle_model,cfg.get("vehicle_confidence",0.3),args.device)
    plates=PlateDetector(args.plate_model,cfg.get("plate_confidence",0.25))
    reader=PlateReader(cfg.get("ocr_languages",["en"]),cfg.get("ocr_gpu",False))
    tracker=CentroidTracker(cfg.get("track_distance",100),cfg.get("track_timeout",2.5))
    roi=[(int(x*w),int(y*h)) for x,y in cfg.get("roi_polygon",[])]
    history=deque(maxlen=30)
    seen={}
    frame_no=0
    with (out/"plates.csv").open("w",newline="",encoding="utf-8") as f:
        log=csv.writer(f)
        log.writerow(["time_seconds","track_id","plate_text","ocr_confidence",
                      "x1","y1","x2","y2","vehicle_class","inside_roi"])
        while True:
            ok,frame=cap.read()
            if not ok: break
            frame_no+=1; now=frame_no/fps
            detections=vehicles.detect(frame)
            tracks=tracker.update([d["box"] for d in detections],now)
            # Associate each track with nearest vehicle detection.
            for tr in tracks:
                candidates=[d for d in detections if
                    abs(((d["box"][0]+d["box"][2])//2)-tr.center[0])+
                    abs(((d["box"][1]+d["box"][3])//2)-tr.center[1])<8]
                det=candidates[0] if candidates else None
                x1,y1,x2,y2=tr.box
                cv2.rectangle(frame,(x1,y1),(x2,y2),(0,190,0),2)
                cls=det["class"] if det else "vehicle"
                cv2.putText(frame,f"ID {tr.track_id} {cls}",
                    (x1,max(16,y1-6)),cv2.FONT_HERSHEY_SIMPLEX,0.42,(0,255,0),1)
                interval=float(cfg.get("ocr_interval_seconds",0.7))
                if now-tr.last_ocr>=interval:
                    plate_box=plates.detect(frame,tr.box)
                    tr.last_ocr=now
                    if plate_box:
                        text,conf=reader.read(frame,plate_box)
                        if text and (conf>tr.plate_conf or not tr.plate_text):
                            tr.plate_text,tr.plate_conf=text,conf
                            px1,py1,px2,py2=plate_box
                            inside=True
                            if len(roi)>=3:
                                inside=cv2.pointPolygonTest(
                                    __import__("numpy").array(roi,dtype="int32"),
                                    (float(tr.center[0]),float(tr.center[1])),False)>=0
                            key=(tr.track_id,text)
                            if now-seen.get(key,-999)>float(cfg.get("dedupe_seconds",5)):
                                log.writerow([round(now,3),tr.track_id,text,round(conf,4),
                                    px1,py1,px2,py2,cls,bool(inside)])
                                seen[key]=now
                                history.append({"id":tr.track_id,"plate":text,"conf":conf})
                if tr.plate_text:
                    cv2.putText(frame,tr.plate_text,(x1,y2+16),
                        cv2.FONT_HERSHEY_SIMPLEX,0.48,(0,255,255),2)
                # Show current localized plate box when present.
                if 'plate_box' in locals() and plate_box:
                    cv2.rectangle(frame,(plate_box[0],plate_box[1]),
                        (plate_box[2],plate_box[3]),(0,255,255),2)
                    plate_box=None
            if len(roi)>=3:
                draw_roi(frame,roi,cfg.get("show_roi",True))
            draw_panel(frame,cfg.get("brand","LPR - Brand"),history)
            writer.write(frame)
            if args.show:
                cv2.imshow("LPR - Brand | Automatic License Plate Recognition",frame)
                if cv2.waitKey(1)&0xFF==ord("q"): break
    cap.release(); writer.release(); cv2.destroyAllWindows()
    print("Annotated video:",out/"annotated.mp4")
    print("Plate log:",out/"plates.csv")
