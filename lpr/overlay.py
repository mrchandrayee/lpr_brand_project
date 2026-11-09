import cv2

def draw_roi(frame,points,enabled=True):
    if not enabled:
        return
    cv2.polylines(frame,[points],True,(0,215,255),2)
    overlay=frame.copy()
    cv2.fillPoly(overlay,[points],(0,190,255))
    cv2.addWeighted(overlay,0.10,frame,0.90,0,dst=frame)

def draw_panel(frame,brand,history):
    h,w=frame.shape[:2]
    panel_w=min(150,max(105,w//3))
    cv2.rectangle(frame,(0,0),(panel_w,h),(8,8,8),-1)
    cv2.putText(frame,"LPR",(8,20),cv2.FONT_HERSHEY_SIMPLEX,0.55,(0,255,0),2)
    y=42
    for item in list(history)[-max(1,(h-50)//37):][::-1]:
        plate=item["plate"] or "UNKNOWN"
        cv2.rectangle(frame,(5,y-14),(panel_w-5,y+17),(45,45,45),1)
        cv2.putText(frame,plate[:17],(9,y),cv2.FONT_HERSHEY_SIMPLEX,
                    0.34,(255,255,255),1)
        cv2.putText(frame,f'ID {item["id"]}  {item["conf"]:.2f}',
                    (9,y+12),cv2.FONT_HERSHEY_SIMPLEX,0.27,(0,210,255),1)
        y+=37
    # Top banner branding
    cv2.rectangle(frame,(0,0),(w,30),(0,30,55),-1)
    cv2.putText(frame,brand,(max(8,w//2-60),21),cv2.FONT_HERSHEY_SIMPLEX,
                0.55,(0,255,0),1,cv2.LINE_AA)
