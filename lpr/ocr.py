import re
import cv2
import easyocr

class PlateReader:
    def __init__(self,languages=None,gpu=False):
        self.reader=easyocr.Reader(languages or ["en"],gpu=gpu)

    @staticmethod
    def normalize(value):
        return re.sub(r"[^A-Z0-9]","",value.upper())

    def read(self,frame,box):
        x1,y1,x2,y2=box
        crop=frame[max(0,y1):max(0,y2),max(0,x1):max(0,x2)]
        if crop.size==0:
            return "",0.0
        crop=cv2.resize(crop,None,fx=3,fy=3,interpolation=cv2.INTER_CUBIC)
        gray=cv2.cvtColor(crop,cv2.COLOR_BGR2GRAY)
        gray=cv2.bilateralFilter(gray,7,50,50)
        result=self.reader.readtext(gray,detail=1,paragraph=False,
            allowlist="ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789")
        if not result:
            return "",0.0
        text="".join(self.normalize(x[1]) for x in result)
        conf=sum(float(x[2]) for x in result)/len(result)
        return text,conf
