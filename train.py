import os
from xml.parsers.expat import model
from ultralytics import YOLO

def train_model():
    # 1. Initialize YOLOv8 medium model pre-trained on COCO dataset
    model = YOLO("yolov8m.pt")

    # 2. Execute training
    # We use imgsz=640, but if your text fields are tiny, consider increasing to 800
    # Inside train.py
    model.train(
        data="data.yaml",           
        epochs=100,                 
        imgsz=640,                  
        batch=16,                   
        device='cpu',  # <--- Change 0 to 'cpu' here
        workers=4,                  
        save=True,                  
        project="id_card_detector", 
        name="yolov8m_execution"
    )

if __name__ == "__main__":
    train_model()