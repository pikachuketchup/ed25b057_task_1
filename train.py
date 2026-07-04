# Modified train.py for low-spec hardware
from ultralytics import YOLO

def train_model():
    # 1. Switch to the Nano model (much smaller and faster)
    model = YOLO("yolov8n.pt") 

    model.train(
        data="data.yaml",           
        epochs=15,                  # Drop epochs significantly just to get a working model
        imgsz=416,                  # Downscale image size from 640 to 416 to reduce pixel calculations
        batch=8,                    # Smaller batch size uses less RAM/VRAM
        device='cpu',               # Keep as 'cpu' or 0 depending on your setup
        workers=2,                  # Reduce parallel workers to prevent system freeze
        project="id_card_detector", 
        name="yolov8n_fast_run"
    )

if __name__ == "__main__":
    train_model()

