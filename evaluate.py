from ultralytics import YOLO

def evaluate_model():
    # Load the best-performing weights from your training execution
    model = YOLO("id_card_detector/yolov8m_execution/weights/best.pt")

    # Run evaluation on the validation split specified in data.yaml
    metrics = model.val(split="val")
    
    # Print high-level metrics
    print(f"Mean Average Precision (mAP) 50-95: {metrics.box.map:.4f}")
    print(f"mAP 50: {metrics.box.map50:.4f}")
    print(f"Precision per class: {metrics.box.mp:.4f}")
    print(f"Recall per class: {metrics.box.mr:.4f}")

if __name__ == "__main__":
    evaluate_model()

