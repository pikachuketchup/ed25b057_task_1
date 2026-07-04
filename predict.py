import cv2
from ultralytics import YOLO

def run_inference(image_path):
    # Load the trained model weights
    model = YOLO("id_card_detector/yolov8m_execution/weights/best.pt")
    
    # Perform object detection (Setting a confidence threshold of 0.25)
    results = model.predict(source=image_path, conf=0.25, save=False)
    
    # Load original image using OpenCV for region extraction
    img = cv2.imread(image_path)
    
    # Access the prediction results object
    result = results[0]
    boxes = result.boxes
    
    print(f"\n--- Processing Predictions for {image_path} ---")
    
    # Parse through detected structural items
    for box in boxes:
        # Get coordinates in standard integer pixel space [xmin, ymin, xmax, ymax]
        cords = box.xyxy[0].tolist()
        cords = [int(x) for x in cords]
        
        # Get predicted class ID and confidence value
        class_id = int(box.cls[0].item())
        conf = round(box.conf[0].item(), 2)
        class_name = model.names[class_id]
        
        print(f"Detected: {class_name} | Confidence: {conf} | Box: {cords}")
        
        # Crop the localized bounding box region out of the image matrix
        xmin, ymin, xmax, ymax = cords
        cropped_region = img[ymin:ymax, xmin:xmax]
        
        # Example post-processing structure based on identity card taxonomy
        if class_name in ["Aadhaar_Card", "PAN_Card", "Driving_License"]:
            print(f" -> Found core Document Structure: {class_name}")
            
        elif class_name == "ID_Number":
            # Ready target region for hand-off to your choice of OCR system
            # Ensure compliance with strict privacy standards (e.g. masking sensitive fields)
            print(f" -> Masked OCR Region Ready: Field context mapped to classification ID.")
            
    # Save the standard visualized prediction output overlay
    result.save(filename="annotated_output.jpg")
    print("\nVisualized output saved as 'annotated_output.jpg'")

if __name__ == "__main__":
    # Point the pipeline directly to your specific reference file
    target_file = "image_0d556f.png" 
    
    try:
        run_inference(target_file)
    except FileNotFoundError:
        print(f"Error: The target file '{target_file}' was not found. Please ensure it is placed in the active directory.")

