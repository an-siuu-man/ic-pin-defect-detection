"""
IC Defect Detection Inference Script
Uses trained YOLO11 model to detect defects in sample images
"""
from ultralytics import YOLO
import os
from pathlib import Path
import shutil

def detect_defects(
    model_path='runs/train/ic_defect_detection/weights/best.pt',
    samples_dir='samples',
    output_dir='samples_detected',
    conf_threshold=0.25,
    save_txt=True,
    save_conf=True
):
    """
    Run inference on sample images and save results with bounding boxes
    
    Args:
        model_path: Path to trained model weights
        samples_dir: Directory containing sample images
        output_dir: Directory to save detection results
        conf_threshold: Confidence threshold for detections
        save_txt: Save detection labels in YOLO format
        save_conf: Save confidence scores in labels
    """
    
    # Check if model exists
    if not os.path.exists(model_path):
        print(f"❌ Model not found at: {model_path}")
        print("Please train the model first using: python python_train.py")
        return
    
    # Check if samples directory exists
    if not os.path.exists(samples_dir):
        print(f"❌ Samples directory not found: {samples_dir}")
        return
    
    # Clear and recreate output directory
    if os.path.exists(output_dir):
        shutil.rmtree(output_dir)
        print(f"🗑️  Cleared previous results from: {output_dir}")
    os.makedirs(output_dir, exist_ok=True)
    
    print("="*60)
    print("IC Defect Detection - Inference")
    print("="*60)
    print(f"Model: {model_path}")
    print(f"Samples: {samples_dir}")
    print(f"Output: {output_dir}")
    print(f"Confidence threshold: {conf_threshold}")
    print("="*60)
    
    # Load trained model
    model = YOLO(model_path)
    
    # Run inference on all images in samples directory
    results = model.predict(
        source=samples_dir,
        conf=conf_threshold,
        save=True,
        save_txt=save_txt,
        save_conf=save_conf,
        project=output_dir,
        name='',
        exist_ok=True,
        line_width=2,
        show_labels=True,
        show_conf=True,
        boxes=True
    )
    
    print("\n" + "="*60)
    print("✓ Detection Complete!")
    print(f"Results saved to: {output_dir}")
    print("="*60)
    
    # Print detection summary
    total_detections = 0
    for i, result in enumerate(results):
        num_detections = len(result.boxes)
        total_detections += num_detections
        img_name = Path(result.path).name
        print(f"  {img_name}: {num_detections} defect(s) detected")
    
    print(f"\nTotal: {total_detections} defects detected across {len(results)} images")
    print("="*60)
    
    return results

if __name__ == '__main__':
    # Run detection on samples
    results = detect_defects(
        model_path='runs/train/ic_defect_detection/weights/best.pt',
        samples_dir='samples',
        output_dir='samples_detected',
        conf_threshold=0.25  # Adjust confidence threshold as needed
    )
