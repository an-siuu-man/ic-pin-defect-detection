

import torch
from ultralytics import YOLO
import os

def check_gpu():
    """Check if GPU is available and display info"""
    if torch.cuda.is_available():
        print(f"✓ GPU is available!")
        print(f"  Device: {torch.cuda.get_device_name(0)}")
        cuda_version = torch.version.cuda if hasattr(torch.version, 'cuda') else "Unknown"
        print(f"  CUDA Version: {cuda_version}")
        print(f"  Number of GPUs: {torch.cuda.device_count()}")
        return True
    else:
        print("⚠ GPU not available. Training will use CPU (slower).")
        return False

def train_yolo11():
    """Train YOLO11 model for IC defect detection"""
    
    # Check GPU availability
    gpu_available = check_gpu()
    
    # Load a YOLO11 model
    # Options: yolo11n.pt (nano), yolo11s.pt (small), yolo11m.pt (medium), 
    #          yolo11l.pt (large), yolo11x.pt (xlarge)
    model = YOLO('yolo11n.pt')  # Start with nano for faster training
    
    # Train the model
    results = model.train(
        data='dataset.yaml',           # path to dataset configuration
        epochs=500,                     # number of training epochs
        imgsz=640,                      # input image size
        batch=16,                       # batch size (adjust based on GPU memory)
        device=0 if gpu_available else 'cpu',  # use GPU 0 if available
        workers=8,                      # number of worker threads
        patience=100,                   # early stopping patience
        save=True,                      # save checkpoints
        project='runs/train',           # project name
        name='ic_defect_detection',    # experiment name
        exist_ok=True,                  # overwrite existing experiment
        pretrained=True,                # use pretrained weights
        optimizer='auto',               # optimizer (SGD, Adam, AdamW, auto)
        verbose=True,                   # verbose output
        seed=42,                        # random seed for reproducibility
        deterministic=True,             # deterministic training
        single_cls=False,               # treat dataset as single-class
        rect=False,                     # rectangular training
        cos_lr=False,                   # use cosine learning rate scheduler
        close_mosaic=10,                # disable mosaic augmentation for final epochs
        resume=False,                   # resume training from last checkpoint
        amp=True,                       # automatic mixed precision training
        fraction=1.0,                   # dataset fraction to train on
        profile=False,                  # profile ONNX and TensorRT speeds
        freeze=None,                    # freeze layers (list of layer indices)
        # Learning rate settings
        lr0=0.01,                       # initial learning rate
        lrf=0.01,                       # final learning rate (lr0 * lrf)
        momentum=0.937,                 # SGD momentum/Adam beta1
        weight_decay=0.0005,            # optimizer weight decay
        warmup_epochs=3.0,              # warmup epochs
        warmup_momentum=0.8,            # warmup initial momentum
        warmup_bias_lr=0.1,             # warmup initial bias lr
        # Augmentation settings
        hsv_h=0.015,                    # HSV-Hue augmentation
        hsv_s=0.7,                      # HSV-Saturation augmentation
        hsv_v=0.4,                      # HSV-Value augmentation
        degrees=0.0,                    # rotation (+/- deg)
        translate=0.1,                  # translation (+/- fraction)
        scale=0.5,                      # scale (+/- gain)
        shear=0.0,                      # shear (+/- deg)
        perspective=0.0,                # perspective (+/- fraction)
        flipud=0.0,                     # vertical flip probability
        fliplr=0.5,                     # horizontal flip probability
        mosaic=1.0,                     # mosaic augmentation probability
        mixup=0.0,                      # mixup augmentation probability
        copy_paste=0.0,                 # copy-paste augmentation probability
    )
    
    print("\n" + "="*60)
    print("Training completed!")
    print(f"Results saved to: {results.save_dir}")
    print("="*60)
    
    return results

def validate_model(model_path='runs/train/ic_defect_detection/weights/best.pt'):
    """Validate the trained model"""
    
    if not os.path.exists(model_path):
        print(f"Model not found at: {model_path}")
        return
    
    model = YOLO(model_path)
    
    # Validate the model
    metrics = model.val(
        data='dataset.yaml',
        imgsz=640,
        batch=16,
        device=0 if torch.cuda.is_available() else 'cpu',
    )
    
    print("\n" + "="*60)
    print("Validation Metrics:")
    print(f"  mAP50: {metrics.box.map50:.4f}")
    print(f"  mAP50-95: {metrics.box.map:.4f}")
    print(f"  Precision: {metrics.box.mp:.4f}")
    print(f"  Recall: {metrics.box.mr:.4f}")
    print("="*60)
    
    return metrics

if __name__ == '__main__':
    # Train the model
    results = train_yolo11()
    
    # Validate the trained model
    validate_model()
