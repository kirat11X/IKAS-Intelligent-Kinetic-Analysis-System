from ultralytics import YOLO

# Load the pretrained medium segmentation model as a baseline
model = YOLO('models/yolov8m-seg.pt') 

# Train with specific optimizations for RTX 4050 (6GB) and a tiny dataset
# results = model.train(
#     data='data/Rock fragments.v4i.yolov8-obb/data.yaml', 
#     epochs=100, 
#     imgsz=640, 
#     batch=4,          # Lowered from 16 to prevent VRAM OOM crashes
#     device=0,         # Targets your RTX 4050 GPU
#     lr0=0.001,        # Slower initial learning rate for stable convergence
#     lrf=0.01,         # Final learning rate fraction (lr0 * lrf)
#     augment=True,     # Forces heavy augmentation to combat the small dataset size[cite: 1]
#     workers=2         # Keeps CPU dataloading overhead low on laptop hardware
# )

results=model("data/Rock fragments.v4i.yolov8-obb/test/images/3_png.jpg")