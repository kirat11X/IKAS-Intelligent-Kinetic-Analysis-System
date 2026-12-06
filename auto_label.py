from ultralytics import YOLO
from pathlib import Path
import cv2

def auto_annotate(data_dir="data_2", model_path="ikas_project/fragment_segmentation/weights/best.pt", conf=0.10):
    print(f"🤖 Loading PyTorch model from: {model_path}")
    model = YOLO(model_path)
    
    img_dir = Path(data_dir)
    images = list(img_dir.glob("*.jpg"))
    
    if not images:
        print("❌ No images found in data_2 folder.")
        return
        
    print(f"🎯 Found {len(images)} images to auto-annotate.")
    
    labeled_count = 0
    total_detections = 0
    
    for i, img_path in enumerate(images):
        if i % 500 == 0:
            print(f"⏳ Processing {i}/{len(images)}...")
            
        # Run AI prediction using the native PyTorch model (avoids ONNX bugs)
        results = model.predict(source=str(img_path), conf=conf, verbose=False)
        
        txt_path = img_path.with_suffix('.txt')
        detections_in_frame = 0
        
        with open(txt_path, "w") as f:
            for r in results:
                # If the AI found segmentation polygons
                if r.masks is not None:
                    for cls_id, mask in zip(r.boxes.cls, r.masks.xyn):
                        # Convert normalized polygon coordinates to YOLO format string
                        line = f"{int(cls_id)} " + " ".join([f"{p[0]:.6f} {p[1]:.6f}" for p in mask])
                        f.write(line + "\n")
                        detections_in_frame += 1
                # If the AI only found bounding boxes
                elif r.boxes is not None and len(r.boxes) > 0:
                    for cls_id, box in zip(r.boxes.cls, r.boxes.xywhn):
                        line = f"{int(cls_id)} {box[0]:.6f} {box[1]:.6f} {box[2]:.6f} {box[3]:.6f}"
                        f.write(line + "\n")
                        detections_in_frame += 1
                        
        if detections_in_frame > 0:
            labeled_count += 1
            total_detections += detections_in_frame
            
    print(f"\n✅ Auto-annotation complete!")
    print(f"📊 The AI found rocks in {labeled_count} images ({total_detections} total fragments detected).")
    print("🚀 Next Step: Open the 'data_2' folder directly in AnyLabeling. All the AI's predictions will already be loaded as editable polygons!")

if __name__ == "__main__":
    auto_annotate()
