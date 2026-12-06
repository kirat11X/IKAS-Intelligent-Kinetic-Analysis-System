from ultralytics import YOLO
from pathlib import Path
import json
import cv2

def auto_annotate_json(data_dir="data_2", model_path="ikas_project/fragment_segmentation/weights/best.pt", conf=0.10):
    print(f"🤖 Loading PyTorch model from: {model_path}")
    model = YOLO(model_path)
    
    img_dir = Path(data_dir)
    images = list(img_dir.glob("*.jpg"))
    
    if not images:
        print("❌ No images found in data_2 folder.")
        return
        
    print(f"🎯 Found {len(images)} images to auto-annotate into native JSON format.")
    
    class_names = model.names # maps class id 0 to 'rock_fragment'
    labeled_count = 0
    total_detections = 0
    
    for i, img_path in enumerate(images):
        if i % 500 == 0:
            print(f"⏳ Processing {i}/{len(images)}...")
            
        results = model.predict(source=str(img_path), conf=conf, verbose=False)
        r = results[0]
        
        json_path = img_path.with_suffix('.json')
        detections_in_frame = 0
        
        img_h, img_w = r.orig_shape
        shapes = []
        
        if r.masks is not None:
            # .xy gives exact pixel coordinates for AnyLabeling
            for cls_id, mask in zip(r.boxes.cls, r.masks.xy):
                class_name = class_names[int(cls_id)]
                points = mask.tolist()
                
                shapes.append({
                    "label": class_name,
                    "text": "",
                    "points": points,
                    "group_id": None,
                    "shape_type": "polygon",
                    "flags": {}
                })
                detections_in_frame += 1
                
        elif r.boxes is not None and len(r.boxes) > 0:
            for cls_id, box in zip(r.boxes.cls, r.boxes.xyxy):
                class_name = class_names[int(cls_id)]
                x1, y1, x2, y2 = box.tolist()
                shapes.append({
                    "label": class_name,
                    "text": "",
                    "points": [[x1, y1], [x2, y2]],
                    "group_id": None,
                    "shape_type": "rectangle",
                    "flags": {}
                })
                detections_in_frame += 1
                
        # If predictions exist, save as LabelMe/AnyLabeling native JSON
        if detections_in_frame > 0:
            labelme_format = {
                "version": "0.3.3",
                "flags": {},
                "shapes": shapes,
                "imagePath": img_path.name,
                "imageData": None,
                "imageHeight": img_h,
                "imageWidth": img_w
            }
            
            with open(json_path, "w") as f:
                json.dump(labelme_format, f, indent=2)
                
            labeled_count += 1
            total_detections += detections_in_frame
            
    print(f"\n✅ Native JSON Auto-annotation complete!")
    print(f"📊 Saved {labeled_count} JSON files ({total_detections} fragments detected).")

if __name__ == "__main__":
    auto_annotate_json()
