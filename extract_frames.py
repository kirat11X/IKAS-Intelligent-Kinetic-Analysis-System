import cv2
import argparse
from pathlib import Path

def extract_frames(input_dir="videos", output_dir="data_2", frame_skip=1):
    input_path = Path(input_dir)
    output_path = Path(output_dir)
    
    if not input_path.exists():
        print(f"❌ Error: Input directory '{input_dir}' does not exist.")
        print(f"Please create it and add your videos: mkdir {input_dir}")
        return
        
    output_path.mkdir(parents=True, exist_ok=True)
    
    # Supported video extensions
    video_exts = {".mp4", ".avi", ".mov", ".mkv"}
    video_files = [f for f in input_path.iterdir() if f.is_file() and f.suffix.lower() in video_exts]
    
    if not video_files:
        print(f"⚠️ No video files found in '{input_dir}'")
        return
        
    total_extracted = 0
    
    for video_file in video_files:
        print(f"🎞️ Processing: {video_file.name}")
        cap = cv2.VideoCapture(str(video_file))
        
        if not cap.isOpened():
            print(f"❌ Failed to open {video_file.name}")
            continue
            
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        print(f"   Native Resolution: {width}x{height}")
            
        frame_idx = 0
        saved_count = 0
        
        while True:
            ret, frame = cap.read()
            if not ret:
                break
                
            # Only save every Nth frame
            if frame_idx % frame_skip == 0:
                out_name = f"{video_file.stem}_frame_{frame_idx:06d}.jpg"
                out_file = output_path / out_name
                
                # CRITICAL: We write at 100% JPEG Quality to ensure absolutely NO downscaling 
                # and minimal compression artifacts. This preserves the exact pixel values
                # of the original video for high-fidelity YOLO training.
                cv2.imwrite(str(out_file), frame, [int(cv2.IMWRITE_JPEG_QUALITY), 100])
                saved_count += 1
                
            frame_idx += 1
            
        cap.release()
        print(f"   ✅ Extracted {saved_count} raw high-resolution frames.")
        total_extracted += saved_count
        
    print(f"\n🎉 Done! Total frames extracted: {total_extracted} into '{output_dir}'")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Extract raw, high-resolution frames from videos for YOLO training.")
    parser.add_argument("--input", default="videos", help="Input directory containing videos (default: videos/)")
    parser.add_argument("--output", default="data_2", help="Output directory for raw frames (default: data_2/)")
    parser.add_argument("--skip", type=int, default=10, help="Extract every Nth frame to avoid identical frames (default: 10)")
    
    args = parser.parse_args()
    
    extract_frames(args.input, args.output, args.skip)
