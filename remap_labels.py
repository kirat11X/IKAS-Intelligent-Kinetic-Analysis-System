import os
from pathlib import Path

# The base path where all your datasets live
base_path = Path("./data")

# Find all .txt files inside any folder named 'labels'
label_files = base_path.rglob("labels/*.txt")

count = 0
for file_path in label_files:
    with open(file_path, 'r') as file:
        lines = file.readlines()
    
    new_lines = []
    for line in lines:
        parts = line.strip().split()
        if len(parts) > 0:
            # Force the first item (the class ID) to be '0'
            parts[0] = '0'
            new_lines.append(" ".join(parts) + "\n")
            
    # Overwrite the file with the corrected labels
    with open(file_path, 'w') as file:
        file.writelines(new_lines)
    count += 1

print(f"Successfully remapped class IDs to 0 for {count} label files!")