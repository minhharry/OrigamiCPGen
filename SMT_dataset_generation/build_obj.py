from solver import get_3d_point_mesh
import numpy as np
import os
import random

def build_off(folder_path):
    """
    Finds all .json files in folder_path recursively and converts them to .off files.
    For each directory (group), only processes 2 random .json files.
    """
    # Ensure progress info
    print(f"Searching for JSON files in: {folder_path}")
    
    count = 0
    # Walk through each directory
    for root, _, files in os.walk(folder_path):
        # Identify all JSON files in this specific directory (this "group")
        json_files = [f for f in files if f.endswith(".json")]
        
        if not json_files:
            continue
            
        # Select up to 2 random files from this group
        selected_files = random.sample(json_files, min(len(json_files), 2))
        
        for file in selected_files:
            input_file = os.path.join(root, file)
            
            # Construct output path while maintaining directory structure
            # We'll place everything under 'output_obj'
            rel_path = os.path.relpath(input_file, os.path.dirname(folder_path) if os.path.dirname(folder_path) else ".")
            output_path = os.path.join("output_obj", rel_path.replace(".json", ".off"))
            
            try:
                vertices, faces = get_3d_point_mesh(input_file,1000)

                if hasattr(vertices, "cpu"):
                    vertices = vertices.cpu().numpy()
                if hasattr(faces, "cpu"):
                    faces = faces.cpu().numpy()

                vertices = np.asarray(vertices, dtype=np.float64).reshape(-1, 3)
                faces = np.asarray(faces, dtype=np.int64).reshape(-1, 3)

                os.makedirs(os.path.dirname(output_path), exist_ok=True)

                with open(output_path, "w") as f:
                    f.write("OFF\n")
                    f.write(f"{len(vertices)} {len(faces)} 0\n")

                    for v in vertices:
                        f.write(f"{v[0]} {v[1]} {v[2]}\n")

                    for face in faces:
                        f.write(f"3 {face[0]} {face[1]} {face[2]}\n")

                print(f"[{count+1}] Saved: {output_path}")
                count += 1
            except Exception as e:
                print(f"Error processing {input_file}: {e}")

    print(f"Finished processing {count} files.")


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Recursively build OFF files from JSON files in a folder")
    parser.add_argument("--folder", default="output_9x9", help="Root folder to search for JSON files")
    args = parser.parse_args()

    build_off(args.folder)