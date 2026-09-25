import os
import json
import torch
from tqdm import tqdm
from pathlib import Path

def compress_output_folders(output_dirs, template_path, output_file, max_samples=None):
    print(f"Loading template from {template_path}...")
    with open(template_path, 'r') as f:
        template = json.load(f)
    
    num_edges = len(template['edges'])
    print(f"Template has {num_edges} edges.")

    # Collect all JSON files from all specified directories
    json_files = []
    print(f"Scanning directories: {', '.join([str(d) for d in output_dirs])}...")
    
    for output_dir in output_dirs:
        if not output_dir.exists():
            print(f"Warning: Directory {output_dir} not found. Skipping.")
            continue
            
        print(f"  Scanning {output_dir}...")
        for root, dirs, files in os.walk(output_dir):
            for file in files:
                if file.endswith('.json'):
                    json_files.append(Path(root) / file)
                    if max_samples and len(json_files) >= max_samples:
                        break
            if max_samples and len(json_files) >= max_samples:
                break
        if max_samples and len(json_files) >= max_samples:
            break
    
    num_samples = len(json_files)
    print(f"Found {num_samples} JSON files.")

    # Pre-allocate tensor for values
    all_values = torch.zeros((num_samples, num_edges), dtype=torch.float32)
    sample_info = []

    print("Compressing files...")
    for i, file_path in enumerate(tqdm(json_files)):
        with open(file_path, 'r') as f:
            data = json.load(f)
        
        # Extract values in order
        values = [edge['value'] for edge in data['edges']]
        
        if len(values) != num_edges:
            print(f"Warning: {file_path} has {len(values)} edges, expected {num_edges}. Skipping.")
            continue
            
        all_values[i] = torch.tensor(values, dtype=torch.float32)
        
        # Store metadata
        # We find which output directory this file belongs to
        parent_output = None
        for d in output_dirs:
            if d.name in file_path.parts:
                parent_output = d.name
                break
        
        # Store metadata (source, group, filename)
        sample_info.append({
            "rel_path": str(file_path), # Store full path for verification simplicity
            "source": parent_output,
            "group": file_path.parent.name,
            "filename": file_path.name
        })

    # Save to disk
    result = {
        "edge_values": all_values,
        "sample_info": sample_info,
        "template_file": str(template_path)
    }
    
    print(f"Saving compressed data to {output_file}...")
    torch.save(result, output_file)
    print("Done!")

if __name__ == "__main__":
    # List of all output folders to process
    output_folders = [Path(f"output{i}" if i > 1 else "output") for i in range(1, 8)]
    template = Path("template_9x9.json")
    target_file = "compressed_output.pth"
    
    if not template.exists():
        print(f"Error: {template} not found.")
    else:
        # Pass None to max_samples for full compression
        compress_output_folders(output_folders, template, target_file, max_samples=None)
