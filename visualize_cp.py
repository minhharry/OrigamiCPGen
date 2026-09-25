import matplotlib.pyplot as plt
import json
import os
import glob
import numpy as np
from pathlib import Path
import torch

def get_color_for_value(value, min_val, mid_val, max_val):
    if value <= min_val:
        return "#FF0000"
    if value >= max_val:
        return "#0000FF"
        
    c_min = (255, 0, 0)
    c_mid = (128, 128, 128)
    c_max = (0, 0, 255)
    
    if value < mid_val:
        start = c_min
        end = c_mid
        ratio = (value - min_val) / (mid_val - min_val)
    else:
        start = c_mid
        end = c_max
        ratio = (value - mid_val) / (max_val - mid_val)
        
    r = int(start[0] + (end[0] - start[0]) * ratio)
    g = int(start[1] + (end[1] - start[1]) * ratio)
    b = int(start[2] + (end[2] - start[2]) * ratio)
    
    return f"#{r:02x}{g:02x}{b:02x}"

def plot_crease_pattern(data, output_path):
    """Core plotting logic extracted from visualize_json."""
    if "nodes" not in data or "edges" not in data:
        return False

    metadata = data.get("metadata", {})
    rows = metadata.get("rows", 9)
    cols = metadata.get("cols", 9)
    
    nodes = data.get("nodes", {})
    edges = data.get("edges", [])
    
    # Values for color mapping from mesheditor2.py
    preset_values = [-3.14,-3.14*3/4, -3.14/2, -3.14/4, 0.0, 3.14/4, 3.14/2, 3.14*3/4, 3.14]
    sorted_vals = sorted(preset_values)
    min_val = sorted_vals[0]
    max_val = sorted_vals[-1]
    mid_val = 0.0
    
    # Determine figure size based on rows/cols to keep it square-ish
    fig_size = max(rows, cols) * 1.2
    fig, ax = plt.subplots(figsize=(fig_size, fig_size))
    ax.set_aspect('equal')
    ax.axis('off')
    
    # Background color
    fig.patch.set_facecolor('white')
    
    # Draw Edges
    for edge in edges:
        u_id = str(edge["u"])
        v_id = str(edge["v"])
        val = edge.get("value", 0.0)
        
        if u_id in nodes and v_id in nodes:
            p1 = nodes[u_id]
            p2 = nodes[v_id]
            x1, y1 = p1[0], p1[1]
            x2, y2 = p2[0], p2[1]
            
            color = get_color_for_value(val, min_val, mid_val, max_val)
            ax.plot([x1, x2], [y1, y2], color=color, linewidth=2.5, zorder=1)
            
            # Label
            mid_x = (x1 + x2) / 2
            mid_y = (y1 + y2) / 2
            
            # Rotate diagonal text slightly if needed? No, let's keep it simple first
            txt = ax.text(mid_x, mid_y, f"{val:.2f}", fontsize=9, fontweight='bold', 
                    ha='center', va='center', zorder=3)
            txt.set_bbox(dict(facecolor='white', alpha=0.9, edgecolor='none', pad=1))

    # Draw Nodes
    node_radius = 0.18
    for node_id, pos in nodes.items():
        x, y = pos[0], pos[1]
        circle = plt.Circle((x, y), node_radius, color='#4a90e2', zorder=2, ec='black', lw=0.5)
        ax.add_patch(circle)
        ax.text(x, y, node_id, color='white', fontsize=8, fontweight='bold', 
                ha='center', va='center', zorder=4)

    # Set limits based on nodes
    all_x = [p[0] for p in nodes.values()]
    all_y = [p[1] for p in nodes.values()]
    ax.set_xlim(min(all_x) - 0.5, max(all_x) + 0.5)
    ax.set_ylim(min(all_y) - 0.5, max(all_y) + 0.5)
    
    plt.savefig(output_path, dpi=120, bbox_inches='tight', pad_inches=0.2)
    plt.close(fig)
    return True

def visualize_json(json_path, skip_existing=True):
    output_path = json_path.replace(".json", "_cp.png")
    if skip_existing and os.path.exists(output_path):
        # print(f"Skipping {json_path}: Image already exists.")
        return "skipped"

    try:
        with open(json_path, 'r') as f:
            data = json.load(f)
        
        if plot_crease_pattern(data, output_path):
            return "success"
        return "failed"
    except Exception as e:
        print(f"Error processing {json_path}: {e}")
        return "failed"

def visualize_pt(pt_path, template_path="test_fold/template_9x9.json", skip_existing=True):
    output_path = pt_path.replace(".pt", "_cp.png")
    if skip_existing and os.path.exists(output_path):
        return "skipped"

    try:
        # Load PT
        checkpoint = torch.load(pt_path, map_location='cpu')
        target_theta = checkpoint.get('optimized_thetas')
        if target_theta is None:
            # Fallback for other potential keys
            target_theta = checkpoint.get('target_theta_gt')
        
        if target_theta is None:
            print(f"Skipping {pt_path}: No thetas found.")
            return "failed"

        # Load Template
        with open(template_path, "r") as f:
            data = json.load(f)
        
        # Mapping logic from data.py save_data_extended
        data["edges"] = sorted(data["edges"], key=lambda e: (e["u"], e["v"]))
        crease_edges = []
        for edge in data["edges"]:
            attr = edge.get("attributes", [])
            if len(attr) >= 4 and all(x is not None for x in attr[:4]):
                crease_edges.append(edge)
                
        target_theta = target_theta.detach().cpu().numpy().flatten()
        
        if len(crease_edges) != len(target_theta):
            print(f"Error in {pt_path}: Template mismatch. Template has {len(crease_edges)} creases, data has {len(target_theta)}.")
            return "failed"
        
        for i, edge in enumerate(crease_edges):
            edge["value"] = float(target_theta[i])

        if plot_crease_pattern(data, output_path):
            return "success"
        return "failed"
    except Exception as e:
        print(f"Error processing {pt_path}: {e}")
        return "failed"

def main():
    skip_existing = True
    
    # 1. Process inference_output (JSON)
    root_dir = "inference_output"
    if os.path.exists(root_dir):
        print(f"Scanning {root_dir} for JSON files...")
        json_files = glob.glob(os.path.join(root_dir, "**", "*.json"), recursive=True)
        count = 0
        skipped = 0
        for jf in json_files:
            res = visualize_json(jf, skip_existing=skip_existing)
            if res == "success":
                print(f"Generated: {jf.replace('.json', '_cp.png')}")
                count += 1
            elif res == "skipped":
                skipped += 1
        print(f"Inference output: {count} generated, {skipped} skipped.")
    else:
        print(f"Directory {root_dir} not found, skipping.")

    # 2. Process optimization_results (PT)
    opt_dir = "optimization_results"
    if os.path.exists(opt_dir):
        print(f"\nScanning {opt_dir} for PT files...")
        pt_files = glob.glob(os.path.join(opt_dir, "**", "*.pt"), recursive=True)
        count = 0
        skipped = 0
        for pf in pt_files:
            res = visualize_pt(pf, skip_existing=skip_existing)
            if res == "success":
                print(f"Generated: {pf.replace('.pt', '_cp.png')}")
                count += 1
            elif res == "skipped":
                skipped += 1
        print(f"Optimization results: {count} generated, {skipped} skipped.")
    else:
        print(f"Directory {opt_dir} not found, skipping.")

    print(f"\nDone!")

if __name__ == "__main__":
    main()
