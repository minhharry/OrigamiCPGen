"""
Rotate a crease pattern graph by 90 degrees counter-clockwise.

Usage:
    python rotate_graph.py <input.json> <output.json>
    python rotate_graph.py <input_dir/> <output_dir/>   # bulk mode (recursive)

The rotation maps (x, y) -> (-y, x) for node coordinates.
Node IDs are remapped to maintain row-major ordering (top-left to bottom-right).
Edge types are swapped: Horizontal <-> Vertical, Diagonal\\ <-> Diagonal/.
"""

from copy import deepcopy
import json
import argparse
from pathlib import Path
import torch


def build_node_id_map(rows, cols):
    """
    Build a mapping from old node ID to new node ID after 90° CCW rotation.

    In a rows x cols grid, node at grid position (r, c) has ID = r * cols + c.
    A 90° CCW rotation maps grid (r, c) -> (cols - 1 - c, r).
    After rotation, the grid becomes cols x rows, so the new ID is:
        new_id = (cols - 1 - c) * rows + r
    """
    old_to_new = {}
    for r in range(rows):
        for c in range(cols):
            old_id = r * cols + c
            new_r = cols - 1 - c
            new_c = r
            new_id = new_r * rows + new_c  # new grid is cols x rows
            old_to_new[old_id] = new_id
    return old_to_new


def rotate_edge_type(edge_type):
    """Swap edge types for a 90° rotation."""
    mapping = {
        "Horizontal": "Vertical",
        "Vertical": "Horizontal",
        "Diagonal\\": "Diagonal/",
        "Diagonal/": "Diagonal\\",
    }
    return mapping.get(edge_type, edge_type)


def rotate_node_coords(x, y):
    """Rotate a point 90° CCW: (x, y) -> (-y, x)."""
    return [-y, x]


def rotate_graph(data):
    """Rotate the entire graph 90° counter-clockwise."""
    result = deepcopy(data)
    rows = data["metadata"]["rows"]
    cols = data["metadata"]["cols"]

    # Build the node ID remapping
    old_to_new = build_node_id_map(rows, cols)

    theta_val = {}
    for i in range(len(data["edges"])):
        u = data["edges"][i]["u"]
        v = data["edges"][i]["v"]

        theta_val[(min(u, v), max(u, v))] = data["edges"][i]["value"]

    for i in range(len(result["edges"])):
        u = result["edges"][i]["u"]
        v = result["edges"][i]["v"]
        u = old_to_new[u]
        v = old_to_new[v]
        result["edges"][i]["value"] = theta_val[(min(u, v), max(u, v))]

    return result


def get_target_theta_permutation(template):
    """
    Compute the permutation indices for target_theta for a 90-degree CCW rotation.
    Requires the template JSON to understand edge ordering used by _extract_data.
    
    Returns:
        torch.Tensor: Permutation indices.
    """
    # Replicate edge sorting and filtering logic from data._extract_data
    edges = deepcopy(template["edges"])
    edges.sort(key=lambda e: (e["u"], e["v"]))
    
    # Identify internal edges (those with 4 face attributes)
    internal_edges = []
    for edge in edges:
        p0, p1, p2, p3 = edge["attributes"][:4]
        if p0 is not None and p1 is not None and p2 is not None and p3 is not None:
            internal_edges.append(edge)
            
    # Map from edge endpoint tuple to its index in the target_theta vector
    edge_to_idx = { (min(e["u"], e["v"]), max(e["u"], e["v"])): i 
                   for i, e in enumerate(internal_edges) }
    
    # Get rotation mapping for nodes
    rows = template["metadata"]["rows"]
    cols = template["metadata"]["cols"]
    old_to_new = build_node_id_map(rows, cols)
    
    # Compute permutation: target_theta_new[i] = target_theta_old[idx_of_rotated_edge]
    permutation = []
    for i, edge in enumerate(internal_edges):
        u_rot = old_to_new[edge["u"]]
        v_rot = old_to_new[edge["v"]]
        rotated_edge_key = (min(u_rot, v_rot), max(u_rot, v_rot))
        
        if rotated_edge_key in edge_to_idx:
            permutation.append(edge_to_idx[rotated_edge_key])
        else:
            # Should not happen for standard symmetric grids
            permutation.append(i)
            
    return torch.tensor(permutation)


def rotate_graph_target_theta(target_theta, permutation):
    """
    Rotate target_theta values based on a precomputed permutation.
    Directly operates on tensors without requiring JSON.
    
    Args:
        target_theta (torch.Tensor): The target theta values. 
                                     Can be (N, 1), (N,), (B, N, 1), or (B, N).
        permutation (torch.Tensor): Precomputed permutation indices.
        
    Returns:
        torch.Tensor: Rotated target theta.
    """
    # Handle both single samples and batches using ellipsis
    if target_theta.shape[-1] == 1:
        return target_theta[..., permutation, :]
    else:
        return target_theta[..., permutation]


def rotate_file(src, dst, rotations):
    """Load, rotate, and save a single JSON file."""
    with open(src, "r") as f:
        data = json.load(f)
    for _ in range(rotations):
        data = rotate_graph(data)
    dst.parent.mkdir(parents=True, exist_ok=True)
    with open(dst, "w") as f:
        json.dump(data, f, indent=4)


def main():
    parser = argparse.ArgumentParser(
        description="Rotate a crease pattern graph by 90° counter-clockwise. "
                    "If both input and output are directories, all JSON files are "
                    "rotated recursively, preserving the directory structure."
    )
    parser.add_argument("input", help="Path to input JSON file or directory")
    parser.add_argument("output", help="Path to output JSON file or directory")
    parser.add_argument(
        "-n", "--times", type=int, default=1,
        help="Number of 90° rotations to apply (default: 1)"
    )
    args = parser.parse_args()

    input_path = Path(args.input)
    output_path = Path(args.output)
    rotations = args.times % 4  # 4 rotations = identity

    if input_path.is_dir():
        # Bulk mode: glob all JSON files recursively
        json_files = list(input_path.rglob("*.json"))
        if not json_files:
            print(f"No JSON files found in {input_path}")
            return
        output_path.mkdir(parents=True, exist_ok=True)
        for src in json_files:
            dst = output_path / src.relative_to(input_path)
            rotate_file(src, dst, rotations)
            print(f"  {src} -> {dst}")
        print(f"\nDone: rotated {len(json_files)} file(s) {args.times}x90°.")
    else:
        # Single file mode
        rotate_file(input_path, output_path, rotations)
        print(f"Rotated graph {args.times}x90° and saved to {output_path}")


if __name__ == "__main__":
    main()
