import json
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from ptu.ptu import Point, Edge

def get_edge_value_by_u_v(edges, u, v):
    for edge in edges:
        if edge["u"] == u and edge["v"] == v:
            return edge["value"]
        elif edge["u"] == v and edge["v"] == u:
            return edge["value"]
    return None

def add_all_connection(points, node_connections, edges):
    for point in points:
        point_connections = node_connections.get(str(point.point_idx), {})
        point.point_root = [points[i] for i in point_connections.get("in_edges", [])]
        point.in_diheral_angles = [get_edge_value_by_u_v(edges, point.point_idx, i) for i in point_connections.get("in_edges", [])]
        point.children = [points[i] for i in point_connections.get("out_edges", [])]
        point.out_diheral_angles = [get_edge_value_by_u_v(edges, point.point_idx, i) for i in point_connections.get("out_edges", [])]

def load_from_json(filepath)->tuple[list[Point], list[Edge], int, int, list[Point]]:
    with open(filepath, 'r', encoding='utf-8') as f:
        data = json.load(f)
    
    metadata = data.get("metadata", {})
    rows = metadata.get("rows", 0)
    cols = metadata.get("cols", 0)
    boundary_nodes_idx = data.get("boundary_nodes", [])
    border_points_idx = data.get("border_points", [])
    node_connections = data.get("node_connections", {})
    nodes_data = data.get("nodes", {})
    points = []
    for i in range(len(nodes_data)):
        coords = nodes_data[str(i)]
        is_border = i in border_points_idx
        points.append(Point(coords[0], coords[1], 0, point_idx=i, is_border=is_border))

    edges_data = data.get("edges", [])
    edges = []
    for edge_data in edges_data:
        edge = Edge(
            u=points[edge_data["u"]],
            v=points[edge_data["v"]],
            value=edge_data["value"],
            attributes=edge_data["attributes"],
            edge_type=edge_data["edge_type"]
        )
        edges.append(edge)
    add_all_connection(points, node_connections, edges_data)
    boundary_nodes = [points[i] for i in boundary_nodes_idx]
    return points, edges, rows, cols, boundary_nodes

from utils.rotate_map import rotate_graph

def _compute_hash(active_edges):
    """Compute hash value from a list of (u_idx, v_idx, value) tuples."""
    sorted_edges = sorted(active_edges)
    value = 0
    for k, (u, v, val) in enumerate(sorted_edges):
        value += (k + 1) * (u * 100 + v) * val
    return round(value, 4)

def _get_active_edges_from_json(data):
    """Extract active edges from a JSON dict as (min_idx, max_idx, rounded_value) tuples."""
    active = []
    for edge in data["edges"]:
        val = edge["value"]
        if val == -999 or val == 0:
            continue
        u_idx = min(edge["u"], edge["v"])
        v_idx = max(edge["u"], edge["v"])
        active.append((u_idx, v_idx, round(val, 4)))
    return active

def get_map_value_from_file(file_path: str):
    with open(file_path, 'r', encoding='utf-8') as f:
        data = json.load(f)
    
    # Compute hash for original + all rotations (90°, 180°, 270°)
    hashes = [_compute_hash(_get_active_edges_from_json(data))]
    
    rotated = data
    for _ in range(3):  # 90°, 180°, 270°
        rotated = rotate_graph(rotated)
        hashes.append(_compute_hash(_get_active_edges_from_json(rotated)))
    
    return min(hashes)

def init_map(rows, cols):
    points = [Point(x - cols/2, y - rows/2, 0) for y in range(rows) for x in range(cols)]
    edges = []
    return points, edges, rows, cols


if __name__ == "__main__":
    points, edges, rows, cols, boundary_nodes = load_from_json("output_9x9/output_sym_Y/2_5.json")
    print(points)
    print(edges)
    print(rows)
    print(cols)