import json
import os
from rotate_graph import rotate_graph
import torch
import torch.nn.functional as F
import numpy as np

def get_data(json_file_path="test_fold/box_boat.json"):
    with open(json_file_path, "r") as f:
        data = json.load(f)

    points, lines, faces, target_theta = [], [], [], []
    for key, node in data["nodes"].items():
        points.append([node[0], node[1], 0.0])

    data["edges"] = sorted(data["edges"], key=lambda e: (e["u"], e["v"]))
    for line in data["edges"]:
        lines.append([line["u"], line["v"]])
        p0, p1, p2, p3 = line["attributes"][0], line["attributes"][1], line["attributes"][2], line["attributes"][3]
        if p0 is not None and p1 is not None and p2 is not None and p3 is not None:
            faces.append([p0, p1, p2, p3])
            target_theta.append([line["value"]])

    points = torch.tensor(points)
    lines = torch.tensor(lines)
    faces_indices = torch.tensor(faces)
    target_theta_gt = torch.tensor(target_theta)
    return points, lines, faces_indices, target_theta_gt

def _extract_data(data):
    points, lines, faces, target_theta = [], [], [], []
    data["nodes"] = dict(sorted(data["nodes"].items(), key=lambda item: int(item[0])))
    for key, node in data["nodes"].items():
        points.append([float(node[0]), float(node[1]), 0.0])

    data["edges"] = sorted(data["edges"], key=lambda e: (e["u"], e["v"]) if e["u"] < e["v"] else (e["v"], e["u"]))
    faces_unique = set()
    for line in data["edges"]:
        lines.append([line["u"], line["v"]])
        p0, p1, p2, p3 = line["attributes"][0], line["attributes"][1], line["attributes"][2], line["attributes"][3]
        if p0 is not None and p1 is not None and p2 is not None and p3 is not None:
            faces.append([p0, p1, p2, p3])
            target_theta.append([line["value"]])
            faces_unique.add(tuple(sorted([p0, p2, p3])))
            faces_unique.add(tuple(sorted([p1, p2, p3])))

    points = torch.tensor(points)
    lines = torch.tensor(lines)
    faces_indices = torch.tensor(faces)
    target_theta_gt = torch.tensor(target_theta)
    faces_indices_unique = torch.tensor(list(faces_unique))
    return points, lines, faces_indices, target_theta_gt, faces_indices_unique

def get_data_extended(json_file_path="test_fold/box_boat.json"):
    with open(json_file_path, "r") as f:
        data = json.load(f)
    return _extract_data(data)

def save_data_extended(json_file_path, target_theta, template_json_path="test_fold/template_9x9.json"):
    """
    Saves the target_theta (fold angles) into a JSON file based on a template.
    The resulting JSON is compatible with get_data_extended.
    """
    with open(template_json_path, "r") as f:
        data = json.load(f)
    
    # Sort edges the same way _extract_data does to ensure matching order
    data["edges"] = sorted(data["edges"], key=lambda e: (e["u"], e["v"]))
    
    # Identify edges that are creases (have 4 attributes)
    crease_edges = []
    for edge in data["edges"]:
        attr = edge.get("attributes", [])
        if len(attr) >= 4 and all(x is not None for x in attr[:4]):
            crease_edges.append(edge)
            
    # Convert target_theta to numpy if it's a tensor
    if hasattr(target_theta, 'detach'):
        target_theta = target_theta.detach().cpu().numpy()
    target_theta = np.array(target_theta).flatten()
    
    if len(crease_edges) != len(target_theta):
        raise ValueError(f"Number of creases in template ({len(crease_edges)}) does not match target_theta ({len(target_theta)})")
    
    # Update crease values
    for i, edge in enumerate(crease_edges):
        edge["value"] = float(target_theta[i])
        
    with open(json_file_path, "w") as f:
        json.dump(data, f, indent=4)
    print(f"Saved JSON to {json_file_path}")

def get_data_extended_rotations(json_file_path="test_fold/box_boat.json"):
    with open(json_file_path, "r") as f:
        data = json.load(f)
    x0 = _extract_data(data)
    data = rotate_graph(data)
    x1 = _extract_data(data)
    data = rotate_graph(data)
    x2 = _extract_data(data)
    data = rotate_graph(data)
    x3 = _extract_data(data)
    return x0, x1, x2, x3


# ---------------------------------------------------------------------------
# Point Cloud Generators
# ---------------------------------------------------------------------------

def generate_unit_sphere_pointcloud(num_points: int = 2048) -> torch.Tensor:
    """Generate a point cloud uniformly sampled on the surface of a unit sphere.

    Uses the standard method: sample from a 3D Gaussian and normalize each
    vector to unit length.

    Returns:
        Tensor of shape (num_points, 3) on the unit sphere.
    """
    points = torch.randn(num_points, 3)
    points = points / points.norm(dim=1, keepdim=True)
    return points


def generate_unit_cube_pointcloud(num_points: int = 2048) -> torch.Tensor:
    """Generate a point cloud uniformly sampled on the surface of a unit cube [-1, 1]^3.

    Points are distributed across the 6 faces proportionally to equal area.

    Returns:
        Tensor of shape (num_points, 3) on the cube surface.
    """
    points_per_face = num_points // 6
    remainder = num_points - points_per_face * 6
    faces_points = []

    for face_idx in range(6):
        n = points_per_face + (1 if face_idx < remainder else 0)
        # Random 2D coordinates in [-1, 1]
        uv = torch.rand(n, 2) * 2 - 1  # uniform in [-1, 1]

        axis = face_idx // 2   # 0=x, 1=y, 2=z
        sign = 1.0 if face_idx % 2 == 0 else -1.0

        coords = torch.zeros(n, 3)
        coords[:, axis] = sign
        # Fill the other two axes with uv
        other_axes = [a for a in range(3) if a != axis]
        coords[:, other_axes[0]] = uv[:, 0]
        coords[:, other_axes[1]] = uv[:, 1]

        faces_points.append(coords)

    points = torch.cat(faces_points, dim=0)
    return points


def simple_fps_numpy(x_np, num_points):
    """NumPy-accelerated Farthest Point Sampling."""
    N = x_np.shape[0]
    if N <= num_points:
        return np.arange(N)
    indices = np.zeros(num_points, dtype=np.int64)
    distance = np.ones(N, dtype=np.float32) * 1e10
    farthest = np.random.randint(0, N)
    
    for i in range(num_points):
        indices[i] = farthest
        centroid = x_np[farthest]
        dist = np.sum((x_np - centroid) ** 2, axis=-1)
        distance = np.minimum(distance, dist)
        farthest = np.argmax(distance)
        
    return indices


def generate_custom_obj_pointcloud(obj_path: str, num_points: int = 2048) -> torch.Tensor:
    """Load and sample a point cloud from a .obj or .off file using FPS and area-weighted sampling.

    Ensures uniform coverage even in low-poly (large triangle) regions by 
    triangulating the mesh and sampling from the surface area.
    """
    if not os.path.exists(obj_path):
        raise FileNotFoundError(f"Mesh file not found: {obj_path}")

    # 1. Manual Parse and Triangulate (to handle quads and avoid Open3D skips)
    verts = []
    faces = []
    
    ext = os.path.splitext(obj_path)[1].lower()
    
    try:
        if ext == '.obj':
            with open(obj_path, 'r') as f:
                for line in f:
                    if line.startswith('v '):
                        parts = line.split()
                        verts.append([float(parts[1]), float(parts[2]), float(parts[3])])
                    elif line.startswith('f '):
                        parts = line.split()[1:]
                        v_indices = []
                        for p in parts:
                            # Handle v/vt/vn format
                            v_indices.append(int(p.split('/')[0]) - 1)
                        # Triangulate fan
                        for i in range(1, len(v_indices) - 1):
                            faces.append([v_indices[0], v_indices[i], v_indices[i+1]])
        elif ext == '.off':
            with open(obj_path, 'r') as f:
                lines = [l.strip() for l in f.readlines() if l.strip() and not l.strip().startswith('#')]
            
            if not lines:
                raise ValueError("Empty OFF file")
                
            line_idx = 0
            if lines[0].startswith('OFF'):
                if len(lines[0]) > 3:
                    # Counts on the same line
                    counts = lines[0][3:].strip().split()
                    num_verts = int(counts[0])
                    num_faces = int(counts[1])
                    line_idx = 1
                else:
                    counts = lines[1].split()
                    num_verts = int(counts[0])
                    num_faces = int(counts[1])
                    line_idx = 2
            else:
                counts = lines[0].split()
                num_verts = int(counts[0])
                num_faces = int(counts[1])
                line_idx = 1
                
            # Read vertices
            for i in range(num_verts):
                verts.append([float(x) for x in lines[line_idx].split()[:3]])
                line_idx += 1
                
            # Read faces
            for i in range(num_faces):
                parts = [int(x) for x in lines[line_idx].split()]
                num_v = parts[0]
                v_indices = parts[1:1+num_v]
                # Triangulate fan
                for j in range(1, len(v_indices) - 1):
                    faces.append([v_indices[0], v_indices[j], v_indices[j+1]])
                line_idx += 1
        else:
            # Force fallback for other extensions
            raise ValueError(f"Unsupported manual parse for extension: {ext}")

    except Exception as e:
        print(f"  [Warning] Manual parse failed for {obj_path}, falling back to Open3D: {e}")
        import open3d as o3d
        mesh = o3d.io.read_triangle_mesh(obj_path)
        verts = np.asarray(mesh.vertices)
        faces = np.asarray(mesh.triangles)

    verts = np.array(verts)
    faces = np.array(faces)

    if len(faces) > 0:
        # 2. Area-weighted sampling
        # Sample more points than requested to provide a good pool for FPS
        num_pool = max(num_points * 4, 4096)
        
        v0 = verts[faces[:, 0]]
        v1 = verts[faces[:, 1]]
        v2 = verts[faces[:, 2]]
        
        # Cross product for area
        areas = 0.5 * np.linalg.norm(np.cross(v1 - v0, v2 - v0), axis=1)
        total_area = np.sum(areas)
        
        if total_area > 1e-9:
            probs = areas / total_area
            face_indices = np.random.choice(len(faces), size=num_pool, p=probs)
            
            # Barycentric sampling
            u = np.sqrt(np.random.rand(num_pool, 1))
            v = np.random.rand(num_pool, 1)
            
            p0 = verts[faces[face_indices, 0]]
            p1 = verts[faces[face_indices, 1]]
            p2 = verts[faces[face_indices, 2]]
            
            dense_points = (1 - u) * p0 + u * (1 - v) * p1 + u * v * p2
        else:
            dense_points = verts
    else:
        # Point cloud only or degenerate mesh
        dense_points = verts

    if len(dense_points) == 0:
        raise ValueError(f"No points/faces found in {obj_path}")

    # 3. Farthest Point Sampling for uniform distribution
    if len(dense_points) > num_points:
        fps_indices = simple_fps_numpy(dense_points, num_points)
        points = dense_points[fps_indices]
    else:
        points = dense_points

    return torch.from_numpy(points).float()


# ---------------------------------------------------------------------------
# Rotation Utilities
# ---------------------------------------------------------------------------

def euler_to_rotation_matrix(angles: torch.Tensor) -> torch.Tensor:
    """Convert Euler angles (roll, pitch, yaw) to a 3×3 rotation matrix.

    Args:
        angles: Tensor of shape (3,) — [roll (X), pitch (Y), yaw (Z)] in radians.

    Returns:
        Rotation matrix of shape (3, 3).
    """
    rx, ry, rz = angles[0], angles[1], angles[2]

    cos_x, sin_x = torch.cos(rx), torch.sin(rx)
    cos_y, sin_y = torch.cos(ry), torch.sin(ry)
    cos_z, sin_z = torch.cos(rz), torch.sin(rz)

    # Rz @ Ry @ Rx
    Rz = torch.stack([
        torch.stack([cos_z, -sin_z, torch.zeros_like(rz)]),
        torch.stack([sin_z,  cos_z, torch.zeros_like(rz)]),
        torch.stack([torch.zeros_like(rz), torch.zeros_like(rz), torch.ones_like(rz)]),
    ])  # (3, 3)

    Ry = torch.stack([
        torch.stack([ cos_y, torch.zeros_like(ry), sin_y]),
        torch.stack([torch.zeros_like(ry), torch.ones_like(ry), torch.zeros_like(ry)]),
        torch.stack([-sin_y, torch.zeros_like(ry), cos_y]),
    ])

    Rx = torch.stack([
        torch.stack([torch.ones_like(rx), torch.zeros_like(rx), torch.zeros_like(rx)]),
        torch.stack([torch.zeros_like(rx), cos_x, -sin_x]),
        torch.stack([torch.zeros_like(rx), sin_x,  cos_x]),
    ])

    R = Rz @ Ry @ Rx  # (3, 3)
    return R


def apply_rotation(pc: torch.Tensor, angles: torch.Tensor) -> torch.Tensor:
    """Rotate a point cloud by Euler angles.

    Args:
        pc:     (B, N, 3) point cloud.
        angles: (3,) Euler angles [rx, ry, rz] in radians.

    Returns:
        Rotated point cloud (B, N, 3).
    """
    R = euler_to_rotation_matrix(angles)  # (3, 3)
    return pc @ R.T  # (B, N, 3) @ (3, 3)


def create_sphere_pointcloud(center, radius, num_points=1000):
    """
    Creates a point cloud distributed on a sphere surface using Fibonacci lattice.
    
    Args:
        center: (x, y, z) tuple or tensor
        radius: float
        num_points: int, controls density (number of points)
        
    Returns:
        torch.Tensor: (num_points, 3) tensor of points
    """
    indices = torch.arange(0, num_points, dtype=torch.float32) + 0.5
    
    phi = torch.acos(1 - 2*indices/num_points)
    theta = torch.pi * (1 + 5**0.5) * indices
    
    x = radius * torch.cos(theta) * torch.sin(phi)
    y = radius * torch.sin(theta) * torch.sin(phi)
    z = radius * torch.cos(phi)
    
    points = torch.stack([x, y, z], dim=1)
    
    # Ensure center is a tensor
    if not isinstance(center, torch.Tensor):
        center = torch.tensor(center, dtype=torch.float32)
    
    points = points + center
    
    return points

if __name__ == "__main__":
    
    from visualization import visualize_point_cloud
    center_point = (0, 0, 0)
    sphere_radius = 2.0
    density_param = 100
    
    sphere_points = create_sphere_pointcloud(center_point, sphere_radius, density_param)
    print(sphere_points.shape)
    
    visualize_point_cloud(sphere_points, show=True)

    points, lines, faces, target_theta_gt, faces_indices_unique = get_data_extended()
    print(points.shape, lines.shape, faces.shape, target_theta_gt.shape, faces_indices_unique.shape)