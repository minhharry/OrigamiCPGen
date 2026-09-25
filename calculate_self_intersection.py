import argparse
import csv
import json
import math
import os
import random
import time
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import open3d as o3d
import torch
from tqdm import tqdm

from data import get_data_extended
from solver import OrigamiObjectMatrix
from visualization import visualize_simulation


class LoadedDatasetData:
    """Container for loaded point clouds, thetas, and provenance metadata."""

    def __init__(
        self,
        points_gt_list: List[torch.Tensor],
        target_theta_list: List[torch.Tensor],
        json_files: Optional[List[str]] = None,
        cache_origins: Optional[List[str]] = None,
        dataset_type: str = "datasetsmt",
    ):
        self.points_gt_list = points_gt_list
        self.target_theta_list = target_theta_list
        self.json_files = json_files
        self.cache_origins = cache_origins if cache_origins is not None else []
        self.dataset_type = dataset_type

    def __len__(self) -> int:
        return len(self.points_gt_list)


def load_config(config_path: str) -> Dict[str, Any]:
    """Loads configuration dictionary from a JSON file."""
    if not os.path.exists(config_path):
        raise FileNotFoundError(f"Configuration file not found: {config_path}")
    with open(config_path, "r", encoding="utf-8") as f:
        return json.load(f)


def calculate_distribution_stats(values: np.ndarray) -> Dict[str, float]:
    """Computes summary statistics for a 1D array of numerical values."""
    if len(values) == 0:
        return {
            "count": 0,
            "mean": 0.0,
            "std": 0.0,
            "min": 0.0,
            "q25": 0.0,
            "median": 0.0,
            "q75": 0.0,
            "q90": 0.0,
            "q95": 0.0,
            "q99": 0.0,
            "max": 0.0,
        }

    return {
        "count": int(len(values)),
        "mean": float(np.mean(values)),
        "std": float(np.std(values)),
        "min": float(np.min(values)),
        "q25": float(np.percentile(values, 25)),
        "median": float(np.median(values)),
        "q75": float(np.percentile(values, 75)),
        "q90": float(np.percentile(values, 90)),
        "q95": float(np.percentile(values, 95)),
        "q99": float(np.percentile(values, 99)),
        "max": float(np.max(values)),
    }


def load_dataset_cache(
    cache_path: Optional[str] = None,
    cache_folder: Optional[str] = None,
    cache_filename_prefix: Optional[str] = None,
    dataset_type: Optional[str] = None,
    max_samples: Optional[int] = None,
) -> LoadedDatasetData:
    """
    Loads dataset cache supporting both:
    - Dataset 4: multiple sim_cache_*.pt files with pair of (points_gt, target_theta)
    - Dataset 3: single PhysicEngineDatasetCache.pt with points_gt, target_theta, json_files
    """
    points_gt_list: List[torch.Tensor] = []
    target_theta_list: List[torch.Tensor] = []
    json_files: Optional[List[str]] = None
    cache_origins: List[str] = []
    detected_type = dataset_type or "datasetsmt"

    # Multi-file directory loading (Dataset 4 or folder mode)
    if cache_folder and os.path.exists(cache_folder):
        prefix = cache_filename_prefix or "sim_cache_"
        all_entries = os.listdir(cache_folder)
        cache_files = sorted([f for f in all_entries if f.startswith(prefix) and f.endswith(".pt")])

        if not cache_files:
            # Check if cache_folder itself contains any .pt files
            cache_files = sorted([f for f in all_entries if f.endswith(".pt")])

        if not cache_files:
            raise FileNotFoundError(f"No cache files found in {cache_folder} with prefix '{prefix}'")

        print(f"Found {len(cache_files)} cache files in {cache_folder}. Loading cache chunks...")
        for cache_file in tqdm(cache_files, desc="Loading Cache Files"):
            full_path = os.path.join(cache_folder, cache_file)
            cache_chunk = torch.load(full_path, map_location="cpu")

            chunk_pts = cache_chunk.get("points_gt_list", [])
            chunk_thetas = cache_chunk.get("target_theta_list", [])
            chunk_json = cache_chunk.get("json_files", None)

            if chunk_json is not None:
                if json_files is None:
                    json_files = []
                json_files.extend(chunk_json)
                detected_type = "datasetptu"

            points_gt_list.extend(chunk_pts)
            target_theta_list.extend(chunk_thetas)
            cache_origins.extend([cache_file] * len(chunk_pts))

            if max_samples is not None and len(points_gt_list) >= max_samples:
                print(f"Reached sample limit ({max_samples}). Stopped loading additional files.")
                break

    # Single cache file loading (Dataset 3 or single .pt file)
    elif cache_path and os.path.exists(cache_path):
        print(f"Loading single cache file from: {cache_path}")
        cache = torch.load(cache_path, map_location="cpu")
        points_gt_list = cache.get("points_gt_list", [])
        target_theta_list = cache.get("target_theta_list", [])
        json_files = cache.get("json_files", None)
        base_name = os.path.basename(cache_path)
        cache_origins = [base_name] * len(points_gt_list)
        detected_type = "datasetptu" if json_files is not None else "datasetsmt"
    else:
        raise ValueError(
            f"Invalid cache specification. Provide existing cache_folder ('{cache_folder}') or cache_path ('{cache_path}')."
        )

    print(f"Loaded {len(points_gt_list)} total samples (Points & Thetas) [Dataset Type: {detected_type}].")
    return LoadedDatasetData(
        points_gt_list=points_gt_list,
        target_theta_list=target_theta_list,
        json_files=json_files,
        cache_origins=cache_origins,
        dataset_type=detected_type,
    )


def evaluate_single_sample_mesh(
    points_3d: torch.Tensor,
    faces_indices_unique: torch.Tensor,
) -> Tuple[bool, int, np.ndarray]:
    """
    Evaluates self-intersection for a single 3D mesh.
    Returns:
        (is_self_intersecting, num_intersecting_pairs, intersecting_pairs_array)
    """
    pts_np = points_3d.numpy().astype(np.float64)
    faces_np = faces_indices_unique.cpu().numpy().astype(np.int32)

    mesh = o3d.geometry.TriangleMesh()
    mesh.vertices = o3d.utility.Vector3dVector(pts_np)
    mesh.triangles = o3d.utility.Vector3iVector(faces_np)

    intersecting_pairs = mesh.get_self_intersecting_triangles()
    pairs_array = np.asarray(intersecting_pairs)
    num_pairs = len(pairs_array)
    return num_pairs > 0, num_pairs, pairs_array


def run_single_sample_inspection(
    template_path: str,
    cache_path: Optional[str] = None,
    cache_folder: Optional[str] = None,
    cache_filename_prefix: Optional[str] = None,
    dataset_type: Optional[str] = None,
    sample_idx: Optional[int] = None,
    max_samples: Optional[int] = None,
    block_size: int = 16,
    num_rotations: int = 4,
    percents: Optional[List[float]] = None,
    visualize: bool = True,
    vis_steps: int = 5000,
    vis_save_path: Optional[str] = None,
    vis_show: bool = True,
    seed: Optional[int] = None,
) -> Dict[str, Any]:
    """
    Inspects 1 sample (random or chosen by index), calculates self-intersections,
    prints details, and visualizes the folding simulation using Plotly.
    """
    if percents is None:
        percents = [-1.0, -0.5, 0.5, 1.0]

    num_scales = len(percents)

    if seed is not None:
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)

    print(f"Loading template topology from: {template_path}")
    base_points, lines, faces, _, faces_indices_unique = get_data_extended(template_path)

    effective_max = (sample_idx + 1) if (sample_idx is not None and sample_idx >= 0) else max_samples

    dataset_data = load_dataset_cache(
        cache_path=cache_path,
        cache_folder=cache_folder,
        cache_filename_prefix=cache_filename_prefix,
        dataset_type=dataset_type,
        max_samples=effective_max,
    )

    total_samples = len(dataset_data)
    if total_samples == 0:
        raise ValueError("No samples loaded from dataset cache.")

    # Determine sample index
    if sample_idx is None or sample_idx < 0:
        sample_idx = random.randint(0, total_samples - 1)
    else:
        sample_idx = min(sample_idx, total_samples - 1)

    pts_3d = dataset_data.points_gt_list[sample_idx]
    target_theta = dataset_data.target_theta_list[sample_idx]
    cache_origin = dataset_data.cache_origins[sample_idx] if dataset_data.cache_origins else "N/A"

    theta_np = target_theta.cpu().numpy()
    non_zero_creases = int(np.count_nonzero(np.abs(theta_np) > 1e-4))
    max_abs_theta_rad = float(np.max(np.abs(theta_np))) if len(theta_np) > 0 else 0.0
    max_abs_theta_deg = math.degrees(max_abs_theta_rad)
    mean_abs_theta_rad = float(np.mean(np.abs(theta_np))) if len(theta_np) > 0 else 0.0
    mean_abs_theta_deg = math.degrees(mean_abs_theta_rad)

    # Compute Dataset 3 specific metadata if available
    json_file_name = "N/A"
    rot_idx = 0
    scale_val = 0.0
    if dataset_data.json_files:
        rot_idx = (sample_idx % block_size) // num_scales
        scale_idx = (sample_idx % block_size) % num_scales
        scale_val = percents[scale_idx] if scale_idx < len(percents) else 0.0
        json_file_idx = sample_idx // block_size
        json_file_name = (
            dataset_data.json_files[json_file_idx] if json_file_idx < len(dataset_data.json_files) else "N/A"
        )

    # Evaluate self-intersection
    is_intersecting, num_pairs, pairs_array = evaluate_single_sample_mesh(pts_3d, faces_indices_unique)

    print("\n" + "=" * 70)
    print("SINGLE SAMPLE EVALUATION REPORT")
    print("=" * 70)
    print(f"Sample Index:                 {sample_idx} / {total_samples - 1}")
    print(f"Dataset Format:               {dataset_data.dataset_type.upper()}")
    print(f"Cache Origin File:            {cache_origin}")
    if dataset_data.json_files:
        print(f"Source JSON File:             {json_file_name}")
        print(f"Rotation:                     Index {rot_idx} ({rot_idx * 90} deg)")
        print(f"Fold Scale Percentage:        {scale_val:+.2f}")
    print(f"Active Creases (non-zero):    {non_zero_creases} / {len(theta_np)}")
    print(f"Max Absolute Fold Angle:      {max_abs_theta_deg:.2f} deg ({max_abs_theta_rad:.4f} rad)")
    print(f"Mean Absolute Fold Angle:     {mean_abs_theta_deg:.2f} deg ({mean_abs_theta_rad:.4f} rad)")
    print(f"Self-Intersecting:            {'YES' if is_intersecting else 'NO'}")
    print(f"Intersecting Triangle Pairs:  {num_pairs}")
    if num_pairs > 0:
        print(f"Sample Triangle Pairs (up to 10): {pairs_array[:10].tolist()}")
    print("=" * 70 + "\n")

    if visualize:
        print(f"Starting simulation visualization with visualize_simulation (steps={vis_steps})...")
        if target_theta.ndim == 1:
            th = target_theta.unsqueeze(0).unsqueeze(-1)
        elif target_theta.ndim == 2:
            th = target_theta.unsqueeze(0)
        else:
            th = target_theta

        ori = OrigamiObjectMatrix(
            points=base_points.clone().unsqueeze(0),
            lines=lines,
            faces=faces,
            target_theta=th,
            fold_percent=1.0,
        )

        if vis_save_path:
            os.makedirs(os.path.dirname(os.path.abspath(vis_save_path)), exist_ok=True)

        visualize_simulation(
            ori=ori,
            num_steps=vis_steps,
            run_all_steps=False,
            save_path=vis_save_path,
            show=vis_show,
            show_axes=True,
        )
        if vis_save_path:
            print(f"Saved interactive simulation visualization to: {vis_save_path}")

    return {
        "sample_idx": sample_idx,
        "dataset_type": dataset_data.dataset_type,
        "cache_origin": cache_origin,
        "json_file": json_file_name,
        "rotation_idx": rot_idx,
        "rotation_deg": rot_idx * 90,
        "scale_percent": scale_val,
        "active_creases": non_zero_creases,
        "max_abs_theta_deg": max_abs_theta_deg,
        "mean_abs_theta_deg": mean_abs_theta_deg,
        "is_self_intersecting": is_intersecting,
        "num_intersecting_pairs": num_pairs,
        "intersecting_pairs": pairs_array.tolist() if num_pairs > 0 else [],
    }


def run_self_intersection_analysis(
    template_path: str,
    output_dir: str,
    cache_path: Optional[str] = None,
    cache_folder: Optional[str] = None,
    cache_filename_prefix: Optional[str] = None,
    dataset_type: Optional[str] = None,
    output_json_name: str = "self_intersection_statistics.json",
    output_csv_name: str = "self_intersection_details.csv",
    save_csv: bool = True,
    max_samples: Optional[int] = None,
    block_size: int = 16,
    num_rotations: int = 4,
    percents: Optional[List[float]] = None,
) -> Dict[str, Any]:
    """
    Analyzes 3D folded vertices in dataset cache for self-intersections using Open3D mesh geometry.
    Generates statistics broken down by angle intensity, active creases, and rotation/scale if applicable.
    """
    if percents is None:
        percents = [-1.0, -0.5, 0.5, 1.0]

    num_scales = len(percents)

    if not os.path.exists(template_path):
        raise FileNotFoundError(f"Template JSON file not found: {template_path}")

    os.makedirs(output_dir, exist_ok=True)

    print(f"Loading template topology from: {template_path}")
    _, _, _, _, faces_indices_unique = get_data_extended(template_path)
    faces_np = faces_indices_unique.cpu().numpy().astype(np.int32)
    num_triangles = len(faces_np)

    print(f"Mesh topology: {num_triangles} triangular faces per mesh.")

    dataset_data = load_dataset_cache(
        cache_path=cache_path,
        cache_folder=cache_folder,
        cache_filename_prefix=cache_filename_prefix,
        dataset_type=dataset_type,
        max_samples=max_samples,
    )

    total_available = len(dataset_data)
    total_to_process = total_available if max_samples is None else min(max_samples, total_available)
    print(f"Found {total_available} total samples. Processing {total_to_process} samples.")

    # Prepare reusable Open3D mesh
    mesh = o3d.geometry.TriangleMesh()
    mesh.triangles = o3d.utility.Vector3iVector(faces_np)

    records = []
    intersect_counts = np.zeros(total_to_process, dtype=np.int32)
    has_intersection_flags = np.zeros(total_to_process, dtype=bool)
    max_thetas_deg = np.zeros(total_to_process, dtype=np.float32)
    mean_thetas_deg = np.zeros(total_to_process, dtype=np.float32)
    active_crease_counts = np.zeros(total_to_process, dtype=np.int32)

    has_datasetptu_meta = dataset_data.json_files is not None
    rotation_indices = np.zeros(total_to_process, dtype=np.int32)
    scale_values = np.zeros(total_to_process, dtype=np.float32)

    start_time = time.time()

    for idx in tqdm(range(total_to_process), desc="Evaluating Self-Intersections"):
        pts = dataset_data.points_gt_list[idx].numpy().astype(np.float64)
        mesh.vertices = o3d.utility.Vector3dVector(pts)

        intersecting_pairs = mesh.get_self_intersecting_triangles()
        num_pairs = len(intersecting_pairs)
        is_self_intersecting = num_pairs > 0

        intersect_counts[idx] = num_pairs
        has_intersection_flags[idx] = is_self_intersecting

        target_th = dataset_data.target_theta_list[idx].cpu().numpy()
        active_cnt = int(np.count_nonzero(np.abs(target_th) > 1e-4))
        max_th_rad = float(np.max(np.abs(target_th))) if len(target_th) > 0 else 0.0
        mean_th_rad = float(np.mean(np.abs(target_th))) if len(target_th) > 0 else 0.0
        max_th_deg = math.degrees(max_th_rad)
        mean_th_deg = math.degrees(mean_th_rad)

        active_crease_counts[idx] = active_cnt
        max_thetas_deg[idx] = max_th_deg
        mean_thetas_deg[idx] = mean_th_deg

        cache_origin = dataset_data.cache_origins[idx] if dataset_data.cache_origins else ""

        record = {
            "sample_idx": idx,
            "cache_file": cache_origin,
            "is_self_intersecting": is_self_intersecting,
            "num_intersecting_pairs": num_pairs,
            "active_creases": active_cnt,
            "max_abs_theta_deg": round(max_th_deg, 2),
            "mean_abs_theta_deg": round(mean_th_deg, 2),
        }

        if has_datasetptu_meta:
            rot_idx = (idx % block_size) // num_scales
            scale_idx = (idx % block_size) % num_scales
            scale_val = percents[scale_idx] if scale_idx < len(percents) else 0.0
            json_file_idx = idx // block_size
            json_file_name = (
                dataset_data.json_files[json_file_idx] if json_file_idx < len(dataset_data.json_files) else ""
            )

            rotation_indices[idx] = rot_idx
            scale_values[idx] = scale_val

            record["json_file"] = json_file_name
            record["rotation_index"] = rot_idx
            record["rotation_deg"] = rot_idx * 90
            record["scale_percent"] = scale_val

        if save_csv:
            records.append(record)

    elapsed_time = time.time() - start_time
    fps = total_to_process / elapsed_time if elapsed_time > 0 else 0.0

    # Aggregate global statistics
    total_intersecting = int(np.sum(has_intersection_flags))
    total_clean = total_to_process - total_intersecting
    intersection_rate = (total_intersecting / total_to_process) * 100.0 if total_to_process > 0 else 0.0
    clean_rate = (total_clean / total_to_process) * 100.0 if total_to_process > 0 else 0.0

    global_pair_stats = calculate_distribution_stats(intersect_counts)
    intersecting_only_pair_stats = calculate_distribution_stats(intersect_counts[has_intersection_flags])

    # Breakdown by max angle magnitude category
    angle_brackets = [
        ("0-45_deg", (max_thetas_deg >= 0) & (max_thetas_deg <= 45.01)),
        ("45-90_deg", (max_thetas_deg > 45.01) & (max_thetas_deg <= 90.01)),
        ("90-135_deg", (max_thetas_deg > 90.01) & (max_thetas_deg <= 135.01)),
        ("135-180_deg", (max_thetas_deg > 135.01)),
    ]
    angle_breakdown = {}
    for bracket_name, mask in angle_brackets:
        sub_flags = has_intersection_flags[mask]
        sub_counts = intersect_counts[mask]
        sub_total = len(sub_flags)
        sub_intersect = int(np.sum(sub_flags))
        sub_rate = (sub_intersect / sub_total * 100.0) if sub_total > 0 else 0.0
        if sub_total > 0:
            angle_breakdown[bracket_name] = {
                "total_samples": sub_total,
                "self_intersecting_samples": sub_intersect,
                "clean_samples": sub_total - sub_intersect,
                "intersection_rate_pct": float(sub_rate),
                "pair_stats": calculate_distribution_stats(sub_counts),
            }

    # Breakdown by active creases count
    unique_active_creases = sorted(np.unique(active_crease_counts).tolist())
    crease_breakdown = {}
    for c_cnt in unique_active_creases:
        mask = active_crease_counts == c_cnt
        sub_flags = has_intersection_flags[mask]
        sub_counts = intersect_counts[mask]
        sub_total = len(sub_flags)
        sub_intersect = int(np.sum(sub_flags))
        sub_rate = (sub_intersect / sub_total * 100.0) if sub_total > 0 else 0.0
        crease_breakdown[f"{c_cnt}_creases"] = {
            "total_samples": sub_total,
            "self_intersecting_samples": sub_intersect,
            "clean_samples": sub_total - sub_intersect,
            "intersection_rate_pct": float(sub_rate),
            "pair_stats": calculate_distribution_stats(sub_counts),
        }

    # Breakdown by source cache file (if multi-file)
    cache_file_breakdown = {}
    unique_cache_files = sorted(list(set(dataset_data.cache_origins[:total_to_process])))
    if len(unique_cache_files) > 1:
        origins_np = np.array(dataset_data.cache_origins[:total_to_process])
        for c_file in unique_cache_files:
            mask = origins_np == c_file
            sub_flags = has_intersection_flags[mask]
            sub_counts = intersect_counts[mask]
            sub_total = len(sub_flags)
            sub_intersect = int(np.sum(sub_flags))
            sub_rate = (sub_intersect / sub_total * 100.0) if sub_total > 0 else 0.0
            cache_file_breakdown[c_file] = {
                "total_samples": sub_total,
                "self_intersecting_samples": sub_intersect,
                "clean_samples": sub_total - sub_intersect,
                "intersection_rate_pct": float(sub_rate),
                "pair_stats": calculate_distribution_stats(sub_counts),
            }

    results: Dict[str, Any] = {
        "metadata": {
            "dataset_type": dataset_data.dataset_type,
            "cache_path": cache_path,
            "cache_folder": cache_folder,
            "cache_filename_prefix": cache_filename_prefix,
            "template_path": template_path,
            "num_mesh_triangles": num_triangles,
            "num_mesh_vertices": int(faces_indices_unique.max().item() + 1),
            "total_samples_analyzed": total_to_process,
            "elapsed_seconds": float(elapsed_time),
            "throughput_samples_per_sec": float(fps),
            "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        },
        "overall_summary": {
            "total_samples": total_to_process,
            "self_intersecting_samples": total_intersecting,
            "self_intersecting_rate_pct": float(intersection_rate),
            "clean_samples": total_clean,
            "clean_rate_pct": float(clean_rate),
            "intersecting_pairs_all_samples": global_pair_stats,
            "intersecting_pairs_intersecting_only": intersecting_only_pair_stats,
        },
        "breakdown_by_max_fold_angle": angle_breakdown,
        "breakdown_by_active_creases": crease_breakdown,
    }

    if cache_file_breakdown:
        results["breakdown_by_cache_file"] = cache_file_breakdown

    # Add Dataset 3 breakdowns if metadata is present
    if has_datasetptu_meta:
        scale_breakdown = {}
        for sc in percents:
            mask = np.isclose(scale_values, sc)
            sub_flags = has_intersection_flags[mask]
            sub_counts = intersect_counts[mask]
            sub_total = len(sub_flags)
            sub_intersect = int(np.sum(sub_flags))
            sub_rate = (sub_intersect / sub_total * 100.0) if sub_total > 0 else 0.0
            scale_breakdown[str(sc)] = {
                "total_samples": sub_total,
                "self_intersecting_samples": sub_intersect,
                "clean_samples": sub_total - sub_intersect,
                "intersection_rate_pct": float(sub_rate),
                "pair_stats": calculate_distribution_stats(sub_counts),
            }

        rotation_breakdown = {}
        for rot in range(num_rotations):
            mask = rotation_indices == rot
            sub_flags = has_intersection_flags[mask]
            sub_counts = intersect_counts[mask]
            sub_total = len(sub_flags)
            sub_intersect = int(np.sum(sub_flags))
            sub_rate = (sub_intersect / sub_total * 100.0) if sub_total > 0 else 0.0
            rotation_breakdown[f"rot_{rot*90}_deg"] = {
                "total_samples": sub_total,
                "self_intersecting_samples": sub_intersect,
                "clean_samples": sub_total - sub_intersect,
                "intersection_rate_pct": float(sub_rate),
                "pair_stats": calculate_distribution_stats(sub_counts),
            }

        results["breakdown_by_scale_percent"] = scale_breakdown
        results["breakdown_by_rotation"] = rotation_breakdown

    # Export JSON report
    output_json_path = os.path.join(output_dir, output_json_name)
    with open(output_json_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=4)
    print(f"Saved statistical summary to: {output_json_path}")

    # Export CSV details if requested
    if save_csv and records:
        output_csv_path = os.path.join(output_dir, output_csv_name)
        with open(output_csv_path, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(records[0].keys()))
            writer.writeheader()
            writer.writerows(records)
        print(f"Saved per-sample details to: {output_csv_path}")

    # Print summary table to console
    print("\n" + "=" * 70)
    print("SELF-INTERSECTION STATISTICAL REPORT")
    print("=" * 70)
    print(f"Dataset Format:                   {dataset_data.dataset_type.upper()}")
    print(f"Total Meshes Evaluated:           {total_to_process:,}")
    print(f"Self-Intersecting Meshes:         {total_intersecting:,} ({intersection_rate:.2f}%)")
    print(f"Clean (No-Intersection) Meshes:   {total_clean:,} ({clean_rate:.2f}%)")
    print(f"Processing Speed:                 {fps:.1f} samples/sec")
    print("-" * 70)
    print("Intersecting Triangle Pairs Distribution (All Samples):")
    print(f"  Mean +/- Std:                   {global_pair_stats['mean']:.2f} +/- {global_pair_stats['std']:.2f}")
    print(
        f"  Median (IQR):                   {global_pair_stats['median']:.1f} [{global_pair_stats['q25']:.1f}, {global_pair_stats['q75']:.1f}]"
    )
    print(f"  Min / Max:                      {global_pair_stats['min']:.0f} / {global_pair_stats['max']:.0f}")
    print(
        f"  90th / 95th / 99th Percentile:  {global_pair_stats['q90']:.1f} / {global_pair_stats['q95']:.1f} / {global_pair_stats['q99']:.1f}"
    )
    print("-" * 70)
    print("Breakdown by Maximum Fold Angle Bracket:")
    for b_name, data in angle_breakdown.items():
        print(
            f"  {b_name:15s}: Rate = {data['intersection_rate_pct']:5.2f}% | Intersecting = {data['self_intersecting_samples']:6d}/{data['total_samples']} | Mean Pairs = {data['pair_stats']['mean']:.2f}"
        )
    print("-" * 70)
    print("Breakdown by Active Creases Count:")
    for c_name, data in crease_breakdown.items():
        print(
            f"  {c_name:15s}: Rate = {data['intersection_rate_pct']:5.2f}% | Intersecting = {data['self_intersecting_samples']:6d}/{data['total_samples']} | Mean Pairs = {data['pair_stats']['mean']:.2f}"
        )

    if has_datasetptu_meta and "breakdown_by_scale_percent" in results:
        print("-" * 70)
        print("Breakdown by Fold Scale Percentage (Dataset 3):")
        for sc, data in results["breakdown_by_scale_percent"].items():
            print(
                f"  Scale {float(sc):+5.2f}: Rate = {data['intersection_rate_pct']:5.2f}% | Intersecting = {data['self_intersecting_samples']:6d}/{data['total_samples']} | Mean Pairs = {data['pair_stats']['mean']:.2f}"
            )
        print("-" * 70)
        print("Breakdown by Rotation Angle (Dataset 3):")
        for rot_name, data in results["breakdown_by_rotation"].items():
            print(
                f"  {rot_name:15s}: Rate = {data['intersection_rate_pct']:5.2f}% | Intersecting = {data['self_intersecting_samples']:6d}/{data['total_samples']} | Mean Pairs = {data['pair_stats']['mean']:.2f}"
            )
    print("=" * 70 + "\n")

    return results


def main():
    parser = argparse.ArgumentParser(description="Calculate self-intersection statistics for 3D folded origami meshes.")
    parser.add_argument(
        "--config", type=str, default="configs/self_intersection_config_ptu.json", help="Path to config JSON file."
    )
    parser.add_argument(
        "--dataset_type",
        type=str,
        default=None,
        choices=["datasetptu", "datasetsmt", "auto"],
        help="Dataset format type ('datasetptu' or 'datasetsmt').",
    )
    parser.add_argument("--cache_folder", type=str, default=None, help="Cache folder directory for multi-file caches.")
    parser.add_argument(
        "--cache_filename_prefix", type=str, default=None, help="Filename prefix for cache chunks (e.g. 'sim_cache_')."
    )
    parser.add_argument("--cache_path", type=str, default=None, help="Override cache_path from config.")
    parser.add_argument("--template_path", type=str, default=None, help="Override template_path from config.")
    parser.add_argument("--output_dir", type=str, default=None, help="Override output_dir from config.")
    parser.add_argument("--output_json_name", type=str, default=None, help="Override output_json_name.")
    parser.add_argument("--output_csv_name", type=str, default=None, help="Override output_csv_name.")
    parser.add_argument("--save_csv", action="store_true", default=None, help="Save per-sample CSV details.")
    parser.add_argument("--no_save_csv", action="store_true", help="Disable saving per-sample CSV details.")
    parser.add_argument("--max_samples", type=int, default=None, help="Limit number of samples to process.")
    parser.add_argument("--block_size", type=int, default=None, help="Block size per JSON pattern (for Dataset 3).")

    # Random / Single sample and visualization options
    parser.add_argument(
        "--random_sample",
        action="store_true",
        help="Select 1 random sample, print self-intersection count, and visualize simulation.",
    )
    parser.add_argument(
        "--sample_idx",
        type=int,
        default=None,
        help="Specific sample index to evaluate and visualize (if not provided with --random_sample, chooses randomly).",
    )
    parser.add_argument("--visualize", action="store_true", help="Visualize simulation using Plotly animation.")
    parser.add_argument("--vis_steps", type=int, default=None, help="Number of simulation steps for visualization.")
    parser.add_argument("--vis_save_path", type=str, default=None, help="HTML save path for visualization.")
    parser.add_argument(
        "--vis_no_show",
        action="store_true",
        help="Do not open browser window for visualization (e.g. for saving HTML only).",
    )
    parser.add_argument("--seed", type=int, default=None, help="Random seed for sample selection.")

    args = parser.parse_args()

    # Load base config
    config = {}
    if os.path.exists(args.config):
        config = load_config(args.config)
    else:
        print(f"Notice: Config file {args.config} not found, using default arguments.")

    # Override config with CLI arguments if provided
    dataset_type = args.dataset_type or config.get("dataset_type", None)
    cache_folder = args.cache_folder or config.get("cache_folder", None)
    cache_filename_prefix = args.cache_filename_prefix or config.get("cache_filename_prefix", None)
    cache_path = args.cache_path or config.get("cache_path", None)

    # Fallback default if neither folder nor path given
    if cache_folder is None and cache_path is None:
        cache_path = "cache/PhysicEngineDatasetCache.pt"

    template_path = args.template_path or config.get("template_path", "test_fold/template_9x9.json")
    output_dir = args.output_dir or config.get("output_dir", "output")
    output_json_name = args.output_json_name or config.get("output_json_name", "self_intersection_statistics.json")
    output_csv_name = args.output_csv_name or config.get("output_csv_name", "self_intersection_details.csv")

    save_csv = config.get("save_csv", True)
    if args.save_csv is not None:
        save_csv = True
    if args.no_save_csv:
        save_csv = False

    max_samples = args.max_samples if args.max_samples is not None else config.get("max_samples", None)
    block_size = args.block_size if args.block_size is not None else config.get("block_size", 16)
    num_rotations = config.get("num_rotations", 4)
    percents = config.get("percents", [-1.0, -0.5, 0.5, 1.0])
    vis_steps = args.vis_steps if args.vis_steps is not None else config.get("vis_steps", 5000)
    vis_save_path = args.vis_save_path or config.get("vis_save_path", "output/simulation_sample.html")
    seed = args.seed if args.seed is not None else config.get("seed", None)

    # Check if single sample inspection is requested
    if args.random_sample or args.sample_idx is not None:
        run_single_sample_inspection(
            template_path=template_path,
            cache_path=cache_path,
            cache_folder=cache_folder,
            cache_filename_prefix=cache_filename_prefix,
            dataset_type=dataset_type,
            sample_idx=args.sample_idx,
            max_samples=max_samples,
            block_size=block_size,
            num_rotations=num_rotations,
            percents=percents,
            visualize=True,
            vis_steps=vis_steps,
            vis_save_path=vis_save_path,
            vis_show=not args.vis_no_show,
            seed=seed,
        )
    else:
        run_self_intersection_analysis(
            template_path=template_path,
            output_dir=output_dir,
            cache_path=cache_path,
            cache_folder=cache_folder,
            cache_filename_prefix=cache_filename_prefix,
            dataset_type=dataset_type,
            output_json_name=output_json_name,
            output_csv_name=output_csv_name,
            save_csv=save_csv,
            max_samples=max_samples,
            block_size=block_size,
            num_rotations=num_rotations,
            percents=percents,
        )


if __name__ == "__main__":
    main()
