import argparse
import os
import json
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from datetime import datetime
from tqdm import tqdm
from torch_geometric.data import Data
import random

# Force matplotlib to use Agg backend for headless systems
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from model import TransformerVAE2
from dataset import RandomPointNormalize
from data import (
    get_data_extended, 
    save_data_extended, 
    generate_unit_sphere_pointcloud,
    generate_unit_cube_pointcloud,
    generate_custom_obj_pointcloud,
    apply_rotation
)
from layers import OrigamiLayer
from loss import InvariantChamferLoss, InvariantHausdorffLoss
from util import pointcloud_sampling3
from visualization import (
    ori_plotly_plot, 
    visualize_point_cloud, 
    visualize_two_point_clouds,
    visualize_simulation
)
from solver import OrigamiObjectMatrix
from plot_loss import plot_loss


# TQDM-friendly print wrapper
def print(*args, **kwargs):
    sep = kwargs.get("sep", " ")
    end = kwargs.get("end", "\n")
    file = kwargs.get("file", None)
    msg = sep.join(str(arg) for arg in args)
    tqdm.write(msg, file=file, end=end)



# ---------------------------------------------------------------------------
# Crease Pattern Visualization Functions (from visualize_cp.py)
# ---------------------------------------------------------------------------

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
    if "nodes" not in data or "edges" not in data:
        return False

    metadata = data.get("metadata", {})
    rows = metadata.get("rows", 9)
    cols = metadata.get("cols", 9)
    
    nodes = data.get("nodes", {})
    edges = data.get("edges", [])
    
    preset_values = [-3.14, -3.14*3/4, -3.14/2, -3.14/4, 0.0, 3.14/4, 3.14/2, 3.14*3/4, 3.14]
    sorted_vals = sorted(preset_values)
    min_val = sorted_vals[0]
    max_val = sorted_vals[-1]
    mid_val = 0.0
    
    fig_size = max(rows, cols) * 1.2
    fig, ax = plt.subplots(figsize=(fig_size, fig_size))
    ax.set_aspect("equal")
    ax.axis("off")
    
    fig.patch.set_facecolor("white")
    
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
            
            mid_x = (x1 + x2) / 2
            mid_y = (y1 + y2) / 2
            
            txt = ax.text(mid_x, mid_y, f"{val:.2f}", fontsize=9, fontweight="bold", 
                    ha="center", va="center", zorder=3)
            txt.set_bbox(dict(facecolor="white", alpha=0.9, edgecolor="none", pad=1))

    node_radius = 0.18
    for node_id, pos in nodes.items():
        x, y = pos[0], pos[1]
        circle = plt.Circle((x, y), node_radius, color="#4a90e2", zorder=2, ec="black", lw=0.5)
        ax.add_patch(circle)
        ax.text(x, y, node_id, color="white", fontsize=8, fontweight="bold", 
                ha="center", va="center", zorder=4)

    all_x = [p[0] for p in nodes.values()]
    all_y = [p[1] for p in nodes.values()]
    ax.set_xlim(min(all_x) - 0.5, max(all_x) + 0.5)
    ax.set_ylim(min(all_y) - 0.5, max(all_y) + 0.5)
    
    plt.savefig(output_path, dpi=120, bbox_inches="tight", pad_inches=0.2)
    plt.close(fig)
    return True


def visualize_json_cp(json_path):
    output_path = json_path.replace(".json", "_cp.png")
    try:
        with open(json_path, "r") as f:
            data = json.load(f)
        plot_crease_pattern(data, output_path)
    except Exception as e:
        print(f"    [Error] Crease pattern visualization failed for {json_path}: {e}")


# ---------------------------------------------------------------------------
# Test-Time Optimisation (from inference_vae2_OOD.py)
# ---------------------------------------------------------------------------

def optimize_z_and_rotation(
    z_init: torch.Tensor,
    angles_init: torch.Tensor,
    prepared_pc: torch.Tensor,
    model: TransformerVAE2,
    solver: OrigamiLayer,
    flat_points_batch: torch.Tensor,
    target_pc: torch.Tensor,
    faces_indices_unique: torch.Tensor,
    criterion: InvariantChamferLoss,
    num_steps: int = 200,
    lr: float = 0.01,
    num_random_points: int = 16,
    opt_target: str = "both",
) -> tuple[torch.Tensor, torch.Tensor, list[float]]:
    z = z_init.clone().detach().requires_grad_(opt_target in ["z", "both"])
    angles = angles_init.clone().detach().requires_grad_(opt_target in ["rotation", "both"])
    
    params_to_opt = []
    if z.requires_grad:
        params_to_opt.append(z)
    if angles.requires_grad:
        params_to_opt.append(angles)
        
    if not params_to_opt:
        print("    [Warning] No parameters to optimize. Returning initial values.")
        return z.detach(), angles.detach(), []

    optimizer = torch.optim.Adam(params_to_opt, lr=lr)
    loss_history: list[float] = []

    for step in range(num_steps):
        optimizer.zero_grad()

        rotated_pc = apply_rotation(prepared_pc, angles)  # (1, N, 3)
        c_emb = model.embed_condition(rotated_pc)

        gen_theta = model.decode(z, c_emb)                              # (1, num_thetas)
        gen_points = solver(gen_theta.unsqueeze(-1), flat_points_batch)  # (1, V, 3)

        gen_pc = pointcloud_sampling3(
            gen_points, faces_indices_unique, num_random_points=num_random_points
        )  # (1, F*M, 3)

        loss, _ = criterion(gen_pc, target_pc, return_mean=True)

        loss.backward()
        optimizer.step()

        loss_val = loss.item()
        loss_history.append(loss_val)

        if (step + 1) % 50 == 0 or step == 0:
            deg = angles.detach().cpu().numpy() * 180 / np.pi
            print(f"    Step {step + 1:>4d}/{num_steps}  loss = {loss_val:.6f}  "
                  f"rot = ({deg[0]:.1f} deg, {deg[1]:.1f} deg, {deg[2]:.1f} deg)")

    return z.detach(), angles.detach(), loss_history


def run_direct_optimization(
    solver: OrigamiLayer,
    flat_points_batch: torch.Tensor,
    target_pc: torch.Tensor,
    faces_indices_unique: torch.Tensor,
    criterion: InvariantChamferLoss,
    num_faces: int,
    num_steps: int = 200,
    lr: float = 0.01,
    num_random_points: int = 16,
    l1_weight: float = 0.01,
) -> tuple[torch.Tensor, list[float]]:
    thetas = nn.Parameter(torch.zeros(1, num_faces, 1, device=flat_points_batch.device))
    optimizer = torch.optim.Adam([thetas], lr=lr)
    loss_history: list[float] = []

    for step in range(num_steps):
        optimizer.zero_grad()
        pred_points = solver(thetas, flat_points_batch)
        pred_pc = pointcloud_sampling3(
            pred_points, faces_indices_unique, num_random_points=num_random_points
        )
        loss, _ = criterion(pred_pc, target_pc, return_mean=True)
        loss = loss + torch.abs(thetas).mean() * l1_weight

        loss.backward()
        optimizer.step()

        loss_val = loss.item()
        loss_history.append(loss_val)

        if (step + 1) % 50 == 0 or step == 0:
            print(f"    Direct Opt Step {step + 1:>4d}/{num_steps}  loss = {loss_val:.6f}")

    return thetas.detach(), loss_history


# ---------------------------------------------------------------------------
# Loss Recalculation Function (from recal_loss.py)
# ---------------------------------------------------------------------------

def calculate_statistical_losses(
    gen_points, 
    raw_pc_pool, 
    faces_indices_unique, 
    normalize, 
    chamfer_criterion, 
    hausdorff_criterion, 
    num_random_points, 
    repeats, 
    device
):
    c_losses = []
    h_losses = []

    with torch.no_grad():
        for i in range(repeats):
            data_target = Data(pos=raw_pc_pool.clone())
            target_pc_normalized = normalize(data_target).pos.unsqueeze(0).to(device)

            gen_pc = pointcloud_sampling3(
                gen_points, faces_indices_unique, num_random_points=num_random_points
            ) # (1, F*M, 3)

            chamfer_loss, _ = chamfer_criterion(gen_pc, target_pc_normalized, return_mean=True)
            hausdorff_loss, _ = hausdorff_criterion(gen_pc, target_pc_normalized, return_mean=True)
            
            c_losses.append(chamfer_loss.item())
            h_losses.append(hausdorff_loss.item())

    c_mean = np.mean(c_losses)
    c_var = np.var(c_losses)
    h_mean = np.mean(h_losses)
    h_var = np.var(h_losses)

    return c_mean, c_var, h_mean, h_var


# ---------------------------------------------------------------------------
# Helper function to get clean target name and point cloud generator
# ---------------------------------------------------------------------------

def get_target_name(target_str):
    if target_str in ["sphere", "cube"]:
        return target_str
    # Extract filename base for custom files
    base = os.path.basename(target_str)
    name, _ = os.path.splitext(base)
    return name


def get_checkpoint_name(checkpoint_path):
    abs_path = os.path.abspath(checkpoint_path)
    parent_dir = os.path.dirname(abs_path)
    folder_name = os.path.basename(parent_dir)
    if folder_name:
        return folder_name
    base = os.path.basename(abs_path)
    name, _ = os.path.splitext(base)
    return name



def get_pc_generator(target_str, num_raw_points):
    if target_str == "sphere":
        return lambda: generate_unit_sphere_pointcloud(num_raw_points)
    elif target_str == "cube":
        return lambda: generate_unit_cube_pointcloud(num_raw_points)
    else:
        if not os.path.exists(target_str):
            raise FileNotFoundError(f"Target mesh file not found: {target_str}")
        return lambda: generate_custom_obj_pointcloud(target_str, num_raw_points)


# ---------------------------------------------------------------------------
# Main Pipeline execution
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description="Unified OOD Inference Pipeline with CP Visualization and Loss Recalculation"
    )
    parser.add_argument("--checkpoint", type=str, nargs="+", required=True, help="Path to one or more model checkpoints (.pth), space or comma separated")
    parser.add_argument("--template", type=str, default="test_fold/template_9x9.json", help="Path to the template JSON file")
    parser.add_argument("--output_dir", type=str, default="inference_output", help="Directory to save results")
    parser.add_argument("--targets", type=str, default=None, help="Comma-separated list of targets (e.g., sphere,cube,testobj/airplane_0459.off)")
    parser.add_argument("--glob_dir", type=str, default=None, help="Directory to recursively search/glob target files from")
    parser.add_argument("--glob_pattern", type=str, default="*.off", help="Pattern to match target files (e.g. *.off or *.obj)")
    parser.add_argument("--num_glob_files", type=int, default=10, help="Number of random files to pick from glob_dir (0 to process all matching files)")
    parser.add_argument("--num_trials", type=int, default=2, help="Number of independent point clouds to test")
    parser.add_argument("--num_variations", type=int, default=2, help="Number of initial z samples to try per trial")
    parser.add_argument("--latent_dim", type=int, default=64, help="Latent dimension of the VAE")
    parser.add_argument("--num_raw_points", type=int, default=2048, help="Number of raw points sampled from targets")
    parser.add_argument("--num_points_normalize", type=int, default=512, help="Target number of points after RandomPointNormalize")
    parser.add_argument("--num_thetas", type=int, default=176, help="Number of fold angles (must match the trained model)")
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu", help="Device to use (cuda/cpu)")
    # Test-time optimisation params
    parser.add_argument("--opt_steps", type=int, default=200, help="Number of gradient-descent steps")
    parser.add_argument("--opt_lr", type=float, default=0.01, help="Learning rate for optimisation")
    parser.add_argument("--opt_target", type=str, default="z", choices=["z", "rotation", "both"], help="What to optimize at test-time")
    parser.add_argument("--init_rotation", type=str, default="zero", choices=["zero", "random"], help="Initial rotation for optimization")
    parser.add_argument("--num_random_points", type=int, default=16, help="Random points per face for pointcloud_sampling3")
    # Direct optimisation params
    parser.add_argument("--direct_opt_steps", type=int, default=400, help="Number of steps for direct optimization")
    parser.add_argument("--direct_opt_lr", type=float, default=0.01, help="Learning rate for direct optimization")
    parser.add_argument("--direct_opt_l1", type=float, default=0.01, help="L1 regularization weight for direct optimization")
    # Recalculation repeats
    parser.add_argument("--repeats", type=int, default=5, help="Number of times to repeat loss calculation for mean/var")

    args = parser.parse_args()

    if not args.targets and not args.glob_dir:
        parser.error("You must specify at least one target using --targets or a glob directory using --glob_dir")

    # Extract all checkpoints, supporting both multiple space-separated arguments and comma-separated lists
    checkpoints = []
    for cp_arg in args.checkpoint:
        for path in cp_arg.split(","):
            path = path.strip()
            if path and path not in checkpoints:
                checkpoints.append(path)

    # Select target files
    targets = []
    if args.glob_dir:
        import glob
        if not os.path.isdir(args.glob_dir):
            raise FileNotFoundError(f"Glob directory not found: {args.glob_dir}")
        
        # Glob recursively for .obj and .off files (and case variations)
        matched_files = []
        for ext in ["*.obj", "*.off", "*.OBJ", "*.OFF"]:
            pattern = os.path.join(args.glob_dir, "**", ext)
            matched_files.extend(glob.glob(pattern, recursive=True))

        if not matched_files:
            print(f"Warning: No .obj or .off files found recursively in directory '{args.glob_dir}'")
        else:
            matched_files.sort()
            if args.num_glob_files > 0 and len(matched_files) > args.num_glob_files:
                targets = random.sample(matched_files, args.num_glob_files)
                print(f"Randomly selected {args.num_glob_files} files from {len(matched_files)} matching files.")
            else:
                targets = matched_files
                print(f"Selected all {len(matched_files)} matching files.")

        if args.targets:
            for t in args.targets.split(","):
                t = t.strip()
                if t and t not in targets:
                    targets.append(t)
    else:
        if args.targets:
            targets = [t.strip() for t in args.targets.split(",")]

    if not targets:
        raise ValueError("No targets selected to process.")

    # Create root output directory with timestamp
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_output_root = os.path.join(args.output_dir, f"pipeline_run_{timestamp}")
    os.makedirs(run_output_root, exist_ok=True)
    print(f"Integrated pipeline run output folder: {run_output_root}")

    # 1. Load Topology from Template
    print(f"Loading template: {args.template}")
    base_points, lines, faces, _, faces_indices_unique = get_data_extended(args.template)
    base_points = base_points.to(args.device)
    lines = lines.to(args.device)
    faces = faces.to(args.device)
    faces_indices_unique = faces_indices_unique.to(args.device)

    # 2. Initialize Origami Solver
    solver = OrigamiLayer(base_points.unsqueeze(0), lines, faces).to(args.device)
    flat_points_batch = base_points.unsqueeze(0).to(args.device)  # (1, N, 3)

    # 3. Prepare transforms and loss criteria
    normalize = RandomPointNormalize(num_points=args.num_points_normalize)
    criterion = InvariantChamferLoss().to(args.device)
    
    # Recalculation specific criteria (using 5 iterations)
    recal_chamfer_crit = InvariantChamferLoss(num_iters=5).to(args.device)
    recal_hausdorff_crit = InvariantHausdorffLoss(num_iters=5).to(args.device)

    # Store all calculated results
    all_calculated_results = []

    # Run pipeline for each checkpoint and target
    checkpoint_bar = tqdm(checkpoints, desc="Checkpoints", disable=len(checkpoints) <= 1)
    for checkpoint_path in checkpoint_bar:
        checkpoint_name = get_checkpoint_name(checkpoint_path)
        checkpoint_bar.set_description(f"Checkpoint: {checkpoint_name}")

        print(f"\n==============================================")
        print(f"Loading Checkpoint: {checkpoint_path}")
        print(f"==============================================")

        if not os.path.exists(checkpoint_path):
            print(f"Error: Checkpoint file not found: {checkpoint_path}. Skipping.")
            continue

        # Load Model for this checkpoint
        model = TransformerVAE2(num_thetas=args.num_thetas, latent_dim=args.latent_dim).to(args.device)
        checkpoint = torch.load(checkpoint_path, map_location=args.device)
        model.load_state_dict(checkpoint["model_state_dict"])
        model.eval()
        for p in model.parameters():
            p.requires_grad_(False)
        print(f"Model loaded successfully. Epoch: {checkpoint.get('epoch', 'unknown')}")

        target_bar = tqdm(targets, desc="Targets", leave=False, disable=len(targets) <= 1)
        for target in target_bar:
            target_name = get_target_name(target)
            target_bar.set_description(f"Target: {target_name}")

            print(f"\n==============================================")
            print(f"Processing Target: {target} ({target_name})")
            print(f"==============================================")

            target_dir = os.path.join(run_output_root, checkpoint_name, target_name)
            os.makedirs(target_dir, exist_ok=True)

            try:
                generate_pc = get_pc_generator(target, args.num_raw_points)
            except Exception as e:
                print(f"Error setting up generator for {target}: {e}. Skipping.")
                continue

            for trial in range(args.num_trials):
                print(f"\n--- Trial {trial + 1}/{args.num_trials} ---")

                # Generate the point cloud pool for the target
                raw_pc = generate_pc()

                # Normalize pos
                data = Data(pos=raw_pc)
                prepared_pc = normalize(data).pos  # (num_points_normalize, 3)

                trial_dir = os.path.join(target_dir, f"trial_{trial}")
                os.makedirs(trial_dir, exist_ok=True)

                # Save the input point cloud HTML
                visualize_point_cloud(
                    prepared_pc,
                    save_path=os.path.join(trial_dir, f"0_input_{target_name}_pc.html"),
                    show=False,
                )

                input_pc_batch = prepared_pc.unsqueeze(0).to(args.device)  # (1, N, 3)
                target_pc = input_pc_batch.detach()

                # Phase 1: Initial sampling
                print(f"  Sampling {args.num_variations} initial (z, rotation) pairs...")
                best_loss = float("inf")
                best_z = None
                best_angles = None

                with torch.no_grad():
                    for v in range(args.num_variations):
                        z = torch.randn(1, args.latent_dim, device=args.device)
                        if args.init_rotation == "zero":
                            angles = torch.zeros(3, device=args.device)
                        else:
                            angles = (torch.rand(3, device=args.device) * 2 - 1) * np.pi

                        rotated_pc = apply_rotation(input_pc_batch, angles)
                        c_emb = model.embed_condition(rotated_pc)
                        gen_theta = model.decode(z, c_emb)
                        gen_points = solver(gen_theta.unsqueeze(-1), flat_points_batch)
                        gen_pc = pointcloud_sampling3(
                            gen_points, faces_indices_unique, num_random_points=args.num_random_points
                        )
                        loss, _ = criterion(gen_pc, target_pc, return_mean=True)
                        loss_val = loss.item()

                        if loss_val < best_loss:
                            best_loss = loss_val
                            best_z = z.clone()
                            best_angles = angles.clone()

                        # Save un-optimized variation
                        var_json_name = f"1_init_variation_{v}.json"
                        var_json_path = os.path.join(trial_dir, var_json_name)
                        save_data_extended(
                            var_json_path,
                            gen_theta.squeeze(0),
                            template_json_path=args.template,
                        )
                        
                        # Generate visual html
                        ori_plotly_plot(
                            gen_points.squeeze(0),
                            faces,
                            save_path=os.path.join(trial_dir, f"1_init_variation_{v}.html"),
                            show=False,
                        )

                        # Crease pattern visualization
                        visualize_json_cp(var_json_path)

                        # Calculate statistical losses immediately
                        c_mean, c_var, h_mean, h_var = calculate_statistical_losses(
                            gen_points, raw_pc, faces_indices_unique, normalize,
                            recal_chamfer_crit, recal_hausdorff_crit, args.num_random_points,
                            args.repeats, args.device
                        )
                        all_calculated_results.append({
                            "checkpoint": checkpoint_name,
                            "target": target_name,
                            "trial": f"trial_{trial}",
                            "file": var_json_name,
                            "chamfer_mean": c_mean,
                            "chamfer_var": c_var,
                            "hausdorff_mean": h_mean,
                            "hausdorff_var": h_var
                        })

                deg = best_angles.cpu().numpy() * 180 / np.pi
                print(f"  Best initial loss = {best_loss:.6f}  "
                      f"rot = ({deg[0]:.1f} deg, {deg[1]:.1f} deg, {deg[2]:.1f} deg)")

                # Phase 2: Test-time Latent & Rotation Optimization
                print(f"  Optimising {args.opt_target} for {args.opt_steps} steps (lr={args.opt_lr})...")
                optimised_z, optimised_angles, loss_history = optimize_z_and_rotation(
                    z_init=best_z,
                    angles_init=best_angles,
                    prepared_pc=input_pc_batch,
                    model=model,
                    solver=solver,
                    flat_points_batch=flat_points_batch,
                    target_pc=target_pc,
                    faces_indices_unique=faces_indices_unique,
                    criterion=criterion,
                    num_steps=args.opt_steps,
                    lr=args.opt_lr,
                    num_random_points=args.num_random_points,
                    opt_target=args.opt_target,
                )

                # Save loss history
                np.savetxt(
                    os.path.join(trial_dir, "loss_history.csv"),
                    loss_history, delimiter=",", header="chamfer_loss",
                )
                plot_loss(
                    loss_history, 
                    save_path=os.path.join(trial_dir, "loss_history.png"),
                    title=f"Trial {trial + 1} TTO Progress",
                    label_train="Chamfer Loss"
                )

                # Final decode and alignment
                opt_json_name = "2_optimised.json"
                with torch.no_grad():
                    rotated_pc_final = apply_rotation(input_pc_batch, optimised_angles)
                    c_emb_final = model.embed_condition(rotated_pc_final)
                    final_theta = model.decode(optimised_z, c_emb_final)
                    final_points = solver(final_theta.unsqueeze(-1), flat_points_batch) # (1, V, 3)

                    final_pc_for_align = pointcloud_sampling3(
                        final_points, faces_indices_unique, num_random_points=args.num_random_points
                    )
                    _, aligned_pc, (R, t, scale) = criterion(final_pc_for_align, rotated_pc_final, return_transform=True)
                    aligned_mesh_points = scale * torch.bmm(final_points, R.transpose(1, 2)) + t

                    # Calculate statistical losses immediately
                    c_mean_opt, c_var_opt, h_mean_opt, h_var_opt = calculate_statistical_losses(
                        final_points, raw_pc, faces_indices_unique, normalize,
                        recal_chamfer_crit, recal_hausdorff_crit, args.num_random_points,
                        args.repeats, args.device
                    )
                    all_calculated_results.append({
                        "checkpoint": checkpoint_name,
                        "target": target_name,
                        "trial": f"trial_{trial}",
                        "file": opt_json_name,
                        "chamfer_mean": c_mean_opt,
                        "chamfer_var": c_var_opt,
                        "hausdorff_mean": h_mean_opt,
                        "hausdorff_var": h_var_opt
                    })

                final_theta_squeezed = final_theta.squeeze(0)

                # Save model output (thetas)
                opt_json_path = os.path.join(trial_dir, opt_json_name)
                save_data_extended(
                    opt_json_path,
                    final_theta_squeezed,
                    template_json_path=args.template,
                )

                # Crease pattern visualization
                visualize_json_cp(opt_json_path)

                # Visualizations: Mesh overlay plot, interactive simulation HTML, point cloud comparisons
                ori_plotly_plot(
                    aligned_mesh_points.squeeze(0),
                    faces,
                    save_path=os.path.join(trial_dir, "2_optimised_mesh_overlay.html"),
                    show=False,
                    pointsclound2=rotated_pc_final.squeeze(0)
                )

                ori_sim = OrigamiObjectMatrix(
                    base_points.unsqueeze(0).cpu(), 
                    lines.cpu(), 
                    faces.cpu(), 
                    final_theta_squeezed.unsqueeze(0).cpu().unsqueeze(-1)
                )
                visualize_simulation(
                    ori_sim, 
                    num_steps=5000, 
                    run_all_steps=True, 
                    save_path=os.path.join(trial_dir, "2_optimised_sim.html"), 
                    show=False
                )

                visualize_two_point_clouds(
                    rotated_pc_final.squeeze(0),
                    aligned_pc.squeeze(0),
                    name1="Target",
                    name2="Optimized",
                    colorscale1="Viridis",
                    colorscale2="Plasma",
                    title=f"Trial {trial + 1}: Target vs Optimized (Aligned)",
                    save_path=os.path.join(trial_dir, "2_comparison_input_vs_output.html"),
                    show=False,
                    show_legend=False
                )

                with torch.no_grad():
                    visualize_point_cloud(
                        rotated_pc_final.squeeze(0),
                        save_path=os.path.join(trial_dir, "2_optimised_rotated_input_pc.html"),
                        show=False,
                    )

                final_deg = optimised_angles.cpu().numpy() * 180 / np.pi
                with open(os.path.join(trial_dir, "optimised_rotation.txt"), "w") as f:
                    f.write(f"Euler angles (degrees): rx={final_deg[0]:.2f}, ry={final_deg[1]:.2f}, rz={final_deg[2]:.2f}\n")
                    f.write(f"Euler angles (radians): rx={optimised_angles[0]:.4f}, ry={optimised_angles[1]:.4f}, rz={optimised_angles[2]:.4f}\n")

                # Phase 3: Latent interpolation (zero -> optimised z)
                print("  Performing latent interpolation (zero -> optimised z)...")
                z_start = torch.zeros(1, args.latent_dim, device=args.device)
                z_end = optimised_z
                steps = 5
                interp_dir = os.path.join(trial_dir, "interpolation")
                os.makedirs(interp_dir, exist_ok=True)

                with torch.no_grad():
                    for s in range(steps):
                        alpha = s / (steps - 1)
                        z_interp = z_start * (1 - alpha) + z_end * alpha
                        interp_theta = model.decode(z_interp, c_emb_final)
                        interp_points = solver(
                            interp_theta.unsqueeze(-1), flat_points_batch
                        ).squeeze(0)

                        ori_plotly_plot(
                            interp_points,
                            faces,
                            save_path=os.path.join(interp_dir, f"step_{s}.html"),
                            show=False,
                        )

                print(f"  Running Direct Optimization on target shape...")
                direct_theta, direct_loss_history = run_direct_optimization(
                    solver=solver,
                    flat_points_batch=flat_points_batch,
                    target_pc=target_pc,
                    faces_indices_unique=faces_indices_unique,
                    criterion=criterion,
                    num_faces=faces.shape[0],
                    num_steps=args.direct_opt_steps,
                    lr=args.direct_opt_lr,
                    num_random_points=args.num_random_points,
                    l1_weight=args.direct_opt_l1,
                )

                np.savetxt(
                    os.path.join(trial_dir, "direct_loss_history.csv"),
                    direct_loss_history, delimiter=",", header="chamfer_loss",
                )
                plot_loss(
                    direct_loss_history, 
                    save_path=os.path.join(trial_dir, "direct_loss_history.png"),
                    title=f"Trial {trial + 1} Direct Optimization Progress",
                    label_train="Chamfer Loss"
                )

                direct_json_name = "3_direct_optimised.json"
                with torch.no_grad():
                    final_direct_points = solver(direct_theta, flat_points_batch)
                    final_direct_pc = pointcloud_sampling3(
                        final_direct_points, faces_indices_unique, num_random_points=args.num_random_points
                    )
                    _, aligned_direct_pc, (R_dir, t_dir, scale_dir) = criterion(final_direct_pc, target_pc, return_transform=True)
                    aligned_direct_mesh_points = scale_dir * torch.bmm(final_direct_points, R_dir.transpose(1, 2)) + t_dir

                    c_mean_dir, c_var_dir, h_mean_dir, h_var_dir = calculate_statistical_losses(
                        final_direct_points, raw_pc, faces_indices_unique, normalize,
                        recal_chamfer_crit, recal_hausdorff_crit, args.num_random_points,
                        args.repeats, args.device
                    )
                    all_calculated_results.append({
                        "checkpoint": checkpoint_name,
                        "target": target_name,
                        "trial": f"trial_{trial}",
                        "file": direct_json_name,
                        "chamfer_mean": c_mean_dir,
                        "chamfer_var": c_var_dir,
                        "hausdorff_mean": h_mean_dir,
                        "hausdorff_var": h_var_dir
                    })

                direct_theta_squeezed = direct_theta.squeeze(0).squeeze(-1)
                direct_json_path = os.path.join(trial_dir, direct_json_name)
                save_data_extended(
                    direct_json_path,
                    direct_theta_squeezed,
                    template_json_path=args.template,
                )

                visualize_json_cp(direct_json_path)

                ori_plotly_plot(
                    aligned_direct_mesh_points.squeeze(0),
                    faces,
                    save_path=os.path.join(trial_dir, "3_direct_optimised_mesh_overlay.html"),
                    show=False,
                    pointsclound2=target_pc.squeeze(0)
                )

                ori_sim_dir = OrigamiObjectMatrix(
                    base_points.unsqueeze(0).cpu(), 
                    lines.cpu(), 
                    faces.cpu(), 
                    direct_theta_squeezed.unsqueeze(0).cpu().unsqueeze(-1)
                )
                visualize_simulation(
                    ori_sim_dir, 
                    num_steps=5000, 
                    run_all_steps=True, 
                    save_path=os.path.join(trial_dir, "3_direct_optimised_sim.html"), 
                    show=False
                )

                visualize_two_point_clouds(
                    target_pc.squeeze(0),
                    aligned_direct_pc.squeeze(0),
                    name1="Target",
                    name2="Direct Optimized",
                    colorscale1="Viridis",
                    colorscale2="Plasma",
                    title=f"Trial {trial + 1}: Target vs Direct Optimized (Aligned)",
                    save_path=os.path.join(trial_dir, "3_direct_comparison_input_vs_output.html"),
                    show=False,
                    show_legend=False
                )

                print(f"  Trial {trial + 1} Complete: Optimized Chamfer mean = {c_mean_opt:.6f} | Direct Chamfer mean = {c_mean_dir:.6f}")

    # Write consolidated calculated losses to a single CSV file
    if all_calculated_results:
        consolidated_csv_path = os.path.join(run_output_root, "all_calculated_losses.csv")
        with open(consolidated_csv_path, "w") as f:
            f.write("checkpoint,target,trial,file,chamfer_mean,chamfer_var,hausdorff_mean,hausdorff_var\n")
            for r in all_calculated_results:
                f.write(f"{r['checkpoint']},{r['target']},{r['trial']},{r['file']},{r['chamfer_mean']:.8f},{r['chamfer_var']:.8f},{r['hausdorff_mean']:.8f},{r['hausdorff_var']:.8f}\n")
        print(f"\nAll calculated losses across all checkpoints and objects consolidated in: {consolidated_csv_path}")

    print(f"\nPipeline finished. All output results stored in: {run_output_root}")


if __name__ == "__main__":
    main()
