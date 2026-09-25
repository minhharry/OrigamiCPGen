import torch
import torch.nn as nn
import torch.optim as optim
from dataset import PhysicEngineDatasetSMT, RandomPointNormalize
from layers import OrigamiLayer
from loss import InvariantChamferLoss
from tqdm import tqdm
import os
import random
import argparse
import numpy as np
from torch_geometric.data import Data

from visualization import visualize_simulation, visualize_point_cloud, visualize_two_point_clouds, ori_plotly_plot
from solver import OrigamiObjectMatrix
from data import (
    get_data_extended,
    generate_unit_sphere_pointcloud,
    generate_unit_cube_pointcloud,
    generate_custom_obj_pointcloud
)

from util import pointcloud_sampling2
from plot_loss import plot_loss

def train():
    parser = argparse.ArgumentParser(description="Direct Optimization of Fold Angles")
    parser.add_argument("--shape", type=str, default="dataset", choices=["dataset", "sphere", "cube", "custom"], help="Target shape type")
    parser.add_argument("--template", type=str, default="test_fold/template_9x9.json", help="Path to template JSON")
    parser.add_argument("--obj_path", type=str, default=None, help="Path to custom OBJ (for shape='custom')")
    parser.add_argument("--sample_idx", type=int, default=-1, help="Index of dataset sample (-1 for random)")
    parser.add_argument("--num_epochs", type=int, default=200, help="Number of optimization epochs")
    parser.add_argument("--lr", type=float, default=0.01, help="Learning rate")
    parser.add_argument("--num_points", type=int, default=512, help="Number of points in target PC")
    parser.add_argument("--device", type=str, default="cpu", help="Device to use (cpu/cuda)")
    parser.add_argument("--output_dir", type=str, default="optimization_results", help="Output directory")
    args = parser.parse_args()

    device = torch.device(args.device if torch.cuda.is_available() or args.device == "cpu" else "cpu")
    print(f"Using device: {device}")

    os.makedirs(args.output_dir, exist_ok=True)

    # 1. Load Topology/Template
    print(f"Loading template: {args.template}")
    template_points, template_lines, template_faces, _, faces_indices_unique = get_data_extended(args.template)
    template_points = template_points.to(device).unsqueeze(0) # (1, N, 3)
    template_lines = template_lines.to(device)
    template_faces = template_faces.to(device)
    num_faces = template_faces.shape[0]

    # 2. Get Target Point Cloud
    target_theta_gt = None
    if args.shape == "dataset":
        print("Loading target from dataset...")
        dataset = PhysicEngineDatasetSMT(cache_folder="./cache", cache_filename_prefix="sim_cache_")
        idx = args.sample_idx if args.sample_idx >= 0 else random.randint(0, len(dataset) - 1)
        target_pos, target_theta_gt = dataset[idx]
        target_pos = target_pos.to(device).unsqueeze(0)  # (1, 512, 3)
        print(f"Sample index: {idx}")
    else:
        print(f"Generating OOD target: {args.shape}")
        if args.shape == "sphere":
            raw_pc = generate_unit_sphere_pointcloud(num_points=2048)
        elif args.shape == "cube":
            raw_pc = generate_unit_cube_pointcloud(num_points=2048)
        elif args.shape == "custom":
            if args.obj_path is None:
                raise ValueError("--obj_path must be specified for custom shape")
            raw_pc = generate_custom_obj_pointcloud(args.obj_path, num_points=2048)
        
        normalize = RandomPointNormalize(num_points=args.num_points)
        data = Data(pos=raw_pc)
        target_pos = normalize(data).pos.to(device).unsqueeze(0) # (1, num_points, 3)
        
        visualize_point_cloud(target_pos.squeeze(0), save_path=os.path.join(args.output_dir, f"{args.shape}_target.html"), show=False)

    # 3. Setup OrigamiLayer
    layer = OrigamiLayer(
        points=template_points,
        lines=template_lines,
        faces=template_faces
    ).to(device)

    # 4. Initialize thetas as learnable parameters
    thetas = nn.Parameter(torch.zeros(1, num_faces, 1, device=device))

    if target_theta_gt is not None:
        print("Ground Truth Theta available. Visualizing GT...")
        ori_gt = OrigamiObjectMatrix(template_points.cpu(), template_lines.cpu(), template_faces.cpu(), target_theta_gt.cpu().view(1, num_faces, 1))
        visualize_simulation(ori_gt, run_all_steps=True) # Optional, can be noisy in automated runs

    # 5. Setup Optimizer and Loss
    optimizer = optim.Adam([thetas], lr=args.lr)
    criterion = InvariantChamferLoss(num_iters=5)

    # 6. Optimization Loop
    losses = []
    pbar = tqdm(range(args.num_epochs))
    for epoch in pbar:
        optimizer.zero_grad()
        
        # Forward pass
        pred_points = layer(thetas, template_points)
        pred_points = pointcloud_sampling2(pred_points, faces_indices_unique, num_subdivisions=1)
        
        # Calculate Loss
        loss, aligned_pred = criterion(pred_points, target_pos) 
        # L1
        loss = loss + torch.abs(thetas).mean()*0.01
        
        # Backward pass
        loss.backward()
        optimizer.step()
        
        pbar.set_description(f"Epoch {epoch} | Loss: {loss.item():.6f}")
        losses.append(loss.item())

    print("Optimization finished.")
    print(f"Final Loss: {loss.item():.6f}")
    
    if target_theta_gt is not None:
        target_theta_gt = target_theta_gt.to(device).view(1, num_faces, 1)
        theta_diff = torch.abs(thetas - target_theta_gt).mean().item()
        print(f"Mean Theta Difference: {theta_diff:.6f}")

    # 7. Save Results
    name_prefix = args.shape
    if args.shape == "custom" and args.obj_path:
        obj_name = os.path.splitext(os.path.basename(args.obj_path))[0]
        name_prefix = f"{args.shape}_{obj_name}"

    save_name = f"{name_prefix}_result.pt"
    torch.save({
        'optimized_thetas': thetas.detach().cpu(),
        'target_theta_gt': target_theta_gt.cpu() if target_theta_gt is not None else None,
        'final_points': pred_points.detach().cpu(),
        'aligned_points': aligned_pred.detach().cpu(),
        'target_pos': target_pos.cpu(),
        'losses': losses
    }, os.path.join(args.output_dir, save_name))
    
    # Save losses to txt
    loss_txt_path = os.path.join(args.output_dir, f"{name_prefix}_loss.txt")
    with open(loss_txt_path, "w") as f:
        for l in losses:
            f.write(f"{l}\n")
    
    # Plot losses
    plot_save_path = os.path.join(args.output_dir, f"{name_prefix}_loss.png")
    plot_loss(
        losses, 
        save_path=plot_save_path, 
        title=f"Direct Optimization Progress: {args.shape}",
        label_train="Chamfer Loss"
    )

    print(f"Results saved to {args.output_dir}/{save_name}")
    print(f"Losses saved to {loss_txt_path}")

    # Final Visualization
    ori_final = OrigamiObjectMatrix(template_points.cpu(), template_lines.cpu(), template_faces.cpu(), thetas.detach().cpu())
    sim_save_path = os.path.join(args.output_dir, f"{name_prefix}_result.html")
    visualize_simulation(ori_final, num_steps=5000, run_all_steps=True, save_path=sim_save_path, show=False)

    # Comparison Visualization (point clouds)
    comp_save_path = os.path.join(args.output_dir, f"{name_prefix}_comparison.html")
    visualize_two_point_clouds(
        target_pos.squeeze(0),
        aligned_pred.squeeze(0),
        name1="Target",
        name2="Optimized",
        title=f"Target vs Optimized: {args.shape}",
        save_path=comp_save_path,
        show=False,
        show_legend=False
    )

    # Origami mesh visualization of pred_points (with target point cloud overlay)
    mesh_save_path = os.path.join(args.output_dir, f"{name_prefix}_pred_mesh.html")
    # pred_points is the folded mesh vertices; render as origami with target as overlay
    pred_mesh_points = layer(thetas, template_points)  # (1, N_vertices, 3)
    
    with torch.no_grad():
        # Get alignment parameters for the final optimized shape
        pred_points_final = pointcloud_sampling2(pred_mesh_points, faces_indices_unique, num_subdivisions=1)
        _, _, (R, t, scale) = criterion(pred_points_final, target_pos, return_transform=True)
        # Apply the transformation to the mesh vertices
        aligned_mesh_points = scale * torch.bmm(pred_mesh_points, R.transpose(1, 2)) + t

    ori_plotly_plot(
        aligned_mesh_points.squeeze(0).detach(),
        template_faces,
        save_path=mesh_save_path,
        show=False,
        pointsclound2=target_pos.squeeze(0)
    )

if __name__ == "__main__":
    train()
