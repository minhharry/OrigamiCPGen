import torch
import json
import os
from torch.utils.data import Dataset
from rotate_graph import get_target_theta_permutation, rotate_graph_target_theta

class IntegerProgrammingDataset(Dataset):
    """
    A PyTorch Dataset for loading compressed graph data.
    Each sample contains target_theta extracted from the template structure.
    """
    def __init__(self, target_theta_path='filtered_data.pt'):
        self.target_thetas = torch.load(target_theta_path)
        torch.manual_seed(42)
        n_rows = self.target_thetas.size(0)
        indices = torch.randperm(n_rows)
        self.target_thetas = self.target_thetas[indices]
        print(self.target_thetas.shape)
        print(self.target_thetas.unique())
        print(self.target_thetas[0].unsqueeze(-1)*torch.pi/4)
    
    def __len__(self):
        return len(self.target_thetas)

    def __getitem__(self, idx):
        return torch.clamp(self.target_thetas[idx].unsqueeze(-1)*torch.pi/4, -3.14, 3.14)

    def get_batch(self, start, end):
        return torch.clamp(self.target_thetas[start:end].unsqueeze(-1)*torch.pi/4, -3.14, 3.14)

if __name__ == "__main__":
    import argparse
    import os
    from solver import OrigamiObjectMatrixJax
    from data import get_data_extended
    from tqdm import tqdm
    
    parser = argparse.ArgumentParser(description="Precompute simulation point clouds for IntegerProgrammingDataset")
    parser.add_argument("--batch_size", type=int, default=128, help="Batch size for JAX simulation")
    parser.add_argument("--num_steps", type=int, default=5000, help="Number of simulation steps")
    parser.add_argument("--output_dir", type=str, default="simulation_cache", help="Directory to save .pt files")
    parser.add_argument("--save_every", type=int, default=10240, help="Number of samples per .pt file")
    parser.add_argument("--template", type=str, default='template_9x9.json', help="Template file")
    parser.add_argument("--theta_path", type=str, default='filtered_data.pt', help="Path to target thetas")
    parser.add_argument("--start_batch", type=int, default=0, help="Starting batch index")
    args = parser.parse_args()

    # Load dataset
    ds = IntegerProgrammingDataset(args.theta_path)
    dataset_size = len(ds)
    print(f"Dataset size: {dataset_size}")
    
    # Load template data
    points, edges, faces, _, _ = get_data_extended(args.template)
    
    os.makedirs(args.output_dir, exist_ok=True)

    target_theta_list = []
    points_gt_list = []
    file_index = (args.start_batch * args.batch_size * 16) // args.save_every

    # Load template JSON for permutation computation
    with open(args.template, 'r') as f:
        template_json = json.load(f)
    
    perm90 = get_target_theta_permutation(template_json)
    perm0 = torch.arange(len(perm90))
    perm180 = perm90[perm90]
    perm270 = perm90[perm180]
    
    rot_perms = [perm0, perm90, perm180, perm270]
    multipliers = [-1.0, -0.5, 0.5, 1.0]

    print(f"Starting precomputation with batch size {args.batch_size}...")
    print(f"Augmenting with 4 rotations and 4 multipliers (16x total samples)")
    
    # Loop through the dataset in batches
    start_idx = args.start_batch * args.batch_size
    for i in tqdm(range(start_idx, dataset_size, args.batch_size)):
        end = min(i + args.batch_size, dataset_size)
        current_batch_size = end - i
        
        # Get original batch of target thetas
        target_thetas_batch_orig = ds.get_batch(i, end)
        points_batched = points.unsqueeze(0).repeat(current_batch_size, 1, 1)

        # Buffer to collect 16 variants for each sample in this batch
        batch_variants_theta = [[] for _ in range(current_batch_size)]
        batch_variants_points = [[] for _ in range(current_batch_size)]

        for mult in multipliers:
            for perm in rot_perms:
                # Apply rotation and scaling
                target_thetas_batch = rotate_graph_target_theta(target_thetas_batch_orig, perm) * mult
                
                # Initialize and run JAX simulation
                ori_jax = OrigamiObjectMatrixJax(points_batched, edges, faces, target_thetas_batch)
                final_points = ori_jax.run_steps(num_steps=args.num_steps) # [batch, 81, 3]
                
                # Move results to CPU
                final_points_cpu = final_points.cpu()
                target_thetas_cpu = target_thetas_batch.squeeze(-1).cpu() # [batch, 176]
                
                # Store in buffer (temporarily separated by variant)
                for b in range(current_batch_size):
                    batch_variants_theta[b].append(target_thetas_cpu[b])
                    batch_variants_points[b].append(final_points_cpu[b])

        # Flatten buffer into the main collection lists, grouping variants for each sample
        for b in range(current_batch_size):
            for v_theta, v_points in zip(batch_variants_theta[b], batch_variants_points[b]):
                target_theta_list.append(v_theta)
                points_gt_list.append(v_points)
                
                # Save whenever we reach the 'save_every' threshold
                if len(target_theta_list) >= args.save_every:
                    save_data = {
                        'target_theta_list': target_theta_list[:args.save_every],
                        'points_gt_list': points_gt_list[:args.save_every]
                    }
                    save_path = os.path.join(args.output_dir, f"sim_cache_{file_index:05d}.pt")
                    torch.save(save_data, save_path)
                    
                    # Remove saved samples and move to next file index
                    target_theta_list = target_theta_list[args.save_every:]
                    points_gt_list = points_gt_list[args.save_every:]
                    file_index += 1

    # Save any remaining samples in the final chunk
    if len(target_theta_list) > 0:
        save_data = {
            'target_theta_list': target_theta_list,
            'points_gt_list': points_gt_list
        }
        save_path = os.path.join(args.output_dir, f"sim_cache_{file_index:05d}.pt")
        torch.save(save_data, save_path)
        print(f"Saved remaining {len(target_theta_list)} samples to {save_path}")

    print(f"Precomputation complete. Total files saved: {file_index + (1 if len(target_theta_list) > 0 else 0)}")
    print(f"Files are located in: {os.path.abspath(args.output_dir)}")


    