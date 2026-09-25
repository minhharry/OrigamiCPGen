import glob
import os
import random
import torch
from torch.utils.data import Dataset
from data import get_data_extended, get_data_extended_rotations
from tqdm import tqdm
from layers import OrigamiLayer
from util import pointcloud_sampling2, pointcloud_sampling3
import torch_geometric.transforms as T
from torch_geometric.data import Data


class OrigamiDataset(Dataset):
    def __init__(self, root_dir, num_subdivisions=4, num_random_points_pool=32, cache_path="./cache/OrigamiDatasetCache.pt"):
        self.root_dir = root_dir
        self.num_subdivisions = num_subdivisions
        self.num_random_points_pool = num_random_points_pool
        self.json_files = sorted(glob.glob(root_dir+"/**/*.json", recursive=True))
        
        if not self.json_files:
            raise ValueError(f"No json files found in {root_dir}")

        first_file = self.json_files[0]
        self.points, self.lines, self.faces, _, self.faces_indices_unique = get_data_extended(first_file)
        
        self.points = self.points
        self.lines = self.lines
        self.faces = self.faces
        self.faces_indices_unique = self.faces_indices_unique

        # Initialize solver for Ground Truth generation
        points_expanded = self.points.unsqueeze(0) 
        self.solver = OrigamiLayer(points_expanded, self.lines, self.faces)

        self.points_gt_list = []
        self.target_theta_list = []

        if os.path.exists(cache_path):
            cache = torch.load(cache_path)
            self.points_gt_list = cache['points_gt_list']
            self.target_theta_list = cache['target_theta_list']
            if 'json_files' in cache:
                self.json_files = cache['json_files']
            print("Loaded pre-computed ground truth from cache.")
            print(f"Loaded {len(self.json_files)} samples.")

        else:
            print("Pre-computing ground truth...")
            for json_file in tqdm(self.json_files):
                sample_list = get_data_extended_rotations(json_file)
                for sample in sample_list:
                    _, _, _, target_theta, _ = sample
                    
                    for sign in [1.0, -1.0]:
                        signed_theta = (target_theta * sign).unsqueeze(0) # (1, F, 1)

                        with torch.no_grad():
                            points_gt = self.solver(signed_theta, points_expanded)
                        
                        self.points_gt_list.append(points_gt.cpu())
                        self.target_theta_list.append(signed_theta.cpu())
            
            if not os.path.exists(os.path.dirname(cache_path)):
                os.makedirs(os.path.dirname(cache_path))
            torch.save({
                'json_files': self.json_files,
                'points_gt_list': self.points_gt_list,
                'target_theta_list': self.target_theta_list
            }, cache_path)
            print(f"Loaded {len(self.json_files)} samples.")
            print(f"Saved pre-computed ground truth to {cache_path}")

    def __len__(self):
        return len(self.target_theta_list)

    def __getitem__(self, idx):        
        points_gt = self.points_gt_list[idx].to(self.device)
        
        # Sampling at runtime
        points_gt_sampling = pointcloud_sampling2(points_gt, self.faces_indices_unique, num_subdivisions=self.num_subdivisions)
        pool = pointcloud_sampling3(points_gt, self.faces_indices_unique, num_random_points=self.num_random_points_pool)
        
        num_points_total = pool.shape[1]
        indices = torch.randperm(num_points_total)[:256]
        input_points = pool[:, indices, :]
        
        return input_points.squeeze(0), points_gt_sampling.squeeze(0), self.target_theta_list[idx].squeeze(0), self.json_files[idx // 8]

class PhysicEngineDataset(Dataset):
    def __init__(self, root_dir:str, device:str='cpu', cache_path:str="./cache/PhysicEngineDatasetCache.pt", shuffle_seed:int|None=None):
        self.root_dir = root_dir
        self.device = device
        self.json_files = sorted(glob.glob(root_dir+"/**/*.json", recursive=True))
        
        if not self.json_files:
            raise ValueError(f"No json files found in {root_dir}")

        first_file = self.json_files[0]
        self.points, self.lines, self.faces, _, self.faces_indices_unique = get_data_extended(first_file)
        
        self.points = self.points.to(device)
        self.lines = self.lines.to(device)
        self.faces = self.faces.to(device)
        self.faces_indices_unique = self.faces_indices_unique.to(device)

        # Initialize solver for Ground Truth generation
        points_expanded = self.points.unsqueeze(0) 
        self.solver = OrigamiLayer(points_expanded, self.lines, self.faces).to(device)

        self.points_gt_list = []
        self.target_theta_list = []

        self.percents = [-1.0, -0.5, 0.5, 1.0]
        self.num_scales = len(self.percents)  
        self.num_rotations = 4
        
        self.block_size = self.num_rotations * self.num_scales
        if os.path.exists(cache_path):
            cache = torch.load(cache_path)
            self.points_gt_list = cache['points_gt_list']
            self.target_theta_list = cache['target_theta_list']
            if 'json_files' in cache:
                self.json_files = cache['json_files']
            print("Loaded pre-computed ground truth.")
            print(f"Loaded {len(self.json_files)} samples.")
        else:
            print("Pre-computing ground truth...")
            if not os.path.exists(os.path.dirname(cache_path)):
                os.makedirs(os.path.dirname(cache_path))
            scales = torch.tensor(self.percents, dtype=torch.float32).to(device) 
            self.pass_json_files = []
            for file_idx, json_file in enumerate(tqdm(self.json_files)):
                sample_list = get_data_extended_rotations(json_file)
                all_thetas = []
                for sample in sample_list:
                    _, _, _, target_theta, _ = sample
                    target_theta = target_theta.to(device) 
                    rotation_thetas = target_theta.unsqueeze(0) * scales.view(self.num_scales, 1, 1)
                    all_thetas.append(rotation_thetas)
                batch_theta = torch.cat(all_thetas, dim=0)
                if batch_theta.isnan().any() == True:
                    print(f"NaN detected in {json_file}, skip this file")
                    continue

                if batch_theta.max() > 3.5 or batch_theta.min() < -3.5:
                    print(f"Angle too large in {json_file}, skip this file")
                    continue

                self.block_size = self.num_rotations * self.num_scales
                batch_points = points_expanded.expand(self.block_size, -1, -1)

                with torch.no_grad():
                    batch_points_gt = self.solver(batch_theta, batch_points)
                
                if batch_points_gt.isnan().any() == True:
                    print(f"NaN detected in {json_file}, skip this file")
                    continue

                for i in range(self.block_size):
                    self.target_theta_list.append(batch_theta[i].squeeze(-1).cpu())
                    self.points_gt_list.append(batch_points_gt[i].cpu())
                
                self.pass_json_files.append(json_file)
                if len(self.pass_json_files) % 1000 == 0:
                    torch.save({
                        'json_files': self.pass_json_files,
                        'points_gt_list': self.points_gt_list,
                        'target_theta_list': self.target_theta_list
                    }, cache_path)

            torch.save({
                'json_files': self.pass_json_files,
                'points_gt_list': self.points_gt_list,
                'target_theta_list': self.target_theta_list
            }, cache_path)
            self.json_files = self.pass_json_files
            
            print(f"Loaded {len(self.json_files)} samples.")
            print(f"Saved pre-computed ground truth to {cache_path}")
        
        if shuffle_seed is not None:
            blocks_a = [self.points_gt_list[i:i+self.block_size] for i in range(0, len(self.points_gt_list), self.block_size)]
            blocks_b = [self.target_theta_list[i:i+self.block_size] for i in range(0, len(self.target_theta_list), self.block_size)]

            combined = list(zip(blocks_a, blocks_b, self.json_files))
            random.Random(shuffle_seed).shuffle(combined)
            blocks_a, blocks_b, self.json_files = zip(*combined)

            self.points_gt_list = [item for sublist in blocks_a for item in sublist]
            self.target_theta_list = [item for sublist in blocks_b for item in sublist]

    def __len__(self):
        return len(self.target_theta_list)

    def __getitem__(self, idx):
        num_rotate = (idx % self.block_size) // self.num_scales
        percentage = self.percents[(idx % self.block_size) % self.num_scales]

        return self.points_gt_list[idx], self.target_theta_list[idx], self.json_files[idx//self.block_size], num_rotate, percentage

class RandomPointNormalize(object):
    """
    1. Downsamples point cloud via Random Sampling (exactly K points).
    2. Centers the cloud at (0,0,0).
    3. Scales the cloud to fit within a unit sphere (max norm = 1).
    """
    def __init__(self, num_points):
        self.num_points = num_points

    def __call__(self, data):
        pos = data.pos

        # 1. Density Normalization (Random Sampling)
        if pos.size(0) > self.num_points:
            indices = torch.randperm(pos.size(0), device=pos.device)[:self.num_points]
            pos = pos[indices]
        elif pos.size(0) < self.num_points:
            indices = torch.randint(0, pos.size(0), (self.num_points,), device=pos.device)
            pos = pos[indices]
            
        # 2. Center at origin
        pos = pos - pos.mean(dim=0)
        
        # 3. Size Normalization (Unit Sphere)
        max_dist = torch.max(torch.norm(pos, dim=1))
        if max_dist > 0:
            pos = pos / max_dist
        
        data.pos = pos
        return data

class PhysicEngineDatasetPTU(Dataset):
    def __init__(self, cache_path:str="./cache/PhysicEngineDatasetCache.pt", shuffle_seed:int|None=None):
        assert os.path.exists(cache_path) == True, "Cache file does not exist."
        assert os.path.exists('test_fold/template_9x9.json') == True, "Template file does not exist."
        self.points, self.lines, self.faces, _, self.faces_indices_unique = get_data_extended('test_fold/template_9x9.json')
        cache = torch.load(cache_path)
        self.points_gt_list = cache['points_gt_list']
        self.target_theta_list = cache['target_theta_list']
        self.json_files = cache['json_files']
        print("Loaded pre-computed ground truth from cache.")
        print(f"Loaded {len(self.json_files)} samples.")
        self.block_size = 16
        if shuffle_seed is not None:
            blocks_a = [self.points_gt_list[i:i+self.block_size] for i in range(0, len(self.points_gt_list), self.block_size)]
            blocks_b = [self.target_theta_list[i:i+self.block_size] for i in range(0, len(self.target_theta_list), self.block_size)]
            combined = list(zip(blocks_a, blocks_b, self.json_files))
            random.Random(shuffle_seed).shuffle(combined)
            blocks_a, blocks_b, self.json_files = zip(*combined)
            self.points_gt_list = [item for sublist in blocks_a for item in sublist]
            self.target_theta_list = [item for sublist in blocks_b for item in sublist]

        self.transform_chain = T.Compose([
            RandomPointNormalize(num_points=512)
        ])

    
    def __len__(self):
        return len(self.target_theta_list)
    
    def __getitem__(self, idx):
        points_sampling = pointcloud_sampling3(self.points_gt_list[idx].unsqueeze(0), self.faces_indices_unique, num_random_points=16) 
        data = Data(pos=points_sampling.squeeze(0))
        data = self.transform_chain(data).pos
        
        return data, self.target_theta_list[idx], self.json_files[idx//self.block_size]

class PhysicEngineDatasetSMT(Dataset):
    def __init__(self, cache_folder:str="./cache", cache_filename_prefix:str="sim_cache_", shuffle_seed:int|None=None):
        assert os.path.exists('test_fold/template_9x9.json') == True, "Template file does not exist."
        self.points, self.lines, self.faces, _, self.faces_indices_unique = get_data_extended('test_fold/template_9x9.json')
        cache_files = [f for f in os.listdir(cache_folder) if f.startswith(cache_filename_prefix)]
        print(f"Found {len(cache_files)} cache files. Files:", cache_files)
        self.points_gt_list = []
        self.target_theta_list = []
        for cache_file in cache_files:
            cache = torch.load(os.path.join(cache_folder, cache_file))
            self.points_gt_list.extend(cache['points_gt_list'])
            self.target_theta_list.extend(cache['target_theta_list'])
        print(torch.stack(self.target_theta_list).unique())

        print("Loaded pre-computed ground truth from cache.")
        print(f"Loaded {len(self.points_gt_list)} pairs (Point Cloud & Theta).")
        self.block_size = 16
        if shuffle_seed is not None:
            blocks_a = [self.points_gt_list[i:i+self.block_size] for i in range(0, len(self.points_gt_list), self.block_size)]
            blocks_b = [self.target_theta_list[i:i+self.block_size] for i in range(0, len(self.target_theta_list), self.block_size)]
            combined = list(zip(blocks_a, blocks_b))
            random.Random(shuffle_seed).shuffle(combined)
            blocks_a, blocks_b = zip(*combined)
            self.points_gt_list = [item for sublist in blocks_a for item in sublist]
            self.target_theta_list = [item for sublist in blocks_b for item in sublist]

        self.transform_chain = T.Compose([
            RandomPointNormalize(num_points=512)
        ])

    
    def __len__(self):
        return len(self.target_theta_list)
    
    def __getitem__(self, idx):
        points_sampling = pointcloud_sampling3(self.points_gt_list[idx].unsqueeze(0), self.faces_indices_unique, num_random_points=16) 
        data = Data(pos=points_sampling.squeeze(0))
        data = self.transform_chain(data).pos
        
        return data, self.target_theta_list[idx]

if __name__ == "__main__":
    print("Dataset!")