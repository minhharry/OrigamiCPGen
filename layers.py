import torch
from torch import nn
from solver import run_simulation_batched, OrigamiObjectMatrix
import jax.numpy as jnp
import jax
import numpy as np

class OrigamiSolverFunction(torch.autograd.Function):
    @staticmethod
    def forward(ctx, 
                target_theta: torch.Tensor,
                points: torch.Tensor, 
                velocities: torch.Tensor, 
                lines: torch.Tensor, 
                faces: torch.Tensor, 
                rest_lengths: torch.Tensor, 
                current_theta: torch.Tensor, 
                origin_length_faces: torch.Tensor, 
                mass: float, 
                ea: float, 
                k_crease: float, 
                damping: float, 
                dt: float):
        target_theta_np = target_theta.detach().cpu().numpy()
        points_np = points.detach().cpu().numpy()
        velocities_np = velocities.detach().cpu().numpy()
        current_theta_np = current_theta.detach().cpu().numpy()
        def solve_func(th):
            return run_simulation_batched(
                jnp.array(points_np), jnp.array(velocities_np), 
                lines, faces, rest_lengths, 
                jnp.array(current_theta_np), th, 
                origin_length_faces, mass, ea, k_crease, damping, dt
            )
        target_theta_jax = jnp.array(target_theta_np)
        simulated_points_jax, vjp_fn = jax.vjp(solve_func, target_theta_jax)
        ctx.vjp_fn = vjp_fn
        ctx.save_for_backward(target_theta)
        # ctx.debug = {
        #     "points": points_np.tolist(),
        #     "velocities": velocities_np.tolist(),
        #     "current_theta": current_theta_np.tolist(),
        #     "target_theta": target_theta_np.tolist(),
        # }
        res = torch.from_numpy(np.array(simulated_points_jax)).to(target_theta.device)
        # assert res.isnan().any() == False, "NaN detected in simulation result"
        return res

    @staticmethod
    def backward(ctx, grad_output):
        target_theta, = ctx.saved_tensors
        grad_output_jax = jnp.array(grad_output.cpu().numpy())
        grad_target_theta_jax = ctx.vjp_fn(grad_output_jax)[0]
        grad_target_theta = torch.from_numpy(np.array(grad_target_theta_jax)).to(grad_output.device)
        # if grad_target_theta.isnan().any() == True:
        #     with open("temp.json", "w") as f:
        #         json.dump(ctx.debug, f)
        # assert grad_target_theta.isnan().any() == False, "NaN detected in gradient"
        if torch.isnan(grad_target_theta).any():
            print("NaN detected in gradient, applying panic gradient")
            nan_mask = torch.isnan(grad_target_theta)
            grad_target_theta[nan_mask] = 0.0
            panic_grad = target_theta
            grad_target_theta[nan_mask] += panic_grad[nan_mask]
        return grad_target_theta, None, None, None, None, None, None, None, None, None, None, None, None

class OrigamiLayer(nn.Module):
    def __init__(self, points: torch.Tensor,
                 lines: torch.Tensor,
                 faces: torch.Tensor,
                 mass: float = 1.0,
                 ea: float = 20.0,
                 k_crease: float = 0.7,
                 damping: float = 0.45,
                 dt: float = -1.0):
        super().__init__()
        self.points = points
        if self.points.dim() == 2:
            self.points = self.points.unsqueeze(0)
        assert self.points.dim() == 3, "Points must be a 3D tensor"
        self.verlocities_torch = torch.zeros_like(self.points)
        self.lines = lines
        assert self.lines.dim() == 2, "Lines must be a 2D tensor"
        self.lines_jax = jnp.array(lines.detach().clone().cpu().numpy())
        self.faces = faces
        assert self.faces.dim() == 2, "Faces must be a 2D tensor"
        self.faces_jax = jnp.array(faces.detach().clone().cpu().numpy())
        # self.target_theta = nn.Parameter(torch.zeros(self.points.shape[0], faces.shape[0], 1))
        self.current_theta_torch = torch.zeros(self.points.shape[0], faces.shape[0], 1)
        self.mass = mass
        self.ea = ea
        self.k_crease = torch.full_like(self.current_theta_torch, k_crease)
        self.k_crease_jax = jnp.array(self.k_crease.numpy())

        self.damping = damping

        self.rest_lengths = self.points[0, self.lines[:, 0]] - self.points[0, self.lines[:, 1]]
        self.rest_lengths = torch.linalg.norm(self.rest_lengths, dim=1, keepdim=True)
        self.rest_lengths_jax = jnp.array(self.rest_lengths.detach().clone().cpu().numpy())

        self.origin_length_faces = self.points[0, self.faces[:, 2]] - self.points[0, self.faces[:, 3]]
        self.origin_length_faces = torch.linalg.norm(self.origin_length_faces, dim=1, keepdim=True)
        self.origin_length_faces_jax = jnp.array(self.origin_length_faces.detach().clone().cpu().numpy())
        if dt < 0.0:
            min_len = float(torch.min(self.rest_lengths))
            self.dt = 1.0 / (2.0 * np.pi * np.sqrt(self.ea / min_len))
        else:
            self.dt = dt
        
    def forward(self, target_theta_torch: torch.Tensor, points_torch: torch.Tensor):
        """
            points_torch: [B, N, 3]
        """
        batch_size = points_torch.shape[0]
        
        velocities = self.verlocities_torch.expand(batch_size, -1, -1)
        current_theta = self.current_theta_torch.expand(batch_size, -1, -1)
        k_crease = jnp.tile(self.k_crease_jax, (batch_size, 1, 1))

        return OrigamiSolverFunction.apply(
            target_theta_torch,
            points_torch,
            velocities,
            self.lines_jax,
            self.faces_jax,
            self.rest_lengths_jax,
            current_theta,
            self.origin_length_faces_jax,
            self.mass,
            self.ea,
            k_crease,
            self.damping,
            self.dt
        )
    
class OrigamiLayer2(nn.Module):
    def __init__(self, points: torch.Tensor,
                 lines: torch.Tensor,
                 faces: torch.Tensor,
                 mass: float = 1.0,
                 ea: float = 20.0,
                 k_crease: float = 0.7,
                 damping: float = 0.45,
                 dt: float = -1.0,
                 run_all_steps: bool = False):
        super().__init__()
        self.lines = lines
        self.faces = faces
        self.mass = mass
        self.ea = ea
        self.k_crease = k_crease
        self.damping = damping
        self.dt = dt
        self.run_all_steps = run_all_steps
        
    def forward(self, target_theta_torch: torch.Tensor, points_torch: torch.Tensor):
        ori = OrigamiObjectMatrix(points_torch, self.lines, self.faces, target_theta_torch, self.mass, self.ea, self.k_crease, self.damping, 1.0, self.dt)
        if self.run_all_steps:
            for i in range(3000):
                ori.step()
        else:
            for i in range(3000):
                if not ori.step():
                    break
        return ori.points

class OrigamiLayer3(nn.Module):
    @staticmethod
    def _step(
        points: torch.Tensor,
        velocities: torch.Tensor,
        theta: torch.Tensor,
        target_theta: torch.Tensor,
        lines: torch.Tensor,
        faces: torch.Tensor,
        rest_lengths: torch.Tensor,
        ea_rest_lengths: torch.Tensor,
        origin_length: torch.Tensor,
        k_crease: torch.Tensor,
        damping_coef: torch.Tensor,
        mass: float,
        dt: float,
        num_points: int,
    ):
        """Pure functional step for origami simulation, compatible with torch.compile."""
        batch_size = points.shape[0]
        
        line_idx0 = lines[:, 0]
        line_idx1 = lines[:, 1]
        face_idx0 = faces[:, 0]
        face_idx1 = faces[:, 1]
        face_idx2 = faces[:, 2]
        face_idx3 = faces[:, 3]
        
        # Initialize forces
        total_forces = torch.zeros_like(points)
        
        point1 = points[:, line_idx0]
        point2 = points[:, line_idx1]

        # Fold force calculation
        p1 = points[:, face_idx0]
        p2 = points[:, face_idx1]
        p3 = points[:, face_idx2]
        p4 = points[:, face_idx3]

        vec_p3p1 = p1 - p3
        vec_p3p2 = p2 - p3
        vec_p3p4 = p4 - p3
        vec_n1 = torch.cross(vec_p3p1, vec_p3p4, dim=2)
        vec_n2 = torch.cross(vec_p3p4, vec_p3p2, dim=2)

        lensq_n1 = (vec_n1**2).sum(dim=2, keepdim=True)
        lensq_n2 = (vec_n2**2).sum(dim=2, keepdim=True)
        lensq_n1 = torch.clamp(lensq_n1, min=1e-6)
        lensq_n2 = torch.clamp(lensq_n2, min=1e-6)
        
        len_p3p4 = torch.linalg.norm(vec_p3p4, dim=2, keepdim=True)
        len_p3p4 = torch.clamp(len_p3p4, min=1e-6)
        
        dotNormals = (vec_n1 * vec_n2).sum(dim=2, keepdim=True)
        cross_n1_n2 = torch.linalg.cross(vec_n1, vec_n2, dim=2)
        y = (cross_n1_n2 * vec_p3p4).sum(dim=2, keepdim=True) / len_p3p4
        
        computed_theta = torch.atan2(y, dotNormals)

        diff = computed_theta - theta
        diff = torch.remainder(diff + torch.pi, 2 * torch.pi) - torch.pi
        new_theta = theta + diff
        
        delta_theta = new_theta - target_theta
        force_factor = -k_crease * origin_length * delta_theta * len_p3p4
        
        p1_forces_vectors = force_factor * (vec_n1 / lensq_n1)
        p2_forces_vectors = force_factor * (vec_n2 / lensq_n2)
        
        lensq_p3p4 = (vec_p3p4**2).sum(dim=2, keepdim=True)
        lensq_p3p4 = torch.clamp(lensq_p3p4, min=1e-6)

        u1 = (vec_p3p1 * vec_p3p4).sum(dim=2, keepdim=True) / lensq_p3p4
        u2 = (vec_p3p2 * vec_p3p4).sum(dim=2, keepdim=True) / lensq_p3p4

        p3_forces_vectors = -((1 - u1) * p1_forces_vectors + (1 - u2) * p2_forces_vectors)
        p4_forces_vectors = -(u1 * p1_forces_vectors + u2 * p2_forces_vectors)

        # Use index_add_ for force accumulation
        total_forces.index_add_(1, face_idx0, p1_forces_vectors)
        total_forces.index_add_(1, face_idx1, p2_forces_vectors)
        total_forces.index_add_(1, face_idx2, p3_forces_vectors)
        total_forces.index_add_(1, face_idx3, p4_forces_vectors)

        # Spring forces
        spring_vectors = point2 - point1
        current_lengths = torch.linalg.norm(spring_vectors, dim=2, keepdim=True)
        current_lengths = torch.clamp(current_lengths, min=1e-3)
        displacements = current_lengths - rest_lengths
        force_magnitudes = -ea_rest_lengths * displacements
        force_vectors = force_magnitudes * (spring_vectors / current_lengths)

        total_forces.index_add_(1, line_idx1, force_vectors)
        total_forces.index_add_(1, line_idx0, -force_vectors)

        # Damping force
        point1velocity = velocities[:, line_idx0]
        point2velocity = velocities[:, line_idx1]
        damping_force = damping_coef * (point2velocity - point1velocity)
        total_forces.index_add_(1, line_idx0, damping_force)
        total_forces.index_add_(1, line_idx1, -damping_force)
        
        # Integration
        accelerations = total_forces / mass
        new_velocities = velocities + accelerations * dt
        new_points = points + new_velocities * dt
        
        return new_points, new_velocities, new_theta

    def __init__(self, points: torch.Tensor,
                 lines: torch.Tensor,
                 faces: torch.Tensor,
                 mass: float = 1.0,
                 ea: float = 20.0,
                 k_crease: float = 0.7,
                 damping: float = 0.45,
                 dt: float = -1.0,
                 run_all_steps: bool = False,
                 num_steps: int = 3000,
                 fold_percent: float = 1.0,
                 k_facet: float = 0.7,
                 compile_step: bool = True):
        super().__init__()
        self.register_buffer('lines', lines)
        self.register_buffer('faces', faces)
        self.mass = mass
        self.ea = ea
        self.base_k_crease = k_crease
        self.k_facet = k_facet
        self.damping = damping
        self.dt = dt
        self.run_all_steps = run_all_steps
        self.num_steps = num_steps
        self.fold_percent = fold_percent
        
        # Handle both 2D [N, 3] and 3D [B, N, 3] points input
        if points.dim() == 3:
            points_2d = points[0]  # Use first batch element for computing constants
        else:
            points_2d = points
        
        # Pre-compute rest lengths from initial points (use CPU indices)
        lines_cpu = lines.cpu()
        p1 = points_2d[lines_cpu[:, 0]]
        p2 = points_2d[lines_cpu[:, 1]]
        rest_lengths = torch.norm(p2 - p1, dim=1, keepdim=True)
        self.register_buffer('rest_lengths', rest_lengths)
        
        ea_rest_lengths = ea / rest_lengths
        self.register_buffer('ea_rest_lengths', ea_rest_lengths)
        
        # Pre-compute origin length for faces
        faces_cpu = faces.cpu()
        origin_length = torch.norm(points_2d[faces_cpu[:, 2]] - points_2d[faces_cpu[:, 3]], dim=1, keepdim=True)
        self.register_buffer('origin_length', origin_length)
        
        # Pre-compute damping coefficient
        damping_coef = 2.0 * damping * torch.sqrt(ea_rest_lengths)
        self.register_buffer('damping_coef', damping_coef)
        
        # Compute dt if not provided
        if dt < 0.0:
            import math
            min_len = float(torch.min(rest_lengths))
            self.dt = 1.0 / (2.0 * math.pi * math.sqrt(ea / min_len))
        
        self.num_points = points_2d.shape[0]
        
        # Compile the step function
        if compile_step:
            self._compiled_step = torch.compile(OrigamiLayer2._step)
        else:
            self._compiled_step = OrigamiLayer2._step
        
    def forward(self, target_theta_torch: torch.Tensor, points_torch: torch.Tensor):
        """
        Args:
            target_theta_torch: [B, num_faces, 1] target fold angles
            points_torch: [B, N, 3] initial point positions
        Returns:
            [B, N, 3] final point positions after simulation
        """
        batch_size = points_torch.shape[0]
        
        # Prepare target theta with fold_percent
        target_theta = target_theta_torch * self.fold_percent
        
        # Prepare k_crease (with k_facet for small angles)
        k_crease = torch.full_like(target_theta, self.base_k_crease)
        k_crease = torch.where(torch.abs(target_theta) <= 0.01, self.k_facet, k_crease)
        
        # Initialize state
        points = points_torch.clone()
        velocities = torch.zeros_like(points)
        theta = torch.zeros_like(target_theta)
        
        # Run simulation for fixed number of steps
        for _ in range(self.num_steps):
            points, velocities, theta = self._compiled_step(
                points,
                velocities,
                theta,
                target_theta,
                self.lines,
                self.faces,
                self.rest_lengths,
                self.ea_rest_lengths,
                self.origin_length,
                k_crease,
                self.damping_coef,
                self.mass,
                self.dt,
                self.num_points,
            )
            if not self.run_all_steps:
                if torch.abs(torch.max(velocities)).item() < 1e-4:
                    break
        
        return points


if __name__ == "__main__":
    from torchinfo import summary
    import json
    # points = torch.tensor([
    #     [-1., 0., 0.], [0.3, -2., 0.], [1., 0., 0.], [-0.5, 1.5, 0.],
    # ])

    # lines = torch.tensor([
    #     [0, 1],
    #     [0, 2],
    #     [0, 3],
    #     [1, 2],
    #     [2, 3],
    # ])

    # faces_indices = torch.tensor([
    #     [3, 1, 2, 0] # p1, p2, p3, p4, p3p4 is the crease
    # ])
    # target_theta = torch.tensor([
    #     [3.10], # ~pi for valley fold, -pi for mountain fold, 0 for no fold, and everything in between, corresponding to the crease p3p4
    # ])

    def load_data():
        with open(r"test_fold\box_boat.json", "r") as f:
            data = json.load(f)

        points, edges, faces, target_theta = [], [], [], []
        for key, node in data["nodes"].items():
            points.append([node[0], node[1], 0.0])

        for edge in data["edges"]:
            edges.append([edge["u"], edge["v"]])
            if edge["attributes"][0] is not None and edge["attributes"][1] is not None and edge["attributes"][2] is not None and edge["attributes"][3] is not None:
                faces.append([edge["attributes"][0], edge["attributes"][1], edge["attributes"][2], edge["attributes"][3]])
                target_theta.append([edge["value"]])

        points = torch.tensor(points, dtype=torch.float32)
        edges = torch.tensor(edges, dtype=torch.long)
        faces = torch.tensor(faces, dtype=torch.long)
        target_theta = torch.tensor(target_theta, dtype=torch.float32)
        return points, edges, faces, target_theta

    points, lines, faces_indices, target_theta = load_data()
    
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    points = points.to(device)
    lines = lines.to(device)
    faces_indices = faces_indices.to(device)
    target_theta = target_theta.to(device)

    model = OrigamiLayer(points, lines, faces_indices).to(device)
    summary(model)
    model2 = OrigamiLayer2(points, lines, faces_indices, run_all_steps=True).to(device)
    summary(model2)
    points = points.unsqueeze(0)
    target_theta = target_theta.unsqueeze(0)
    t1 = target_theta.clone().detach().requires_grad_(True)
    p1 = points.clone().detach()
    t2 = target_theta.clone().detach().requires_grad_(True)
    p2 = points.clone().detach()

    points1 = model(t1, p1)
    points2 = model2(t2, p2)
    print(points1.shape, points2.shape)
    print("Max points error: ", torch.max(torch.abs(points1 - points2)).item())

    loss1 = (points1 ** 2).sum()
    loss2 = (points2 ** 2).sum()
    
    print(f"Loss 1: {loss1.item()}")
    print(f"Loss 2: {loss2.item()}")
    
    loss1.backward()
    loss2.backward()
    g1 = t1.grad
    g2 = t2.grad
    if torch.isnan(g1).any():
        print("NaNs in g1")
    if torch.isnan(g2).any():
        print("NaNs in g2")
    diff = (g1 - g2).abs()
    print(f"Max grad error: {diff.max().item()}")
