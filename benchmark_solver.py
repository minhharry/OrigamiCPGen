import torch
import time
import numpy as np
import jax
import jax.numpy as jnp
import pandas as pd
from solver import OrigamiObjectMatrix, OrigamiObjectMatrixJax, run_simulation_batched as jax_sim_func
from data import get_data_extended
import argparse
import os

def run_jax_benchmark(points, edges, faces, target_theta, batch_size, num_steps):
    """Runs JAX benchmark for forward and backward passes."""
    # Prepare data for JAX
    batched_points_jax = points.clone().unsqueeze(0).repeat(batch_size, 1, 1)
    batched_theta_jax = target_theta.clone().unsqueeze(0).repeat(batch_size, 1, 1)
    ori_jax = OrigamiObjectMatrixJax(batched_points_jax, edges, faces, batched_theta_jax)
    
    # 1. JAX Forward - First run (includes compilation)
    start_jax_fwd_jit = time.perf_counter()
    _ = ori_jax.run_steps(num_steps=num_steps)
    jax.block_until_ready(_)
    fwd_first_run_time = time.perf_counter() - start_jax_fwd_jit

    # 2. JAX Forward - Second run (pure execution)
    start_jax_fwd = time.perf_counter()
    jax_out = ori_jax.run_steps(num_steps=num_steps)
    jax.block_until_ready(jax_out)
    jax_fwd_time = time.perf_counter() - start_jax_fwd
    
    # Pure JIT time is the difference
    jax_fwd_jit_time = max(0, fwd_first_run_time - jax_fwd_time)

    # 3. JAX Backward (VJP) Setup
    params = (
        ori_jax.lines_jax, ori_jax.faces_jax, ori_jax.rest_lengths, 
        ori_jax.theta_jax, ori_jax.origin_length_faces, 
        ori_jax.mass, ori_jax.ea, ori_jax.k_crease_jax, ori_jax.damping, ori_jax.dt
    )
    
    @jax.jit
    def jax_loss_fn(th):
        res = jax_sim_func(
            ori_jax.points_jax, ori_jax.velocities_jax, 
            params[0], params[1], params[2], params[3], th,
            params[4], params[5], params[6], params[7], params[8], params[9],
            num_steps=num_steps
        )
        return jnp.sum(res)

    grad_fn = jax.jit(jax.grad(jax_loss_fn))
    
    # 4. JAX Backward - First run (includes compilation)
    start_jax_bwd_jit = time.perf_counter()
    _ = grad_fn(ori_jax.target_theta_jax)
    jax.block_until_ready(_)
    bwd_first_run_time = time.perf_counter() - start_jax_bwd_jit
    
    # 5. JAX Backward - Second run (pure execution)
    start_jax_bwd = time.perf_counter()
    jax_grad = grad_fn(ori_jax.target_theta_jax)
    jax.block_until_ready(jax_grad)
    jax_bwd_time = time.perf_counter() - start_jax_bwd
    
    # Pure JIT time is the difference
    jax_bwd_jit_time = max(0, bwd_first_run_time - jax_bwd_time)

    return {
        "jax_fwd": jax_fwd_time,
        "jax_fwd_jit": jax_fwd_jit_time,
        "jax_bwd": jax_bwd_time,
        "jax_bwd_jit": jax_bwd_jit_time
    }

def clear_jax_memory():
    """Attempts to free JAX memory to prevent OOM errors in loops."""
    import jax
    jax.clear_caches()
    if hasattr(jax, 'clear_backends'):
        try:
            jax.clear_backends()
        except:
            pass

def run_pytorch_benchmark(points, edges, faces, target_theta, batch_size, num_steps, device):
    """Runs PyTorch benchmark for forward and backward passes on a specific device."""
    batched_points_pt = points.clone().unsqueeze(0).repeat(batch_size, 1, 1).to(device)
    batched_theta_pt = target_theta.clone().unsqueeze(0).repeat(batch_size, 1, 1).to(device).requires_grad_(True)
    
    ori_pt = OrigamiObjectMatrix(batched_points_pt, edges.to(device), faces.to(device), batched_theta_pt)
    
    # PyTorch Forward
    start_pt_fwd = time.perf_counter()
    for _ in range(num_steps):
        ori_pt.step()
    if device == "cuda":
        torch.cuda.synchronize()
    fwd_time = time.perf_counter() - start_pt_fwd
    
    # PyTorch Backward
    try:
        loss = ori_pt.points.sum()
        start_pt_bwd = time.perf_counter()
        loss.backward()
        if device == "cuda":
            torch.cuda.synchronize()
        bwd_time = time.perf_counter() - start_pt_bwd
    except Exception as e:
        print(f"  PT {device.upper()} Bwd Failed: {e}")
        bwd_time = float('nan')
    
    return {
        f"pt_{device}_fwd": fwd_time,
        f"pt_{device}_bwd": bwd_time
    }

def benchmark():
    parser = argparse.ArgumentParser(description="Benchmark Origami Solver (PyTorch vs JAX)")
    parser.add_argument("--json_path", type=str, default="test_fold/test9x9.json", help="Path to the crease pattern JSON")
    parser.add_argument("--output_csv", type=str, default="benchmark_results.csv", help="Path to save CSV results")
    parser.add_argument("--batch_sizes", type=int, nargs="+", default=[1, 2, 4, 8, 16, 32], help="Batch sizes to benchmark")
    parser.add_argument("--steps", type=int, nargs="+", default=[500, 1000, 2000, 3000, 5000, 10000], help="Number of steps to benchmark")
    args = parser.parse_args()

    print(f"Benchmarking with pattern: {args.json_path}")
    print(f"PyTorch Device(s): CPU {'+ CUDA' if torch.cuda.is_available() else ''}")
    print(f"JAX Device: {jax.devices()[0].device_kind}")
    print("=" * 100)

    # Load data
    points, edges, faces, target_theta, _ = get_data_extended(args.json_path)
    
    batch_sizes = args.batch_sizes
    num_steps_list = args.steps
    
    pt_devices = ["cpu"]
    if torch.cuda.is_available():
        pt_devices.append("cuda")

    results = []

    for bs in batch_sizes:
        for steps in num_steps_list:
            print(f"Config: Batch Size = {bs}, Num Steps = {steps}")
            
            config_result = {
                "batch_size": bs,
                "num_steps": steps,
            }

            # --- JAX Benchmark ---
            try:
                jax_res = run_jax_benchmark(points, edges, faces, target_theta, bs, steps)
                config_result.update(jax_res)
                print(f"  JAX:  Fwd: {jax_res['jax_fwd']:.4f}s (JIT: {jax_res['jax_fwd_jit']:.4f}s) | Bwd: {jax_res['jax_bwd']:.4f}s (JIT: {jax_res['jax_bwd_jit']:.4f}s)")
            except Exception as e:
                print(f"  JAX Benchmark Failed: {e}")
                config_result.update({"jax_fwd": 0, "jax_fwd_jit": 0, "jax_bwd": 0, "jax_bwd_jit": 0})
            
            clear_jax_memory()
            
            # --- PyTorch Benchmarks ---
            for device in pt_devices:
                pt_res = run_pytorch_benchmark(points, edges, faces, target_theta, bs, steps, device)
                config_result.update(pt_res)
                print(f"  PT {device.upper().ljust(4)}: Fwd: {pt_res[f'pt_{device}_fwd']:.4f}s | Bwd: {pt_res[f'pt_{device}_bwd']:.4f}s")
            
            results.append(config_result)
            print("-" * 60)

    # Save to CSV
    df = pd.DataFrame(results)
    df.to_csv(args.output_csv, index=False)
    print(f"\nResults saved to {args.output_csv}")

    # Final summary table
    print("\n" + "=" * 160)
    headers = ["Batch", "Steps", "JAX Fwd", "JAX JIT", "JAX Bwd", "JAX JIT", "PT CPU Fwd", "PT CPU Bwd"]
    if "cuda" in pt_devices:
        headers += ["PT CUDA Fwd", "PT CUDA Bwd"]
    
    header_str = " | ".join([f"{h:<10}" for h in headers])
    print(header_str)
    print("-" * 160)
    
    for r in results:
        vals = [
            str(r['batch_size']),
            str(r['num_steps']),
            f"{r['jax_fwd']:.4f}",
            f"{r['jax_fwd_jit']:.4f}",
            f"{r['jax_bwd']:.4f}",
            f"{r['jax_bwd_jit']:.4f}",
            f"{r.get('pt_cpu_fwd', 0):.4f}",
            f"{r.get('pt_cpu_bwd', 0):.4f}"
        ]
        if "cuda" in pt_devices:
            vals += [f"{r.get('pt_cuda_fwd', 0):.4f}", f"{r.get('pt_cuda_bwd', 0):.4f}"]
        
        row_str = " | ".join([f"{v:<10}" for v in vals])
        print(row_str)
    print("=" * 160)

    # Speedup Summary
    print("\nSpeedup Summary (JAX vs PT CPU):")
    print("-" * 60)
    for r in results:
        fwd_speedup = r['pt_cpu_fwd'] / r['jax_fwd'] if r['jax_fwd'] > 0 else 0
        bwd_speedup = r['pt_cpu_bwd'] / r['jax_bwd'] if r['jax_bwd'] > 0 else 0
        print(f"BS {r['batch_size']} Steps {r['num_steps']}: Fwd {fwd_speedup:.1f}x | Bwd {bwd_speedup:.1f}x")

if __name__ == "__main__":
    benchmark()

