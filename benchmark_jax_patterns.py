import torch
import time
import numpy as np
import jax
import jax.numpy as jnp
import pandas as pd
import argparse
import os
import threading
import psutil
import gc

from solver import OrigamiObjectMatrixJax, run_simulation_batched as jax_sim_func
from data import get_data_extended

class PeakMemoryTracker:
    """
    Context manager to track peak Resident Set Size (RSS) memory of the current process.
    """
    def __init__(self, interval=0.01):
        self.interval = interval
        self.peak_memory = 0
        self.running = False
        self.thread = None
        self.process = psutil.Process(os.getpid())

    def _poll(self):
        while self.running:
            try:
                mem = self.process.memory_info().rss
                if mem > self.peak_memory:
                    self.peak_memory = mem
            except Exception:
                pass
            time.sleep(self.interval)

    def __enter__(self):
        self.peak_memory = self.process.memory_info().rss
        self.running = True
        self.thread = threading.Thread(target=self._poll, daemon=True)
        self.thread.start()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.running = False
        if self.thread:
            self.thread.join(timeout=1.0)

    def get_peak_mb(self):
        return self.peak_memory / (1024.0 * 1024.0)

def clear_jax_memory():
    """Attempts to free JAX and Python memory to prevent memory overhead."""
    jax.clear_caches()
    gc.collect()

def run_jax_benchmark_for_pattern(json_path, batch_size, num_steps):
    """
    Loads data for a specific pattern and runs JAX forward and backward benchmarks,
    measuring peak RAM usage for each phase. Handles errors gracefully.
    """
    if not os.path.exists(json_path):
        raise FileNotFoundError(f"Pattern file not found at: {json_path}")

    # Load pattern data
    points, edges, faces, target_theta, _ = get_data_extended(json_path)

    # Extract structural details
    num_points = points.shape[0]
    num_edges = edges.shape[0]
    num_faces = faces.shape[0]
    num_creases = target_theta.shape[0]

    # Prepare batched data for JAX
    batched_points_jax = points.clone().unsqueeze(0).repeat(batch_size, 1, 1)
    batched_theta_jax = target_theta.clone().unsqueeze(0).repeat(batch_size, 1, 1)

    ori_jax = OrigamiObjectMatrixJax(batched_points_jax, edges, faces, batched_theta_jax)

    results = {
        "num_points": num_points,
        "num_edges": num_edges,
        "num_faces": num_faces,
        "num_creases": num_creases,
        "fwd_time": float('nan'),
        "fwd_jit_time": float('nan'),
        "fwd_peak_ram_mb": float('nan'),
        "fwd_jit_peak_ram_mb": float('nan'),
        "bwd_time": float('nan'),
        "bwd_jit_time": float('nan'),
        "bwd_peak_ram_mb": float('nan'),
        "bwd_jit_peak_ram_mb": float('nan'),
        "status": "Success",
        "error_msg": ""
    }

    # 1. JAX Forward - First run (includes compilation)
    try:
        start_fwd_jit = time.perf_counter()
        with PeakMemoryTracker() as tracker:
            _ = ori_jax.run_steps(num_steps=num_steps)
            jax.block_until_ready(_)
        results["fwd_jit_peak_ram_mb"] = tracker.get_peak_mb()
        fwd_first_run_time = time.perf_counter() - start_fwd_jit
    except Exception as e:
        results["status"] = "Failed (Fwd Compile)"
        results["error_msg"] = str(e)
        if 'tracker' in locals():
            results["fwd_jit_peak_ram_mb"] = tracker.get_peak_mb()
        return results

    # 2. JAX Forward - Second run (pure execution)
    try:
        start_fwd = time.perf_counter()
        with PeakMemoryTracker() as tracker:
            jax_out = ori_jax.run_steps(num_steps=num_steps)
            jax.block_until_ready(jax_out)
        results["fwd_peak_ram_mb"] = tracker.get_peak_mb()
        fwd_time = time.perf_counter() - start_fwd
        results["fwd_time"] = fwd_time
        results["fwd_jit_time"] = max(0.0, fwd_first_run_time - fwd_time)
    except Exception as e:
        results["status"] = "Failed (Fwd Run)"
        results["error_msg"] = str(e)
        if 'tracker' in locals():
            results["fwd_peak_ram_mb"] = tracker.get_peak_mb()
        return results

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

    try:
        grad_fn = jax.jit(jax.grad(jax_loss_fn))
    except Exception as e:
        results["status"] = "Failed (Bwd Setup)"
        results["error_msg"] = str(e)
        return results

    # 4. JAX Backward - First run (includes compilation)
    try:
        start_bwd_jit = time.perf_counter()
        with PeakMemoryTracker() as tracker:
            _ = grad_fn(ori_jax.target_theta_jax)
            jax.block_until_ready(_)
        results["bwd_jit_peak_ram_mb"] = tracker.get_peak_mb()
        bwd_first_run_time = time.perf_counter() - start_bwd_jit
    except Exception as e:
        results["status"] = "Failed (Bwd Compile)"
        results["error_msg"] = str(e)
        if 'tracker' in locals():
            results["bwd_jit_peak_ram_mb"] = tracker.get_peak_mb()
        return results

    # 5. JAX Backward - Second run (pure execution)
    try:
        start_bwd = time.perf_counter()
        with PeakMemoryTracker() as tracker:
            jax_grad = grad_fn(ori_jax.target_theta_jax)
            jax.block_until_ready(jax_grad)
        results["bwd_peak_ram_mb"] = tracker.get_peak_mb()
        bwd_time = time.perf_counter() - start_bwd
        results["bwd_time"] = bwd_time
        results["bwd_jit_time"] = max(0.0, bwd_first_run_time - bwd_time)
    except Exception as e:
        results["status"] = "Failed (Bwd Run)"
        results["error_msg"] = str(e)
        if 'tracker' in locals():
            results["bwd_peak_ram_mb"] = tracker.get_peak_mb()
        return results

    return results

def main():
    parser = argparse.ArgumentParser(description="JAX Forward and Backward Runtime and RAM Benchmark across Crease Patterns")
    parser.add_argument("--batch_sizes", type=int, nargs="+", default=[1, 4, 8, 16, 32], help="Batch sizes to evaluate")
    parser.add_argument("--steps", type=int, nargs="+", default=[10000], help="Number of simulation steps to run")
    parser.add_argument("--output_csv", type=str, default="benchmark_jax_patterns.csv", help="CSV path for results")
    parser.add_argument("--output_md", type=str, default="benchmark_jax_patterns.md", help="Markdown path for results")
    args = parser.parse_args()

    default_patterns = [
        "test_fold/test5x5.json",
        "test_fold/test9x9.json",
        "test_fold/test17x17.json"
    ]

    print("JAX Device Kind: {}".format(jax.devices()[0].device_kind))
    print("Running benchmark for patterns: {}".format(default_patterns))
    print("=" * 100)

    results = []

    for pattern_path in default_patterns:
        pattern_name = os.path.basename(pattern_path)
        print("Benchmarking pattern: {}".format(pattern_name))
        print("-" * 60)

        for bs in args.batch_sizes:
            for steps in args.steps:
                print("Config: Batch Size = {}, Steps = {}".format(bs, steps))
                res = run_jax_benchmark_for_pattern(pattern_path, bs, steps)
                record = {
                    "pattern": pattern_name,
                    "num_points": res["num_points"],
                    "num_edges": res["num_edges"],
                    "num_faces": res["num_faces"],
                    "num_creases": res["num_creases"],
                    "batch_size": bs,
                    "steps": steps,
                    "fwd_time_s": res["fwd_time"],
                    "fwd_jit_time_s": res["fwd_jit_time"],
                    "fwd_peak_ram_mb": res["fwd_peak_ram_mb"],
                    "fwd_jit_peak_ram_mb": res["fwd_jit_peak_ram_mb"],
                    "bwd_time_s": res["bwd_time"],
                    "bwd_jit_time_s": res["bwd_jit_time"],
                    "bwd_peak_ram_mb": res["bwd_peak_ram_mb"],
                    "bwd_jit_peak_ram_mb": res["bwd_jit_peak_ram_mb"],
                    "status": res["status"],
                    "error_msg": res["error_msg"]
                }
                results.append(record)

                if res["status"] == "Success":
                    print("  Fwd Time: {:.4f}s (JIT Compile: {:.4f}s) | Peak RAM: {:.1f} MB (JIT Peak RAM: {:.1f} MB)".format(
                        res["fwd_time"], res["fwd_jit_time"], res["fwd_peak_ram_mb"], res["fwd_jit_peak_ram_mb"]))
                    print("  Bwd Time: {:.4f}s (JIT Compile: {:.4f}s) | Peak RAM: {:.1f} MB (JIT Peak RAM: {:.1f} MB)".format(
                        res["bwd_time"], res["bwd_jit_time"], res["bwd_peak_ram_mb"], res["bwd_jit_peak_ram_mb"]))
                else:
                    print("  Failed at: {}".format(res["status"]))
                    print("  Error: {}".format(res["error_msg"]))
                    print("  Measured RAM so far: Fwd JIT Peak: {:.1f} MB | Fwd Run Peak: {:.1f} MB | Bwd JIT Peak: {:.1f} MB".format(
                        res["fwd_jit_peak_ram_mb"] if not np.isnan(res["fwd_jit_peak_ram_mb"]) else 0.0,
                        res["fwd_peak_ram_mb"] if not np.isnan(res["fwd_peak_ram_mb"]) else 0.0,
                        res["bwd_jit_peak_ram_mb"] if not np.isnan(res["bwd_jit_peak_ram_mb"]) else 0.0
                    ))

                clear_jax_memory()
                print("-" * 40)
        print("=" * 100)

    # Save to CSV
    df = pd.DataFrame(results)
    df.to_csv(args.output_csv, index=False)
    print("Results saved to: {}".format(args.output_csv))

    # Generate Markdown Output Table
    md_lines = [
        "# Crease Pattern JAX Runtime & RAM Benchmark Results",
        "",
        "This file contains benchmark results comparing the JAX forward and backward pass runtimes and Resident Set Size (RSS) RAM usage across three crease pattern types (5x5, 9x9, 17x17) under different batch sizes and step counts.",
        "",
        "## Hardware/JAX Configuration",
        "- **JAX Device**: {}".format(jax.devices()[0].device_kind),
        "- **Date/Time**: {}".format(time.strftime("%Y-%m-%d %H:%M:%S")),
        "",
        "## Benchmark Table",
        "",
        "| Pattern | Vertices | Edges | Faces | Creases | Batch Size | Steps | Fwd Time (s) | Fwd JIT (s) | Fwd RAM (MB) | Fwd JIT RAM (MB) | Bwd Time (s) | Bwd JIT (s) | Bwd RAM (MB) | Bwd JIT RAM (MB) | Status |",
        "| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |"
    ]

    for r in results:
        # Format time columns
        fwd_t = "{:.4f}".format(r["fwd_time_s"]) if not np.isnan(r["fwd_time_s"]) else "N/A"
        fwd_jit_t = "{:.4f}".format(r["fwd_jit_time_s"]) if not np.isnan(r["fwd_jit_time_s"]) else "N/A"
        bwd_t = "{:.4f}".format(r["bwd_time_s"]) if not np.isnan(r["bwd_time_s"]) else "N/A"
        bwd_jit_t = "{:.4f}".format(r["bwd_jit_time_s"]) if not np.isnan(r["bwd_jit_time_s"]) else "N/A"
        
        # Format RAM columns
        fwd_ram = "{:.1f}".format(r["fwd_peak_ram_mb"]) if not np.isnan(r["fwd_peak_ram_mb"]) else "N/A"
        fwd_jit_ram = "{:.1f}".format(r["fwd_jit_peak_ram_mb"]) if not np.isnan(r["fwd_jit_peak_ram_mb"]) else "N/A"
        bwd_ram = "{:.1f}".format(r["bwd_peak_ram_mb"]) if not np.isnan(r["bwd_peak_ram_mb"]) else "N/A"
        bwd_jit_ram = "{:.1f}".format(r["bwd_jit_peak_ram_mb"]) if not np.isnan(r["bwd_jit_peak_ram_mb"]) else "N/A"

        md_lines.append(
            "| {} | {} | {} | {} | {} | {} | {} | {} | {} | {} | {} | {} | {} | {} | {} | {} |".format(
                r["pattern"], r["num_points"], r["num_edges"], r["num_faces"], r["num_creases"],
                r["batch_size"], r["steps"], fwd_t, fwd_jit_t, fwd_ram, fwd_jit_ram,
                bwd_t, bwd_jit_t, bwd_ram, bwd_jit_ram, r["status"]
            )
        )

    md_content = "\n".join(md_lines)
    with open(args.output_md, "w") as f:
        f.write(md_content)
    print("Markdown summary saved to: {}".format(args.output_md))

if __name__ == "__main__":
    main()
