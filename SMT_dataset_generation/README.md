# SMT Dataset Generation

Generates flat-foldable crease patterns on a $9 \times 9$ grid using the Z3 SMT solver.

---

## 1. Setup

This module is used as an independent project with its own virtual environment:

```powershell
cd SMT_dataset_generation
uv sync
```

---

## 2. Order of Execution

Run all steps from inside `SMT_dataset_generation/`:

### Step 1: Synthesize Discrete Patterns
Run the SMT pattern generator with different configurations (supports multiple parallel processes targeting separate output folders):

```powershell
uv run python generate_patterns.py -n 2000 --output output/

# Run parallel streams
uv run python generate_patterns2.py -n 2000 --output output2/
uv run python generate_patterns3.py -n 2000 --output output3/
...
uv run python generate_patterns8.py -n 2000 --output output8/
```

### Step 2: Consolidate Patterns
Aggregate all generated JSON files into a single PyTorch archive (`compressed_output.pth`):

```powershell
uv run python compress1.py
```

### Step 3: Filter Duplicates
Execute [compress2.ipynb](compress2.ipynb) to remove duplicate topologies and export `filtered_data.pt`:

### Step 4: 16x Augmentation & Simulation Caching
Precompute the folded 3D geometries and augmentations ($4 \text{ rotations} \times 4 \text{ multipliers}$) using the JAX physics simulator:

```powershell
uv run python ip_dataset.py `
  --theta_path filtered_data.pt `
  --template template_9x9.json `
  --output_dir ../cache/ `
  --num_steps 5000 `
  --save_every 10240 `
  --batch_size 128 # Reduce this if out of memory
```
