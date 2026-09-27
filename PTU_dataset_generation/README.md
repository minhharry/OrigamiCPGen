# PTU Dataset Generation

Generates kinematic crease patterns on a $9 \times 9$ grid using the Principle of Three Units (PTU) with the PTU-2 heuristic.

---

## 1. Setup

This module is used as an independent project with its own virtual environment:

```powershell
cd PTU_dataset_generation
uv sync
```

---

## 2. Generate Crease Patterns

Run pattern generation directly from inside this directory:

```powershell
uv run python main.py
```

- **Input**: 86 seed patterns from [pattern_9x9](pattern_9x9).
- **Output**: Synthesized patterns saved to [output_9x9](output_9x9)

---

## 3. Integration with Root Project (Simulation Cache)

To precompute the 3D folded simulation ground-truth cache for training the downstream VAE, run:

```powershell
cd ..
uv run python create_ptu_dataset_cache.py
```

Outputs the cached dataset file: `./cache/PhysicEngineDatasetCache.pt`.