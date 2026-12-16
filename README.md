# Artificial-Instances-p-regions


This repository contains a Python library to **generate artificial instances for the p-regions problem**.  
It includes ready-to-use scripts and examples so you can quickly create datasets.

---

## Overview

The p-regions problem involves partitioning a set of spatial units into **p contiguous regions**.  
This library helps researchers and students generate **synthetic data** to test algorithms and benchmark solutions without requiring real-world datasets.

---

## Installation

Follow these steps to set up a local development environment.

1. **Clone the repository**
   
   ``` bash
   git clone https://github.com/DiegoHuerta1/Artificial-Instances-p-regions.git
   cd Artificial-Instances-p-regions
   ```

3. **Create and activate a virtual environment**

   
   ```bash
   python -m venv venv
   .\venv\Scripts\activate
   ```


4. **Upgrade pip and install dependencies**
   
   ```bash
   python -m pip install --upgrade pip
   pip install -r requirements.txt
   ```

---

## Usage


### Example: Generate a Single Instance

See `example_generate_instance.ipynb`:

```python
from Instance_Generator import Single_Instance_Generator

generator = Single_Instance_Generator(num_points = 20, num_regions = 3, num_features = 3,
                                      beta_parameter = 20, seed = 10)
generator.generate_instance()
generator.save_instance("example_instance.pkl")
```

### Example: Generate Multiple Instances

```bash
python example_generate_folder.py
```

This script creates several instances and stores them in a specified folder.
`Folder_Generator` takes one list per parameter (`N`, `K`, `L`, `beta` and, optionally, `seed`),
with one entry per instance:

- Each instance is saved as `N{N}_K{K}_L{L}_b{beta}_s{seed}.pkl`, for example `N300_K10_L10_b2_s1.pkl`.
- `manifest.json` in the same folder lists the parameters of every instance.
- If no seeds are given, the instance index (0, 1, 2, ...) is used as the seed.

### Reproducibility

- An instance is determined by its parameters and its seed. Instances with the same `N`, `K` and seed share
  the points, the graph and the planted partition; only the features change with `beta`. This makes
  `beta` a clean difficulty parameter.
- Regenerating an instance on another machine or with other library versions can change the features in the
  last floating-point digits. Keep the generated files as the reference instead of regenerating them.
- Versions before December 2026 ignored `seed = 0` (that instance was not reproducible).
  Instances generated with any other seed are unchanged.

### Optimality certificate

With `compute_status = True` (in either class), the generator checks whether the planted partition `P` is
certified as the global optimum of the k-means objective (Meilă, 2006, Corollary 4), and hence of the
p-regions problem. The check needs an `N x N` eigendecomposition, so it is off by default.
In practice it only certifies very separated instances (large `beta`).

---

## Repository Structure

- **Instance_Generator/** – Core Python module for creating artificial instances.  
- **example_generate_instance.ipynb** – Example of how to produce a single instance.  
- **example_generate_folder.py** – Example of how to generate and save multiple instances.  
- **requirements.txt** – Python dependencies.  

---

## Output

The generated instance is returned as an `igraph.Graph` object with the following attributes:

**Node attributes**:
- `"x"` — list representing the node’s feature vector.
- `"name"` — string containing the node index.

**Graph attributes**:
- `"pos"` — dictionary mapping node IDs to their spatial coordinates.
- `"P"` — dictionary describing the partition of nodes.
- `"status"` — string indicating whether the partition `P` is certified optimal for the p-regions problem
  (`"Not computed"` unless `compute_status = True`).


---

**Author:** Diego Huerta  






