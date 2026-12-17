
import sys
import torch
import transformers
import adapters
import sklearn
import pandas as pd
import numpy as np
import scipy

print("=" * 50)
print("PROJECT ENVIRONMENT CHECK")
print("=" * 50)

print("Python Version:", sys.version.split()[0])
print("PyTorch Version:", torch.__version__)
print("Transformers Version:", transformers.__version__)
print("Adapters Version:", adapters.__version__)
print("Scikit-learn Version:", sklearn.__version__)
print("Pandas Version:", pd.__version__)
print("NumPy Version:", np.__version__)
print("SciPy Version:", scipy.__version__)

print("\n" + "=" * 50)
print("DEVICE CHECK")
print("=" * 50)

print("CUDA Available:", torch.cuda.is_available())
print("CPU Threads:", torch.get_num_threads())

device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

print("Selected Device:", device)

# Test PyTorch tensor operation
x = torch.tensor([1.0, 2.0, 3.0])
y = torch.tensor([4.0, 5.0, 6.0])

print("Tensor Test:", x + y)

print("\nEnvironment verification completed.")
