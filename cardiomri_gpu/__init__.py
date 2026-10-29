"""CardioMRI v0.3.2 — GPU pipeline for the Dirichlet/PDE cardiac MRI model.

The mathematics is identical to the CPU package ``cardiomri`` shipped in
``CardioMRI_AI_2026_v0.3.1.post1``; only the *implementation* differs: every
operator here is batched, device-agnostic and free of host synchronisation, so
that a whole epoch runs without leaving the GPU.
"""

__version__ = "0.3.2"

__all__ = ["__version__"]
