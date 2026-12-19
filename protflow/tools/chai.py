"""Chai-1 structure prediction with colabfold-cuda."""
from ._colabfold_cuda import _AF3Predictor


class Chai1Cuda(_AF3Predictor):
    """Run Chai-1 with cf-af3. Accepts FASTA, AF3 jobs and LocalFoldParams."""

    model = "chai1"
