"""Mol-1 structure prediction with colabfold-cuda."""
from .boltz import _BoltzInputPredictor


class Mol1(_BoltzInputPredictor):
    """Run Mol-1 using the same inputs and run arguments as Boltz2Cuda.

    Mol-1 accepts BoltzParams for adding entities. Pocket and contact
    constraints are unsupported by this checkpoint.
    """

    model = "mol1"
