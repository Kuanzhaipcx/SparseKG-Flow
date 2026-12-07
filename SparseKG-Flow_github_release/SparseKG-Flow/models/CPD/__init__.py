"""CPD: Causal-Physio-Diffusion perturbation model.

The production entry point is :class:`CPDPerturbationModel`, a PyTorch
Lightning module designed to be plugged into the State training pipeline.
"""

from .lightning import CPDPerturbationModel

__all__ = ["CPDPerturbationModel"]
