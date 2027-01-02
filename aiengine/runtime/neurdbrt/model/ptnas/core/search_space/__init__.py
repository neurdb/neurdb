"""pTNAS search spaces used by the runtime: Space 1 (ResNet) and the MLP space.

Vendored subset of pTNAS ``src/search_space``; the NAS-Bench-Tabular and
block-mixed spaces are not needed in the engine and are left out.
"""

from .base import BaseSearchSpace
from .mlp import PTNASMLP
from .resnet import PTNASResNet

__all__ = ["BaseSearchSpace", "PTNASMLP", "PTNASResNet"]
