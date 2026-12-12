"""slicerheart_patch_flattening: 3D patch -> 2D template flattening for surgical planning.

Default method: ARAP (see pipeline.flatten_recommended and README "Recommendation").
"""

from .geometric import METHODS, flatten
from .mesh import TriMesh
from .pipeline import DEFAULT_METHOD, flatten_recommended

__version__ = "0.4.0"
__all__ = ["DEFAULT_METHOD", "METHODS", "TriMesh", "flatten", "flatten_recommended"]
