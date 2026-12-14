"""slicerheart_patch: algorithms for surgical patch and baffle planning.

Baffle surface generation (surface), 3D patch -> 2D template flattening (geometric, pipeline),
relief cuts and cut patterns (pattern), and the VTK interface (vtk_api).

Default method: ARAP (see pipeline.flatten_recommended and README "Recommendation").
"""

from .geometric import METHODS, flatten
from .mesh import TriMesh
from .pipeline import DEFAULT_METHOD, flatten_recommended

try:
    from importlib.metadata import version as _version

    __version__ = _version("slicerheart_patch")
except Exception:  # not installed, e.g. source tree on sys.path
    __version__ = "unknown"

__all__ = ["DEFAULT_METHOD", "METHODS", "TriMesh", "flatten", "flatten_recommended"]
