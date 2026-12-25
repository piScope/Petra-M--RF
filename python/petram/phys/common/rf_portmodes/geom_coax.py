"""
Mesh analysis for a concentric coaxial analytical aperture.
"""
import numpy as np
from .common import PortGeometry
from ..rf_port_geometry import (extract_port_aperture, port_perimeter_loops,
                                port_circle, port_angular_axes)


def analyze_portgeometry(port, mesh, *, selection=None):
    """
    Return inner/outer radii and the reference-defined outward angular frame.
    """
    aperture = extract_port_aperture(port, mesh, resolve_reference=True, selection=selection)
    loops = port_perimeter_loops(aperture)
    if len(loops) != 2:
        raise ValueError('A coaxial aperture must have inner and outer perimeter loops.')
    circles = sorted((port_circle(aperture, loop) for loop in loops), key=lambda item: item[1])
    (inner, a), (outer, b) = circles
    if np.linalg.norm(inner-outer) > aperture.tolerance:
        raise ValueError('Analytical coaxial ports require concentric inner and outer rims.')
    center = (inner+outer)/2
    ax1, ax2 = port_angular_axes(aperture, center)
    return PortGeometry(kind='coax', ctr=center, ax1=ax1, ax2=ax2,
                        norm=aperture.norm, a=a, b=b)
