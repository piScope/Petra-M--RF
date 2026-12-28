"""
Mesh analysis for a concentric coaxial analytical aperture.
"""
import numpy as np
from .common import PortGeometry
from ..rf_port_geometry import (extract_port_aperture, port_perimeter_loops,
                                port_circle, port_angular_axes, extract_axial_port_interval)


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


def analyze_portgeometry_2da(port, mesh, *, selection=None):
    """
    Return radii and outward frame for a horizontal, connected coaxial edge.

    All ranks participate when the mesh is distributed.
    """
    selection = port._sel_index if selection is None else selection
    a, b, z, normal, _ = extract_axial_port_interval(mesh, selection)
    if a <= 0:
        raise ValueError('An axial coaxial aperture requires 0 < inner radius < outer radius.')
    return PortGeometry(kind='coax', ctr=(0., 0., z), norm=(0., 0., normal), a=a, b=b)
