"""
Mesh analysis for a circular analytical aperture.
"""
from .common import PortGeometry
from ..rf_port_geometry import (extract_port_aperture, port_perimeter_loops,
                                port_circle, port_angular_axes)


def analyze_portgeometry(port, mesh, *, selection=None):
    """
    Fit a circular rim and construct an outward angular frame.
    """
    aperture = extract_port_aperture(port, mesh, resolve_reference=True, selection=selection)
    loops = port_perimeter_loops(aperture)
    if len(loops) != 1:
        raise ValueError('A circular aperture must have exactly one perimeter loop.')
    center, radius = port_circle(aperture, loops[0])
    ax1, ax2 = port_angular_axes(aperture, center)
    return PortGeometry(kind='circular', ctr=center, ax1=ax1, ax2=ax2,
                        norm=aperture.norm, a=radius)
