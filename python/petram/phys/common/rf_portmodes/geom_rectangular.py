"""
Mesh analysis for a rectangular analytical aperture.
"""
from .common import PortGeometry
from ..rf_port_geometry import extract_port_aperture, port_rectangle


def analyze_portgeometry(port, mesh, *, selection=None):
    """
    Return the true center, long/short dimensions, and outward frame.
    """
    aperture = extract_port_aperture(port, mesh, selection=selection)
    center, ax1, ax2, a, b = port_rectangle(aperture)
    return PortGeometry(kind='rect', ctr=center, ax1=ax1, ax2=ax2,
                        norm=aperture.norm, a=a, b=b)
