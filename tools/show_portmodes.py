"""
Animate complex analytical port modes in piScope WaveViewer windows.

python tools/show_portmodes.py [--port PORT] [--kind rect circular coax plate]
    [--family TE --m 2 --n 0] [--frequency 3e9] [--a .3 --b .2]
    [--floquet-phase 0.43] [--output-prefix /tmp/portmodes]

Without mode overrides, show Rect TE10/TM11, circular TE11, coax TEM, and
plate TE(0,1). Dimensions are in metres; frequency is in Hz; phase in radians.

By default, it launches a new piScope and leaves it open. Use --port to 
connect to an existing piScope session.
"""
import argparse

import numpy as np


def main():
    """
    Share the GUI plotting entry point without importing individual families.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--port', type=int, default=-1,
                        help='piScope port; -1 launches a new session (default)')
    parser.add_argument('--kind', nargs='+', choices=('rect', 'circular', 'coax', 'plate'),
                        default=['rect', 'circular', 'coax', 'plate'])
    parser.add_argument('--family', choices=('TE', 'TM', 'TEM'))
    parser.add_argument('--m', type=int)
    parser.add_argument('--n', type=int)
    parser.add_argument('--a', type=float)
    parser.add_argument('--b', type=float)
    parser.add_argument('--frequency', type=float, default=3e9)
    parser.add_argument('--floquet-phase', type=float, default=0.)
    parser.add_argument('--output-prefix')
    args = parser.parse_args()

    from ifigure.interactive import connect, launch
    from petram.phys.common.rf_portmodes.common import (
        PortGeometry, PortMode, PortParameters)
    from petram.phys.common.rf_portmodes.plot_portmodes import plot_mode

    presets = {'rect': (.3, .2, (('TE', 1, 0), ('TM', 1, 1))),
               'circular': (.15, 0., (('TE', 1, 1),)),
               'coax': (.04, .1, (('TEM', 0, 0),)),
               'plate': (.3, .12, (('TE', 0, 1),))}
    parameters = PortParameters(omega=2*np.pi*args.frequency,
                                floquet_phase=args.floquet_phase)
    session = (launch(targeting='fixed') if args.port == -1
               else connect(args.port, targeting='fixed'))
    try:
        for kind in args.kind:
            a, b, modes = presets[kind]
            geometry = PortGeometry(kind=kind, a=a if args.a is None else args.a,
                                    b=b if args.b is None else args.b)
            # An explicitly selected mode produces one figure per geometry.
            if any(value is not None for value in (args.family, args.m, args.n)):
                family, m, n = modes[0]
                modes = ((family if args.family is None else args.family,
                          m if args.m is None else args.m,
                          n if args.n is None else args.n),)
            for family, m, n in modes:
                mode = PortMode(family, m, n)
                viewer = plot_mode(geometry, mode, parameters)
                label = f'{kind}_{family}_{str(m).replace("-", "m")}_{str(n).replace("-", "m")}'
                if args.output_prefix:
                    viewer.savefig(f'{args.output_prefix}_{label}.png', current_page=True)
                print(f'{label} plotted', flush=True)
    finally:
        session.disconnect()


if __name__ == '__main__':
    main()
