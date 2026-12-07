'''

  evaulate derivative of Nedelec element using
  DiscreteLinearOperator

'''
from petram.mfem_config import use_parallel
import petram.debug

dprint1, dprint2, dprint3 = petram.debug.init_dprints('eval_deriv')

if use_parallel:
    import mfem.par as mfem
    FiniteElementSpace = mfem.ParFiniteElementSpace
    DiscreteLinearOperator = mfem.ParDiscreteLinearOperator
    GridFunction = mfem.ParGridFunction
else:
    import mfem.ser as mfem
    FiniteElementSpace = mfem.FiniteElementSpace
    DiscreteLinearOperator = mfem.DiscreteLinearOperator
    GridFunction = mfem.GridFunction


def eval_curl(gfr, gfi=None):
    '''
    evaluate curl, gfr/gfi is supposed to be Et
    '''
    if use_parallel:
        fes = gfr.ParFESpace()
        mesh = fes.GetParMesh()
    else:
        fes = gfr.FESpace()
        mesh = fes.GetMesh()

    ordering = fes.GetOrdering()
    vdim = 1
    sdim = mesh.SpaceDimension()
    p = fes.GetOrder(0)
    rt_coll = mfem.L2_FECollection(p - 1, sdim)

    rts = FiniteElementSpace(mesh, rt_coll, vdim, ordering)

    curl = DiscreteLinearOperator(fes, rts)
    itp = mfem.CurlInterpolator()
    curl.AddDomainInterpolator(itp)
    curl.Assemble()
    curl.Finalize()

    br = GridFunction(rts)
    curl.Mult(gfr, br)
    if gfi is not None:
        bi = GridFunction(rts)
        curl.Mult(gfi, bi)
    else:
        bi = None

    # Keep both the space and its finite-element collection alive.
    return br, bi, (rts, rt_coll)


def eval_grad(gfr, gfi=None):
    '''
    evaluate grad
    '''
    if use_parallel:
        fes = gfr.ParFESpace()
        mesh = fes.GetParMesh()
    else:
        fes = gfr.FESpace()
        mesh = fes.GetMesh()

    ordering = fes.GetOrdering()
    vdim = 1
    sdim = mesh.SpaceDimension()
    p = fes.GetOrder(0)
    #rt_coll = mfem.L2_FECollection(p - 1, sdim)
    #rt_coll = mfem.ND_FECollection(p - 1, sdim)
    rt_coll = mfem.ND_FECollection(p, sdim)

    rts = FiniteElementSpace(mesh, rt_coll, vdim, ordering)

    grad = DiscreteLinearOperator(fes, rts)
    itp = mfem.GradientInterpolator()
    grad.AddDomainInterpolator(itp)
    grad.Assemble()
    grad.Finalize()

    br = GridFunction(rts)
    grad.Mult(gfr, br)
    if gfi is not None:
        bi = GridFunction(rts)
        grad.Mult(gfi, bi)
    else:
        bi = None
    # Keep both the space and its finite-element collection alive.
    return br, bi, (rts, rt_coll)
