#!/usr/bin/env python3
# run_ultraweak_poisson_condensed_fdargs.py
#
# Corrected: use fd.TrialFunction / fd.TestFunction (not ufl.*), RT as FunctionSpace.

import math
import numpy as np
import firedrake as fd
from petsc4py import PETSc
import ufl

from dpg_ultraweak_fd_base_patched import DPGWeakForm_FD

def main():
    deg = 1
    ne  = 16
    mesh = fd.UnitSquareMesh(ne, ne)
    x, y = fd.SpatialCoordinate(mesh)

    # Manufactured solution and data
    u_exact = fd.sin(math.pi*x) * fd.sin(math.pi*y)
    f_expr  = 2*(math.pi**2) * u_exact  # -Δu = f

    # -------- Trial spaces --------
    V_u     = fd.FunctionSpace(mesh, "DG", deg)                 # scalar L2
    V_sigma = fd.VectorFunctionSpace(mesh, "DG", deg)           # vector L2
    V_uhat  = fd.FunctionSpace(mesh, "Discontinuous Lagrange Trace", deg)  # H^{1/2}
    V_sigh  = fd.FunctionSpace(mesh, "HDiv Trace", deg)         # H^{-1/2}

    # -------- Test spaces (broken) --------
    V_v   = fd.FunctionSpace(mesh, "DG", deg+1)                 # scalar (broken H1)
    V_tau = fd.FunctionSpace(mesh, "RT", deg)                   # vector H(div)

    trial_spaces = [V_u, V_sigma, V_uhat, V_sigh]
    test_spaces  = [V_v, V_tau]

    dpg = DPGWeakForm_FD(trial_spaces, test_spaces, mesh)

    # Symbols **use Firedrake's Argument constructors**
    v   = fd.TestFunction(V_v)
    tau = fd.TestFunction(V_tau)

    u      = fd.TrialFunction(V_u)
    sigma  = fd.TrialFunction(V_sigma)
    uhat   = fd.TrialFunction(V_uhat)
    sighat = fd.TrialFunction(V_sigh)

    # Sanity
    assert sigma.ufl_shape == tau.ufl_shape == (mesh.topological_dimension(),)
    assert v.ufl_shape == u.ufl_shape == ()

    dx = fd.dx(domain=mesh)
    dS = fd.dS(domain=mesh)   # interior facets
    ds = fd.ds(domain=mesh)   # boundary facets

    # -------- B forms --------
    form_tau_sigma = ufl.dot(sigma, tau) * dx
    form_tau_u     = ufl.inner(u, ufl.div(tau)) * dx
    form_tau_uhat  = - ufl.inner(uhat, ufl.dot(tau, ufl.FacetNormal(mesh))) * (dS + ds)

    form_v_sigma   = ufl.dot(sigma, ufl.grad(v)) * dx
    form_v_sighat  = - ufl.inner(sighat, v) * (dS + ds)

    dpg.add_trial_integrator(form_v_sigma,   trial_idx=1, test_idx=0)
    dpg.add_trial_integrator(form_v_sighat,  trial_idx=3, test_idx=0)

    dpg.add_trial_integrator(form_tau_sigma, trial_idx=1, test_idx=1)
    dpg.add_trial_integrator(form_tau_u,     trial_idx=0, test_idx=1)
    dpg.add_trial_integrator(form_tau_uhat,  trial_idx=2, test_idx=1)

    # -------- Test norm --------
    v2 = fd.TestFunction(V_v); w2 = fd.TrialFunction(V_v)
    R00 = (ufl.inner(ufl.grad(w2), ufl.grad(v2)) + ufl.inner(w2, v2)) * dx
    dpg.add_test_integrator(R00, test_i=0, test_j=0)

    t2 = fd.TestFunction(V_tau); z2 = fd.TrialFunction(V_tau)
    R11 = (ufl.inner(z2, t2) + ufl.inner(ufl.div(z2), ufl.div(t2))) * dx
    dpg.add_test_integrator(R11, test_i=1, test_j=1)

    # -------- RHS --------
    dpg.add_domain_lf_integrator(ufl.inner(f_expr, v) * dx, test_idx=0)

    # -------- Condensed assembly --------
    dpg.set_trace_blocks([2, 3])
    dpg.assemble_condensed_matrix(trace_blocks=[2, 3])
    dpg.assemble_condensed_rhs(rhs_forms={0: ufl.inner(f_expr, v)*dx}, trace_blocks=[2, 3])

    # -------- Dirichlet û = u_exact on boundary in condensed system --------
    u_exact_bdry = fd.Function(V_uhat); u_exact_bdry.interpolate(u_exact)
    bc_uhat = fd.DirichletBC(V_uhat, u_exact_bdry, "on_boundary")
    nodes = np.asarray(bc_uhat.nodes, dtype=np.int32)
    lg = V_uhat.dof_dset.lgmap
    grows = np.asarray(lg.apply(nodes.tolist()), dtype=np.int64)
    grows = grows[grows >= 0]

    A = dpg.A_condensed; F = dpg.F_condensed
    with u_exact_bdry.dat.vec_ro as gv:
        gvals = gv.getValues(grows.tolist())

    rows = grows.astype(np.int32)  # uhat is first condensed block
    A.zeroRowsColumns(rows, diag=1.0)
    F.setValues(rows.tolist(), gvals, addv=False)
    F.assemble()

    # -------- Solve --------
    ksp = PETSc.KSP().create(mesh.comm)
    try:
        ksp.setType("cg"); ksp.getPC().setType("hypre")
    except Exception:
        ksp.setType("preonly"); ksp.getPC().setType("lu")
    ksp.setOperators(A)
    ksp.setFromOptions()
    Uhat = A.createVecRight()
    ksp.solve(F, Uhat)
    PETSc.Sys.Print(f"[solve] reason={ksp.getConvergedReason()} its={ksp.getIterationNumber()} ||r||={ksp.getResidualNorm():.3e}")

    # Split and report
    size_uhat = fd.Function(V_uhat).dat.vec.getSize()
    uh_vals   = Uhat.getValues(list(range(0, size_uhat)))
    sh_vals   = Uhat.getValues(list(range(size_uhat, Uhat.getSize())))
    PETSc.Sys.Print(f"[solution] ||û||_2={np.linalg.norm(uh_vals):.3e}  ||σ̂_n||_2={np.linalg.norm(sh_vals):.3e}")

if __name__ == "__main__":
    main()
