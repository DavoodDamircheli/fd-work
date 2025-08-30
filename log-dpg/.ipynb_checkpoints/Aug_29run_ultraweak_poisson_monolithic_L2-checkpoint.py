#!/usr/bin/env python3
import math
import numpy as np
import firedrake as fd
from petsc4py import PETSc
import ufl

from dpg_ultraweak_fd_base_patched import DPGWeakForm_FD

def split_solution_to_functions(dpg, Uglob):
    funcs = [fd.Function(V) for V in dpg.trial_spaces]

    g_sizes = []
    for V in dpg.trial_spaces:
        tmp = fd.Function(V)
        with tmp.dat.vec_ro as v:
            g_sizes.append(v.getSize())
    g_starts = np.cumsum([0] + g_sizes[:-1])

    for i, V in enumerate(dpg.trial_spaces):
        lg = V.dof_dset.lgmap
        with funcs[i].dat.vec as v:
            nloc = v.getLocalSize()
            loc_ids = np.arange(nloc, dtype=np.int32)
            g_block = np.asarray(lg.apply(loc_ids.tolist()), dtype=np.int64)
            mask = g_block >= 0
            rows_mono = (g_block[mask] + g_starts[i]).astype(np.int32)
            vals = Uglob.getValues(rows_mono.tolist())
            v.setValues(loc_ids[mask].tolist(), vals, addv=False)
    return funcs

def main():
    deg = 1
    ne  = 24
    mesh = fd.UnitSquareMesh(ne, ne)
    x, y = fd.SpatialCoordinate(mesh)

    u_exact = fd.sin(math.pi*x) * fd.sin(math.pi*y)
    f_expr  = 2*(math.pi**2) * u_exact

    V_u     = fd.FunctionSpace(mesh, "DG", deg)
    V_sigma = fd.VectorFunctionSpace(mesh, "DG", deg)
    V_uhat  = fd.FunctionSpace(mesh, "Discontinuous Lagrange Trace", deg)
    V_sigh  = fd.FunctionSpace(mesh, "HDiv Trace", deg)
    trial_spaces = [V_u, V_sigma, V_uhat, V_sigh]

    RT_el  = ufl.FiniteElement("RT", mesh.ufl_cell(), deg)
    BRT_el = ufl.BrokenElement(RT_el)
    V_tau  = fd.FunctionSpace(mesh, BRT_el)
    V_v    = fd.FunctionSpace(mesh, "DG", deg+1)
    test_spaces  = [V_v, V_tau]

    dpg = DPGWeakForm_FD(trial_spaces, test_spaces, mesh)

    v   = fd.TestFunction(V_v)
    tau = fd.TestFunction(V_tau)
    u      = fd.TrialFunction(V_u)
    sigma  = fd.TrialFunction(V_sigma)
    uhat   = fd.TrialFunction(V_uhat)
    sighat = fd.TrialFunction(V_sigh)

    dx = fd.dx(domain=mesh); dS = fd.dS(domain=mesh); ds = fd.ds(domain=mesh)
    n  = ufl.FacetNormal(mesh)

    form_tau_sigma = ufl.dot(sigma, tau) * dx
    form_tau_u     = ufl.inner(u, ufl.div(tau)) * dx
    form_tau_uhat  = (- ufl.inner(uhat('+'), ufl.dot(tau('+'), n('+'))) * dS
                      - ufl.inner(uhat('-'), ufl.dot(tau('-'), n('-'))) * dS
                      - ufl.inner(uhat,      ufl.dot(tau,      n     )) * ds)
    form_v_sigma   = ufl.dot(sigma, ufl.grad(v)) * dx
    form_v_sighat  = (- ufl.inner(sighat('+'), v('+')) * dS
                      - ufl.inner(sighat('-'), v('-')) * dS
                      - ufl.inner(sighat,      v     ) * ds)

    dpg.add_trial_integrator(form_v_sigma,   trial_idx=1, test_idx=0)
    dpg.add_trial_integrator(form_v_sighat,  trial_idx=3, test_idx=0)
    dpg.add_trial_integrator(form_tau_sigma, trial_idx=1, test_idx=1)
    dpg.add_trial_integrator(form_tau_u,     trial_idx=0, test_idx=1)
    dpg.add_trial_integrator(form_tau_uhat,  trial_idx=2, test_idx=1)

    v2 = fd.TestFunction(V_v); w2 = fd.TrialFunction(V_v)
    R00 = (ufl.inner(ufl.grad(w2), ufl.grad(v2)) + ufl.inner(w2, v2)) * dx
    t2 = fd.TestFunction(V_tau); z2 = fd.TrialFunction(V_tau)
    R11 = (ufl.inner(z2, t2) + ufl.inner(ufl.div(z2), ufl.div(t2))) * dx
    dpg.add_test_integrator(R00, test_i=0, test_j=0)
    dpg.add_test_integrator(R11, test_i=1, test_j=1)

    L0 = ufl.inner(f_expr, v) * dx
    dpg.add_domain_lf_integrator(L0, test_idx=0)

    dpg.assemble_global_matrix()
    dpg.assemble_rhs(rhs_forms={0: L0})

    dpg.apply_dirichlet_on_trace(V_uhat, u_exact, where="on_boundary")

    ksp = PETSc.KSP().create(mesh.comm)
    try:
        ksp.setType("cg"); ksp.getPC().setType("hypre")
    except Exception:
        ksp.setType("preonly"); ksp.getPC().setType("lu")
    ksp.setOperators(dpg.A_global); ksp.setFromOptions()
    U = dpg.A_global.createVecRight()
    ksp.solve(dpg.F_global, U)
    PETSc.Sys.Print(f"[mono-solve] reason={ksp.getConvergedReason()} its={ksp.getIterationNumber()} ||r||={ksp.getResidualNorm():.3e}")

    u_h, sigma_h, uhat_h, sighat_h = split_solution_to_functions(dpg, U)

    err_u = fd.assemble((u_h - u_exact)**2 * fd.dx(domain=mesh))**0.5
    PETSc.Sys.Print(f"[error] L2(u) = {err_u:.6e}")

    grad_u = ufl.grad(u_exact)
    sigma_n_exact = ufl.inner(grad_u, n)
    err_sig = fd.assemble((sighat_h - sigma_n_exact)**2 * (dS + ds))**0.5
    PETSc.Sys.Print(f"[error] L2(σ̂_n) on skeleton = {err_sig:.6e}")

if __name__ == "__main__":
    main()
