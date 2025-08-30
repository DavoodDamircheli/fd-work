#!/usr/bin/env python3
# run_ultraweak_poisson_condensed.py
#
# Minimal example: ultraweak Poisson on unit square using the patched DPG base.
# Solve in condensed (trace-only) form.
#
# Requirements:
#   - firedrake
#   - petsc4py
#
# Make sure the patched class file "dpg_ultraweak_fd_base_patched.py" is in the same folder.
#
# Usage:
#   python3 run_ultraweak_poisson_condensed.py
#
# Notes:
#   - This assembles a Schur-complement system on [û, σ̂_n] and applies Dirichlet data to û.
#   - It stops after solving the condensed system (no interior reconstruction here).
#
import math
import numpy as np
import firedrake as fd
from petsc4py import PETSc
import ufl

from dpg_ultraweak_fd_base_patched import DPGWeakForm_FD

def main():
    deg = 1     # trial degree (DG for u, DG vector for sigma, trace spaces at same degree)
    ne  = 16    # mesh divisions per dimension

    mesh = fd.UnitSquareMesh(ne, ne)
    x, y = fd.SpatialCoordinate(mesh)

    # Manufactured solution and data
    u_exact = fd.sin(math.pi*x) * fd.sin(math.pi*y)
    f_expr  = 2*(math.pi**2) * u_exact  # -Δu = f  => f = 2π^2 sinπx sinπy

    # ------------------ Trial spaces ------------------
    V_u     = fd.FunctionSpace(mesh, "DG", deg)                # L2 scalar
    V_sigma = fd.VectorFunctionSpace(mesh, "DG", deg)          # (L2)^d
    V_uhat  = fd.FunctionSpace(mesh, "Discontinuous Lagrange Trace", deg)  # H^{1/2} trace
    V_sigh  = fd.FunctionSpace(mesh, "HDiv Trace", deg)        # H^{-1/2} (normal flux trace)

    trial_spaces = [V_u, V_sigma, V_uhat, V_sigh]

    # ------------------ Test spaces -------------------
    # Use "broken" spaces: DG for v (H1-broken), RT for tau (Hdiv-broken)
    V_v   = fd.FunctionSpace(mesh, "DG", deg+1)                # scalar
    V_tau = fd.VectorFunctionSpace(mesh, "RT", deg)            # vector H(div)
    test_spaces  = [V_v, V_tau]

    dpg = DPGWeakForm_FD(trial_spaces, test_spaces, mesh)

    # Trial/test symbols
    v  = ufl.TestFunction(V_v)
    tau= ufl.TestFunction(V_tau)

    u      = ufl.TrialFunction(V_u)
    sigma  = ufl.TrialFunction(V_sigma)
    uhat   = ufl.TrialFunction(V_uhat)
    sighat = ufl.TrialFunction(V_sigh)

    dx = fd.dx(domain=mesh)
    dS = fd.dS(domain=mesh)   # interior facets
    ds = fd.ds(domain=mesh)   # boundary facets

    # ------------------ B forms (ultraweak Poisson) ------------------
    # Test block j=1 (tau):  (sigma, tau)_K + (u, div tau)_K - <uhat, tau·n>_{∂K}
    form_tau_sigma = ufl.inner(sigma, tau)*dx
    form_tau_u     = ufl.inner(u, ufl.div(tau))*dx
    form_tau_uhat  = - ufl.inner(uhat, ufl.dot(tau, ufl.FacetNormal(mesh))) * (dS + ds)

    # Test block j=0 (v): (sigma, grad v)_K - <sighat, v>_{∂K}
    form_v_sigma   = ufl.inner(sigma, ufl.grad(v))*dx
    form_v_sighat  = - ufl.inner(sighat, v) * (dS + ds)

    # Register B blocks: (trial_idx, test_idx)
    # test indices: 0 -> v, 1 -> tau
    dpg.add_trial_integrator(form_v_sigma,   trial_idx=1, test_idx=0)   # sigma, v
    dpg.add_trial_integrator(form_v_sighat,  trial_idx=3, test_idx=0)   # sighat, v

    dpg.add_trial_integrator(form_tau_sigma, trial_idx=1, test_idx=1)   # sigma, tau
    dpg.add_trial_integrator(form_tau_u,     trial_idx=0, test_idx=1)   # u, tau
    dpg.add_trial_integrator(form_tau_uhat,  trial_idx=2, test_idx=1)   # uhat, tau

    # ------------------ Test norm (broken H1/Hdiv graph) ------------------
    # R_00: (grad v, grad w) + (v, w)
    v2 = ufl.TestFunction(V_v); w2 = ufl.TrialFunction(V_v)
    R00 = (ufl.inner(ufl.grad(w2), ufl.grad(v2)) + ufl.inner(w2, v2)) * dx
    dpg.add_test_integrator(R00, test_i=0, test_j=0)

    # R_11: (tau, zeta) + (div tau, div zeta)
    t2 = ufl.TestFunction(V_tau); z2 = ufl.TrialFunction(V_tau)
    R11 = (ufl.inner(z2, t2) + ufl.inner(ufl.div(z2), ufl.div(t2))) * dx
    dpg.add_test_integrator(R11, test_i=1, test_j=1)

    # ------------------ RHS: (f, v) ------------------
    dpg.add_domain_lf_integrator(ufl.inner(f_expr, v)*dx, test_idx=0)

    # ------------------ Assemble condensed system on traces ------------------
    # trace blocks are indices 2 (uhat) and 3 (sighat)
    dpg.set_trace_blocks([2, 3])
    dpg.assemble_condensed_matrix(trace_blocks=[2, 3])
    dpg.assemble_condensed_rhs(rhs_forms={0: ufl.inner(f_expr, v)*dx}, trace_blocks=[2, 3])

    # ------------------ Dirichlet BC on uhat (boundary û = u_exact) ----------
    u_exact_bdry = fd.Function(V_uhat)
    u_exact_bdry.interpolate(u_exact)
    # apply to condensed system: for condensed we can simply zeroRows on A_condensed
    # using the class helper would affect A_global; so do it here directly.
    # Build global indices in condensed space for uhat boundary nodes:
    bc_uhat = fd.DirichletBC(V_uhat, u_exact_bdry, \"on_boundary\")
    nodes = np.asarray(bc_uhat.nodes, dtype=np.int32)
    lg = V_uhat.dof_dset.lgmap
    grows = np.asarray(lg.apply(nodes.tolist()), dtype=np.int64)
    grows = grows[grows >= 0]

    # In condensed operator, block order is [uhat, sighat] with starts [0, size(uhat)]
    size_uhat = fd.Function(V_uhat).dat.vec.getSize()
    rows = grows.astype(np.int32)  # already within uhat-block start 0

    # Fetch g values on those dofs (global layout of the block)
    with u_exact_bdry.dat.vec_ro as gv:
        gvals = gv.getValues(grows.tolist())

    # Apply strong BCs on condensed system
    A = dpg.A_condensed
    F = dpg.F_condensed
    A.zeroRowsColumns(rows, diag=1.0)
    F.setValues(rows.tolist(), gvals, addv=False)
    F.assemble()

    # ------------------ Solve condensed system ------------------
    ksp = PETSc.KSP().create(mesh.comm)
    try:
        ksp.setType(\"cg\"); ksp.getPC().setType(\"hypre\")
    except Exception:
        ksp.setType(\"preonly\"); ksp.getPC().setType(\"lu\")
    ksp.setOperators(A)
    ksp.setFromOptions()
    Uhat = A.createVecRight()
    ksp.solve(F, Uhat)
    PETSc.Sys.Print(f\"[solve] KSP converged: {ksp.getConvergedReason()} in {ksp.getIterationNumber()} its, ||r||={ksp.getResidualNorm():.3e}\")

    # Report norms of trace solution blocks
    # Split Uhat into [uhat, sighat] blocks
    uhat_size = size_uhat
    uh_vals   = Uhat.getValues(list(range(0, uhat_size)))
    sh_vals   = Uhat.getValues(list(range(uhat_size, Uhat.getSize())))
    PETSc.Sys.Print(f\"[solution] ||û||_2={np.linalg.norm(uh_vals):.3e}  ||σ̂_n||_2={np.linalg.norm(sh_vals):.3e}\")

if __name__ == \"__main__\":
    main()
