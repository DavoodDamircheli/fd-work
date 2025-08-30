#!/usr/bin/env python3
# run_ultraweak_poisson_condensed_with_error.py
#
# Solves ultraweak Poisson in condensed (traces-only) form,
# reconstructs interior (u, sigma) per cell, and reports L2 errors.
#
import math
import numpy as np
import firedrake as fd
from petsc4py import PETSc
import ufl

from dpg_ultraweak_fd_base_patched import DPGWeakForm_FD

def reconstruct_interior(dpg, trace_blocks, Uhat, rhs_forms):
    """
    Per-cell reconstruction of interior unknowns (u, sigma) given trace solution Uhat.
    Returns Functions uh (DG scalar), sigmah (DG vector), and also filled trace Functions (uhat_h, sighat_h).
    """
    mesh = dpg.mesh
    V_u, V_sigma, V_uhat, V_sigh = dpg.trial_spaces
    V_v, V_tau = dpg.test_spaces

    # Build Functions to hold reconstructions
    uh      = fd.Function(V_u);      uh.assign(0.0)
    sigmah  = fd.Function(V_sigma);  sigmah.assign(0.0)
    uhat_h  = fd.Function(V_uhat);   uhat_h.assign(0.0)
    sighat_h= fd.Function(V_sigh);   sighat_h.assign(0.0)

    # Fill the trace Functions directly from Uhat (block order [uhat, sighat])
    tmp_uh = fd.Function(V_uhat)
    with tmp_uh.dat.vec_ro as v:
        size_uhat = v.getSize()
    with uhat_h.dat.vec as v:
        v.setValues(range(size_uhat), Uhat.getValues(list(range(size_uhat))), addv=False)
    with sighat_h.dat.vec as v:
        v.setValues(range(V_sigh.dof_dset.layout_vec.getSize() if hasattr(V_sigh.dof_dset, "layout_vec") else V_sigh.dof_dset.size),
                    Uhat.getValues(list(range(size_uhat, Uhat.getSize()))), addv=False)

    # Prepare rhs test vectors lj for each test block
    rhs_vec = {}
    for j, form in rhs_forms.items():
        rhs_vec[j] = fd.assemble(form)

    # Helper to map local dofs to global PETSc indices
    def _cell_dofs(V, cell):
        cmap = V.cell_node_map()
        try:
            return np.asarray(cmap.values_with_halo[cell, :], dtype=np.int32)
        except Exception:
            return np.asarray(cmap.values[cell, :], dtype=np.int32)

    def _lg(V):
        return V.dof_dset.lgmap

    def _ltg(V, loc):
        return np.asarray(_lg(V).apply(loc.tolist()), dtype=np.int32)

    # Identify interior vs trace indices
    trace_set = set(int(t) for t in trace_blocks)
    interior  = [i for i in range(len(dpg.trial_spaces)) if i not in trace_set]
    # convenience maps for spaces
    def tri_space(i,j):
        return dpg.trial_forms[(i,j)].arguments()[1].function_space()
    def tst_space(i,j):
        return dpg.trial_forms[(i,j)].arguments()[0].function_space()

    # Build tests grouped by j
    trials_by_j = {}
    for (j,i) in dpg.B_blocks.keys():
        trials_by_j.setdefault(j, []).append(i)

    ncells = mesh.cell_set.size
    # For each test block j we have local Rinv per cell
    # Reconstruct by normal equations restricted to interior unknowns:
    # A_II u_I = sum_j B_Ij^T Rinv_j ( l_j - B_Tj u_T )
    for cell in range(ncells):
        A_II = None
        rhsI = None
        for j, i_list in trials_by_j.items():
            if (j,j) not in dpg.local_R_invs:
                continue
            Rinv = dpg.local_R_invs[(j,j)][cell]
            # Build J_g once from any participating trial
            V_test = tst_space(i_list[0], j)
            J_loc = _cell_dofs(V_test, cell)
            if J_loc.size == 0:
                continue
            J_g = _ltg(V_test, J_loc)
            J_g = J_g[J_g >= 0]
            if J_g.size == 0:
                continue
            # Get l_j(cell)
            lj = rhs_vec.get(j, None)
            if lj is None:
                l_cell = np.zeros(J_g.size)
            else:
                with lj.dat.vec_ro as lv:
                    l_cell = lv.getValues(J_g.tolist())

            # Build B_Ij and B_Tj for this cell
            B_I_cols = []
            I_g_cols = []
            for i in interior:
                if i not in i_list:
                    continue
                V_tri = tri_space(i, j)
                Bglob = dpg.B_blocks[(j, i)]
                I_loc = _cell_dofs(V_tri, cell)
                if I_loc.size == 0:
                    continue
                I_g = _ltg(V_tri, I_loc); I_g = I_g[I_g >= 0]
                if I_g.size == 0:
                    continue
                # extract local block
                B_Ij = Bglob.getValues(J_g.tolist(), I_g.tolist())
                B_I_cols.append(B_Ij)
                I_g_cols.append((i, I_g))

            B_T_cols = []
            T_g_cols = []
            for t in trace_blocks:
                if t not in i_list:
                    continue
                V_tri = tri_space(t, j)
                Bglob = dpg.B_blocks[(j, t)]
                T_loc = _cell_dofs(V_tri, cell)
                if T_loc.size == 0:
                    continue
                T_g = _ltg(V_tri, T_loc); T_g = T_g[T_g >= 0]
                if T_g.size == 0:
                    continue
                B_Tj = Bglob.getValues(J_g.tolist(), T_g.tolist())
                B_T_cols.append(B_Tj)
                T_g_cols.append((t, T_g))

            if not B_I_cols:
                continue

            B_I = np.concatenate(B_I_cols, axis=1)
            # Build concatenated trace vector for this cell in the same order as B_T_cols
            if B_T_cols:
                B_T = np.concatenate(B_T_cols, axis=1)
                # Create per-cell trace dof values from Uhat
                # condensed ordering: [uhat (0..size_uhat-1), sighat (size_uhat..)]
                uT_cell_vals = []
                for (t, T_g) in T_g_cols:
                    if t == trace_blocks[0]:  # uhat
                        offs = 0
                    else:                      # sighat
                        offs = size_uhat
                    uT_cell_vals.append(Uhat.getValues((T_g + offs).tolist()))
                uT_cell = np.concatenate(uT_cell_vals)
                r_cell = l_cell - B_T @ uT_cell
            else:
                r_cell = l_cell

            # Accumulate normal equations
            A_loc = B_I.T @ Rinv @ B_I
            b_loc = B_I.T @ Rinv @ r_cell

            if A_II is None:
                A_II = A_loc
                rhsI = b_loc
            else:
                A_II = A_II + A_loc
                rhsI = rhsI + b_loc

        if A_II is None:
            continue

        # Solve for interior dofs vector u_I (concatenated per interior block order in I_g_cols sequence)
        try:
            u_I = np.linalg.solve(A_II, rhsI)
        except Exception:
            u_I = np.linalg.pinv(A_II) @ rhsI

        # Scatter u_I back into uh and sigmah
        cursor = 0
        for (j, i_list) in trials_by_j.items():
            pass  # only to silence unused; we already built I_g_cols in the last j-loop

        # We must rebuild I_g_cols for the last j that contributed; safer: recompute once per cell across all i
        Iglob_all = []
        for i in interior:
            # pick any j that contains i to fetch the dofs; prefer j=0 if present
            chosen_j = None
            for jj in trials_by_j.keys():
                if i in trials_by_j[jj]:
                    chosen_j = jj; break
            if chosen_j is None:
                continue
            V_tri = tri_space(i, chosen_j)
            I_loc = _cell_dofs(V_tri, cell)
            if I_loc.size == 0:
                continue
            I_g = _ltg(V_tri, I_loc); I_g = I_g[I_g >= 0]
            if I_g.size == 0:
                continue
            Iglob_all.append((i, I_g))

        # The order of concatenation in B_I_cols above was by the loop over "interior"
        # We'll respect that order here, too.
        cursor = 0
        for (i, I_g) in Iglob_all:
            n = I_g.size
            vals = u_I[cursor:cursor+n]
            cursor += n
            if i == 0:
                with uh.dat.vec as v:
                    v.setValues(I_g.tolist(), vals, addv=True)
            elif i == 1:
                with sigmah.dat.vec as v:
                    v.setValues(I_g.tolist(), vals, addv=True)

    uh.dat.vec.assemblyBegin(); uh.dat.vec.assemblyEnd()
    sigmah.dat.vec.assemblyBegin(); sigmah.dat.vec.assemblyEnd()

    return uh, sigmah, uhat_h, sighat_h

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

    # Firedrake Arguments
    v   = fd.TestFunction(V_v)
    tau = fd.TestFunction(V_tau)
    u      = fd.TrialFunction(V_u)
    sigma  = fd.TrialFunction(V_sigma)
    uhat   = fd.TrialFunction(V_uhat)
    sighat = fd.TrialFunction(V_sigh)

    dx = fd.dx(domain=mesh); dS = fd.dS(domain=mesh); ds = fd.ds(domain=mesh)
    n  = ufl.FacetNormal(mesh)

    # ---- B forms (with proper restrictions on facets) ----
    form_tau_sigma = ufl.dot(sigma, tau) * dx
    form_tau_u     = ufl.inner(u, ufl.div(tau)) * dx
    form_tau_uhat  = (- ufl.inner(uhat('+'), ufl.dot(tau('+'), n('+'))) * dS
                      - ufl.inner(uhat('-'), ufl.dot(tau('-'), n('-'))) * dS
                      - ufl.inner(uhat,      ufl.dot(tau,      n     )) * ds)

    form_v_sigma   = ufl.dot(sigma, ufl.grad(v)) * dx
    form_v_sighat  = (- ufl.inner(sighat('+'), v('+')) * dS
                      - ufl.inner(sighat('-'), v('-')) * dS
                      - ufl.inner(sighat,      v     ) * ds)

    # Register B
    dpg.add_trial_integrator(form_v_sigma,   trial_idx=1, test_idx=0)  # (sigma, grad v)
    dpg.add_trial_integrator(form_v_sighat,  trial_idx=3, test_idx=0)  # (-<sighat, v>)
    dpg.add_trial_integrator(form_tau_sigma, trial_idx=1, test_idx=1)  # (sigma, tau)
    dpg.add_trial_integrator(form_tau_u,     trial_idx=0, test_idx=1)  # (u, div tau)
    dpg.add_trial_integrator(form_tau_uhat,  trial_idx=2, test_idx=1)  # (-<uhat, tau·n>)

    # Test norm
    v2 = fd.TestFunction(V_v); w2 = fd.TrialFunction(V_v)
    R00 = (ufl.inner(ufl.grad(w2), ufl.grad(v2)) + ufl.inner(w2, v2)) * dx
    dpg.add_test_integrator(R00, test_i=0, test_j=0)
    t2 = fd.TestFunction(V_tau); z2 = fd.TrialFunction(V_tau)
    R11 = (ufl.inner(z2, t2) + ufl.inner(ufl.div(z2), ufl.div(t2))) * dx
    dpg.add_test_integrator(R11, test_i=1, test_j=1)

    # RHS
    L0 = ufl.inner(f_expr, v) * dx
    dpg.add_domain_lf_integrator(L0, test_idx=0)

    # Condensed assembly
    dpg.set_trace_blocks([2, 3])
    dpg.assemble_condensed_matrix(trace_blocks=[2, 3])
    dpg.assemble_condensed_rhs(rhs_forms={0: L0}, trace_blocks=[2, 3])

    # Dirichlet on û = u_exact
    u_exact_bdry = fd.Function(V_uhat); u_exact_bdry.interpolate(u_exact)
    bc_uhat = fd.DirichletBC(V_uhat, u_exact_bdry, "on_boundary")
    nodes = np.asarray(bc_uhat.nodes, dtype=np.int32)
    lg = V_uhat.dof_dset.lgmap
    grows = np.asarray(lg.apply(nodes.tolist()), dtype=np.int64); grows = grows[grows >= 0]
    # place boundary values into condensed system
    A = dpg.A_condensed; F = dpg.F_condensed
    with u_exact_bdry.dat.vec_ro as gv:
        gvals = gv.getValues(grows.tolist())
    rows = grows.astype(np.int32)  # uhat block offset 0
    A.zeroRowsColumns(rows, diag=1.0)
    F.setValues(rows.tolist(), gvals, addv=False); F.assemble()

    # Solve condensed
    ksp = PETSc.KSP().create(mesh.comm)
    try:
        ksp.setType("cg"); ksp.getPC().setType("hypre")
    except Exception:
        ksp.setType("preonly"); ksp.getPC().setType("lu")
    ksp.setOperators(A); ksp.setFromOptions()
    Uhat = A.createVecRight(); ksp.solve(F, Uhat)
    PETSc.Sys.Print(f"[solve] reason={ksp.getConvergedReason()} its={ksp.getIterationNumber()} ||r||={ksp.getResidualNorm():.3e}")

    # Reconstruct interior and compute L2 errors
    uh, sigmah, uhat_h, sighat_h = reconstruct_interior(dpg, trace_blocks=[2,3], Uhat=Uhat, rhs_forms={0: L0})

    # L2 error in u over the domain
    err_u = fd.assemble((uh - u_exact)**2 * fd.dx(domain=mesh))**0.5
    PETSc.Sys.Print(f"[error] L2(u) = {err_u:.6e}")

    # Optional: boundary trace error for σ·n (compare sighat_h vs ∂u_exact/∂n)
    grad_u = ufl.grad(u_exact)
    nrm = ufl.FacetNormal(mesh)
    sigma_n_exact = ufl.inner(grad_u, nrm)
    err_sig = fd.assemble((sighat_h - sigma_n_exact)**2 * (fd.dS(domain=mesh) + fd.ds(domain=mesh)))**0.5
    PETSc.Sys.Print(f"[error] L2(σ̂_n) on skeleton = {err_sig:.6e}")

if __name__ == "__main__":
    main()
