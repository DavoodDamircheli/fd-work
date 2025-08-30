
# Firedrake implementation of a block-assembled Ultraweak DPG for Poisson
# ----------------------------------------------------------------------------
# What you get in this single file:
# - DPGWeakForm_FD: Firedrake class to register B blocks and test-norm R blocks,
#   assemble A = B^T R^{-1} B (cell-by-cell with local R^{-1}), and assemble
#   the right-hand side F = B^T R^{-1} l.
# - Boundary handling: apply_dirichlet_on_trace() that uses Firedrake's
#   DirichletBC.apply to constrain the trace space (û) on the domain boundary.
# - A runnable demo in __main__: manufactured solution on a rectangle domain
#   u = sin(pi x) sin(2 pi y), f = -(Δu), with convergence-friendly defaults.
#
# Notes:
# - Firedrake uses PETSc under the hood; matrices are PETSc.Mat and vectors
#   are PETSc.Vec. We convert Firedrake assembled objects as needed via .M or
#   .dat.vec.
# - Cell-local extraction uses cell_node_map().values[...] to fetch the dof
#   indices per element cell for both test and trial spaces.
# - The test norm is the standard "space-induced" norm:
#     ||(τ,v)||^2 = ||τ||^2 + ||div τ||^2 + ||v||^2 + ||∇v||^2.
# - For generality, we don’t hardcode function space families: you can plug in
#   your own (e.g., RT × H1 for tests; DG for trials), just keep the order
#   consistent when you register the forms.
# ----------------------------------------------------------------------------

from __future__ import annotations
import numpy as np
from typing import Dict, Tuple, List, Optional

import firedrake as fd
from petsc4py import PETSc
import ufl
# ---------------------------------------------------------------------------
# Helper: get cell dofs for a Firedrake FunctionSpace
# ---------------------------------------------------------------------------
from petsc4py import PETSc
import numpy as np

def _cell_dofs(V, cell: int) -> np.ndarray:
    cmap = V.cell_node_map()
    try:
        return np.asarray(cmap.values_with_halo[cell, :], dtype=np.int32)
    except Exception:
        return np.asarray(cmap.values[cell, :], dtype=np.int32)

def _local_to_global_dofs(V, local_idx: np.ndarray) -> np.ndarray:
    """Map Firedrake-local dof indices to PETSc *global* row/col indices."""
    local_idx = np.asarray(local_idx, dtype=np.int32)
    lg: PETSc.LGMap = V.dof_dset.lgmap    # Firedrake exposes a PETSc LGMap here
    # PETSc.LGMap.apply returns global indices for the provided local ones
    return np.asarray(lg.apply(local_idx.tolist()), dtype=np.int32)

def _block_getValues(mat: PETSc.Mat, rows_g: np.ndarray, cols_g: np.ndarray) -> np.ndarray:
    """Safe wrapper around Mat.getValues with numpy arrays of GLOBAL indices."""
    return mat.getValues(rows_g.tolist(), cols_g.tolist())


# ---------------------------------------------------------------------------
# Core class
# ---------------------------------------------------------------------------

class DPGWeakForm_FD:
    def __init__(self, trial_spaces: List[fd.FunctionSpace], test_spaces: List[fd.FunctionSpace], mesh: fd.Mesh):
        self.trial_spaces = trial_spaces
        self.test_spaces  = test_spaces
        self.mesh         = mesh

        # Registries
        # trial_forms[(i,j)] is a UFL bilinear form: (test j, trial i)
        self.trial_forms: Dict[Tuple[int,int], ufl.form.Form] = {}
        # test_norm_forms[(j,j)] is a UFL bilinear form for the j-th test block
        self.test_norm_forms: Dict[Tuple[int,int], ufl.form.Form] = {}
        # linear forms (optional legacy accumulator per test block)
        self.linear_forms: Dict[int, ufl.form.Form] = {}

        # Assembled pieces
        self.B_blocks: Dict[Tuple[int,int], PETSc.Mat] = {}
        self.local_R_invs: Dict[Tuple[int,int], List[np.ndarray]] = {}
        self.A_global: Optional[PETSc.Mat] = None
        self.F_global: Optional[PETSc.Vec] = None

        # Default measures (can be overridden by caller via attributes)
        self.dx = fd.dx(domain=mesh)
        self.ds = fd.ds(domain=mesh)
        self.dS = fd.dS(domain=mesh)

        # Offsets for concatenated trial unknowns (computed during assembly)
        self._trial_offsets: Optional[List[int]] = None

        PETSc.Sys.Print(f"[DPGWeakForm_FD] init: {len(trial_spaces)} trial spaces, {len(test_spaces)} test spaces")

    # ------------------------------- API ----------------------------------

    def add_trial_integrator(self, form_expr: ufl.form.Form, trial_idx: int, test_idx: int):
        self.trial_forms[(trial_idx, test_idx)] = form_expr
        PETSc.Sys.Print(f"[DPG] add B: trial {trial_idx} -> test {test_idx}")

    def add_test_integrator(self, form_expr: ufl.form.Form, test_i: int, test_j: int):
        self.test_norm_forms[(test_i, test_j)] = form_expr
        PETSc.Sys.Print(f"[DPG] add R: test {test_i} <-> test {test_j}")

    def add_domain_lf_integrator(self, form_expr: ufl.form.Form, test_idx: int):
        self.linear_forms[test_idx] = self.linear_forms.get(test_idx, 0) + form_expr
        PETSc.Sys.Print(f"[DPG] add l on test {test_idx}")

    # ----------------------- internal assembly steps -----------------------

    def _assemble_B_blocks(self):
        self.B_blocks.clear()
        for (i, j), a in self.trial_forms.items():
            Aij = fd.assemble(a, mat_type="aij").M.handle  # <- PETSc.Mat, not op2.Mat
            Aij.assemble()
            self.B_blocks[(j, i)] = Aij  # keyed by (test j, trial i)
            #print(self.B_blocks[(j, i)])
        PETSc.Sys.Print(f"[DPG] B blocks: {len(self.B_blocks)}")

    def _assemble_local_R_inverses(self):
        self.local_R_invs.clear()
        for (j, k), rform in self.test_norm_forms.items():
            # R_jj global matrix (symmetric SPD typically)
            #glob = fd.assemble(rform, mat_type="aij").M
            # AFTER
            Rglob = fd.assemble(rform, mat_type="aij").M.handle   # <- PETSc.Mat
            Rglob.assemble()  # harmless if already assembled
          

            # Extract per-cell local blocks R_K and invert (or pinv)
            V_test  = rform.arguments()[1].function_space()  # (trial, test)
            V_trial = rform.arguments()[0].function_space()
            ncells  = self.mesh.cell_set.size

            self.local_R_invs[(j, k)] = []
            for cell in range(ncells):
                J_loc = _cell_dofs(V_test,  cell)
                I_loc = _cell_dofs(V_trial, cell)
                if J_loc.size == 0 or I_loc.size == 0:
                    self.local_R_invs[(j, k)].append(np.zeros((0, 0)))
                    continue
                
                J_g = _local_to_global_dofs(V_test,  J_loc)
                I_g = _local_to_global_dofs(V_trial, I_loc)
              
                R_loc = _block_getValues(Rglob, J_g, I_g)
                R_loc = 0.5 * (R_loc + R_loc.T)  # symmetrize (safety)
                
                try:
                    Rinv_loc = np.linalg.inv(R_loc)
                except np.linalg.LinAlgError:
                    Rinv_loc = np.linalg.pinv(R_loc, rcond=1e-12)
                
                self.local_R_invs[(j, k)].append(Rinv_loc)



        PETSc.Sys.Print("[DPG] local R^{-1} blocks assembled")

    def _compute_trial_offsets(self):
        offs = []
        total = 0
        for Vs in self.trial_spaces:
            n_loc = Vs.dof_dset.layout_vec.getLocalSize()
            offs.append(total)
            total += n_loc
        self._trial_offsets = offs
        return total

    # ---------------------------- public assembly --------------------------

    def assemble_global_matrix(self):
        PETSc.Sys.Print("[DPG] assembling A = B^T R^{-1} B ...")
        self._assemble_B_blocks()
        self._assemble_local_R_inverses()
        total_local = self._compute_trial_offsets()

        comm = self.mesh.comm
        A = PETSc.Mat().createAIJ([total_local, total_local], comm=comm)
        A.setUp()

        # Group trials that appear with each test block j
        trials_by_j: Dict[int, List[int]] = {}
        for (j, i) in self.B_blocks.keys():
            trials_by_j.setdefault(j, []).append(i)

        ncells = self.mesh.cell_set.size

        
        for j, i_list in trials_by_j.items():
            # test space for this block j
            any_i  = i_list[0]
            V_test = self.trial_forms[(any_i, j)].arguments()[0].function_space()
            dm_test = V_test
        
            # trial spaces + B mats for this j
            dm_trial = {i: self.trial_forms[(i, j)].arguments()[1].function_space() for i in i_list}
            Bglob    = {i: self.B_blocks[(j, i)] for i in i_list}  # <-- PETSc.Mat (use .M.handle at creation)
        
            for cell in range(ncells):
                # test dofs on this cell
                J_loc = _cell_dofs(dm_test, cell)
                if J_loc.size == 0:
                    continue
                J_g = _local_to_global_dofs(dm_test, J_loc)
        
                # local R^{-1} for this test block/cell
                
                Rinv = self.local_R_invs[(j, j)][cell]
                # build all per-trial local B blocks for this cell
                Bloc = {}
                for i in i_list:
                    Iiloc = _cell_dofs(dm_trial[i], cell)
                    if Iiloc.size == 0:
                        continue
                    Ii_g = _local_to_global_dofs(dm_trial[i], Iiloc)
                    # extract B_{j,i}[J_g, Ii_g] using PETSc Mat.getValues
                    Bloc[i] = _block_getValues(Bglob[i], J_g, Ii_g)
        
                # accumulate A_{ik} += B_i^T Rinv B_k for all i,k that exist on this cell
                for i in i_list:
                    if i not in Bloc:
                        continue
                    I_i     = _cell_dofs(dm_trial[i], cell)
                    Ii_glob = (I_i + self._trial_offsets[i]).astype(np.int32)
                    Bi      = Bloc[i]
        
                    for k in i_list:
                        if k not in Bloc:
                            continue
                        K_k     = _cell_dofs(dm_trial[k], cell)
                        Kk_glob = (K_k + self._trial_offsets[k]).astype(np.int32)
                        Bk      = Bloc[k]
        
                        Aik = Bi.T @ Rinv @ Bk
                        A.setValues(Ii_glob.tolist(), Kk_glob.tolist(), Aik, addv=True)

        A.assemble()
        self.A_global = A
        PETSc.Sys.Print("[DPG] A assembled")

    def assemble_rhs(self, rhs_forms=None, test_idx=None, rhs_form=None):
        assert self.local_R_invs, "Call assemble_global_matrix() first (it builds local R^{-1})."
        assert self.B_blocks,     "Call assemble_global_matrix() first (it builds B blocks)."
    
        if rhs_forms is None:
            rhs_forms = {}
            if (test_idx is not None) and (rhs_form is not None):
                rhs_forms[int(test_idx)] = rhs_form
    
        total_local = sum(Vs.dof_dset.layout_vec.getLocalSize() for Vs in self.trial_spaces)
        F = PETSc.Vec().createMPI(total_local, comm=self.mesh.comm); F.set(0.0)
    
        ncells = self.mesh.cell_set.size
        cached_l = {}
    
        for (j, i), B_global in self.B_blocks.items():
            V_trial = self.trial_forms[(i, j)].arguments()[1].function_space()
            V_test  = self.trial_forms[(i, j)].arguments()[0].function_space()
            off_i   = self._trial_offsets[i]
    
            # assemble / get ℓ_j once
            if j not in cached_l:
                if j in rhs_forms:
                    vj = fd.assemble(rhs_forms[j])     # firedrake.Vector
                    # use read-only PETSc Vec via context manager
                    cached_l[j] = vj                   # store the firedrake.Vector; we'll open vec_ro below
                elif j in self.linear_forms:
                    vj = fd.assemble(self.linear_forms[j])
                    cached_l[j] = vj
                else:
                    cached_l[j] = None  # zero
            vj = cached_l[j]
    
            if vj is None:
                # no load on this test block: skip
                continue
    
            # Open PETSc Vec once per block, reuse inside cell loop
            with vj.dat.vec_ro as lj:
                for cell in range(ncells):
                    It_loc = _cell_dofs(V_trial, cell)
                    Jt_loc = _cell_dofs(V_test,  cell)
                    if It_loc.size == 0 or Jt_loc.size == 0:
                        continue
    
                    It_g   = _local_to_global_dofs(V_trial, It_loc)
                    Jt_g   = _local_to_global_dofs(V_test,  Jt_loc)
    
                    # IMPORTANT: B_global must be a PETSc.Mat (use .M.handle at creation)
                    B_loc    = _block_getValues(B_global, Jt_g, It_g)
                    Rinv_loc = self.local_R_invs[(j, j)][cell]
                    l_loc    = lj.getValues(Jt_g.tolist())   # PETSc Vec read
    
                    F_loc = B_loc.T @ Rinv_loc @ l_loc
                    Iglob = (It_loc + off_i).astype(np.int32)
                    F.setValues(Iglob.tolist(), F_loc, addv=True)
    
        F.assemble()
        self.F_global = F
        PETSc.Sys.Print("[DPG] F assembled")


    # -------------------------- boundary conditions ------------------------

    def v0_apply_dirichlet_on_trace(self, trace_space: fd.FunctionSpace, g, where="on_boundary"):
        """
        Strongly impose Dirichlet on the trace unknown û inside the *monolithic*
        (concatenated) A_global, F_global that we assembled by hand.
    
        - Zeros rows & columns for those û dofs
        - Puts 1.0 on the diagonal
        - Sets RHS to the boundary value g at those dofs
        """
        assert self.A_global is not None and self.F_global is not None, "Assemble A and F first."
    
        # 1) Build a Firedrake BC to *discover constrained nodes* on trace_space
        if np.isscalar(g):
            gfun = fd.Function(trace_space); gfun.assign(float(g))
        elif isinstance(g, fd.Function):
            gfun = g
        else:
            raise TypeError("g must be a scalar or a firedrake.Function")
    
        bc = fd.DirichletBC(trace_space, gfun, where)
    
        # 2) Get the local DOF indices for û that are constrained by this BC
        nodes = np.asarray(bc.nodes, dtype=np.int32)  # Firedrake-local indices in 'trace_space'
        if nodes.size == 0:
            PETSc.Sys.Print("[DPG] Dirichlet BC: no nodes matched; nothing to do.")
            return
        print("this is the debug")
        print(nodes)
        # 3) Find which trial block index corresponds to 'trace_space' and its offset
        try:
            trace_block_idx = next(i for i, Vs in enumerate(self.trial_spaces) if Vs is trace_space)
        except StopIteration:
            raise ValueError("trace_space must be one of self.trial_spaces (same object).")
        off = self._trial_offsets[trace_block_idx]
        
        # 4) Global indices in our monolithic A,F
        rows = (nodes + off).astype(np.int32)
        
        
        # 5) Evaluate boundary values at those dofs (homog: zeros; inhomog: sample gfun)
        if np.isscalar(g):
            gvals = np.full(nodes.size, float(g), dtype=float)
        else:
            with gfun.dat.vec_ro as gv:
                gvals = gv.getValues(nodes.tolist())
    
        # 6) Zero rows & columns at 'rows', and put 1.0 on the diagonal
        #    (This makes those unknowns equal to the RHS entries.)
        print("this is the debug")
        print(rows)
        self.A_global.zeroRowsColumns(rows, diag=1.0)
      
        # 7) Set RHS entries to the boundary values at those dofs
        #    First clear whatever was there, then insert gvals.
        self.F_global.setValues(rows.tolist(), np.zeros_like(gvals), addv=False)  # INSERT
        self.F_global.setValues(rows.tolist(), gvals, addv=False)                 # INSERT
        self.F_global.assemble()
    
        PETSc.Sys.Print("[DPG] Dirichlet BC on trace applied (strong).")
    def apply_dirichlet_on_trace(self, trace_space: fd.FunctionSpace, g, where="on_boundary"):
        """
        Strongly impose Dirichlet on the trace unknown û inside the *monolithic*
        (concatenated) A_global, F_global that we assembled by hand.
    
        - Zeros rows & columns for those û dofs
        - Puts 1.0 on the diagonal
        - Sets RHS to the boundary value g at those dofs
        """
        assert self.A_global is not None and self.F_global is not None, "Assemble A and F first."
    
        # 1) Build a Firedrake BC to *discover constrained nodes* on trace_space
        if np.isscalar(g):
            gfun = fd.Function(trace_space); gfun.assign(float(g))
        elif isinstance(g, fd.Function):
            gfun = g
        else:
            raise TypeError("g must be a scalar or a firedrake.Function")
    
        bc = fd.DirichletBC(trace_space, gfun, where)
    
        # 2) Get the local DOF indices for û that are constrained by this BC
        nodes = np.asarray(bc.nodes, dtype=np.int32)  # Firedrake-local indices in 'trace_space'
        if nodes.size == 0:
            PETSc.Sys.Print("[DPG] Dirichlet BC: no nodes matched; nothing to do.")
            return
        print("this is the debug")
        print(nodes)
        # 3) Find which trial block index corresponds to 'trace_space' and its offset
        try:
            trace_block_idx = next(i for i, Vs in enumerate(self.trial_spaces) if Vs is trace_space)
        except StopIteration:
            raise ValueError("trace_space must be one of self.trial_spaces (same object).")
        off = self._trial_offsets[trace_block_idx]
        
        # 4) Global indices in our monolithic A,F
        # (A) Map local trace dofs -> global indices in the trace block
        lg = trace_space.dof_dset.lgmap
        grows_in_block = np.asarray(lg.apply(nodes), dtype=np.int64)
        grows_in_block = grows_in_block[grows_in_block >= 0]  # drop ghosts just in case
        
        # (B) Get global block starts using PETSc global sizes
        def _gsize(V):
            tmp = fd.Function(V)
            with tmp.dat.vec_ro as v:
                return v.getSize()
        
        block_sizes  = [_gsize(Vs) for Vs in self.trial_spaces]
        block_starts = np.cumsum([0] + block_sizes[:-1])
        
        # (C) Shift into monolithic global indices
        trace_block_idx   = next(i for i, Vs in enumerate(self.trial_spaces) if Vs is trace_space)
        trace_block_start = block_starts[trace_block_idx]
        rows = (grows_in_block + trace_block_start).astype(np.int32)

        
        
        # 5) Evaluate boundary values at those dofs (homog: zeros; inhomog: sample gfun)
        if np.isscalar(g):
            gvals = np.full(nodes.size, float(g), dtype=float)
        else:
            with gfun.dat.vec_ro as gv:
                gvals = gv.getValues(nodes.tolist())
    
        # 6) Zero rows & columns at 'rows', and put 1.0 on the diagonal
        #    (This makes those unknowns equal to the RHS entries.)
        print("this is the debug")
        print(rows)
        self.A_global.zeroRowsColumns(rows, diag=1.0)
      
        # 7) Set RHS entries to the boundary values at those dofs
        #    First clear whatever was there, then insert gvals.
        self.F_global.setValues(rows.tolist(), np.zeros_like(gvals), addv=False)  # INSERT
        self.F_global.setValues(rows.tolist(), gvals, addv=False)                 # INSERT
        self.F_global.assemble()
    
        PETSc.Sys.Print("[DPG] Dirichlet BC on trace applied (strong).")

            