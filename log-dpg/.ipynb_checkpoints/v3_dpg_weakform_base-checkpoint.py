import numpy as np
import ufl
from dolfinx import mesh, fem
from mpi4py import MPI
from numpy.linalg import matrix_rank
from dolfinx.fem import form, petsc, assemble_matrix, Form,create_matrix
from petsc4py import PETSc
from ufl import as_vector
from numpy.linalg import inv, LinAlgError
from dolfinx.fem import locate_dofs_topological
from petsc4py import PETSc
from dolfinx.fem import Function, locate_dofs_topological
#from dolfinx.fem.petsc import assemble_matrix_local
#-------------------



#from dolfinx.fem.petsc import assemble_local
class DPGWeakForm:
    def __init__(self, trial_spaces: list, test_spaces: list, mesh):
        self.trial_spaces = trial_spaces  # e.g. [u_fes, sigma_fes, ...]
        self.test_spaces = test_spaces    # e.g. [tau_fes, v_fes]
        self.mesh = mesh

        self.trial_forms = {}       # (trial_idx, test_idx): ufl form
        self.test_norm_forms = {}   # (test_i, test_j): ufl form
        self.linear_forms = {}      # test_idx: ufl form

        self.bilinear_forms = {}           # ← Add this line

        self.local_R_invs = None
        self.A_global = None
        self.F_global = None
        # ... other init code

        print("[DPGWeakForm] Initialized with",
              len(trial_spaces), "trial spaces and",
              len(test_spaces), "test spaces")
    def add_bilinear_form(self, form_expr, i, j):
        self.bilinear_forms[(i, j)] = form_expr

    def add_trial_integrator(self, form, trial_idx, test_idx):
        key = (trial_idx, test_idx)
        self.trial_forms[key] = form
        print(f"[DPGWeakForm] Added trial integrator: trial {trial_idx} -> test {test_idx}")

    def add_test_integrator(self, form, test_i, test_j):
        key = (test_i, test_j)
        self.test_norm_forms[key] = form
        print(f"[DPGWeakForm] Added test norm integrator: test {test_i} <-> test {test_j}")


    def add_domain_lf_integrator(self, form, test_idx):
        # Accumulate (sum) multiple linear forms on the same test block
        if test_idx in self.linear_forms:
            self.linear_forms[test_idx] = self.linear_forms[test_idx] + form
        else:
            self.linear_forms[test_idx] = form
        print(f"[DPGWeakForm] Added linear form for test space {test_idx}")

    def __assemble_B(self):
        #print("[DPGWeakForm] Assembling B matrix...")
        self.B_blocks = {}

        for (i, j), ufl_form in self.trial_forms.items():
            #print(f"[DPGWeakForm] Assembling B[{j},{i}]")
            a_form = form(ufl_form)
            Aij = petsc.assemble_matrix(a_form)
            Aij.assemble()
            self.B_blocks[(j, i)] = Aij


    def __assemble_R(self):
        #print("[DPGWeakForm] Assembling local Riesz norm blocks...")
        self.R_blocks = {}

        for (i, j), r_form in self.test_norm_forms.items():
            #print(f"[DPGWeakForm] Assembling R[{i},{j}]")
            a_form = form(r_form)
            Aij = petsc.assemble_matrix(a_form)
            Aij.assemble()
            Aij_dense = Aij.convert("dense")  # Optional: convert to dense for inversion

            # Extract local block (naive global inverse for now)
            Aij_array = Aij_dense.getDenseArray()
            try:
                Aij_inv_array = np.linalg.inv(Aij_array)
            except np.linalg.LinAlgError:
                #rint(f"[DPGWeakForm] Warning: Matrix R[{i},{j}] is singular.")
                Aij_inv_array = np.eye(Aij_array.shape[0]) * 1e-8

            self.R_blocks[(i, j)] = Aij_inv_array
    def __assemble_local_R_inverses(self):
        self.local_R_invs = {}
    
        for (j, k), bilinear_form in self.test_norm_forms.items():
            V_trial = bilinear_form.arguments()[0].ufl_function_space()
            V_test  = bilinear_form.arguments()[1].ufl_function_space()
    
            A_global = petsc.assemble_matrix(form(bilinear_form))
            A_global.assemble()
    
            dm_trial = V_trial.dofmap
            dm_test  = V_test.dofmap
            mesh = V_test.mesh
            tdim = mesh.topology.dim
            num_cells = mesh.topology.index_map(tdim).size_local
    
            self.local_R_invs[(j, k)] = []
    
            for cell in range(num_cells):
                J = dm_test.cell_dofs(cell)    # rows = TEST dofs
                I = dm_trial.cell_dofs(cell)   # cols = TRIAL dofs
    
                R_loc = A_global.getValues(J, I)
    
                # Optional: enforce symmetry for SPD norms (helps condition prints)
                R_loc = 0.5 * (R_loc + R_loc.T)
    
                rank = matrix_rank(R_loc)
                cond = np.linalg.cond(R_loc)
                # print(f"[Cell {cell}] Rank: {rank}, Cond: {cond:.2e}, Shape: {R_loc.shape}")
    
                if rank < R_loc.shape[0] or cond > 1e12:
                    Rinv_loc = np.linalg.pinv(R_loc, rcond=1e-12)
                else:
                    try:
                        Rinv_loc = np.linalg.inv(R_loc)
                    except LinAlgError:
                        Rinv_loc = np.zeros_like(R_loc)
    
                self.local_R_invs[(j, k)].append(Rinv_loc)

    
    
    
    def assemble_global_matrix(self):
        """
        Assemble A = sum_j sum_{i,k} B_{j,i}^T R_j^{-1} B_{j,k}.
        Supports multiple trial spaces by using per-trial offsets.
        """
        print("[DPG] Assembling local R⁻¹ and B blocks first...")
        self.__assemble_B()
        self.__assemble_local_R_inverses()
    
        # Trial-space offsets and total local size
        self._trial_offsets = []
        total_local = 0
        for Vs in self.trial_spaces:
            dm = Vs.dofmap
            n_loc = dm.index_map.size_local * dm.bs
            self._trial_offsets.append(total_local)
            total_local += n_loc
    
        comm = self.mesh.comm
        self.A_global = PETSc.Mat().createAIJ([total_local, total_local], comm=comm)
        self.A_global.setUp()
    
        tdim = self.mesh.topology.dim
        num_cells = self.mesh.topology.index_map(tdim).size_local
    
        # Group available trial indices by test block j
        trials_by_j = {}
        for (j, i) in self.B_blocks.keys():
            trials_by_j.setdefault(j, []).append(i)
    
        # For each test block j, assemble all (i,k) pairs
        for j, i_list in trials_by_j.items():
            # Pick any i in this block to get the test space for j
            V_test = self.trial_forms[(i_list[0], j)].arguments()[0].ufl_function_space()
            dm_test = V_test.dofmap
    
            # Pre-prepare dofmaps for all trial spaces in i_list
            dm_trial = {i: self.trial_forms[(i, j)].arguments()[1].ufl_function_space().dofmap
                        for i in i_list}
            # PETSc matrices for B_{j,i}
            Bglob = {i: self.B_blocks[(j, i)] for i in i_list}
    
            for cell in range(num_cells):
                J = dm_test.cell_dofs(cell)             # test dofs on cell
                if len(J) == 0:
                    continue
                Rinv = self.local_R_invs[(j, j)][cell]  # local R_j^{-1}
                # Cache B_{j,i}(cell) for all i
                Bloc = {}
                for i in i_list:
                    I_i = dm_trial[i].cell_dofs(cell)
                    if len(I_i) == 0:
                        continue
                    Bloc[i] = Bglob[i].getValues(J, I_i)
    
                # Now all pairs (i,k)
                for i in i_list:
                    if i not in Bloc:
                        continue
                    I_i = dm_trial[i].cell_dofs(cell)
                    Ii_glob = I_i + self._trial_offsets[i]
                    Bi = Bloc[i]
                    for k in i_list:
                        if k not in Bloc:
                            continue
                        K_k = dm_trial[k].cell_dofs(cell)
                        Kk_glob = K_k + self._trial_offsets[k]
                        Bk = Bloc[k]
                        Aik = Bi.T @ Rinv @ Bk
                        self.A_global.setValues(Ii_glob, Kk_glob, Aik, addv=True)
    
        self.A_global.assemble()

    def assemble_rhs(self, rhs_forms=None, test_idx=None, rhs_form=None, f_expr=None):
        """
        Assemble F = Σ_{(j,i)} Σ_K B_{j,i,K}^T R_{j,K}^{-1} l_{j,K}.
    
        You can now provide RHS in three ways (priority in this order):
          1) rhs_forms: dict[int, ufl.Form or PETSc.Vec], keyed by test-block j
          2) rhs_form + test_idx: a single UFL form for that test-block
          3) legacy: self.linear_forms[j] or f_expr -> (f_expr, v_j)
    
        Notes:
          - If you pass a UFL form for block j, it must be defined on the SAME
            test space V_j (i.e., use that block's test function v_j in the form).
          - You may also pass a pre-assembled PETSc.Vec in rhs_forms[j] (advanced).
        """
        assert self.local_R_invs is not None, "R⁻¹ must be assembled first"
        assert self.B_blocks       is not None, "B blocks must be assembled first"
    
        # Normalize inputs
        if rhs_forms is None:
            if (test_idx is not None) and (rhs_form is not None):
                rhs_forms = {int(test_idx): rhs_form}
            else:
                rhs_forms = {}
    
        # Ensure offsets (re-use if A was already assembled)
        if not hasattr(self, "_trial_offsets"):
            self.__assemble_B()
            self.__assemble_local_R_inverses()
            self._trial_offsets = []
            total_local = 0
            for Vs in self.trial_spaces:
                dm = Vs.dofmap
                n_loc = dm.index_map.size_local * dm.bs
                self._trial_offsets.append(total_local)
                total_local += n_loc
        else:
            total_local = sum(Vs.dofmap.index_map.size_local * Vs.dofmap.bs
                              for Vs in self.trial_spaces)
    
        self.F_global = PETSc.Vec().createMPI(total_local, comm=self.mesh.comm)
        self.F_global.set(0.0)
    
        tdim = self.mesh.topology.dim
        num_cells = self.mesh.topology.index_map(tdim).size_local
    
        cached_l = {}
    
        for (j, i), B_global in self.B_blocks.items():
            # spaces & offsets for this (test j, trial i) block
            V_trial = self.trial_forms[(i, j)].arguments()[1].ufl_function_space()
            V_test  = self.trial_forms[(i, j)].arguments()[0].ufl_function_space()
            dm_trial = V_trial.dofmap
            dm_test  = V_test.dofmap
            off_i    = self._trial_offsets[i]
    
            # assemble l_j only once per test block j
            if j not in cached_l:
                l_src = None
    
                # (1) explicit forms/vecs provided by caller
                if j in rhs_forms and rhs_forms[j] is not None:
                    l_src = rhs_forms[j]
    
                # (2) legacy: user-supplied linear form dictionary on self
                elif hasattr(self, "linear_forms") and (j in self.linear_forms):
                    l_src = self.linear_forms[j]
    
                # (3) legacy: scalar/vector f_expr fallback: build (f_expr, v_j)
                elif f_expr is not None:
                    vj = ufl.TestFunction(V_test)
                    if vj.ufl_shape != ():
                        # If f_expr is scalar but vj is vector-valued, broadcast it
                        try:
                            _ = f_expr.ufl_shape  # may fail for scalar Constants
                            fe_shape = f_expr.ufl_shape
                        except Exception:
                            fe_shape = ()
    
                        if fe_shape == ():
                            f_expr_vec = ufl.as_vector([f_expr] * vj.ufl_shape[0])
                        else:
                            f_expr_vec = f_expr
                        l_src = ufl.dot(f_expr_vec, vj) * ufl.dx
                    else:
                        #l_src = (f_expr * vj) * ufl.dx
                        l_src = (f_expr * vj) * self.dx   # store dxq as self.dx at init
    
                # Build the PETSc vector for l_j
                if isinstance(l_src, PETSc.Vec):
                    l_vec = l_src.copy()  # assume assembled on V_test
                elif l_src is None:
                    # zero load for this test block
                    l_vec = PETSc.Vec().createMPI(dm_test.index_map.size_local * dm_test.bs,
                                                  comm=self.mesh.comm)
                    l_vec.set(0.0); l_vec.assemble()
                else:
                    # UFL form path
                    rhs_form = fem.form(l_src)
                    l_vec = fem.petsc.create_vector(rhs_form)
                    fem.petsc.assemble_vector(l_vec, rhs_form)
                    l_vec.ghostUpdate(addv=PETSc.InsertMode.ADD, mode=PETSc.ScatterMode.REVERSE)
    
                # Optionally add Neumann vector if compatible with this test block
                if hasattr(self, "G_neumann") and (self.G_neumann is not None):
                    if self.G_neumann.getLocalSize() == l_vec.getLocalSize():
                        l_vec.axpy(1.0, self.G_neumann)
    
                cached_l[j] = l_vec
            else:
                l_vec = cached_l[j]
    
            # Accumulate F via local R⁻¹
            for cell in range(num_cells):
                It = dm_trial.cell_dofs(cell)
                Jt = dm_test.cell_dofs(cell)
                if len(It) == 0 or len(Jt) == 0:
                    continue
                B_loc    = B_global.getValues(Jt, It)
                Rinv_loc = self.local_R_invs[(j, j)][cell]
                l_loc    = l_vec.getValues(Jt)
    
                F_loc = B_loc.T @ Rinv_loc @ l_loc
                Iglob = It + off_i
                self.F_global.setValues(Iglob, F_loc, addv=True)
    
        self.F_global.assemble()
        # print("[DPG] Global RHS vector assembled.")

    def row_elimination_apply_dirichlet_bc_on_trace(self, trace_space, facet_tags, tag_id, g_func):
        import numpy as np
        from dolfinx.fem import Function, locate_dofs_topological
    
        if self.A_global is None or self.F_global is None:
            raise RuntimeError("Assemble A and F before BCs.")
        if not hasattr(self, "_trial_offsets"):
            raise RuntimeError("Offsets missing; assemble first.")
    
        A, F = self.A_global, self.F_global
        A.assemble(); F.assemble()
    
        mesh = trace_space.mesh
        comm = mesh.comm
        tdim, fdim = mesh.topology.dim, mesh.topology.dim - 1
    
        # Locate boundary DOFs for this space (facet → else vertices/edges if CG)
        facets = facet_tags.find(tag_id)
        dofs = locate_dofs_topological(trace_space, fdim, facets)
        if dofs.size == 0:  # CG fallback
            mesh.topology.create_connectivity(fdim, 0)
            mesh.topology.create_connectivity(fdim, 1)
            f2v = mesh.topology.connectivity(fdim, 0)
            f2e = mesh.topology.connectivity(fdim, 1)
            bverts = np.unique(np.hstack([f2v.links(int(f)) for f in facets])) if len(facets) else np.array([], np.int32)
            bedges = np.unique(np.hstack([f2e.links(int(f)) for f in facets])) if len(facets) else np.array([], np.int32)
            dofs_v = locate_dofs_topological(trace_space, 0, bverts) if bverts.size else np.array([], np.int32)
            dofs_e = locate_dofs_topological(trace_space, 1, bedges) if bedges.size else np.array([], np.int32)
            dofs   = np.unique(np.concatenate([dofs_v, dofs_e])).astype(np.int32)
    
        if dofs.size == 0:
            if comm.rank == 0:
                print(f"[DPG] No DOFs for tag {tag_id} in this trace space.")
            return
    
        # Values u0 at those DOFs
        if np.isscalar(g_func) or isinstance(g_func, PETSc.ScalarType):
            g_expr = Function(trace_space); g_expr.x.array[:] = float(g_func)
        else:
            g_expr = g_func
        vals = g_expr.x.array[dofs].astype(PETSc.ScalarType)
    
        # Global indices for these DOFs (block offset)
        try:
            tindex = self.trial_spaces.index(trace_space)
        except ValueError:
            raise RuntimeError("trace_space must be one of trial_spaces")
        off = self._trial_offsets[tindex]
    
        m, n = A.getSize()
        zero_row = np.zeros(n, dtype=PETSc.ScalarType)
    
        # Row-only elimination — no column reads
        for dof, val in zip(dofs, vals):
            glob = off + int(dof)
            A.setValues([glob], range(n), zero_row)  # zero row
            A.setValue(glob, glob, 1.0)              # set diag
            F.setValue(glob, val)                    # set RHS
    
        A.assemble(); F.assemble()
        if comm.rank == 0:
            print(f"[DPG] Applied (row-only) Dirichlet to {len(dofs)} DOFs (tag={tag_id}).")
 
    def apply_dirichlet_bc_on_trace_fast(self, trace_space, facet_tags, tag_ids, g):
        """
        Fast Dirichlet on hat_u (û) using PETSc batch zeroing.
        Tries symmetric zeroRowsColumns; falls back to row-only zeroRows.
        Works for zero or nonzero BCs g.
        """
        import numpy as np
        from dolfinx.fem import Function, locate_dofs_topological
    
        if self.A_global is None or self.F_global is None:
            raise RuntimeError("Assemble A and F before applying BCs.")
        if not hasattr(self, "_trial_offsets"):
            raise RuntimeError("Offsets missing; assemble first.")
    
        A, F = self.A_global, self.F_global
        A.assemble(); F.assemble()
    
        mesh = trace_space.mesh
        comm = mesh.comm
        tdim, fdim = mesh.topology.dim, mesh.topology.dim - 1
    
        # ---- collect boundary facets for the requested tags
        if np.isscalar(tag_ids): tag_ids = [int(tag_ids)]
        facets_all = np.array([], dtype=np.int32)
        for tid in tag_ids:
            f = facet_tags.find(int(tid))
            if f.size:
                facets_all = np.concatenate([facets_all, f.astype(np.int32)])
        facets_all = np.unique(facets_all)
    
        if facets_all.size == 0:
            if comm.rank == 0:
                print("[DPG] No boundary facets for the given tags; nothing to constrain.")
            return
    
        # ---- dofs on those facets (facet spaces); fallback to verts/edges for CG
        dofs = locate_dofs_topological(trace_space, fdim, facets_all)
        if dofs.size == 0:
            mesh.topology.create_connectivity(fdim, 0)
            mesh.topology.create_connectivity(fdim, 1)
            f2v = mesh.topology.connectivity(fdim, 0)
            f2e = mesh.topology.connectivity(fdim, 1)
            bverts = np.unique(np.hstack([f2v.links(int(f)) for f in facets_all])) if facets_all.size else np.array([], np.int32)
            bedges = np.unique(np.hstack([f2e.links(int(f)) for f in facets_all])) if facets_all.size else np.array([], np.int32)
            dv = locate_dofs_topological(trace_space, 0, bverts) if bverts.size else np.array([], np.int32)
            de = locate_dofs_topological(trace_space, 1, bedges) if bedges.size else np.array([], np.int32)
            dofs = np.unique(np.concatenate([dv, de])).astype(np.int32)
    
        if dofs.size == 0:
            if comm.rank == 0:
                print("[DPG] No DOFs found to constrain in this trace space.")
            return
    
        # ---- map to global unknown indices of the full system
        try:
            tindex = self.trial_spaces.index(trace_space)
        except ValueError:
            raise RuntimeError("trace_space must be one of trial_spaces")
        off = self._trial_offsets[tindex]
        glob = (off + dofs).astype(np.int32)  # 1D array of ints
    
        # ---- BC values
        if np.isscalar(g) or isinstance(g, PETSc.ScalarType):
            g_vals = np.full(dofs.shape, float(g), dtype=PETSc.ScalarType)
        elif isinstance(g, Function):
            g_vals = g.x.array[dofs].astype(PETSc.ScalarType)
        else:
            raise TypeError("g must be a scalar or a dolfinx Function in the same space.")
    
        # ---- try symmetric: zeroRowsColumns (vectorized)
        # petsc4py usually supports: Mat.zeroRowsColumns(rows, diag, x=None, b=None)
        # rows can be a list/ndarray or an IS.
        def _zero_rows_columns(rows, diag, xvec=None, bvec=None):
            try:
                A.zeroRowsColumns(rows, diag, xvec, bvec)
                return True
            except AttributeError:
                return False
    
        # Build global vector with g at constrained indices
        x = A.createVecRight(); x.set(0.0)
        if not np.allclose(g_vals, 0.0):
            x.setValues(glob, g_vals)
        x.assemble()
    
        # Case 1: symmetric & zero Dirichlet (fastest)
        if np.allclose(g_vals, 0.0):
            if _zero_rows_columns(glob, 1.0, None, None):
                F.setValues(glob, g_vals); F.assemble(); A.assemble()
                if comm.rank == 0:
                    print(f"[DPG] Fast Dirichlet (sym, zero) on {glob.size} DOFs.")
                return
            # fallback to row-only
            try:
                A.zeroRows(glob, 1.0, None, None)
                F.setValues(glob, g_vals); F.assemble(); A.assemble()
                if comm.rank == 0:
                    print(f"[DPG] Dirichlet (row-only, zero) on {glob.size} DOFs.")
                return
            except AttributeError:
                pass
    
        # Case 2: symmetric & nonzero Dirichlet
        else:
            if _zero_rows_columns(glob, 1.0, x, F):
                A.assemble(); F.assemble()
                if comm.rank == 0:
                    print(f"[DPG] Fast Dirichlet (sym, nonzero) on {glob.size} DOFs.")
                return
            # fallback: explicit RHS shift + symmetric zero
            try:
                tmp = A.createVecLeft()
                A.mult(x, tmp)           # tmp = A * x
                F.axpy(-1.0, tmp)        # F := F - tmp
                if _zero_rows_columns(glob, 1.0, None, None):
                    F.setValues(glob, g_vals)  # ensure exact values
                    F.assemble(); A.assemble()
                    if comm.rank == 0:
                        print(f"[DPG] Dirichlet (sym via shift) on {glob.size} DOFs.")
                    return
            except AttributeError:
                pass
    
        # Final fallback: row-only (works everywhere; non-SPD)
        try:
            A.zeroRows(glob, 1.0, x if not np.allclose(g_vals, 0.0) else None,
                       F if not np.allclose(g_vals, 0.0) else None)
            # For safety, set RHS entries explicitly:
            F.setValues(glob, g_vals)
            F.assemble(); A.assemble()
            if comm.rank == 0:
                print(f"[DPG] Dirichlet (row-only) on {glob.size} DOFs.")
        except AttributeError as e:
            raise RuntimeError("Your PETSc build lacks zeroRowsColumns and zeroRows.") from e
    

    
    def apply_neumann_bc_on_rhs(self, neumann_form, facet_tags, tag_id):
        """
        Assemble and apply Neumann BC contribution to the RHS.
    
        Parameters:
            neumann_form: a UFL form representing ∫_ΓN h · v ds
            facet_tags  : dolfinx.mesh.meshtags with boundary info
            tag_id      : integer ID marking Neumann boundary
        """
 
    
        # Assemble Neumann RHS into test function space
        mesh = neumann_form.ufl_domain()
        ds_N = ufl.Measure("ds", domain=mesh, subdomain_data=facet_tags)
        neumann_form_tagged = ufl.replace(neumann_form, {ufl.ds: ds_N(tag_id)})
    
        neumann_vec = fem.petsc.assemble_vector(fem.form(neumann_form_tagged))
        neumann_vec.ghostUpdate(addv=PETSc.InsertMode.ADD, mode=PETSc.ScatterMode.REVERSE)
    
        # Save Neumann vector to use in Bᵀ R⁻¹ G
        self.G_neumann = neumann_vec
        #print("[DPG] Neumann boundary contribution assembled.")
