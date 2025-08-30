# dpg_ultraweak_fd_base_patched.py
from __future__ import annotations
import numpy as np
from typing import Dict, Tuple, List, Optional

import firedrake as fd
from petsc4py import PETSc
import ufl

def _cell_dofs(V, cell: int) -> np.ndarray:
    cmap = V.cell_node_map()
    try:
        return np.asarray(cmap.values_with_halo[cell, :], dtype=np.int32)
    except Exception:
        return np.asarray(cmap.values[cell, :], dtype=np.int32)

def _local_to_global_dofs(V, local_idx: np.ndarray) -> np.ndarray:
    local_idx = np.asarray(local_idx, dtype=np.int32)
    lg: PETSc.LGMap = V.dof_dset.lgmap
    return np.asarray(lg.apply(local_idx.tolist()), dtype=np.int32)

def _block_getValues(mat: PETSc.Mat, rows_g: np.ndarray, cols_g: np.ndarray) -> np.ndarray:
    return mat.getValues(rows_g.tolist(), cols_g.tolist())

class DPGWeakForm_FD:
    def __init__(self, trial_spaces: List[fd.FunctionSpace], test_spaces: List[fd.FunctionSpace], mesh: fd.Mesh):
        self.trial_spaces = trial_spaces
        self.test_spaces  = test_spaces
        self.mesh         = mesh

        self.trial_forms: Dict[Tuple[int,int], ufl.form.Form] = {}
        self.test_norm_forms: Dict[Tuple[int,int], ufl.form.Form] = {}
        self.linear_forms: Dict[int, ufl.form.Form] = {}

        self.B_blocks: Dict[Tuple[int,int], PETSc.Mat] = {}
        self.local_R_invs: Dict[Tuple[int,int], List[np.ndarray]] = {}
        self.A_global: Optional[PETSc.Mat] = None
        self.F_global: Optional[PETSc.Vec] = None

        self.A_condensed: Optional[PETSc.Mat] = None
        self.F_condensed: Optional[PETSc.Vec] = None

        self.is_trace_block: Optional[List[bool]] = None

        self._trial_gsizes: Optional[List[int]] = None
        self._trial_gstarts: Optional[List[int]] = None

        self.dx = fd.dx(domain=mesh)
        self.ds = fd.ds(domain=mesh)
        self.dS = fd.dS(domain=mesh)

        self._trial_offsets: Optional[List[int]] = None

        PETSc.Sys.Print(f"[DPGWeakForm_FD] init: {len(trial_spaces)} trial spaces, {len(test_spaces)} test spaces")

    def add_trial_integrator(self, form_expr: ufl.form.Form, trial_idx: int, test_idx: int):
        self.trial_forms[(trial_idx, test_idx)] = form_expr
        PETSc.Sys.Print(f"[DPG] add B: trial {trial_idx} -> test {test_idx}")

    def add_test_integrator(self, form_expr: ufl.form.Form, test_i: int, test_j: int):
        self.test_norm_forms[(test_i, test_j)] = form_expr
        PETSc.Sys.Print(f"[DPG] add R: test {test_i} <-> test {test_j}]")

    def add_domain_lf_integrator(self, form_expr: ufl.form.Form, test_idx: int):
        self.linear_forms[test_idx] = self.linear_forms.get(test_idx, 0) + form_expr
        PETSc.Sys.Print(f"[DPG] add l on test {test_idx}")

    def _assemble_B_blocks(self):
        self.B_blocks.clear()
        for (i, j), a in self.trial_forms.items():
            Aij = fd.assemble(a, mat_type="aij").M.handle
            Aij.assemble()
            self.B_blocks[(j, i)] = Aij
        PETSc.Sys.Print(f"[DPG] B blocks: {len(self.B_blocks)}")

    def _assemble_local_R_inverses(self):
        self.local_R_invs.clear()
        for (j, k), rform in self.test_norm_forms.items():
            Rglob = fd.assemble(rform, mat_type="aij").M.handle
            Rglob.assemble()
            V_test  = rform.arguments()[1].function_space()
            V_trial = rform.arguments()[0].function_space()
            ncells  = self.mesh.cell_set.size
            self.local_R_invs[(j, k)] = []
            for cell in range(ncells):
                J_loc = _cell_dofs(V_test, cell)
                I_loc = _cell_dofs(V_trial, cell)
                if J_loc.size == 0:
                    self.local_R_invs[(j, k)].append(np.empty((0, 0))); continue
                J_g = _local_to_global_dofs(V_test, J_loc)
                J_g = J_g[J_g >= 0].astype(np.int32)
                if J_g.size == 0:
                    self.local_R_invs[(j, k)].append(np.empty((0, 0))); continue
                Rloc = _block_getValues(Rglob, J_g, J_g)
                try: Rinv = np.linalg.inv(Rloc)
                except Exception: Rinv = np.linalg.pinv(Rloc)
                self.local_R_invs[(j, k)].append(Rinv)
        PETSc.Sys.Print("[DPG] local R^{-1} blocks assembled")

    def _compute_trial_offsets(self) -> int:
        sizes = [Vs.dof_dset.layout_vec.getLocalSize() for Vs in self.trial_spaces]
        offs  = np.cumsum([0] + sizes[:-1]).astype(int).tolist()
        self._trial_offsets = offs
        return sum(sizes)

    def _compute_trial_global_offsets(self):
        gs = []
        for Vs in self.trial_spaces:
            tmp = fd.Function(Vs)
            with tmp.dat.vec_ro as v:
                gs.append(v.getSize())
        self._trial_gsizes  = gs
        starts = np.cumsum([0] + gs[:-1]).tolist()
        self._trial_gstarts = starts
        return gs, starts

    def assemble_global_matrix(self):
        PETSc.Sys.Print("[DPG] assembling A = B^T R^{-1} B ...")
        self._assemble_B_blocks()
        self._assemble_local_R_inverses()
        total_local = self._compute_trial_offsets()
        comm = self.mesh.comm
        A = PETSc.Mat().createAIJ([total_local, total_local], comm=comm)
        A.setUp()

        trials_by_j: Dict[int, List[int]] = {}
        for (j, i) in self.B_blocks.keys():
            trials_by_j.setdefault(j, []).append(i)

        ncells = self.mesh.cell_set.size
        for j, i_list in trials_by_j.items():
            any_i  = i_list[0]
            V_test = self.trial_forms[(any_i, j)].arguments()[0].function_space()
            dm_trial = {i: self.trial_forms[(i, j)].arguments()[1].function_space() for i in i_list}
            Bglob    = {i: self.B_blocks[(j, i)] for i in i_list}
            Rinv_list = self.local_R_invs[(j, j)]

            for cell in range(ncells):
                J_loc = _cell_dofs(V_test, cell)
                if J_loc.size == 0:
                    continue
                J_g = _local_to_global_dofs(V_test, J_loc)
                J_g = J_g[J_g >= 0].astype(np.int32)
                if J_g.size == 0:
                    continue
                Rinv = Rinv_list[cell]

                Bi_cache = {}
                for i in i_list:
                    Ii_loc = _cell_dofs(dm_trial[i], cell)
                    if Ii_loc.size == 0:
                        continue
                    Ii_g = _local_to_global_dofs(dm_trial[i], Ii_loc)
                    Ii_g = Ii_g[Ii_g >= 0].astype(np.int32)
                    if Ii_g.size == 0:
                        continue
                    Bi = _block_getValues(Bglob[i], J_g, Ii_g)
                    Bi_cache[i] = (Bi, Ii_g)

                for i in i_list:
                    if i not in Bi_cache:
                        continue
                    Bi, Ii_g = Bi_cache[i]
                    Ii_glob = (Ii_g + self._trial_offsets[i]).astype(np.int32)
                    for k in i_list:
                        if k not in Bi_cache:
                            continue
                        Bk, Ik_g = Bi_cache[k]
                        Ik_glob = (Ik_g + self._trial_offsets[k]).astype(np.int32)
                        Aik = Bi.T @ Rinv @ Bk
                        A.setValues(Ii_glob.tolist(), Ik_glob.tolist(), Aik, addv=True)

        A.assemble()
        self.A_global = A
        PETSc.Sys.Print("[DPG] A assembled")

    def assemble_rhs(self, rhs_forms=None, test_idx=None, rhs_form=None):
        assert self.local_R_inverses_ready(), "Call assemble_global_matrix() first (it builds local R^{-1})."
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

            if j not in cached_l:
                if j in rhs_forms:
                    vj = fd.assemble(rhs_forms[j])
                    cached_l[j] = vj
                elif j in self.linear_forms:
                    vj = fd.assemble(self.linear_forms[j])
                    cached_l[j] = vj
                else:
                    cached_l[j] = None
            vj = cached_l[j]
            if vj is None:
                continue

            with vj.dat.vec_ro as lj:
                for cell in range(ncells):
                    It_loc = _cell_dofs(V_trial, cell)
                    Jt_loc = _cell_dofs(V_test,  cell)
                    if It_loc.size == 0 or Jt_loc.size == 0:
                        continue
                    It_g   = _local_to_global_dofs(V_trial, It_loc)
                    Jt_g   = _local_to_global_dofs(V_test,  Jt_loc)
                    It_g   = It_g[It_g >= 0].astype(np.int32)
                    Jt_g   = Jt_g[Jt_g >= 0].astype(np.int32)
                    if It_g.size == 0 or Jt_g.size == 0:
                        continue
                    Bloc   = _block_getValues(B_global, Jt_g, It_g)
                    Rinv   = self.local_R_inverses[(j, j)][cell]
                    lj_loc = lj.getValues(Jt_g.tolist())
                    contrib = Bloc.T @ Rinv @ lj_loc
                    Ii_glob = (It_g + off_i).astype(np.int32)
                    F.setValues(Ii_glob.tolist(), contrib, addv=True)

        F.assemble()
        self.F_global = F
        PETSc.Sys.Print("[DPG] F assembled")

    def apply_dirichlet_on_trace(self, trace_space: fd.FunctionSpace, g, where="on_boundary"):
        assert self.A_global is not None and self.F_global is not None, "Assemble A and F first."
        if np.isscalar(g):
            gfun = fd.Function(trace_space); gfun.assign(float(g))
        elif isinstance(g, fd.Function):
            gfun = g
        else:
            gfun = fd.Function(trace_space)
            gfun.interpolate(g)
        bc = fd.DirichletBC(trace_space, gfun, where)

        nodes = np.asarray(bc.nodes, dtype=np.int32)
        if nodes.size == 0:
            PETSc.Sys.Print("[DPG] Dirichlet BC: no nodes matched; nothing to do.")
            return

        try:
            trace_block_idx = next(i for i, Vs in enumerate(self.trial_spaces) if Vs is trace_space)
        except StopIteration:
            raise ValueError("trace_space must be one of self.trial_spaces (same object).")

        lg = trace_space.dof_dset.lgmap
        grows_in_block = np.asarray(lg.apply(nodes.tolist()), dtype=np.int64)
        grows_in_block = grows_in_block[grows_in_block >= 0]

        if self._trial_gsizes is None or self._trial_gstarts is None:
            self._compute_trial_global_offsets()
        rows = (grows_in_block + self._trial_gstarts[trace_block_idx]).astype(np.int32)

        if np.isscalar(g):
            gvals = np.full(rows.size, float(g), dtype=float)
        else:
            with gfun.dat.vec_ro as gv:
                gvals = gv.getValues(grows_in_block.tolist())

        self.A_global.zeroRowsColumns(rows, diag=1.0)
        self.F_global.setValues(rows.tolist(), np.zeros_like(gvals), addv=False)
        self.F_global.setValues(rows.tolist(), gvals, addv=False)
        self.F_global.assemble()
        PETSc.Sys.Print("[DPG] Dirichlet BC on trace applied (strong, global-indexed).")

    def set_trace_blocks(self, trace_indices: List[int]):
        self.is_trace_block = [False]*len(self.trial_spaces)
        for t in trace_indices:
            self.is_trace_block[int(t)] = True

    def _restrict_block_to_cell(self, B_global: PETSc.Mat, V_test: fd.FunctionSpace,
                                V_trial: fd.FunctionSpace, cell: int):
        J_loc = _cell_dofs(V_test,  cell)
        I_loc = _cell_dofs(V_trial, cell)
        if J_loc.size == 0 or I_loc.size == 0:
            return None, None, None
        J_g = _local_to_global_dofs(V_test,  J_loc)
        I_g = _local_to_global_dofs(V_trial, I_loc)
        J_mask = J_g >= 0
        I_mask = I_g >= 0
        if not np.any(J_mask) or not np.any(I_mask):
            return None, None, None
        J_g = J_g[J_mask].astype(np.int32)
        I_g = I_g[I_mask].astype(np.int32)
        B_cell = _block_getValues(B_global, J_g, I_g)
        return B_cell, J_g, I_g

    def assemble_condensed_matrix(self, trace_blocks: List[int]):
        PETSc.Sys.Print("[DPG] assembling condensed S (traces-only) ...")
        self._assemble_B_blocks()
        self._assemble_local_R_inverses()
        gs, starts = self._compute_trial_global_offsets()

        trace_set = set(int(t) for t in trace_blocks)
        interior  = [i for i in range(len(self.trial_spaces)) if i not in trace_set]

        t_sizes  = [gs[t] for t in trace_blocks]
        t_starts = np.cumsum([0] + t_sizes[:-1]).tolist()

        nS = sum(t_sizes)
        S  = PETSc.Mat().createAIJ([nS, nS], comm=self.mesh.comm); S.setUp()

        trials_by_j: Dict[int, List[int]] = {}
        for (j, i) in self.B_blocks.keys():
            trials_by_j.setdefault(j, []).append(i)

        ncells = self.mesh.cell_set.size

        for j, i_list in trials_by_j.items():
            any_i = i_list[0]
            V_test = self.trial_forms[(any_i, j)].arguments()[0].function_space()
            Rinv_list = self.local_R_inverses.get((j, j), None)
            if Rinv_list is None:
                continue

            for cell in range(ncells):
                B_I_cols = []
                I_globs  = []
                for i in interior:
                    if i not in i_list:
                        continue
                    V_tri = self.trial_forms[(i, j)].arguments()[1].function_space()
                    Bglob = self.B_blocks[(j, i)]
                    Bc, Jg, Ig = self._restrict_block_to_cell(Bglob, V_test, V_tri, cell)
                    if Bc is None:
                        continue
                    B_I_cols.append(Bc)
                    I_globs.append(Ig + starts[i])

                B_T_cols = []
                T_globs  = []
                for t in trace_blocks:
                    if t not in i_list:
                        continue
                    V_tri = self.trial_forms[(t, j)].arguments()[1].function_space()
                    Bglob = self.B_blocks[(j, t)]
                    Bc, Jg, Ig = self._restrict_block_to_cell(Bglob, V_test, V_tri, cell)
                    if Bc is None:
                        continue
                    B_T_cols.append(Bc)
                    T_globs.append(Ig + t_starts[trace_blocks.index(t)])

                if not B_T_cols:
                    continue

                B_T = np.concatenate(B_T_cols, axis=1)
                B_I = np.concatenate(B_I_cols, axis=1) if B_I_cols else None
                Rinv = Rinv_list[cell]

                if B_I is None or B_I.shape[1] == 0:
                    S_cell = B_T.T @ Rinv @ B_T
                else:
                    A_II = B_I.T @ Rinv @ B_I
                    A_IT = B_I.T @ Rinv @ B_T
                    A_TI = A_IT.T
                    try:
                        A_II_inv = np.linalg.inv(A_II)
                    except Exception:
                        A_II_inv = np.linalg.pinv(A_II)
                    S_cell = B_T.T @ Rinv @ B_T - A_TI @ A_II_inv @ A_IT

                cols_S = np.concatenate(T_globs).astype(np.int32)
                S.setValues(cols_S.tolist(), cols_S.tolist(), S_cell, addv=True)

        S.assemble()
        self.A_condensed = S
        PETSc.Sys.Print("[DPG] S (condensed) assembled.")

    def assemble_condensed_rhs(self, rhs_forms: Dict[int, ufl.form.Form], trace_blocks: List[int]):
        assert self.local_R_inverses_ready(), "Call assemble_global_matrix() or _assemble_local_R_inverses() first."
        if self._trial_gsizes is None or self._trial_gstarts is None:
            self._compute_trial_global_offsets()

        gs, starts = self._trial_gsizes, self._trial_gstarts
        trace_set = set(int(t) for t in trace_blocks)
        interior  = [i for i in range(len(self.trial_spaces)) if i not in trace_set]
        t_sizes  = [gs[t] for t in trace_blocks]
        t_starts = np.cumsum([0] + t_sizes[:-1]).tolist()
        nS = sum(t_sizes)
        F = PETSc.Vec().createMPI(nS, comm=self.mesh.comm); F.set(0.0)

        trials_by_j: Dict[int, List[int]] = {}
        for (j, i) in self.B_blocks.keys():
            trials_by_j.setdefault(j, []).append(i)
        ncells = self.mesh.cell_set.size

        cached_l = {}

        for j, i_list in trials_by_j.items():
            if j not in cached_l:
                if j in rhs_forms:
                    vj = fd.assemble(rhs_forms[j])
                    cached_l[j] = vj
                elif j in self.linear_forms:
                    vj = fd.assemble(self.linear_forms[j])
                    cached_l[j] = vj
                else:
                    cached_l[j] = None
            vj = cached_l[j]
            if vj is None:
                continue

            any_i = i_list[0]
            V_test = self.trial_forms[(any_i, j)].arguments()[0].function_space()
            Rinv_list = self.local_R_inverses.get((j, j), None)
            if Rinv_list is None:
                continue

            with vj.dat.vec_ro as lj:
                for cell in range(ncells):
                    J_test_g = None

                    B_I_cols = []
                    for i in interior:
                        if i not in i_list:
                            continue
                        V_tri = self.trial_forms[(i, j)].arguments()[1].function_space()
                        Bglob = self.B_blocks[(j, i)]
                        Bc, Jg, Ig = self._restrict_block_to_cell(Bglob, V_test, V_tri, cell)
                        if Bc is None:
                            continue
                        if J_test_g is None:
                            J_test_g = Jg
                        B_I_cols.append(Bc)

                    B_T_cols = []
                    T_globs  = []
                    for t in trace_blocks:
                        if t not in i_list:
                            continue
                        V_tri = self.trial_forms[(t, j)].arguments()[1].function_space()
                        Bglob = self.B_blocks[(j, t)]
                        Bc, Jg, Ig = self._restrict_block_to_cell(Bglob, V_test, V_tri, cell)
                        if Bc is None:
                            continue
                        if J_test_g is None:
                            J_test_g = Jg
                        B_T_cols.append(Bc)
                        T_globs.append(Ig + t_starts[trace_blocks.index(t)])

                    if not B_T_cols or J_test_g is None:
                        continue

                    B_T = np.concatenate(B_T_cols, axis=1)
                    B_I = np.concatenate(B_I_cols, axis=1) if B_I_cols else None
                    Rinv = Rinv_list[cell]
                    l_cell = lj.getValues(J_test_g.tolist())

                    if B_I is None or B_I.shape[1] == 0:
                        f_t_cell = B_T.T @ Rinv @ l_cell
                    else:
                        A_II = B_I.T @ Rinv @ B_I
                        A_TI = (B_I.T @ Rinv @ B_T).T
                        try:
                            A_II_inv = np.linalg.inv(A_II)
                        except Exception:
                            A_II_inv = np.linalg.pinv(A_II)
                        f_I_cell = B_I.T @ Rinv @ l_cell
                        f_t_cell = B_T.T @ Rinv @ l_cell - A_TI @ (A_II_inv @ f_I_cell)

                    cols_S = np.concatenate(T_globs).astype(np.int32)
                    F.setValues(cols_S.tolist(), f_t_cell, addv=True)

        F.assemble()
        self.F_condensed = F
        PETSc.Sys.Print("[DPG] condensed RHS assembled.")

    def local_R_inverses_ready(self) -> bool:
        return bool(self.local_R_invs)
