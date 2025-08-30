import numpy as np
import ufl
import firedrake as fd
from petsc4py import PETSc
from numpy.linalg import inv, matrix_rank, LinAlgError

class DPGWeakForm:
    def __init__(self, trial_spaces: list, test_spaces: list, mesh):
        self.trial_spaces = trial_spaces
        self.test_spaces = test_spaces
        self.mesh = mesh

        self._trial_offsets = []
        self._test_offsets = []

        # Precompute global offsets for trial blocks
        g_sizes = [Vs.dof_dset.layout_vec.getGlobalSize() for Vs in self.trial_spaces]
        self._trial_offsets = np.cumsum([0] + g_sizes[:-1])

        # Mark trace spaces (heuristic: look for "Trace" in name)
        self.is_trace_block = ["Trace" in Vs.ufl_element().family() for Vs in self.trial_spaces]

        self.A_global = None
        self.F_global = None

    def assemble(self, bilinear_forms, linear_forms, test_norms):
        """
        bilinear_forms: list of (trial_idx, test_idx, ufl_form)
        linear_forms:   list of (test_idx, ufl_form)
        test_norms:     list of (test_idx, ufl_form)
        """
        comm = self.mesh.comm

        # Assemble test norm (block diagonal)
        self.R_blocks = []
        self.R_invs   = []
        for j, V in enumerate(self.test_spaces):
            Rj = fd.assemble(test_norms[j], mat_type="aij").M.handle
            self.R_blocks.append(Rj)

            # Ensure block is local block-diagonal (broken test)
            # Quick structural check: if nnz per row >> dim(V), warn
            if Rj.getInfo()["nz_used"] > 2 * V.dof_dset.layout_vec.getLocalSize():
                raise RuntimeError(f"Test space {j} not broken: R has global couplings.")

            # Invert small local block
            Rloc = Rj.getDenseArray()
            try:
                Rinv = inv(Rloc)
            except LinAlgError:
                Rinv = np.linalg.pinv(Rloc)
            self.R_invs.append(Rinv)

        # Assemble B and l elementwise
        B_blocks = {}
        l_blocks = {}
        for (i, j, a_ij) in bilinear_forms:
            Bij = fd.assemble(a_ij, mat_type="aij").M.handle
            B_blocks[(i, j)] = Bij
        for (j, ell_j) in linear_forms:
            lj = fd.assemble(ell_j).dat.vec
            l_blocks[j] = lj

        # Form global A and F
        # For now: no static condensation (full monolithic)
        n_tot = sum(Vs.dof_dset.layout_vec.getGlobalSize() for Vs in self.trial_spaces)
        self.A_global = PETSc.Mat().createAIJ([n_tot, n_tot], comm=comm)
        self.F_global = PETSc.Vec().createMPI(n_tot, comm=comm)

        for (i, j), Bij in B_blocks.items():
            Rinv = self.R_invs[j]
            lj   = l_blocks[j]

            # Apply Rinv locally: A += B^T R^-1 B,  F += B^T R^-1 l
            B_dense = Bij.getDenseArray()
            Aij = B_dense.T @ (Rinv @ B_dense)
            Fi  = B_dense.T @ (Rinv @ lj.getArray())

            off_i = self._trial_offsets[i]
            n_i   = self.trial_spaces[i].dof_dset.layout_vec.getGlobalSize()
            rows  = np.arange(off_i, off_i + n_i, dtype=np.int32)

            self.A_global.setValues(rows, rows, Aij, addv=True)
            self.F_global.setValues(rows, Fi, addv=True)

        self.A_global.assemble()
        self.F_global.assemble()

    def apply_dirichlet_on_trace(self, trace_block_idx, nodes, gvals=None):
        """
        Apply essential BCs on a trace block (zero rows/cols, set RHS).
        """
        trace_space = self.trial_spaces[trace_block_idx]
        lg = trace_space.dof_dset.lgmap

        # Map local dofs to global indices in this block
        grows_in_block = np.asarray(lg.apply(nodes), dtype=np.int64)
        grows_in_block = grows_in_block[grows_in_block >= 0]  # drop ghosts

        # Global monolithic indices
        rows_mono = (grows_in_block + self._trial_offsets[trace_block_idx]).astype(np.int32)

        # Apply zeroing
        self.A_global.zeroRowsColumns(rows_mono, diag=1.0)

        if gvals is not None:
            self.F_global.setValues(rows_mono, gvals, addv=False)
            self.F_global.assemble()

    def compute_residual_estimator(self, U):
        """
        Compute elementwise residual estimator: ||R^-1 (l - B U)||^2 per element.
        """
        estimators = []
        for j, Rinv in enumerate(self.R_invs):
            # Placeholder: in real use, cache local B_j and l_j per element
            estimators.append(0.0)
        return estimators
