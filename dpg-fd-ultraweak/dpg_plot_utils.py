# dpg_plot_utils.py
import firedrake as fd
import matplotlib.pyplot as plt

class DPGPlotter:
    """
    Lightweight Firedrake plotting utility for scalar fields on 2D meshes.
    Uses firedrake.tripcolor under the hood (matplotlib).
    """
    def __init__(self, mesh: fd.Mesh, plot_degree: int = 2):
        self.mesh = mesh
        # a smooth-ish CG space for plotting/interpolation of UFL expressions
        self.Vplot = fd.FunctionSpace(mesh, "CG", max(1, plot_degree))

    # -----------------
    # helpers
    # -----------------
    def _to_function(self, obj) -> fd.Function:
        """
        Accepts either a firedrake.Function or a UFL expression.
        Returns a firedrake.Function living in Vplot.
        """
        if isinstance(obj, fd.Function):
            # if it's already a Function, return as-is (assumed scalar)
            return obj
        # otherwise treat it as UFL expr and interpolate to Vplot
        return fd.interpolate(obj, self.Vplot)

    # -----------------
    # plotters
    # -----------------
    def plot_scalar(self, f_or_ufl, title: str | None = None, shading: str = "gouraud"):
        """
        Plot a scalar field (Function or UFL expression) with a colorbar.
        """
        f = self._to_function(f_or_ufl)
        fig, ax = plt.subplots()
        # firedrake.tripcolor builds a triangulation from the mesh
        m = fd.tripcolor(f, axes=ax, shading=shading)
        fig.colorbar(m, ax=ax)
        if title:
            ax.set_title(title)
        ax.set_aspect("equal")
        ax.set_xlabel("x")
        ax.set_ylabel("y")
        fig.tight_layout()
        return fig, ax

    def plot_comparison(self, exact_ufl_or_fun, approx_fun: fd.Function, titles=("u_exact", "u_h"), shading="gouraud"):
        """
        Side-by-side plots: exact (as UFL or Function) and approximate (Function).
        """
        uex = self._to_function(exact_ufl_or_fun)
        uh  = self._to_function(approx_fun)

        fig, axes = plt.subplots(1, 2, figsize=(10, 4), constrained_layout=True)
        m0 = fd.tripcolor(uex, axes=axes[0], shading=shading)
        fig.colorbar(m0, ax=axes[0]); axes[0].set_title(titles[0]); axes[0].set_aspect("equal")

        m1 = fd.tripcolor(uh,  axes=axes[1], shading=shading)
        fig.colorbar(m1, ax=axes[1]); axes[1].set_title(titles[1]); axes[1].set_aspect("equal")

        for ax in axes:
            ax.set_xlabel("x"); ax.set_ylabel("y")
        return fig, axes

    def plot_error(self, exact_ufl_or_fun, approx_fun: fd.Function, title="u_exact - u_h", shading="gouraud"):
        """
        Plot the error field (exact - approx).
        """
        uex = self._to_function(exact_ufl_or_fun)
        uh  = self._to_function(approx_fun)
        e   = fd.Function(self.Vplot); e.interpolate(uex - uh)

        fig, ax = plt.subplots()
        m = fd.tripcolor(e, axes=ax, shading=shading)
        fig.colorbar(m, ax=ax)
        ax.set_title(title)
        ax.set_aspect("equal")
        ax.set_xlabel("x"); ax.set_ylabel("y")
        fig.tight_layout()
        return fig, ax

    # -----------------
    # VTK export
    # -----------------
    def save_vtk(self, filename: str, **name_to_field):
        """
        Save one or more fields to VTK (Paraview). Usage:
            plotter.save_vtk("out.pvd", uh=uh, uex=u_exact)
        UFL expressions will be interpolated to Vplot automatically.
        """
        from firedrake.output import VTKFile
        vtk = VTKFile(filename)
        to_write = []
        for name, obj in name_to_field.items():
            f = self._to_function(obj)
            f.rename(name)
            to_write.append(f)
        vtk.write(*to_write)
