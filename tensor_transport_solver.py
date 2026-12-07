"""Conservative full-tensor AMR on uniform Cartesian cells (NumPy/SciPy, CPU).

The stationary equation is div(Sigma grad(phi)) = 0, with
Sigma = sigma_perp I + (sigma_parallel - sigma_perp) m m.T.
This includes all off-diagonal entries. It is NOT an angle-dependent scalar.

Discretization: lowest-order hybrid/mimetic finite volume on rectangular cells.
Cell potentials and zero-flux boundary faces are eliminated locally. Shared
internal face potentials enforce continuity of normal current. The resulting
system is symmetric positive definite for positive-definite conductivity tensors
and at least one Dirichlet face per connected component. See Droniou et al.,
MMMAS 20 (2010), 265--295, https://arxiv.org/abs/0812.2097.

Importing this module never connects to BORIS, starts simulations, or writes
files. TensorAMRTransport supplies the existing film/contact layout and the
attributes consumed by BorisCurrentAdapter. CartesianMesh and
ConservativeTensorSolver also support other uniform Cartesian cell assemblies.
"""
from __future__ import annotations

from dataclasses import dataclass
from time import perf_counter
from typing import Mapping

import numpy as np
from scipy.sparse import coo_matrix, csr_matrix
from scipy.sparse.csgraph import connected_components
from scipy.sparse.linalg import LinearOperator, cg, splu

REFERENCE_VOLTAGE = 0.110
__all__ = ["REFERENCE_VOLTAGE", "amr_conductivity", "CartesianMesh", "ConservativeTensorSolver", "TensorAMRTransport", "skyrmion_fabric_mesh"]


def amr_conductivity(magnetization, sigma_perp, sigma_parallel):
    """Return (...,3,3) symmetric conductivity tensors, in S/m.

    M may be unit magnetization or magnetization in A/m. It is normalized here.
    Both principal conductivities must be positive and finite.
    """
    m = np.asarray(magnetization, dtype=float)
    if m.ndim < 1 or m.shape[-1] != 3 or not np.isfinite(m).all():
        raise ValueError("Magnetization must be finite with a final dimension of 3")
    magnitude = np.linalg.norm(m, axis=-1)
    if np.any(magnitude == 0):
        raise ValueError("Magnetization direction is undefined for zero vectors")
    perpendicular = np.asarray(sigma_perp, dtype=float)
    parallel = np.asarray(sigma_parallel, dtype=float)
    if not np.isfinite(perpendicular).all() or not np.isfinite(parallel).all() or np.any(perpendicular <= 0) or np.any(parallel <= 0):
        raise ValueError("Principal conductivities must be positive and finite")
    unit_m = m / magnitude[..., None]
    return perpendicular[..., None, None] * np.eye(3) + (parallel - perpendicular)[..., None, None] * unit_m[..., :, None] * unit_m[..., None, :]


@dataclass
class CartesianMesh:
    """Uniform Cartesian cells and prescribed boundary face potentials.

    cells: integer (n,3) lower-corner coordinates in x,y,z grid units.
    steps: physical (dx,dy,dz), in metres.
    dirichlet: { (axis, ix, iy, iz): potential_in_volts }.
    A face key specifies its normal axis and lower grid-plane coordinates.
    Faces absent from dirichlet and touching only one cell are insulating.
    Cell order is retained in all returned fields.
    """
    cells: np.ndarray
    steps: tuple
    dirichlet: Mapping

    def __post_init__(self):
        original = np.asarray(self.cells)
        self.steps = np.asarray(self.steps, dtype=float)
        if original.ndim != 2 or original.shape[1] != 3 or not len(original) or not np.isfinite(original).all() or np.any(original != np.rint(original)):
            raise ValueError("cells must be a nonempty integer array of shape (n,3)")
        self.cells = original.astype(np.int64)
        if self.steps.shape != (3,) or not np.isfinite(self.steps).all() or np.any(self.steps <= 0):
            raise ValueError("steps must be three positive finite distances")
        if len(np.unique(self.cells, axis=0)) != len(self.cells):
            raise ValueError("Duplicate cells are not allowed")
        self.n = len(self.cells)
        self.volume = float(np.prod(self.steps))
        self.area = self.volume / self.steps
        # Local faces are x-, x+, y-, y+, z-, z+.
        keys = np.empty((self.n, 6, 4), dtype=np.int64)
        keys[:, :, 0] = np.repeat(np.arange(3), 2)
        keys[:, :, 1:] = self.cells[:, None, :]
        for axis in range(3):
            keys[:, 2 * axis + 1, 1 + axis] += 1
        self.face_keys, first, inverse, self.counts = np.unique(keys.reshape(-1, 4), axis=0, return_index=True, return_inverse=True, return_counts=True)
        self.cell_faces = inverse.reshape(self.n, 6)
        self.nfaces = len(self.face_keys)
        self.known = np.full(self.nfaces, np.nan)
        lookup = {tuple(key): float(value) for key, value in self.dirichlet.items()}
        if any(not np.isfinite(value) for value in lookup.values()):
            raise ValueError("Dirichlet potentials must be finite")
        remaining = set(lookup)
        for face in np.flatnonzero(self.counts == 1):
            key = tuple(self.face_keys[face])
            if key in lookup:
                self.known[face] = lookup[key]
                remaining.remove(key)
        if remaining:
            raise ValueError("Dirichlet key is not a boundary face: " + str(next(iter(remaining))))
        if not np.isfinite(self.known[~np.isnan(self.known)]).all() or not np.isfinite(self.known).any():
            raise ValueError("At least one finite Dirichlet boundary potential is required")
        self.dirichlet_faces = np.flatnonzero(np.isfinite(self.known))
        self.internal_faces = np.flatnonzero(self.counts == 2)
        self.insulating = (self.counts == 1) & np.isnan(self.known)
        self.free_index = np.full(self.nfaces, -1, dtype=np.int64)
        self.free_index[self.internal_faces] = np.arange(len(self.internal_faces))
        self.local_free = self.free_index[self.cell_faces]
        self.nfree = len(self.internal_faces)
        # Slot 0: cell on the negative-coordinate side; slot 1: positive side.
        self.face_cells = np.full((self.nfaces, 2), -1, dtype=np.int64)
        for slot in range(6):
            self.face_cells[self.cell_faces[:, slot], 1 - slot % 2] = np.arange(self.n)
        self.centers = (self.cells + 0.5) * self.steps
        self.face_centers = self.face_keys[:, 1:].astype(float) + 0.5
        self.face_centers[np.arange(self.nfaces), self.face_keys[:, 0]] -= 0.5
        self.face_centers *= self.steps
        # Every disconnected component must have a voltage reference.
        pairs = self.face_cells[self.internal_faces]
        adjacency = coo_matrix((np.ones(2 * len(pairs)), (np.r_[pairs[:, 0], pairs[:, 1]], np.r_[pairs[:, 1], pairs[:, 0]])), shape=(self.n, self.n))
        count, labels = connected_components(adjacency, directed=False)
        boundary_owners = self.face_cells[self.dirichlet_faces].max(axis=1)
        if len(np.unique(labels[boundary_owners])) != count:
            raise ValueError("Each disconnected component needs a Dirichlet face")
        local_insulating = self.insulating[self.cell_faces]
        codes = local_insulating @ (1 << np.arange(6))
        self.boundary_groups = []
        for code in np.unique(codes):
            ids = np.flatnonzero(codes == code)
            insulated = np.flatnonzero(code & (1 << np.arange(6)))
            active = np.flatnonzero(~np.isin(np.arange(6), insulated))
            self.boundary_groups.append((ids, active, insulated))

    @classmethod
    def box(cls, shape, steps, boundary_potential):
        """Build a (nz,ny,nx) box.

        boundary_potential(axis, side, center_xyz) returns a voltage or None
        for an insulating face. side is -1 or +1. Coordinates are in metres.
        """
        if len(shape) != 3 or any(int(value) != value or value <= 0 for value in shape):
            raise ValueError("shape must contain positive integers (nz,ny,nx)")
        z, y, x = np.indices(tuple(map(int, shape)))
        cells = np.column_stack((x.ravel(), y.ravel(), z.ravel()))
        sizes = np.asarray(shape[::-1])
        steps = np.asarray(steps, dtype=float)
        prescribed = {}
        for axis in range(3):
            for side in (-1, 1):
                boundary = cells[cells[:, axis] == (0 if side == -1 else sizes[axis] - 1)]
                for cell in boundary:
                    corner = cell.copy()
                    if side == 1:
                        corner[axis] += 1
                    center = (corner + 0.5) * steps
                    center[axis] = corner[axis] * steps[axis]
                    voltage = boundary_potential(axis, side, center)
                    if voltage is not None:
                        prescribed[(axis, *corner)] = float(voltage)
        return cls(cells, steps, prescribed)


class ConservativeTensorSolver:
    """Stationary full-tensor solver on a CartesianMesh.

    Conductivity is supplied per cell as (n,3,3), in S/m. Optional cell_sources
    are generated currents in A (not A/m3); zero is the physical AMR case.
    CG uses an additive auxiliary-cell/Jacobi preconditioner. A scalar cell
    Laplacian is LU-factorized once, rather than factorizing the larger face
    system on every magnetization update. All arrays use float64.
    """
    def __init__(self, mesh, *, linear_tolerance=1e-12, conservation_tolerance=1e-7, max_iterations=1000, reference_conductivity=None):
        if not 0 < linear_tolerance < 1 or not 0 < conservation_tolerance < 1 or max_iterations < 1:
            raise ValueError("Invalid solver tolerances or iteration limit")
        self.mesh = mesh
        self.linear_tolerance = linear_tolerance
        self.conservation_tolerance = conservation_tolerance
        self.max_iterations = int(max_iterations)
        self.reference_conductivity = reference_conductivity
        self._coarse_factor = None
        self._face_guess = np.zeros(mesh.nfree)

    def _precondition(self, diagonal, conductivity):
        mesh = self.mesh
        if self._coarse_factor is None:
            reference = self.reference_conductivity
            if reference is None:
                reference = np.trace(conductivity, axis1=1, axis2=2) / 3
            reference = np.broadcast_to(np.asarray(reference, dtype=float), (mesh.n,)).copy()
            if not np.isfinite(reference).all() or np.any(reference <= 0):
                raise ValueError("reference_conductivity must be positive and finite")
            pairs = mesh.face_cells[mesh.internal_faces]
            u, v = pairs.T
            axis = mesh.face_keys[mesh.internal_faces, 0]
            half = 2 * reference[:, None] * mesh.volume / mesh.steps[None, :]**2
            gu, gv = half[u, axis], half[v, axis]
            g = gu * gv / (gu + gv)
            bc_faces = mesh.dirichlet_faces
            owners = mesh.face_cells[bc_faces].max(axis=1)
            gb = half[owners, mesh.face_keys[bc_faces, 0]]
            d = np.bincount(np.r_[u, v, owners], weights=np.r_[g, g, gb], minlength=mesh.n)
            ids = np.arange(mesh.n)
            coarse = coo_matrix((np.r_[d, -g, -g], (np.r_[ids, u, v], np.r_[ids, v, u])), shape=(mesh.n, mesh.n)).tocsc()
            self._coarse_factor = splu(coarse, permc_spec="MMD_AT_PLUS_A")
            face_ids = np.arange(mesh.nfree)
            self._interpolation = coo_matrix((np.r_[gu / (gu + gv), gv / (gu + gv)], (np.r_[face_ids, face_ids], np.r_[u, v])), shape=(mesh.nfree, mesh.n)).tocsr()
            self._restriction = self._interpolation.T.tocsr()
        inverse_diagonal = 1 / diagonal

        def apply(vector):
            coarse_rhs = self._restriction @ vector
            return inverse_diagonal * vector + self._interpolation @ self._coarse_factor.solve(coarse_rhs)

        return LinearOperator((mesh.nfree, mesh.nfree), matvec=apply, dtype=float)

    def solve(self, conductivity, *, cell_sources=None):
        """Solve and store cell/face potentials, shared face currents, and cell J."""
        start = perf_counter()
        mesh = self.mesh
        sigma = np.asarray(conductivity, dtype=float)
        if sigma.shape == (3, 3):
            sigma = np.broadcast_to(sigma, (mesh.n, 3, 3)).copy()
        if sigma.shape != (mesh.n, 3, 3) or not np.isfinite(sigma).all():
            raise ValueError("Conductivity must have shape (n,3,3), or (3,3), and be finite")
        scale = np.max(abs(sigma))
        if scale == 0 or np.max(abs(sigma - sigma.transpose(0, 2, 1))) > 1e-12 * scale:
            raise ValueError("Conductivity must be symmetric")
        if np.any(np.linalg.eigvalsh(sigma) <= 0):
            raise ValueError("Conductivity must be positive definite in every cell")
        sources = np.zeros(mesh.n) if cell_sources is None else np.asarray(cell_sources, dtype=float)
        if sources.shape != (mesh.n,) or not np.isfinite(sources).all():
            raise ValueError("cell_sources must be a finite (n,) array, in amperes")
        # HMM energy: V grad(phi).Sigma.grad(phi) + face residual stabilization.
        # On boxes this is a half-cell resistor star plus off-diagonal couplings.
        diagonal_sigma = np.diagonal(sigma, axis1=1, axis2=2)
        g = np.repeat(2 * mesh.volume * diagonal_sigma / mesh.steps**2, 2, axis=1)
        total = g.sum(axis=1)
        local = -g[:, :, None] * g[:, None, :] / total[:, None, None]
        local[:, np.arange(6), np.arange(6)] += g
        for a in range(3):
            for b in range(a + 1, 3):
                coefficient = mesh.volume * sigma[:, a, b] / (mesh.steps[a] * mesh.steps[b])
                for sa in range(2):
                    for sb in range(2):
                        value = coefficient * (-1 if sa != sb else 1)
                        local[:, 2 * a + sa, 2 * b + sb] += value
                        local[:, 2 * b + sb, 2 * a + sa] += value
        local_rhs = g * (sources / total)[:, None]
        condensed = local.copy()
        condensed_rhs = local_rhs.copy()
        recovery = []
        # Insulating face potentials are local unknowns; eliminate them exactly.
        for ids, active, insulated in mesh.boundary_groups:
            if not len(insulated):
                continue
            block = local[ids[:, None, None], insulated[None, :, None], insulated[None, None, :]]
            coupling = local[ids[:, None, None], insulated[None, :, None], active[None, None, :]]
            inverse_coupling = np.linalg.solve(block, coupling)
            inverse_rhs = np.linalg.solve(block, local_rhs[np.ix_(ids, insulated)][..., None])[..., 0]
            transpose = coupling.transpose(0, 2, 1)
            schur = local[ids[:, None, None], active[None, :, None], active[None, None, :]] - transpose @ inverse_coupling
            condensed[ids] = 0
            condensed[ids[:, None, None], active[None, :, None], active[None, None, :]] = schur
            condensed_rhs[ids] = 0
            condensed_rhs[np.ix_(ids, active)] = local_rhs[np.ix_(ids, active)] - np.einsum("nij,nj->ni", transpose, inverse_rhs)
            recovery.append((ids, active, insulated, inverse_coupling, inverse_rhs))
        # Work in a shifted potential gauge: constant boundary V gives exact J=0.
        boundary_values = mesh.known[mesh.dirichlet_faces]
        minimum = float(boundary_values.min())
        gauge = minimum + (float(boundary_values.max()) - minimum) / 2
        shifted_known = mesh.known - gauge
        local_known = np.nan_to_num(shifted_known[mesh.cell_faces], nan=0.0)
        local_b = condensed_rhs - np.einsum("nij,nj->ni", condensed, local_known)
        valid = mesh.local_free >= 0
        rhs = np.bincount(mesh.local_free[valid], weights=local_b[valid], minlength=mesh.nfree)
        rows = np.repeat(mesh.local_free, 6, axis=1).ravel()
        columns = np.tile(mesh.local_free, (1, 6)).ravel()
        entries = condensed.ravel()
        included = (rows >= 0) & (columns >= 0) & (entries != 0)
        operator = coo_matrix((entries[included], (rows[included], columns[included])), shape=(mesh.nfree, mesh.nfree)).tocsr()
        iterations = [0]
        if mesh.nfree:
            preconditioner = self._precondition(operator.diagonal(), sigma)

            def count(_):
                iterations[0] += 1

            solution, status = cg(operator, rhs, x0=self._face_guess, M=preconditioner, rtol=self.linear_tolerance, atol=0, maxiter=self.max_iterations, callback=count)
            if status:
                raise RuntimeError("Tensor potential CG did not converge: " + str(status))
            residual = rhs - operator @ solution
            relative_residual = np.linalg.norm(residual) / max(np.linalg.norm(rhs), 1e-300)
            # Recompute the true residual; recursive CG residuals can drift.
            if relative_residual > 5 * self.linear_tolerance:
                correction, status = cg(operator, residual, M=preconditioner, rtol=0.01, atol=0, maxiter=self.max_iterations, callback=count)
                if status:
                    raise RuntimeError("Tensor potential refinement did not converge")
                solution += correction
                relative_residual = np.linalg.norm(rhs - operator @ solution) / max(np.linalg.norm(rhs), 1e-300)
            self._face_guess = solution.copy()
        else:
            solution = np.empty(0)
            relative_residual = 0.0
        face_potential = np.nan_to_num(shifted_known, nan=0.0)
        face_potential[mesh.internal_faces] = solution
        local_phi = face_potential[mesh.cell_faces]
        for ids, active, insulated, inverse_coupling, inverse_rhs in recovery:
            local_phi[np.ix_(ids, insulated)] = inverse_rhs - np.einsum("nij,nj->ni", inverse_coupling, local_phi[np.ix_(ids, active)])
        # Each insulating face belongs to exactly one cell, so no averaging here.
        insulated_local = mesh.insulating[mesh.cell_faces]
        face_potential[mesh.cell_faces[insulated_local]] = local_phi[insulated_local]
        potential = ((g * local_phi).sum(axis=1) + sources) / total
        local_outward = -(np.einsum("nij,nj->ni", local, local_phi) - local_rhs)
        signs = np.tile([-1.0, 1.0], 3)
        # One oriented current per shared face, used with opposite cell signs.
        current = np.bincount(mesh.cell_faces.ravel(), weights=(local_outward * signs).ravel(), minlength=mesh.nfaces) / mesh.counts
        current[mesh.insulating] = 0.0
        shared_outward = current[mesh.cell_faces] * signs
        divergence_error = shared_outward.sum(axis=1) - sources
        scale_current = max(float(np.max(abs(current))), float(np.max(abs(sources))), 1e-300)
        jump_error = float(np.max(abs(shared_outward - local_outward)) / scale_current)
        local_error = float(np.max(abs(divergence_error)) / scale_current)
        self.face_potential = face_potential + gauge
        self.potential = potential + gauge
        self.face_current = current
        self.cell_outward_current = shared_outward
        self.cell_j = (current[mesh.cell_faces[:, 0::2]] + current[mesh.cell_faces[:, 1::2]]) / (2 * mesh.area)
        self.gradient = (local_phi[:, 1::2] - local_phi[:, 0::2]) / mesh.steps
        constitutive = -np.einsum("nij,nj->ni", sigma, self.gradient)
        current_scale = max(float(np.max(abs(constitutive))), 1e-300)
        constitutive_error = float(np.max(abs(self.cell_j - constitutive)) / current_scale)
        # Boundary current is positive OUT of the domain, independent of axis.
        boundary_faces = mesh.dirichlet_faces
        boundary_sign = np.where(mesh.face_cells[boundary_faces, 0] >= 0, 1.0, -1.0)
        self.boundary_current = current[boundary_faces] * boundary_sign
        net = float(self.boundary_current.sum() - sources.sum())
        energy = float(np.einsum("ni,nij,nj->", local_phi, local, local_phi) + np.sum(sources**2 / total))
        boundary_power = float(-mesh.known[boundary_faces] @ self.boundary_current + self.potential @ sources)
        power_error = abs(energy - boundary_power) / max(abs(energy), abs(boundary_power), 1e-300)
        self.sigma_tensor = sigma.copy()
        self.info = {"cg_iterations": iterations[0], "linear_relative_residual": float(relative_residual), "max_cell_balance_relative_error": local_error, "max_face_flux_relative_jump": jump_error, "constitutive_current_relative_error": constitutive_error, "net_boundary_current_minus_source_A": net, "power_W": energy, "power_balance_relative_error": float(power_error), "charge_seconds": perf_counter() - start}
        if max(local_error, jump_error) > self.conservation_tolerance or relative_residual > max(100 * self.linear_tolerance, 1e-10):
            raise RuntimeError("Tensor conservation/residual verification failed: " + str(self.info))
        return self.info.copy()


def skyrmion_fabric_mesh(reference_voltage=REFERENCE_VOLTAGE):
    """Existing 500x250x1 nm FM and both 2x2x1 nm Au contacts, two z cells."""
    if not np.isfinite(reference_voltage) or reference_voltage <= 0:
        raise ValueError("reference_voltage must be positive and finite")
    shape = (2, 250, 500)
    z, y, x = np.indices(shape)
    film = np.column_stack((x.ravel(), y.ravel(), z.ravel()))
    z, y, x = np.indices((2, 2, 2))
    contact = np.column_stack((x.ravel(), y.ravel(), z.ravel()))
    cells = np.concatenate([film, contact + [49, 124, 2], contact + [449, 124, 2]])
    boundary = {}
    for x0, voltage in [(49, reference_voltage / 2), (449, -reference_voltage / 2)]:
        for yy in range(124, 126):
            for xx in range(x0, x0 + 2):
                boundary[(2, xx, yy, 4)] = voltage
    return CartesianMesh(cells, (1e-9, 1e-9, 0.5e-9), boundary)


class TensorAMRTransport:
    """Importable full-tensor AMR for the existing BORIS film/contact geometry.

    amr is 100*(rho_parallel/rho_perp - 1), matching the old percentage convention.
    Default sigma_perp=5e6 S/m allows a controlled comparison to the scalar model.
    Alternatively, specify sigma_mean=(sigma_parallel+2*sigma_perp)/3, as in the
    paper's definition. Supply at most one normalization. The paper's numerical
    sigma_mean is not established by this code. Au remains isotropic at 2e7 S/m.

    solve(M) accepts M.shape=(1,250,500,3) or (2,250,500,3). A one-layer magnetic
    snapshot is copied to both electrical layers, never averaged before solving.
    cell_j contains FM, Au, Au_1 in the order expected by BorisCurrentAdapter.
    All fields refer to reference_voltage, not necessarily the actual drive.
    There is no scalar .sigma attribute: use .sigma_tensor (n,3,3).
    """
    def __init__(self, amr=200.0, *, sigma_perp=None, sigma_mean=None, au_conductivity=2e7, reference_voltage=REFERENCE_VOLTAGE, linear_tolerance=1e-12, conservation_tolerance=1e-7, max_iterations=1000):
        if not np.isfinite(amr) or amr <= -100:
            raise ValueError("AMR percentage must exceed -100")
        if sigma_perp is not None and sigma_mean is not None:
            raise ValueError("Specify sigma_perp OR sigma_mean, not both")
        ratio = 1 + amr / 100
        if sigma_mean is not None:
            sigma_perp = 3 * sigma_mean / (2 + 1 / ratio)
        self.sigma_perp = float(5e6 if sigma_perp is None else sigma_perp)
        self.sigma_parallel = self.sigma_perp / ratio
        self.sigma_mean = (self.sigma_parallel + 2 * self.sigma_perp) / 3
        if min(self.sigma_perp, au_conductivity) <= 0 or not np.isfinite([self.sigma_perp, au_conductivity]).all():
            raise ValueError("Conductivities must be positive and finite")
        self.amr = float(amr)
        self.reference_voltage = float(reference_voltage)
        self.shape = (2, 250, 500)
        self.steps = np.array([1e-9, 1e-9, 0.5e-9])
        self.nfm = int(np.prod(self.shape))
        self.n = self.nfm + 16
        self.au_conductivity = float(au_conductivity)
        mesh = skyrmion_fabric_mesh(reference_voltage)
        reference = np.r_[np.full(self.nfm, self.sigma_mean), np.full(16, au_conductivity)]
        self.solver = ConservativeTensorSolver(mesh, linear_tolerance=linear_tolerance, conservation_tolerance=conservation_tolerance, max_iterations=max_iterations, reference_conductivity=reference)

    @classmethod
    def from_paper(cls, *, a=1.0, sigma_mean, **kwargs):
        """Use a=2*(rho_parallel-rho_perp)/(rho_parallel+rho_perp), -2<a<2.

        a=1 implies rho_parallel/rho_perp=3, or amr=200%. This implements the
        printed positive-a convention; the paper's contradictory prose about
        the ordering of rho_parallel/rho_perp is not silently resolved.
        """
        if not np.isfinite(a) or not -2 < a < 2:
            raise ValueError("The paper's a must lie strictly between -2 and 2")
        return cls(amr=200 * a / (2 - a), sigma_mean=sigma_mean, **kwargs)

    def solve(self, magnetization):
        """Compute one linear tensor solve for frozen M; return R and diagnostics."""
        start = perf_counter()
        m = np.asarray(magnetization, dtype=float)
        if m.shape == (1, 250, 500, 3):
            m = np.repeat(m, 2, axis=0)
        if m.shape != (2, 250, 500, 3):
            raise ValueError("M must have shape (1,250,500,3) or (2,250,500,3)")
        tensors = np.empty((self.n, 3, 3))
        tensors[:self.nfm] = amr_conductivity(m.reshape(self.nfm, 3), self.sigma_perp, self.sigma_parallel)
        tensors[self.nfm:] = np.eye(3) * self.au_conductivity
        info = self.solver.solve(tensors)
        voltage = self.solver.mesh.known[self.solver.mesh.dirichlet_faces]
        left = float(self.solver.boundary_current[voltage > 0].sum())
        right = float(self.solver.boundary_current[voltage < 0].sum())
        current = (right - left) / 2
        if current <= 0:
            raise RuntimeError("Nonpositive reference current in tensor-AMR solve")
        self.cell_j = self.solver.cell_j
        self.potential = self.solver.potential
        self.sigma_tensor = self.solver.sigma_tensor
        self.face_current = self.solver.face_current
        self.info = {**info, "model": "full conductivity tensor AMR", "I": current, "net_I": left + right, "abs_net_over_I": abs((left + right) / current), "R_ohm": self.reference_voltage / current, "charge_iterations": 1, "sigma_perp_S_per_m": self.sigma_perp, "sigma_parallel_S_per_m": self.sigma_parallel, "sigma_mean_S_per_m": self.sigma_mean, "reference_voltage_V": self.reference_voltage, "charge_seconds": perf_counter() - start}
        if self.info["abs_net_over_I"] > self.solver.conservation_tolerance:
            raise RuntimeError("Tensor terminal current balance failed: " + str(self.info))
        return self.info.copy()
