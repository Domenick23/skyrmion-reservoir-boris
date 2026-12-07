"""Conservative scalar-AMR electrical solver, independent of BORIS.

Importing this module does not connect to BORIS, start a simulation, or create
files. NumPy and SciPy perform the numerical work on the CPU. This is scalar
AMR, not the paper's conductivity tensor.

The validated geometry is currently fixed: a 500 x 250 x 1 nm film, electrical
cells of 1 x 1 x 0.5 nm, and two 2 x 2 x 1 nm Au contacts. Both electrical z
layers are included. Changing the geometry requires changing the network too.

Example:
    solver = CoupledTransport(amr=200, tolerance=1e-6)
    result = solver.solve(M)  # M.shape == (1, 250, 500, 3), in A/m
    resistance = result["R_ohm"]
    J = solver.cell_j[:solver.nfm].reshape(*solver.shape, 3)

J and potential are reference fields at a 0.110 V potential difference.
For a frozen M, scale J by applied_voltage / 0.110. A solve does not advance
magnetic time. Keep the same solver object between updates to reuse guesses
and its sparse preconditioner. An explicit cache_path can supply a warm start.
"""
from pathlib import Path
import re
import time
import numpy as np

REFERENCE_VOLTAGE = 0.110

def read_ovf(path):
    """Read a binary OVF into an array ordered (z, y, x, component), plus its header."""
    data = Path(path).read_bytes()
    match = re.search(b'# Begin: Data Binary ([48])\\s*\\r?\\n', data, re.I)
    if not match:
        raise ValueError('Expected a binary OVF: ' + str(path))
    size = int(match[1])
    header = data[:match.start()].decode('utf-8', errors='replace')
    meta = {k.strip().lower(): v.strip() for (k, v) in re.findall('^#[ \\t]*([^:\\r\\n]+):[ \\t]*(.*)$', header, re.M)}
    check = 1234567.0 if size == 4 else 123456789012345.0
    endian = '<' if np.frombuffer(data, dtype='<f' + str(size), count=1, offset=match.end())[0] == check else '>'
    shape = [int(meta[k + 'nodes']) for k in 'zyx'] + [int(meta.get('valuedim', 3))]
    array = np.frombuffer(data, dtype=endian + 'f' + str(size), count=int(np.prod(shape)), offset=match.end() + size).copy().reshape(shape)
    return (array, meta)

def write_ovf(path, array, steps, origin=(0, 0, 0), quantity='J', units='A/m2'):
    """Write a scalar/vector array as OVF 2.0 Binary 8; steps and origin are in metres."""
    (nz, ny, nx, components) = array.shape
    (dx, dy, dz) = steps
    lines = ['# OOMMF OVF 2.0', '# Segment count: 1', '# Begin: Segment', '# Begin: Header', '# Title: Conservative transport validation', '# meshtype: rectangular', '# meshunit: m']
    for (axis, count, step, start) in zip('xyz', [nx, ny, nz], steps, origin):
        lines.extend([f'# {axis}min: {start:.15g}', f'# {axis}max: {start + count * step:.15g}', f'# {axis}nodes: {count}', f'# {axis}stepsize: {step:.15g}', f'# {axis}base: {start + step / 2:.15g}'])
    labels = [quantity] if components == 1 else [quantity + c for c in 'xyz'[:components]]
    lines.extend([f'# valuedim: {components}', '# valuelabels: ' + ' '.join(labels), '# valueunits: ' + ' '.join([units] * components), '# End: Header', '# Begin: Data Binary 8'])
    with Path(path).open('wb') as stream:
        stream.write(('\n'.join(lines) + '\n').encode())
        stream.write(np.array([123456789012345.0], dtype='<f8').tobytes())
        stream.write(np.asarray(array, dtype='<f8').tobytes())
        stream.write(b'\n# End: Data Binary 8\n# End: Segment\n')

class CoupledTransport:
    """Solve stationary scalar-AMR transport on the validated film/contact network.

    amr is a percentage (200 means rho_parallel/rho_perpendicular = 3).
    tolerance bounds max(abs(sigma_target-sigma)/sigma_base).
    cache_path is optional; no cache is read when cold_start is True.
    This class does not communicate with BORIS or write any files."""

    def __init__(self, amr, tolerance=1e-06, cold_start=False, *, cache_path=None):
        from scipy.sparse.linalg import splu, LinearOperator
        if not np.isfinite(amr) or amr <= -100 or (not np.isfinite(tolerance)) or (tolerance <= 0):
            raise ValueError('AMR must exceed -100 percent and tolerance must be positive and finite')
        self.amr = amr
        self.tolerance = tolerance
        # Electrical array order is (z, y, x); physical step order is (x, y, z).
        self.steps = np.array([1e-09, 1e-09, 5e-10])
        self.shape = (2, 250, 500)
        self.nfm = int(np.prod(self.shape))
        cache_path = Path(cache_path) if cache_path is not None else None
        if cache_path is not None and cache_path.exists() and (not cold_start):
            with np.load(cache_path) as cached:
                self.u = cached['edge_u'].copy()
                self.v = cached['edge_v'].copy()
                self.axis = cached['axis'].copy()
                self.sigma = cached['sigma'].copy()
                self.potential = cached['potential'].copy()
        else:
            fm = np.arange(self.nfm).reshape(self.shape)
            us = []
            vs = []
            directions = []

            def append_edges(u, v, component):
                us.append(np.asarray(u).ravel())
                vs.append(np.asarray(v).ravel())
                directions.append(np.full(np.size(u), component))
            for (number, mesh) in enumerate([fm, (self.nfm + np.arange(8)).reshape(2, 2, 2), (self.nfm + 8 + np.arange(8)).reshape(2, 2, 2)]):
                append_edges(mesh[:, :, :-1], mesh[:, :, 1:], 0)
                append_edges(mesh[:, :-1, :], mesh[:, 1:, :], 1)
                append_edges(mesh[:-1], mesh[1:], 2)
                if number:
                    x = 49 if number == 1 else 449
                    append_edges(fm[-1, 124:126, x:x + 2], mesh[0], 2)
            # Each edge stores two cell indices and its direction: 0=x, 1=y, 2=z.
            self.u = np.concatenate(us)
            self.v = np.concatenate(vs)
            self.axis = np.concatenate(directions)
            self.sigma = np.full(self.nfm + 16, 5000000.0)
            self.sigma[self.nfm:] = 20000000.0
            self.potential = np.zeros(self.nfm + 16)
        self.n = len(self.sigma)
        if self.n != self.nfm + 16 or self.axis.shape != self.u.shape:
            raise ValueError('Coupled mode requires the original 500x250x1 nm geometry and 1x1x0.5 nm electrical grid')
        self.area = np.prod(self.steps) / self.steps[self.axis]
        self.length = self.steps[self.axis]
        self.bc_nodes = self.nfm + np.r_[np.arange(4, 8), np.arange(12, 16)]
        self.bc_voltage = np.r_[np.full(4, 0.055), np.full(4, -0.055)]
        self.base = np.full(self.n, 5000000.0)
        self.base[self.nfm:] = 20000000.0
        indices = np.arange(self.n)
        coo_row = np.r_[indices, self.u, self.v]
        coo_col = np.r_[indices, self.v, self.u]
        self.order = np.lexsort((coo_col, coo_row))
        self.csr_indices = coo_col[self.order]
        self.indptr = np.r_[0, np.cumsum(np.bincount(coo_row, minlength=self.n))]
        self.component_masks = [self.axis == component for component in range(3)]
        (operator, _, _, _) = self.matrix(self.sigma)
        self.factor = splu(operator.tocsc(), permc_spec='MMD_AT_PLUS_A')
        self.preconditioner = LinearOperator(operator.shape, matvec=self.factor.solve)
        self.solves_since_factor = 0

    def matrix(self, sigma):
        """Assemble the sparse current-balance equations and shared-face conductances."""
        from scipy.sparse import csr_matrix
        # Two half-cell resistances in series give harmonic face conductivity.
        g = 2 * sigma[self.u] * sigma[self.v] / (sigma[self.u] + sigma[self.v]) * self.area / self.length
        gb = sigma[self.bc_nodes] * self.steps[0] * self.steps[1] / (self.steps[2] / 2)
        diagonal = np.bincount(np.r_[self.u, self.v, self.bc_nodes], weights=np.r_[g, g, gb], minlength=self.n)
        data = np.r_[diagonal, -g, -g][self.order]
        operator = csr_matrix((data, self.csr_indices, self.indptr), shape=(self.n, self.n))
        rhs = np.zeros(self.n)
        rhs[self.bc_nodes] = gb * self.bc_voltage
        return (operator, rhs, g, gb)

    def solve(self, magnetization, max_iterations=80):
        """Converge conductivity and potential for frozen M; return resistance and diagnostics.

        Stores reference-voltage cell_j, face currents, sigma and potential.
        Two iterations are nested: CG for potential and Anderson-mixed AMR
        updates for conductivity. Neither iteration advances physical time."""
        from scipy.sparse.linalg import cg
        start = time.perf_counter()
        magnetization = np.asarray(magnetization)
        if magnetization.shape != (1, 250, 500, 3):
            raise ValueError('Expected magnetic M.shape == (1, 250, 500, 3) on the validated 1 nm magnetic grid')
        m = np.repeat(magnetization, 2, axis=0).reshape(self.nfm, 3)
        if not np.all(np.isfinite(m)) or np.any(np.linalg.norm(m, axis=1) == 0):
            raise RuntimeError('Magnetization is non-finite or empty in the coupled transport mesh')
        m = m / np.linalg.norm(m, axis=1)[:, None]
        total_cg = 0
        history = []
        previous_change = float('inf')
        for iteration in range(max_iterations):
            (operator, rhs, g, gb) = self.matrix(self.sigma)
            count = [0]

            def callback(_):
                count[0] += 1
            linear_tolerance = 1e-08 if previous_change > 0.001 else 1e-10 if previous_change > 1e-05 else 1e-12
            (self.potential, status) = cg(operator, rhs, x0=self.potential, M=self.preconditioner, rtol=linear_tolerance, atol=0, maxiter=250, callback=callback)
            if status:
                raise RuntimeError('Coupled charge solve failed: ' + str(status))
            total_cg += count[0]
            # One current per face: exactly opposite contributions to its cells.
            face = g * (self.potential[self.u] - self.potential[self.v])
            boundary = gb * (self.potential[self.bc_nodes] - self.bc_voltage)
            cell_j = np.empty((self.n, 3))
            for (component, mask) in enumerate(self.component_masks):
                density = face[mask] / (2 * self.area[mask])
                cell_j[:, component] = np.bincount(self.u[mask], weights=density, minlength=self.n) + np.bincount(self.v[mask], weights=density, minlength=self.n)
            cell_j[self.bc_nodes, 2] += boundary / (2 * self.steps[0] * self.steps[1])
            norm = np.linalg.norm(cell_j[:self.nfm], axis=1)
            direction = np.divide(cell_j[:self.nfm], norm[:, None], out=np.zeros_like(m), where=norm[:, None] > 0)
            # Scalar AMR: sigma = sigma_base / (1 + AMR/100 * cos(theta)**2).
            target = self.base.copy()
            target[:self.nfm] /= 1 + self.amr / 100 * (direction * m).sum(axis=1) ** 2
            change = float(np.max(np.abs((target - self.sigma) / self.base)))
            if change <= self.tolerance:
                if linear_tolerance <= 1e-12:
                    break
                previous_change = 0.0
                continue
            # Damped Anderson acceleration of the conductivity fixed point.
            x = self.sigma / self.base
            f = (target - self.sigma) / self.base
            if change > 2 * previous_change:
                history = []
            history.append((x.copy(), f.copy()))
            history = history[-5:]
            candidate = x + 0.8 * f
            if len(history) > 1:
                dx = np.column_stack([history[k + 1][0] - history[k][0] for k in range(len(history) - 1)])
                df = np.column_stack([history[k + 1][1] - history[k][1] for k in range(len(history) - 1)])
                gram = df.T @ df
                ridge = max(float(np.trace(gram)) * 1e-12, 1e-30)
                gamma = np.linalg.solve(gram + ridge * np.eye(len(gram)), df.T @ f)
                candidate -= (dx + 0.8 * df) @ gamma
            lower = min(1.0, 1 / (1 + self.amr / 100))
            upper = max(1.0, 1 / (1 + self.amr / 100))
            self.sigma = self.base * np.clip(candidate, lower, upper)
            self.sigma[self.nfm:] = self.base[self.nfm:]
            previous_change = change
        else:
            raise RuntimeError('Coupled AMR self-consistency did not converge')
        (left, right) = (boundary[:4].sum(), boundary[4:].sum())
        current = (right - left) / 2
        self.cell_j = cell_j
        self.face = face
        self.info = {'I': float(current), 'net_I': float(left + right), 'abs_net_over_I': float(abs((left + right) / current)), 'R_ohm': float(0.11 / current), 'charge_iterations': iteration + 1, 'cg_iterations': total_cg, 'sigma_relative_change': change, 'linear_relative_residual': float(np.linalg.norm(operator @ self.potential - rhs) / np.linalg.norm(rhs)), 'charge_seconds': time.perf_counter() - start}
        if self.info['abs_net_over_I'] > 1e-07:
            raise RuntimeError('Conservative current balance check failed')
        self.solves_since_factor += 1
        if total_cg / (iteration + 1) > 7 or self.solves_since_factor >= 25:
            from scipy.sparse.linalg import splu, LinearOperator
            self.factor = splu(operator.tocsc(), permc_spec='MMD_AT_PLUS_A')
            self.preconditioner = LinearOperator(operator.shape, matvec=self.factor.solve)
            self.solves_since_factor = 0
        self.info['charge_seconds'] = time.perf_counter() - start
        return self.info

