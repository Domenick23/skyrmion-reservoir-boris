"""Cell-centred tensor AMR following MicMag2/MicroMagnum CurrentPath.

Reference: MicMag2 commit 495a9a9a930dd7bb0fb33b611b9ba8e2e1141098,
CurrentCalculator.cpp (conductivity, harmonic normal interpolation and weighted
transverse interpolation), LinearSolver.cpp (row scaling and adaptive GMRES).

This is a NumPy/SciPy implementation, not an import of the upstream C++ binary.
The default reference-LU preconditioner accelerates the SAME stencil; upstream
currently disables its SSOR application. Use preconditioning='none' to omit it.
Contact potentials are prescribed at CELL CENTRES, as in upstream CurrentPath.
Returned J uses conventional-current sign; the inspected C++ get_j uses the
opposite sign. Literal upstream mixed terms have the discrepancy documented in
MICROMAGNUM_TRANSPORT.md. upstream_cell_j retains the raw sign/convention.
Importing this library does not connect to BORIS or start simulations.
"""
from __future__ import annotations
from time import perf_counter
import numpy as np
from scipy.sparse import coo_matrix, diags
from scipy.sparse.csgraph import connected_components
from scipy.sparse.linalg import LinearOperator, gmres, splu

UPSTREAM_COMMIT = '495a9a9a930dd7bb0fb33b611b9ba8e2e1141098'
REFERENCE_VOLTAGE = 0.110


def amr_parameter_for_ratio(ratio, dimension=2):
    """Convert rho_parallel/rho_perp to the upstream supplied AMR fraction."""
    ratio = np.asarray(ratio, dtype=float)
    if dimension not in (2, 3) or not np.isfinite(ratio).all() or np.any(ratio <= 0):
        raise ValueError('Positive finite resistivity ratio and dimension 2 or 3 required')
    return dimension * (ratio - 1) / (ratio + dimension - 1)


def currentpath_conductivity(magnetization, sigma0, amr, dimension=2):
    """The exact tensor/parameter conversion in CurrentCalculator.cpp.

    sigma0 is the three-dimensional mean principal conductivity, in S/m.
    amr is a FRACTION in the upstream dimension-dependent convention, not percent.
    """
    m = np.asarray(magnetization, dtype=float)
    if m.ndim != 2 or m.shape[1] != 3 or not np.isfinite(m).all():
        raise ValueError('Magnetization must be a finite (n,3) array')
    n = len(m)
    base = np.broadcast_to(np.asarray(sigma0, float), (n,))
    supplied = np.broadcast_to(np.asarray(amr, float), (n,))
    if dimension not in (2, 3) or not np.isfinite(base).all() or np.any(base <= 0) or not np.isfinite(supplied).all():
        raise ValueError('Invalid conductivity, AMR or dimension')
    denominator = 3*dimension + (2*dimension-3)*supplied
    if np.any(denominator == 0):
        raise ValueError('Singular upstream AMR conversion')
    internal = -3*dimension*supplied/denominator
    if np.any(1-internal/3 <= 0) or np.any(1+2*internal/3 <= 0):
        raise ValueError('AMR would produce a nonpositive conductivity eigenvalue')
    norm = np.linalg.norm(m, axis=1)
    if np.any((norm == 0) & (supplied != 0)):
        raise ValueError('Nonzero AMR needs a nonzero magnetization direction')
    unit = np.divide(m, norm[:, None], out=np.zeros_like(m), where=norm[:, None] > 0)
    return base[:, None, None] * (np.eye(3) + internal[:, None, None] *
               (unit[:, :, None]*unit[:, None, :] - np.eye(3)/3))


class CurrentPathSolver:
    """Shared-flux implementation of the upstream cell-centred Cartesian stencil.

    cells: integer lower-corner grid coordinates, (n,3), arbitrary order.
    contacts: {cell_index: voltage}; exactly two distinct electrode voltages.
    contact_normals: optional {cell_index: (axis, side)} for an external contact
    face. It completes the boundary-cell J reconstruction for BORIS injection;
    it adds NO half-cell resistance and does NOT alter the transport solution.
    """
    def __init__(self, cells, steps, contacts, sigma0, amr=0., dimension=2, *,
                 contact_normals=None, linear_tolerance=1e-12,
                 conservation_tolerance=1e-7, preconditioning='reference_lu',
                 max_cycles=200, restart_max=25, restart_min=1,
                 cross_normalization='upstream'):
        original = np.asarray(cells)
        if original.ndim != 2 or original.shape[1] != 3 or not len(original) or np.any(original != np.rint(original)):
            raise ValueError('cells must be a nonempty integer (n,3) array')
        self.cells = original.astype(np.int64)
        self.n = len(self.cells)
        if len(np.unique(self.cells, axis=0)) != self.n:
            raise ValueError('Duplicate cells')
        self.steps = np.asarray(steps, float)
        if self.steps.shape != (3,) or not np.isfinite(self.steps).all() or np.any(self.steps <= 0):
            raise ValueError('Three positive cell sizes required')
        self.area = np.prod(self.steps)/self.steps
        if not 0 < linear_tolerance < 1 or not 0 < conservation_tolerance < 1:
            raise ValueError('Invalid tolerances')
        if preconditioning not in ('reference_lu', 'none'):
            raise ValueError('preconditioning must be reference_lu or none')
        self.tolerance = linear_tolerance
        self.conservation_tolerance = conservation_tolerance
        self.preconditioning = preconditioning
        if cross_normalization not in ('upstream','tensor_consistent'):
            raise ValueError('cross_normalization must be upstream or tensor_consistent')
        self.cross_normalization = cross_normalization
        self.max_cycles = int(max_cycles)
        self.restart_max, self.restart_min = int(restart_max), int(restart_min)
        if self.max_cycles < 1 or not 1 <= self.restart_min <= self.restart_max:
            raise ValueError('Invalid GMRES iteration limits')
        self.sigma0 = np.broadcast_to(np.asarray(sigma0, float), (self.n,)).copy()
        self.amr = np.broadcast_to(np.asarray(amr, float), (self.n,)).copy()
        self.dimension = dimension
        self.known = np.full(self.n, np.nan)
        for node, voltage in contacts.items():
            if not 0 <= int(node) < self.n or not np.isfinite(voltage):
                raise ValueError('Invalid contact node or voltage')
            self.known[int(node)] = voltage
        self.fixed = np.flatnonzero(np.isfinite(self.known))
        self.free = np.flatnonzero(np.isnan(self.known))
        if len(np.unique(self.known[self.fixed])) != 2 or not len(self.free):
            raise ValueError('Two distinct contact voltages and free cells are required')
        self.contact_normals = dict(contact_normals or {})
        self.neighbours = np.full((self.n, 6), -1, dtype=np.int32)
        # Vectorized dense lookup avoids millions of Python dictionary lookups.
        minimum = self.cells.min(axis=0)
        local_cells = self.cells-minimum+1
        extent = tuple((local_cells.max(axis=0)+2).tolist())
        lookup = np.full(extent, -1, dtype=np.int32)
        lookup[tuple(local_cells.T)] = np.arange(self.n)
        for a in range(3):
            for s, shift in enumerate((-1, 1)):
                position = local_cells.copy(); position[:, a] += shift
                self.neighbours[:, 2*a+s] = lookup[tuple(position.T)]
        u, v, axes = [], [], []
        for a in range(3):
            ids = np.flatnonzero(self.neighbours[:, 2*a+1] >= 0)
            u.append(ids); v.append(self.neighbours[ids, 2*a+1]); axes.append(np.full(len(ids), a))
        self.u, self.v, self.axis = [np.concatenate(items).astype(np.int32) for items in (u, v, axes)]
        self.nedges = len(self.u)
        edge_ids = np.arange(self.nedges, dtype=np.int32)
        self.incidence = coo_matrix((np.r_[np.ones(self.nedges), -np.ones(self.nedges)],
                         (np.r_[self.u, self.v], np.r_[edge_ids, edge_ids])), shape=(self.n, self.nedges)).tocsr()
        adjacency = coo_matrix((np.ones(2*self.nedges), (np.r_[self.u,self.v], np.r_[self.v,self.u])), shape=(self.n,self.n))
        count, labels = connected_components(adjacency, directed=False)
        if len(np.unique(labels[self.fixed])) != count:
            raise ValueError('Every connected component requires a contact reference')
        for node, (axis, side) in self.contact_normals.items():
            if node not in contacts or axis not in (0,1,2) or side not in (-1,1) or self.neighbours[node, 2*axis+(side+1)//2] >= 0:
                raise ValueError('Contact normal must point out of the conductor')
        # Geometry-only index arrays for the normal and mixed face coefficients.
        self._normal_rows = edge_ids
        self._mixed = []
        for a in range(3):
            edges = np.flatnonzero(self.axis == a).astype(np.int32)
            for b in range(3):
                if b == a: continue
                for owner in (self.u[edges], self.v[edges]):
                    for side, sign in enumerate((-1,1)):
                        neighbour = self.neighbours[owner, 2*b+side]
                        exists = neighbour >= 0
                        safe = np.where(exists, neighbour, owner)
                        self._mixed.append((a,b,sign,edges,owner,safe,exists))
        self._factor = None
        self._guess = np.zeros(len(self.free))
        self._history = []

    def assemble_flux_operator(self, tensor):
        """I(u->v) = P @ phi, including the upstream transverse interpolation."""
        t = np.asarray(tensor)
        su = t[self.u, self.axis, self.axis]
        sv = t[self.v, self.axis, self.axis]
        harmonic = 2*su*sv/(su+sv)
        normal = harmonic*self.area[self.axis]/self.steps[self.axis]
        rows = [self._normal_rows, self._normal_rows]
        cols = [self.u, self.v]
        data = [normal, -normal]
        for a,b,sign,edges,owner,neighbour,exists in self._mixed:
            # get_sigma in upstream means sigma0, not sigma_aa.
            neighbour_sigma = self.sigma0[neighbour]*exists
            coefficient = (-sign*harmonic[edges]*self.area[a]/(2*self.steps[b])
                           *t[owner,a,b]/(self.sigma0[owner]+neighbour_sigma))
            if self.cross_normalization == 'tensor_consistent':
                # Upstream calculateRowOfA/get_j divide by sigma0; get_R instead
                # divides by sigma_aa. Only the latter passes affine tensor flux.
                coefficient *= self.sigma0[owner]/t[owner,a,a]
            rows += [edges, edges]
            cols += [owner, neighbour]
            data += [coefficient, coefficient*neighbour_sigma/self.sigma0[owner]]
        p = coo_matrix((np.concatenate(data), (np.concatenate(rows), np.concatenate(cols))),
                       shape=(self.nedges,self.n)).tocsr()
        p.eliminate_zeros()
        return p

    def _solve_linear(self, a, rhs):
        diagonal = a.diagonal()
        if np.any(diagonal <= 0):
            raise RuntimeError('Nonpositive diagonal in CurrentPath stencil')
        normalized = diags(1/diagonal) @ a
        b = rhs/diagonal
        norm_b = max(float(np.linalg.norm(b)), 1e-300)
        preconditioner = None
        if self.preconditioning == 'reference_lu':
            if self._factor is None:
                reference = self.sigma0[:,None,None]*np.eye(3)
                p0 = self.assemble_flux_operator(reference)
                a0 = self.incidence @ p0
                self._factor = splu(a0[self.free][:,self.free].tocsc(), permc_spec='MMD_AT_PLUS_A')
            preconditioner = LinearOperator(a.shape, matvec=lambda x:self._factor.solve(diagonal*x))
        x = self._guess.copy()
        # Upstream uses a four-solution history to improve the initial guess.
        if len(self._history) >= 2:
            differences = np.column_stack([old-self._history[-1] for old in self._history[:-1]])
            image = normalized @ differences
            gram = image.T @ image
            target = image.T @ (b-normalized@self._history[-1])
            coefficient = np.linalg.lstsq(gram,target,rcond=1e-12)[0]
            x = self._history[-1]+differences@coefficient
        residual = float(np.linalg.norm(b-normalized@x))
        restart = self.restart_max
        iterations = 0
        cycles = 0
        while residual > self.tolerance*norm_b and cycles < self.max_cycles:
            count = [0]
            def callback(_): count[0] += 1
            # Solve a residual correction. Solving the full RHS with an already
            # accurate warm start can make SciPy's preconditioned inner stopping
            # test exit before improving the true residual (especially at 1e-12).
            defect=b-normalized@x
            correction_tolerance=max(1e-14,min(.1,.2*self.tolerance*norm_b/max(residual,1e-300)))
            correction, status = gmres(normalized,defect,M=preconditioner,rtol=correction_tolerance,
                              atol=0,restart=restart,maxiter=1,callback=callback,callback_type='pr_norm')
            x += correction
            if status < 0: raise RuntimeError('GMRES breakdown: '+str(status))
            new_residual = float(np.linalg.norm(b-normalized@x))
            contraction = new_residual/max(residual,1e-300)
            if contraction > .99: restart = self.restart_max
            elif contraction > .3: restart -= 3
            if restart < self.restart_min: restart = self.restart_max
            residual = new_residual
            iterations += count[0]; cycles += 1
        if residual > 5*self.tolerance*norm_b:
            raise RuntimeError(f'GMRES failed: relative residual {residual/norm_b}, iterations {iterations}')
        self._guess = x.copy()
        self._history.append(x.copy()); self._history = self._history[-4:]
        return x, iterations, cycles, residual/norm_b

    def solve(self, magnetization):
        start = perf_counter()
        self.sigma_tensor = currentpath_conductivity(magnetization,self.sigma0,self.amr,self.dimension)
        self.flux_operator = self.assemble_flux_operator(self.sigma_tensor)
        full = (self.incidence @ self.flux_operator).tocsr()
        rhs = -(full[self.free][:,self.fixed] @ self.known[self.fixed])
        operator = full[self.free][:,self.free].tocsr()
        solution, iterations, cycles, relative = self._solve_linear(operator,rhs)
        self.potential = self.known.copy(); self.potential[self.free] = solution
        self.face_current = self.flux_operator @ self.potential
        self.node_balance = self.incidence @ self.face_current
        self.boundary_current = -self.node_balance[self.fixed]
        voltage = self.known[self.fixed]
        high, low = voltage.max(), voltage.min()
        left = float(self.boundary_current[voltage==high].sum())
        right = float(self.boundary_current[voltage==low].sum())
        current = (right-left)/2
        if current <= 0: raise RuntimeError('Nonpositive terminal current')
        cell_j = np.zeros((self.n,3))
        for a in range(3):
            mask = self.axis==a
            density = self.face_current[mask]/(2*self.area[a])
            cell_j[:,a] = np.bincount(np.r_[self.u[mask],self.v[mask]], weights=np.r_[density,density], minlength=self.n)
        # Exact sign of the original get_j output, before electrode completion.
        self.upstream_cell_j = -cell_j.copy() if self.cross_normalization == 'upstream' else None
        for node,(a,side) in self.contact_normals.items():
            cell_j[node,a] += -self.node_balance[node]*side/(2*self.area[a])
        self.cell_j = cell_j
        scale = max(float(np.max(abs(self.face_current))),1e-300)
        balance_error = float(np.max(abs(self.node_balance[self.free]))/scale)
        net = left+right
        power = float(self.potential@self.node_balance)
        expected_power = (high-low)*current
        self.info = dict(model='MicMag2 CurrentPath cell-centred full-tensor AMR',
            I=current,net_I=net,abs_net_over_I=abs(net/current),R_ohm=(high-low)/current,
            gmres_iterations=iterations,gmres_cycles=cycles,linear_relative_residual=relative,
            max_cell_balance_relative_error=balance_error,max_face_flux_relative_jump=0.,
            power_W=power,power_balance_relative_error=abs(power-expected_power)/max(abs(power),1e-300),
            charge_seconds=perf_counter()-start,preconditioning=self.preconditioning,
            upstream_commit=UPSTREAM_COMMIT,cross_normalization=self.cross_normalization)
        if max(balance_error,abs(net/current)) > self.conservation_tolerance:
            raise RuntimeError('CurrentPath conservation check failed: '+str(self.info))
        return self.info.copy()


class MicromagnumAMRTransport(CurrentPathSolver):
    """Existing 500x250x1 nm FM + Au layout; compatible with BorisCurrentAdapter.

    amr is the project's PERCENT convention. At 200%, default dimension=2
    gives upstream amr=1, sigma0=3.8888889e6 S/m, sigma_perp=5e6 S/m.
    Two electrical z layers are solved explicitly; a single magnetic layer is
    copied to both. The top Au cells, not the outer faces, are equipotentials.
    """
    def __init__(self, amr=200., sigma_perp=5e6, *, au_conductivity=2e7,
                 reference_voltage=REFERENCE_VOLTAGE, amr_dimension=2, **kwargs):
        if not np.isfinite(amr) or amr <= -100:
            raise ValueError('AMR percentage must exceed -100')
        self.sigma_perp = float(sigma_perp)
        self.sigma_parallel = self.sigma_perp/(1+amr/100)
        self.sigma_mean = (self.sigma_parallel+2*self.sigma_perp)/3
        self.au_conductivity = float(au_conductivity)
        self.reference_voltage = float(reference_voltage)
        self.shape = (2,250,500)
        self.nfm = int(np.prod(self.shape))
        z,y,x = np.indices(self.shape)
        film = np.column_stack((x.ravel(),y.ravel(),z.ravel()))
        z,y,x = np.indices((2,2,2))
        contact = np.column_stack((x.ravel(),y.ravel(),z.ravel()))
        cells = np.concatenate((film,contact+[49,124,2],contact+[449,124,2]))
        contact_nodes = self.nfm+np.r_[np.arange(4,8),np.arange(12,16)]
        voltage = np.r_[np.full(4,reference_voltage/2),np.full(4,-reference_voltage/2)]
        contacts = dict(zip(contact_nodes,voltage))
        sigma0 = np.r_[np.full(self.nfm,self.sigma_mean),np.full(16,au_conductivity)]
        self.upstream_amr = float(amr_parameter_for_ratio(1+amr/100,amr_dimension))
        supplied = np.r_[np.full(self.nfm,self.upstream_amr),np.zeros(16)]
        super().__init__(cells,(1e-9,1e-9,.5e-9),contacts,sigma0,supplied,amr_dimension,
                         contact_normals={int(k):(2,1) for k in contact_nodes},**kwargs)

    def solve(self, magnetization):
        m = np.asarray(magnetization,float)
        if m.shape == (1,250,500,3): m=np.repeat(m,2,axis=0)
        if m.shape != (2,250,500,3): raise ValueError('Expected one or two magnetic layers on 250x500 cells')
        total = np.zeros((self.n,3)); total[:self.nfm] = m.reshape(self.nfm,3)
        return super().solve(total)
