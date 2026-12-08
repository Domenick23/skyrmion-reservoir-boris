"""Geometría e importación de corriente en BORIS para nanocontactos circulares de oro.

Usa el esquema numérico CurrentPath. El disco se aproxima seleccionando centros de celda. Para radio de 1 nm y paso de 0.5 nm en el plano, se obtiene una sección de 12 celdas (3 nm²)."""
from pathlib import Path
import numpy as np
from micromagnum_transport_solver import (
    CurrentPathSolver, amr_parameter_for_ratio, REFERENCE_VOLTAGE,
)
from boris_transport import values
from transport_solver import write_ovf


def contact_geometry(radius_nm=1., xy_step_nm=.5, shape='circle'):
    """Sitúa los centros en (50, 125) y (450, 125) nm y conserva 1 nm de altura.
    
    La opción square construye un cuadrado de lado 2r para comparar geometrías. Hay dos capas de transporte de 0.5 nm. La malla magnética usa celdas de 1 nm."""
    if xy_step_nm not in (.5, 1.) or radius_nm != 1. or shape not in ('circle', 'square'):
        raise ValueError('Supported: radius 1 nm, xy step 0.5 or 1 nm, circle or square')
    factor = int(round(1/xy_step_nm))
    width = 2*factor
    film_shape = (2, 250*factor, 500*factor)
    nfm = int(np.prod(film_shape))
    z, y, x = np.indices((2, width, width))
    distance2 = ((x+.5)*xy_step_nm-radius_nm)**2 + ((y+.5)*xy_step_nm-radius_nm)**2
    mask = distance2 <= radius_nm**2 if shape == 'circle' else np.ones_like(x, dtype=bool)
    active = np.flatnonzero(mask.ravel())
    top = np.flatnonzero(mask.ravel() & (z.ravel() == 1))
    result = []
    for index, left in enumerate((49, 449)):
        origin = (left*1e-9, 124e-9, 1e-9)
        count = len(active)
        result.append(dict(mesh=('Au', 'Au_1')[index], shape=(2, width, width),
            origin=origin, rectangle=[*origin, (left+2)*1e-9, 126e-9, 2e-9],
            start=nfm+index*count, stop=nfm+(index+1)*count,
            active_flat=active, top_local_indices=np.flatnonzero(z.ravel()[active] == 1),
            local_cells=np.column_stack((x.ravel()[active], y.ravel()[active], z.ravel()[active])),
            top_electrode=[left*1e-9, 124e-9, 2e-9, (left+2)*1e-9, 126e-9, 2e-9]))
    return dict(radius_nm=radius_nm, shape=shape, xy_step_nm=xy_step_nm,
                refinement_factor=factor, film_shape=film_shape,
                steps=(xy_step_nm*1e-9, xy_step_nm*1e-9, .5e-9),
                footprint_cells=len(top), discrete_area_nm2=len(top)*xy_step_nm**2,
                analytical_circle_area_nm2=np.pi*radius_nm**2, contacts=result)


class CircularContactTransport(CurrentPathSolver):
    """Aplica el tensor AMR y el solucionador a una huella de contacto configurable."""

    def __init__(self, amr=200., sigma_perp=5e6, *, radius_nm=1., xy_step_nm=.5,
                 contact_shape='circle', au_conductivity=2e7,
                 reference_voltage=REFERENCE_VOLTAGE, amr_dimension=2, **kwargs):
        if not np.isfinite(amr) or amr <= -100:
            raise ValueError('AMR percentage must exceed -100')
        self.geometry = contact_geometry(radius_nm, xy_step_nm, contact_shape)
        self.shape = self.geometry['film_shape']
        self.refinement_factor = self.geometry['refinement_factor']
        self.contact_layout = self.geometry['contacts']
        self.sigma_perp = float(sigma_perp)
        self.sigma_parallel = self.sigma_perp/(1+amr/100)
        self.sigma_mean = (self.sigma_parallel+2*self.sigma_perp)/3
        self.au_conductivity = float(au_conductivity)
        self.reference_voltage = float(reference_voltage)
        self.nfm = int(np.prod(self.shape))
        z, y, x = np.indices(self.shape)
        parts = [np.column_stack((x.ravel(), y.ravel(), z.ravel()))]
        contacts = {}
        for index, item in enumerate(self.contact_layout):
            offset = np.rint(np.array(item['origin'])/self.geometry['steps']).astype(int)
            parts.append(item['local_cells']+offset)
            top = item['start']+item['top_local_indices']
            contacts.update({int(node): (1 if index == 0 else -1)*reference_voltage/2 for node in top})
        cells = np.concatenate(parts)
        nau = len(cells)-self.nfm
        sigma0 = np.r_[np.full(self.nfm, self.sigma_mean), np.full(nau, au_conductivity)]
        self.upstream_amr = float(amr_parameter_for_ratio(1+amr/100, amr_dimension))
        supplied = np.r_[np.full(self.nfm, self.upstream_amr), np.zeros(nau)]
        super().__init__(cells, self.geometry['steps'], contacts, sigma0, supplied,
                         amr_dimension, contact_normals={node: (2, 1) for node in contacts}, **kwargs)

    def magnetic_on_electrical_grid(self, magnetization):
        m = np.asarray(magnetization, float)
        if m.shape == (1, 250, 500, 3):
            factor = self.refinement_factor
            m = np.repeat(np.repeat(np.repeat(m, 2, axis=0), factor, axis=1), factor, axis=2)
        if m.shape != (*self.shape, 3):
            raise ValueError('Expected the original magnetic mesh or the refined electrical mesh')
        return m

    def solve(self, magnetization):
        m = self.magnetic_on_electrical_grid(magnetization)
        total = np.zeros((self.n, 3)); total[:self.nfm] = m.reshape(self.nfm, 3)
        return super().solve(total)


def current_arrays(solver):
    """Rellena con ceros las celdas fuera de cada disco de oro."""
    arrays = [('FM', solver.cell_j[:solver.nfm].reshape(*solver.shape, 3), (0, 0, 0))]
    for item in solver.contact_layout:
        dense = np.zeros((int(np.prod(item['shape'])), 3))
        dense[item['active_flat']] = solver.cell_j[item['start']:item['stop']]
        arrays.append((item['mesh'], dense.reshape(*item['shape'], 3), item['origin']))
    return arrays


class ContactCurrentAdapter:
    """Importa las corrientes a las mallas de BORIS según la convención de voltaje de referencia."""

    def __init__(self, ns, solver, output_dir, tag):
        self.ns, self.solver = ns, solver
        self.output_dir, self.tag = Path(output_dir), tag

    def inject(self, voltage):
        ns, solver = self.ns, self.solver
        ns.setpotential(voltage)
        for mesh, current, origin in current_arrays(solver):
            path = self.output_dir/(self.tag+'_injected_'+mesh+'.ovf')
            write_ovf(path, current*(voltage/solver.reference_voltage), solver.steps, origin)
            ns.loadovf2curr(mesh, str(path))
        if ns.disabletransportsolver(1) != 1:
            raise RuntimeError('BORIS did not disable native transport')
        return values(ns, 'I')


def resize_boris_contacts(ns, geometry):
    """Ajusta la malla eléctrica, las máscaras de oro y los electrodos superiores a la geometría del solucionador."""
    from NetSocks import Shape
    ns.setpotential(0.); ns.disabletransportsolver(1)
    ns.clearelectrodes()
    ns.ecellsize('FM', geometry['steps'])
    for item in geometry['contacts']:
        mesh = item['mesh']
        ns.meshrect(mesh, item['rectangle'])
        ns.ecellsize(mesh, geometry['steps'])
        ns.delrect(mesh)
        # Shape positions are local to each Au bounding rectangle. Explicit Shape
        # objects avoid changing the session's global shape drawing settings.
        if geometry['shape'] == 'circle':
            ns.shape_set(mesh, Shape.disk([2e-9, 2e-9, 1e-9], [1e-9, 1e-9, .5e-9]))
        else:
            ns.addrect(mesh, [0., 0., 0., 2e-9, 2e-9, 1e-9])
        if not np.allclose(ns.meshrect(mesh), item['rectangle'], rtol=1e-12, atol=1e-18):
            raise RuntimeError('BORIS Au rectangle differs from the transport geometry')
        ns.addelectrode(item['top_electrode'])
    ns.designateground(1); ns.meshfocus('FM')
    for mesh in ('FM', 'Au', 'Au_1'):
        if not np.allclose(ns.ecellsize(mesh), geometry['steps'], rtol=1e-12, atol=0):
            raise RuntimeError('BORIS electrical cell size mismatch for '+mesh)
    if not np.allclose(ns.cellsize('FM'), [1e-9]*3, rtol=1e-12, atol=0):
        raise RuntimeError('The FM magnetic mesh changed unexpectedly')
