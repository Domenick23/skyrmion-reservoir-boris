"""BORIS communication and time stepping for the conservative transport solver.

No BORIS connection is made on import. The caller supplies the voltage function
and controls the experiment through an argparse Namespace (as in borrador.py).
The numerical core in transport_solver.py can also be used without this adapter.
"""
from pathlib import Path
import csv
import hashlib
import json
import time
import numpy as np
from transport_solver import CoupledTransport, REFERENCE_VOLTAGE, read_ovf, write_ovf

# Allow clock roundoff, while still detecting even one missing magnetic step.
# At dt=50 fs this is 5 fs, versus only 0.061 fs accumulated over 401.25 ns.
TIME_TOLERANCE_STEP_FRACTION = 0.1


def check_time_advance(previous_time_s, actual_time_s, step, block_steps, dt_s):
    """Validate the cumulative clock AND the latest block, without querying BORIS.

    BORIS repeatedly adds dt; the Python schedule uses integer_steps * dt.
    Their floating-point results need not be identical after millions of steps.
    A tolerance below one timestep tolerates roundoff but rejects lost/extra
    steps. The block check also detects a stalled or backwards-moving clock.
    """
    if not np.isfinite(dt_s) or dt_s <= 0 or step < block_steps or block_steps < 0:
        raise ValueError('Invalid timestep or step counts for time verification')
    expected_time_s = step * dt_s
    expected_advance_s = block_steps * dt_s
    actual_advance_s = actual_time_s - previous_time_s
    total_error_s = actual_time_s - expected_time_s
    block_error_s = actual_advance_s - expected_advance_s
    tolerance_s = max(1e-19, TIME_TOLERANCE_STEP_FRACTION * dt_s)
    details = {
        'expected_total_steps': int(step), 'expected_block_steps': int(block_steps),
        'magnetic_dt_s': dt_s, 'expected_time_s': expected_time_s,
        'previous_actual_time_s': previous_time_s, 'actual_time_s': actual_time_s,
        'expected_advance_s': expected_advance_s, 'actual_advance_s': actual_advance_s,
        'total_time_error_s': total_error_s, 'block_time_error_s': block_error_s,
        'tolerance_s': tolerance_s,
    }
    if (not np.isfinite([previous_time_s, actual_time_s, actual_advance_s]).all()
            or abs(total_error_s) > tolerance_s or abs(block_error_s) > tolerance_s):
        diagnostic = {key: (str(value) if isinstance(value, (float, np.floating))
                            and not np.isfinite(value) else value)
                      for key, value in details.items()}
        raise RuntimeError('BORIS time-advance verification failed: '
                           + json.dumps(diagnostic, allow_nan=False))
    return details


def connect():
    """Open the NetSocks connection only when explicitly requested."""
    from NetSocks import NSClient
    ns = NSClient()
    ns.script_verbose = False
    ns.timeout_ms = 180000
    return ns

def values(ns, name, mesh=''):
    value = ns.showdata(meshname=mesh, dataname=name)
    return list(value) if isinstance(value, (list, tuple)) else [value]

class BorisCurrentAdapter:
    """Import the solver's reference current, scaled to the actual voltage.

    This is the BORIS/file-I/O layer. The pure electrical solver knows nothing
    about NetSocks. One adapter is reused throughout each experiment.
    """

    def __init__(self, ns, solver, output_dir, tag):
        self.ns = ns
        self.solver = solver
        self.output_dir = Path(output_dir)
        self.tag = tag

    def inject(self, voltage):
        """Set V, import J into all three meshes, then disable native transport."""
        ns = self.ns
        solver = self.solver
        scale = voltage / getattr(solver, "reference_voltage", REFERENCE_VOLTAGE)
        ns.setpotential(voltage)
        arrays = [
            ("FM", solver.cell_j[:solver.nfm].reshape(*solver.shape, 3), (0, 0, 0)),
            ("Au", solver.cell_j[solver.nfm:solver.nfm + 8].reshape(2, 2, 2, 3), (49e-9, 124e-9, 1e-9)),
            ("Au_1", solver.cell_j[solver.nfm + 8:].reshape(2, 2, 2, 3), (449e-9, 124e-9, 1e-9)),
        ]
        for mesh, current, origin in arrays:
            path = self.output_dir / (self.tag + "_injected_" + mesh + ".ovf")
            write_ovf(path, current * scale, solver.steps, origin)
            ns.loadovf2curr(mesh, str(path))
        # setpotential enables native transport: this must happen AFTER setting V.
        if ns.disabletransportsolver(1) != 1:
            raise RuntimeError("BORIS did not disable its native transport iteration")
        return values(ns, "I")

def run_coupled_experiment(ns, args, *, project_dir, output_dir, voltage_function, solver=None, transport_model="scalar", driver_path=None, block_boundaries_s=None, rest_intervals_s=None, on_sample=None, extra_metadata=None):
    """Run the configured experiment with stationary charge solves between magnetic blocks.

    voltage_function(time_s) is supplied by the caller. Existing column names,
    reference-voltage resistance, midpoint drive, current checks and state backup
    behavior are retained. Current stays exactly zero in the Figure 3(a) rests."""
    if transport_model not in ("scalar", "tensor"):
        raise ValueError("Unknown transport model")
    is_tensor = transport_model == "tensor"
    if is_tensor and solver is None:
        raise ValueError("A tensor solver instance must be supplied")
    ROOT = Path(project_dir).resolve()
    OUT = Path(output_dir).resolve()
    OUT.mkdir(parents=True, exist_ok=True)
    if len(args.amr) != 1:
        raise ValueError('Use one --amr value, e.g. --amr 200')
    if args.grid:
        raise ValueError('Coupled mode currently uses the original electrical grid')
    if min(args.dt_fs, args.duration, args.update_ps, args.rest_update_ps, args.frequency_ghz, args.charge_tol) <= 0 or args.amr[0] <= -100:
        raise ValueError('Time scales and tolerance must be positive, and AMR must exceed -100 percent')
    backup = OUT / (args.tag + '_before_run.bsm')
    ns.savesim(str(backup))
    start = time.perf_counter()
    if solver is None:
        solver = CoupledTransport(args.amr[0], args.charge_tol, args.cold_start, cache_path=OUT / 'conservative_200_fvm_fields.npz')
    reference_voltage = getattr(solver, "reference_voltage", REFERENCE_VOLTAGE)
    adapter = BorisCurrentAdapter(ns, solver, OUT, args.tag)
    dt = args.dt_fs * 1e-15
    duration = args.duration * 1e-12
    nsteps = int(round(duration / dt))
    refresh_steps = max(1, int(round(args.update_ps * 1e-12 / dt)))
    rest_steps = max(1, int(round(args.rest_update_ps * 1e-12 / dt)))
    if nsteps < 1 or not np.isclose(nsteps * dt, duration, rtol=1e-10, atol=1e-20):
        raise ValueError('Duration must be an integer number of magnetic steps')
    if not np.isclose(refresh_steps * dt, args.update_ps * 1e-12, rtol=1e-10, atol=1e-20):
        raise ValueError('Current refresh interval must be an integer number of magnetic steps')
    if not np.isclose(rest_steps * dt, args.rest_update_ps * 1e-12, rtol=1e-10, atol=1e-20):
        raise ValueError('Rest sampling interval must be an integer number of magnetic steps')
    half_period_steps = int(round(0.5 / (args.frequency_ghz * 1000000000.0 * dt)))
    if half_period_steps < 1:
        raise ValueError('Drive frequency exceeds the time-step resolution')
    if args.drive == 'figure3a' and nsteps != 8 * half_period_steps:
        raise ValueError('Figure 3(a) requires duration = 4000/frequency_GHz ps')

    def aligned_step(value):
        result=int(round(value/dt))
        if not np.isclose(result*dt,value,rtol=1e-10,atol=1e-20):
            raise ValueError("Custom boundary is not aligned with magnetic dt")
        return result
    custom_boundaries = sorted(set([nsteps] + [aligned_step(t) for t in (block_boundaries_s or [])]))
    custom_rests = [(aligned_step(a),aligned_step(b)) for a,b in (rest_intervals_s or [])]
    if any(t<0 or t>nsteps for t in custom_boundaries) or any(a<0 or b<a or b>nsteps for a,b in custom_rests):
        raise ValueError("Custom time boundaries lie outside the experiment")

    def voltage_at(step):
        return float(voltage_function(step * dt))
    columns = ['time_s', 'stime_s', 'V_V', 'I_A', 'Net_I_A', 'Jx_A_per_m2', 'Jy_A_per_m2', 'Jz_A_per_m2', 'Mx_A_per_m', 'My_A_per_m', 'Mz_A_per_m', 'R_ohm', 'I_conservative_A', 'Net_I_conservative_A', 'abs_net_over_I', 'charge_iterations', 'cg_iterations', 'sigma_relative_change', 'linear_relative_residual', 'charge_seconds', 'Boris_seconds_previous_block']
    if is_tensor:
        # There is no outer conductivity iteration in the full-tensor model.
        columns[columns.index("sigma_relative_change")] = "max_cell_balance_relative_error"
        columns += ["max_face_flux_relative_jump", "constitutive_current_relative_error"]
    columns += ['BORIS_time_s', 'BORIS_time_error_s', 'BORIS_block_time_error_s']
    metadata = dict(vars(args))
    metadata["transport_model"] = transport_model
    metadata["reference_voltage_V"] = reference_voltage
    metadata['time_validation'] = {
        'checks': 'Cumulative time and elapsed time of each magnetic block',
        'tolerance_step_fraction': TIME_TOLERANCE_STEP_FRACTION,
        'tolerance_s': max(1e-19, TIME_TOLERANCE_STEP_FRACTION * dt),
    }
    if extra_metadata:
        metadata.update(extra_metadata)
    if is_tensor:
        metadata.update(sigma_perp_S_per_m=solver.sigma_perp,
                        sigma_parallel_S_per_m=solver.sigma_parallel,
                        sigma_mean_S_per_m=solver.sigma_mean,
                        amr_normalization="100*(rho_parallel/rho_perp - 1)")
    metadata['source'] = str(args.source or ROOT / 'equilibrium_400mT.bsm')
    metadata['script_sha256'] = hashlib.sha256(Path(driver_path or ROOT / 'borrador.py').read_bytes()).hexdigest()
    metadata['module_sha256'] = {name: hashlib.sha256((ROOT / name).read_bytes()).hexdigest() for name in ('transport_solver.py', 'boris_transport.py', 'figure3a_analysis.py')}
    if is_tensor:
        metadata["module_sha256"]["tensor_transport_solver.py"] = hashlib.sha256((ROOT / "tensor_transport_solver.py").read_bytes()).hexdigest()
    if extra_metadata and extra_metadata.get("experiment")=="figure3b":
        metadata["module_sha256"]["figure3b_experiment.py"] = hashlib.sha256((ROOT/"figure3b_experiment.py").read_bytes()).hexdigest()
    (OUT / (args.tag + '_coupled_config.json')).write_text(json.dumps(metadata, indent=2, default=str), encoding='utf-8')
    logpath = OUT / (args.tag + '_coupled.csv')
    tablepath = OUT / (args.tag + '_pulse_conservative.txt')
    completed = False
    try:
        ns.loadsim(metadata['source'])
        ns.savedataflag(0)
        ns.dataprecision(14)
        ns.cuda(args.cuda)
        if not np.allclose(ns.ecellsize('FM'), solver.steps, rtol=1e-12, atol=0):
            raise ValueError('Electrical grid does not match conservative coupling geometry')
        conductivities = [("FM", solver.sigma_perp), ("Au", solver.au_conductivity), ("Au_1", solver.au_conductivity)] if is_tensor else [("FM", 5e6), ("Au", 2e7), ("Au_1", 2e7)]
        for (mesh, conductivity) in conductivities:
            if is_tensor:
                # Bookkeeping only: native transport stays disabled during evolution.
                ns.setparam(mesh, "elC", conductivity)
            if not np.isclose(ns.setparam(mesh, 'elC'), conductivity, rtol=1e-10):
                raise ValueError('Base conductivity does not match conservative model for ' + mesh)
        ns.setparam('FM', 'amr', args.amr[0])
        ns.setode('LLG-STT', 'RK4')
        ns.setdt(dt)
        ns.setstage(meshname='FM', stagetype='Hxyz')
        ns.editstagevalue(0, [0, 0, 0.4 / (4 * np.pi * 1e-07)])
        ns.editdatasave(0, 'none')
        ns.reset()
        ns.disabletransportsolver(1)
        mpath = OUT / (args.tag + '_live_M.ovf')
        run_seconds = 0.0
        step = 0
        actual_time = float(values(ns, 'time')[0])
        clock = check_time_advance(0.0, actual_time, step, 0, dt)
        rows = []
        last_injected_voltage = None
        with logpath.open('w', newline='', encoding='utf-8') as csvstream, tablepath.open('w', encoding='utf-8') as tabstream:
            writer = csv.DictWriter(csvstream, fieldnames=columns)
            writer.writeheader()
            tabstream.write('# Conservative transport coupled to BORIS LLG-STT/RK4. SI units.\n# ' + '\t'.join(columns) + '\n')
            while True:
                ns.saveovf2('FM', 'M', 'bin8', str(mpath))
                (m, m_meta) = read_ovf(mpath)
                if step == 0:
                    write_ovf(OUT / (args.tag + '_initial_M.ovf'), m, [float(m_meta[axis + 'stepsize']) for axis in 'xyz'], quantity='M', units='A/m')
                # Virtual reference solve also measures R at V=0 without probe STT.
                info = solver.solve(m)
                voltage = voltage_at(step)
                scale = voltage / reference_voltage
                resting = args.drive == 'figure3a' and (2 * half_period_steps <= step < 4 * half_period_steps or step >= 6 * half_period_steps)
                if rest_intervals_s is not None:
                    resting=any(a<=step<b for a,b in custom_rests)
                block_steps = min(rest_steps if resting else refresh_steps, nsteps - step)
                if step<nsteps:
                    block_steps=min(block_steps,min(boundary-step for boundary in custom_boundaries if boundary>step))
                if args.drive == 'square' and step < nsteps:
                    block_steps = min(block_steps, half_period_steps - step % half_period_steps)
                if args.drive == 'figure3a' and step < nsteps:
                    boundaries = [2 * half_period_steps, 4 * half_period_steps, 5 * half_period_steps, 6 * half_period_steps, nsteps]
                    block_steps = min(block_steps, min((boundary - step for boundary in boundaries if boundary > step)))
                if block_steps:
                    ns.editstagestop(0, 'iter', block_steps)
                if voltage == 0 and (last_injected_voltage == 0):
                    (measured_i, measured_net) = values(ns, 'I')
                else:
                    (measured_i, measured_net) = adapter.inject(voltage)
                    last_injected_voltage = voltage
                expected = info['I'] * scale
                if abs(measured_i - expected) > max(abs(expected) * 1e-08, 1e-15):
                    raise RuntimeError('BORIS imported current does not match conservative solution')
                if abs(measured_i) > 1e-15 and abs(measured_net / measured_i) > 1e-07:
                    raise RuntimeError('BORIS terminal current balance failed after import')
                average_j = solver.cell_j[:solver.nfm].mean(axis=0) * scale
                average_m = m.mean(axis=(0, 1, 2))
                numbers = [step * dt, step * dt, voltage, measured_i, measured_net, *average_j, *average_m, info['R_ohm'], expected, info['net_I'] * scale, info['abs_net_over_I'], info['charge_iterations'], info['cg_iterations'], info['max_cell_balance_relative_error'] if is_tensor else info['sigma_relative_change'], info['linear_relative_residual'], info['charge_seconds'], run_seconds]
                if is_tensor:
                    numbers += [info["max_face_flux_relative_jump"], info["constitutive_current_relative_error"]]
                numbers += [actual_time, clock['total_time_error_s'], clock['block_time_error_s']]
                row = dict(zip(columns, numbers))
                writer.writerow(row)
                csvstream.flush()
                rows.append(row)
                tabstream.write('\t'.join((format(value, '.15g') for value in numbers)) + '\n')
                tabstream.flush()
                print(json.dumps({'tag': args.tag, 'time_ps': step * dt * 1000000000000.0, 'I_uA': measured_i * 1000000.0, 'Net_I_A': measured_net, 'R_ohm': info['R_ohm'], 'charge_iters': info['charge_iterations'], 'charge_seconds': info['charge_seconds'], 'BORIS_time_ps': actual_time * 1e12, 'time_error_fs': clock['total_time_error_s'] * 1e15}, default=str), flush=True)
                if on_sample is not None:
                    on_sample(row)
                if step == nsteps:
                    break
                # Hold the spatial current pattern over the block; use midpoint V.
                if args.drive in ['sine', 'figure3a', 'pulse_train']:
                    midpoint_voltage = voltage_at(step + block_steps / 2)
                    if midpoint_voltage != voltage:
                        adapter.inject(midpoint_voltage)
                        last_injected_voltage = midpoint_voltage
                before_run = time.perf_counter()
                ns.Run(0)
                run_seconds = time.perf_counter() - before_run
                next_step = step + block_steps
                next_actual_time = float(values(ns, 'time')[0])
                clock = check_time_advance(actual_time, next_actual_time, next_step, block_steps, dt)
                step = next_step
                actual_time = next_actual_time
                if ns.disabletransportsolver() != 1:
                    raise RuntimeError('Native transport was unexpectedly re-enabled')
        ns.saveovf2('FM', 'Jc', 'bin8', str(OUT / (args.tag + '_final_J.ovf')))
        ns.saveovf2('FM', 'M', 'bin8', str(OUT / (args.tag + '_final_M.ovf')))
        if is_tensor:
            # Export independent tensor entries, never label a tensor as scalar elC.
            for a, b, component in [(0, 0, "xx"), (0, 1, "xy"), (0, 2, "xz"), (1, 1, "yy"), (1, 2, "yz"), (2, 2, "zz")]:
                values_array = solver.sigma_tensor[:solver.nfm, a, b].reshape(*solver.shape, 1)
                write_ovf(OUT / (args.tag + "_final_sigma_" + component + ".ovf"), values_array, solver.steps, quantity="sigma_" + component, units="S/m")
        else:
            write_ovf(OUT / (args.tag + '_final_sigma.ovf'), solver.sigma[:solver.nfm].reshape(*solver.shape, 1), solver.steps, quantity='conductivity', units='S/m')
        write_ovf(OUT / (args.tag + '_final_potential.ovf'), (solver.potential[:solver.nfm] * scale).reshape(*solver.shape, 1), solver.steps, quantity='potential', units='V')
        if is_tensor:
            np.savez_compressed(OUT / (args.tag + "_final_transport.npz"),
                                conductivity_tensor_S_per_m=solver.sigma_tensor,
                                potential_at_reference_voltage_V=solver.potential,
                                current_density_at_reference_voltage_A_per_m2=solver.cell_j,
                                reference_voltage_V=reference_voltage)
        else:
            np.savez_compressed(OUT / (args.tag + '_final_transport.npz'), sigma_S_per_m=solver.sigma, potential_at_positive_110mV_V=solver.potential, current_density_at_positive_110mV_A_per_m2=solver.cell_j)
        if args.save_state:
            ns.savesim(str(OUT / (args.tag + '_final.bsm')))
        summary = {'tag': args.tag, 'duration_ps': args.duration, 'update_ps': args.update_ps, 'dt_fs': args.dt_fs, 'wall_seconds': time.perf_counter() - start, 'charge_seconds': sum((row['charge_seconds'] for row in rows)), 'max_abs_net_over_I': max((row['abs_net_over_I'] for row in rows)), 'max_BORIS_abs_net_over_I': max((abs(row['Net_I_A'] / row['I_A']) for row in rows if abs(row['I_A']) > 1e-15), default=0.0), 'updates': len(rows)}
        summary["transport_model"] = transport_model
        summary['time_tolerance_s'] = max(1e-19, TIME_TOLERANCE_STEP_FRACTION * dt)
        summary['max_abs_BORIS_time_error_s'] = max(abs(row['BORIS_time_error_s']) for row in rows)
        summary['max_abs_BORIS_block_time_error_s'] = max(abs(row['BORIS_block_time_error_s']) for row in rows)
        if is_tensor:
            summary["max_cell_balance_relative_error"] = max(row["max_cell_balance_relative_error"] for row in rows)
            summary["max_face_flux_relative_jump"] = max(row["max_face_flux_relative_jump"] for row in rows)
            summary["max_constitutive_current_relative_error"] = max(row["constitutive_current_relative_error"] for row in rows)
        else:
            summary["max_sigma_relative_change"] = max(row["sigma_relative_change"] for row in rows)
        (OUT / (args.tag + '_coupled_summary.json')).write_text(json.dumps(summary, indent=2, default=str), encoding='utf-8')
        print(json.dumps(summary, default=str), flush=True)
        completed = True
    finally:
        if not completed or not args.keep_final_state:
            ns.loadsim(str(backup))

def load_coupled_result(ns, args, *, output_dir):
    OUT = Path(output_dir)
    with (OUT / (args.tag + '_coupled.csv')).open(newline='', encoding='utf-8') as stream:
        last = list(csv.DictReader(stream))[-1]
    paths = [('FM', OUT / (args.tag + '_injected_FM.ovf')), ('Au', OUT / (args.tag + '_injected_Au.ovf')), ('Au_1', OUT / (args.tag + '_injected_Au_1.ovf'))]
    for (_, path) in paths:
        if not path.exists():
            raise FileNotFoundError(path)
    ns.loadsim(str(args.source or OUT / (args.tag + '_final.bsm')))
    ns.dataprecision(14)
    ns.savedataflag(0)
    ns.setpotential(float(last['V_V']))
    for (mesh, path) in paths:
        ns.loadovf2curr(mesh, str(path))
    ns.disabletransportsolver(1)
    (i, net) = values(ns, 'I')
    if abs(i - float(last['I_A'])) > abs(i) * 1e-08:
        raise RuntimeError('Reloaded final current differs from the verified result')
    print(json.dumps({'loaded_result': args.tag, 'time': values(ns, 'time')[0], 'V': values(ns, 'V')[0], 'I': i, 'Net_I': net, 'abs_Net_I_over_I': abs(net / i) if i else 0.0, 'native_transport_disabled': ns.disabletransportsolver()}), flush=True)

