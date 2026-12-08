"""Simula pulsos a 5 GHz con DMI gaussiana y contactos de oro de radio 1 nm.

Reutiliza la textura magnética preparada y refina la malla eléctrica a 0.5 nm antes de aplicar seno, reposo, cuadrado y reposo."""
from pathlib import Path
import os
for _key in ('OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'OMP_NUM_THREADS'):
    os.environ[_key] = '1'
import sys, argparse, json, time, shutil, hashlib, csv, traceback
import numpy as np

HERE = Path(__file__).resolve().parent
PROJECT = HERE
sys.path.append(str(PROJECT))
import simular_pulsos_aislados as protocol
from boris_transport import connect, values, check_time_advance
from transport_solver import read_ovf
from contact_transport import CircularContactTransport, ContactCurrentAdapter, contact_geometry, resize_boris_contacts
from gaussian_dmi import core_motion

BASE_RUN = PROJECT/'Fig3d_gaussian_DMI_results/Gaussian_DMI_20261201_144700_759247200Z'
SOURCE_STATE = BASE_RUN/'prepared_equilibrium.bsm'
OUTPUT_ROOT = PROJECT/'Fig3d_circular_contacts_results'
CONTACT_RADIUS_NM = 1.0  # Radius. Diameter is 2 nm.
TRANSPORT_XY_STEP_NM = .5
VOLTAGE_MV = 86.0
FREQUENCY_GHZ = 5.0
RINGDOWN_NS = 1.0
DEPENDENCIES = ('simular_pulsos_aislados.py', 'boris_transport.py',
                'micromagnum_transport_solver.py', 'transport_solver.py', 'gaussian_dmi.py')


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def magnetic_digest(m):
    return hashlib.sha256(np.ascontiguousarray(m, dtype='<f8').tobytes()).hexdigest()


def atomic_json(path, data):
    path = Path(path); temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(data, indent=2, default=str, allow_nan=False), encoding='utf-8')
    for attempt in range(6):
        try:
            temporary.replace(path); return
        except PermissionError:
            if attempt == 5: raise
            time.sleep(.05*(attempt+1))


def settings():
    return dict(voltages_mv=[VOLTAGE_MV], frequency_ghz=FREQUENCY_GHZ,
                ringdown_ns=RINGDOWN_NS, dt_fs=50., update_ps=5., rest_update_ps=20.,
                amr_percent=200., cross_normalization='upstream', linear_tol=1e-12, cuda=1)


def plan():
    geometry = contact_geometry(CONTACT_RADIUS_NM, TRANSPORT_XY_STEP_NM)
    config = settings(); protocol.schedule(config)
    return dict(config=config, source=str(SOURCE_STATE), source_sha256=sha(SOURCE_STATE),
        geometry={k: v for k, v in geometry.items() if k != 'contacts'},
        baseline_run=str(BASE_RUN), initial_magnetization_sha256=magnetic_digest(read_ovf(BASE_RUN/'pulse/initial_M.ovf')[0]),
        D_distribution='Identical saved Gaussian map: D0=-3 mJ/m2, sigma=1.2 mJ/m2',
        magnetic_grid_nm=[1., 1., 1.], transport_grid_nm=[.5, .5, .5],
        interpolation='Each 1 nm magnetic cell is constant over its 2x2x2 transport cells',
        comparison_scope='Contact shape and electrical resolution change; this is not a radius-2-nm to radius-1-nm comparison. The old contacts were 2x2 nm squares.',
        **protocol.protocol_times(config))


def verify_D(ns, folder, suffix):
    target, _ = read_ovf(BASE_RUN/'gaussian_D_scaling.ovf')
    path = folder/('D_'+suffix+'.ovf')
    ns.saveovf2param('FM', 'bin8', 'D', str(path))
    returned, _ = read_ovf(path)
    passed = returned.shape == target.shape and np.allclose(returned, target, rtol=1e-12, atol=1e-14)
    atomic_json(folder/('D_'+suffix+'.json'), dict(passed=bool(passed)))
    if not passed: raise RuntimeError('Gaussian DMI map changed')


def verify_native_contacts(ns, folder, solver):
    checks = {}
    for item in solver.contact_layout:
        path = folder/('contact_conductivity_'+item['mesh']+'.ovf')
        ns.saveovf2(item['mesh'], 'elC', 'bin8', str(path))
        native, _ = read_ovf(path)
        expected = np.zeros(int(np.prod(item['shape'])), dtype=bool)
        expected[item['active_flat']] = True; expected = expected.reshape(item['shape'])
        if native.shape != (*item['shape'], 1):
            raise RuntimeError('Unexpected native conductivity export shape')
        actual = native[..., 0] > 0
        checks[item['mesh']] = dict(passed=bool(np.array_equal(actual, expected)),
                                    nonempty_cells=int(actual.sum()), expected_cells=int(expected.sum()))
    atomic_json(folder/'contact_mask_check.json', checks)
    if not all(x['passed'] for x in checks.values()):
        raise RuntimeError('BORIS Au masks differ from the Python circular contacts')


def prepare(ns, folder, manifest, solver):
    ns.loadsim(str(folder/'input_equilibrium.bsm'))
    ns.savedataflag(0); ns.dataprecision(14); ns.cuda(1)
    ns.saveovf2('FM', 'M', 'bin8', str(folder/'before_geometry_M.ovf'))
    before, _ = read_ovf(folder/'before_geometry_M.ovf')
    if magnetic_digest(before) != manifest['initial_magnetization_sha256']:
        raise RuntimeError('Loaded texture differs from the Gaussian comparison source')
    resize_boris_contacts(ns, solver.geometry)
    ns.saveovf2('FM', 'M', 'bin8', str(folder/'after_geometry_M.ovf'))
    after, _ = read_ovf(folder/'after_geometry_M.ovf')
    if not np.array_equal(before, after):
        raise RuntimeError('Changing Au/transport geometry altered the magnetic texture')
    verify_D(ns, folder, 'before_pulses')
    verify_native_contacts(ns, folder, solver)
    info = solver.solve(after)
    adapter = ContactCurrentAdapter(ns, solver, folder, 'preflight')
    current, net = adapter.inject(VOLTAGE_MV/1000)
    expected = info['I']*(VOLTAGE_MV/1000)/solver.reference_voltage
    if abs(current-expected) > max(abs(expected)*1e-8, 1e-15):
        raise RuntimeError('Circular-contact reference current import mismatch')
    if abs(net/current) > 1e-7:
        raise RuntimeError('Circular-contact terminal current imbalance')
    for item in solver.contact_layout:
        path = folder/('preflight_returned_J_'+item['mesh']+'.ovf')
        ns.saveovf2(item['mesh'], 'Jc', 'bin8', str(path))
        returned, _ = read_ovf(path)
        sent, _ = read_ovf(folder/('preflight_injected_'+item['mesh']+'.ovf'))
        if not np.allclose(returned, sent, rtol=1e-10, atol=1e-5):
            raise RuntimeError('Au current roundtrip mismatch')
    zero = adapter.inject(0.)
    if max(abs(float(x)) for x in zero) > 1e-18:
        raise RuntimeError('Preflight current did not return to zero')
    ns.savesim(str(folder/'prepared_circular_contacts.bsm'))
    atomic_json(folder/'preflight.json', dict(passed=True, initial_M_unchanged=True,
        R0_ohm=info['R_ohm'], expected_current_A=expected, BORIS_current_A=current,
        BORIS_abs_net_over_I=abs(net/current), zero_current_A=zero[0], charge=info))


def run_pulses(ns, folder, config, solver):
    """Aplica RK4 con excitación en el punto medio de cada bloque, el intervalo de actualización y los controles del protocolo original."""
    folder.mkdir()
    dt, edges, refresh, rest_refresh = protocol.schedule(config); end = edges[-1]
    ns.setode('LLG-STT', 'RK4'); ns.setdt(dt); ns.setstage(meshname='FM', stagetype='Hxyz')
    ns.editstagevalue(0, [0, 0, .4/(4*np.pi*1e-7)]); ns.editdatasave(0, 'none'); ns.reset()
    ns.disabletransportsolver(1)
    adapter = ContactCurrentAdapter(ns, solver, folder, 'current')
    mpath = folder/'live_M.ovf'; step = 0; previous_seconds = 0.; last_voltage = None
    actual = float(values(ns, 'time')[0]); clock = check_time_advance(0., actual, 0, 0, dt)
    records = []; start = time.perf_counter()
    with (folder/'coupled.csv').open('w', newline='', encoding='utf-8') as stream:
        writer = None
        while True:
            ns.saveovf2('FM', 'M', 'bin8', str(mpath)); m, header = read_ovf(mpath)
            if step == 0:
                shutil.copy2(mpath, folder/'initial_M.ovf')
                digest = magnetic_digest(m)
            info = solver.solve(m)
            v = protocol.waveform(step*dt, VOLTAGE_MV/1000, config['frequency_ghz'], config['ringdown_ns'])
            if last_voltage == v == 0.: current, net = values(ns, 'I')
            else: current, net = adapter.inject(v); last_voltage = v
            expected = info['I']*v/solver.reference_voltage
            if abs(current-expected) > max(abs(expected)*1e-8, 1e-15):
                raise RuntimeError('BORIS imported current mismatch')
            if abs(current) > 1e-15 and abs(net/current) > 1e-7:
                raise RuntimeError('BORIS terminal current imbalance')
            row = dict(time_s=step*dt, V_V=v, I_A=current, Net_I_A=net, R_ohm=info['R_ohm'],
                I_reference_A=info['I'], I_expected_A=expected, abs_net_over_I=info['abs_net_over_I'],
                gmres_iterations=info['gmres_iterations'], linear_relative_residual=info['linear_relative_residual'],
                max_cell_balance_relative_error=info['max_cell_balance_relative_error'],
                charge_seconds=info['charge_seconds'], BORIS_seconds_previous_block=previous_seconds,
                BORIS_time_s=actual, BORIS_time_error_s=clock['total_time_error_s'])
            if writer is None: writer = csv.DictWriter(stream, fieldnames=list(row)); writer.writeheader()
            writer.writerow(row); stream.flush(); records.append(row)
            atomic_json(folder/'progress.json', dict(state='running', time_ns=step*dt*1e9,
                elapsed_seconds=time.perf_counter()-start, R_ohm=info['R_ohm']))
            if step == end: break
            resting = (edges[0] <= step < edges[1]) or step >= edges[3]
            block = min(rest_refresh if resting else refresh, end-step, min(k-step for k in edges if k > step))
            ns.editstagestop(0, 'iter', block)
            mid = protocol.waveform((step+block/2)*dt, VOLTAGE_MV/1000, config['frequency_ghz'], config['ringdown_ns'])
            if mid != last_voltage: adapter.inject(mid); last_voltage = mid
            before = time.perf_counter(); ns.Run(0); previous_seconds = time.perf_counter()-before
            next_time = float(values(ns, 'time')[0]); clock = check_time_advance(actual, next_time, step+block, block, dt)
            step += block; actual = next_time
            if ns.disabletransportsolver() != 1:
                raise RuntimeError('Native transport unexpectedly enabled')
    ns.saveovf2('FM', 'M', 'bin8', str(folder/'final_M.ovf'))
    ns.saveovf2('FM', 'Jc', 'bin8', str(folder/'final_J.ovf'))
    ns.savesim(str(folder/'final.bsm'))
    response = np.array([row['R_ohm'] for row in records]); response = response/response[0]-1
    summary = dict(completed=True, amplitude_mV=VOLTAGE_MV, duration_ns=records[-1]['time_s']*1e9,
        samples=len(records), initial_magnetization_sha256=digest, R0_ohm=records[0]['R_ohm'],
        response_min=float(response.min()), response_max=float(response.max()), final_response=float(response[-1]),
        peak_abs_current_A=max(abs(row['I_A']) for row in records), elapsed_seconds=time.perf_counter()-start,
        max_BORIS_abs_net_over_I=max((abs(row['Net_I_A']/row['I_A']) for row in records if abs(row['I_A']) > 1e-15), default=0.),
        max_cell_balance_relative_error=max(row['max_cell_balance_relative_error'] for row in records),
        max_abs_BORIS_time_error_s=max(abs(row['BORIS_time_error_s']) for row in records))
    atomic_json(folder/'summary.json', summary)
    atomic_json(folder/'progress.json', dict(state='complete', time_ns=summary['duration_ns']))
    return summary


def plot_results(folder):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    manifest = json.loads((folder/'experiment.json').read_text())
    amplitude = manifest['config']['voltages_mv'][0]
    frequency = manifest['config']['frequency_ghz']
    ringdown = manifest['config']['ringdown_ns']
    data = protocol.read_table(folder/'pulse/coupled.csv')
    old = protocol.read_table(Path(manifest['baseline_run'])/'pulse/coupled.csv')
    times = protocol.protocol_times(manifest['config'])
    dense = np.unique(np.r_[np.linspace(0, times['duration_ns'], 2401), list(times.values()), np.array(list(times.values()))-1e-8])
    v = np.array([protocol.waveform(t*1e-9, amplitude/1000, frequency, ringdown)*1000 for t in dense])
    metrics = {}
    for key, trace in (('previous_square', old), ('circular_radius_1nm', data)):
        t = trace['time_s']*1e9; r = trace['R_ohm']/trace['R_ohm'][0]-1
        i = np.argmin(abs(t-times['square_start_ns']))
        metrics[key] = dict(R0_ohm=float(trace['R_ohm'][0]),
            sine_ringdown_end_percent=float(100*r[i]), square_ringdown_end_percent=float(100*r[-1]))
    initial, _ = read_ovf(folder/'pulse/initial_M.ovf'); final, _ = read_ovf(folder/'pulse/final_M.ovf')
    metrics['texture'] = core_motion(initial, final)
    metrics['comparison_note'] = manifest['comparison_scope']
    atomic_json(folder/'comparison_metrics.json', metrics)
    for comparison, name in ((False, 'figure3d_es'), (True, 'comparison_contacts_es')):
        fig, ax = plt.subplots(figsize=(11, 5), layout='constrained'); other = ax.twinx(); handles = []
        if comparison:
            a, = ax.plot(old['time_s']*1e9, old['R_ohm']/old['R_ohm'][0]-1,
                color='gray', lw=1.1, alpha=.65, label='Anterior: Au cuadrado de 2 × 2 nm; malla eléctrica 1 nm')
            handles.append(a)
        a, = ax.plot(data['time_s']*1e9, data['R_ohm']/data['R_ohm'][0]-1,
            color='#d62728', lw=1.4, label='Au circular: radio 1 nm; malla eléctrica 0.5 nm')
        handles.append(a)
        a, = other.plot(dense, v, color='#1456b8', ls='--', lw=1.2, alpha=.85, label='Voltaje aplicado'); handles.append(a)
        # Symmetric axes align R/R0-1=0 with V=0, as in the existing Fig. 3(d) plots.
        limit = float(np.max(abs(data['R_ohm']/data['R_ohm'][0]-1)))
        if comparison: limit = max(limit, float(np.max(abs(old['R_ohm']/old['R_ohm'][0]-1))))
        limit = max(1.12*limit, 1e-6)
        ax.set(xlabel='Tiempo (ns)', ylabel=r'Resistencia $R/R_0-1$', xlim=(0, times['duration_ns']), ylim=(-limit, limit))
        other.set(ylabel='Voltaje (mV)', ylim=(-1.2*amplitude, 1.2*amplitude)); other.tick_params(axis='y', labelcolor='#1456b8')
        ax.axhline(0, color='gray', lw=.5); ax.grid(alpha=.15); ax.legend(handles=handles, loc='best', fontsize=8)
        ax.set_title(f'Figura 3(d): contactos circulares de radio 1 nm\n{frequency:g} GHz · {amplitude:g} mV · DMI gaussiana · relajaciones de {ringdown:g} ns')
        for ext in ('png', 'svg'): fig.savefig(folder/(name+'.'+ext), dpi=200)
        plt.close(fig)
    with (folder/'figure3d.csv').open('w', newline='', encoding='utf-8') as stream:
        writer = csv.writer(stream); writer.writerow(['time_ns', 'R_ohm', 'R_over_R0_minus_1', 'voltage_mV'])
        writer.writerows(zip(data['time_s']*1e9, data['R_ohm'], data['R_ohm']/data['R_ohm'][0]-1, data['V_V']*1000))
    return metrics


def execute(ns, folder, manifest):
    if ns.isrunning(): raise RuntimeError('BORIS is running; nothing was interrupted')
    backup = folder/'live_backup'; backup.mkdir(); captured = False
    state = dict(state='running', phase='initializing', pid=os.getpid()); start = time.perf_counter()
    def status(phase, **extra):
        state.update(phase=phase, elapsed_seconds=time.perf_counter()-start, **extra)
        atomic_json(folder/'job_status.json', state); print('PHASE '+phase, flush=True)
    try:
        ns.savesim(str(backup/'before_job.bsm'))
        original = dict(focus=ns.meshfocus(), time_s=float(values(ns, 'time')[0]), cuda=ns.cuda(), currents=[])
        if original['focus'] in ('FM', 'Au', 'Au_1'):
            original.update(voltage=values(ns, 'V')[0], disabled=ns.disabletransportsolver())
            for mesh in ('FM', 'Au', 'Au_1'):
                ns.saveovf2(mesh, 'Jc', 'bin8', str(backup/('before_J_'+mesh+'.ovf'))); original['currents'].append(mesh)
        atomic_json(backup/'before_job.json', original); captured = True; ns.timeout_ms = 3600000
        status('geometry_and_import_checks')
        solver = CircularContactTransport(amr=200., radius_nm=CONTACT_RADIUS_NM,
            xy_step_nm=TRANSPORT_XY_STEP_NM, cross_normalization='upstream',
            linear_tolerance=1e-12, preconditioning='reference_lu')
        prepare(ns, folder, manifest, solver)
        status('pulse_5GHz')
        summary = run_pulses(ns, folder/'pulse', manifest['config'], solver)
        if summary['initial_magnetization_sha256'] != manifest['initial_magnetization_sha256']:
            raise RuntimeError('Pulse initial magnetization differs from the comparison source')
        verify_D(ns, folder, 'after_pulses')
        status('analysis'); metrics = plot_results(folder)
        status('complete', state='complete', metrics=metrics, pulse_runtime_seconds=summary['elapsed_seconds'])
    except BaseException:
        status(state.get('phase', 'failed'), state='failed', error=traceback.format_exc()); raise
    finally:
        try:
            if captured:
                if ns.isrunning(): ns.stop()
                ns.loadsim(str(backup/'before_job.bsm'))
                if original['currents']:
                    ns.setpotential(original['voltage'])
                    for mesh in original['currents']: ns.loadovf2curr(mesh, str(backup/('before_J_'+mesh+'.ovf')))
                    ns.disabletransportsolver(int(original['disabled']))
                ns.cuda(int(original['cuda']))
                after = dict(focus=ns.meshfocus(), time_s=float(values(ns, 'time')[0]), cuda=ns.cuda(), running=ns.isrunning())
                passed = (after['focus'] == original['focus'] and after['cuda'] == original['cuda'] and not after['running']
                    and abs(after['time_s']-original['time_s']) <= max(1e-15, abs(original['time_s'])*1e-5))
                atomic_json(backup/'restoration_check.json', dict(passed=passed, before=original, after=after))
                if not passed: raise RuntimeError('Original BORIS session restoration failed')
                state['restored_prejob_state'] = True; atomic_json(folder/'job_status.json', state)
        except BaseException:
            state.update(state='failed', restoration_error=traceback.format_exc()); atomic_json(folder/'job_status.json', state); raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode', nargs='?', choices=('run', 'plan', 'plot'), default='run')
    parser.add_argument('--run-dir', type=Path)
    parser.add_argument('--output-dir', type=Path, default=OUTPUT_ROOT)
    args = parser.parse_args()
    if args.mode == 'plot':
        if args.run_dir is None: parser.error('plot requires --run-dir')
        print(json.dumps(plot_results(args.run_dir), indent=2)); return
    manifest = plan()
    if args.mode == 'plan': print(json.dumps(manifest, indent=2)); return
    ns = connect()
    if ns.isrunning(): raise RuntimeError('BORIS is running; nothing was interrupted')
    folder = args.output_dir.resolve()/('Circular_r1nm_'+protocol.stamp()); folder.mkdir(parents=True)
    snapshot = folder/'source_snapshot'; snapshot.mkdir()
    sources = [Path(__file__), HERE/'contact_transport.py']+[PROJECT/name for name in DEPENDENCIES]
    for file in sources: shutil.copy2(file, snapshot/file.name)
    manifest['code_sha256'] = {file.name: sha(file) for file in sources}
    atomic_json(folder/'experiment.json', manifest)
    shutil.copy2(SOURCE_STATE, folder/'input_equilibrium.bsm')
    print('Run folder: '+str(folder), flush=True)
    execute(ns, folder, manifest)


if __name__ == '__main__': main()
