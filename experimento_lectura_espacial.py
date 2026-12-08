"""Adquiere la lectura espacial usando el protocolo del tren de pulsos."""
from pathlib import Path
import argparse
import ast
import csv
import json
import os
import shutil
import subprocess
import sys
import time
import traceback
from datetime import datetime,timezone
import numpy as np
from experimento_tren_micromagnum import (run_phase,phase_plan,next_block,atomic_json,
                                          digest,stamp,PulseProtocol,connect,values)
from transport_solver import read_ovf
from lectura_regional_mz import regions,homogeneous_order,target_samples,SpatialRecorder,regional_mz

CODE_FILES=('simular_lectura_espacial.py','experimento_lectura_espacial.py','lectura_regional_mz.py','analizar_lectura_espacial.py')
REUSED_FILES=('experimento_tren_micromagnum.py','micromagnum_transport_solver.py',
              'boris_transport.py','transport_solver.py','protocolo_tren_pulsos.py')


def same_acquisition_code(current,original):
    """Admite cambios exclusivos de graficación al verificar la versión del código de adquisición."""
    def without_plot(path):
        tree=ast.parse(Path(path).read_text(encoding='utf-8'))
        tree.body=[node for node in tree.body if not isinstance(node,(ast.FunctionDef,ast.AsyncFunctionDef))
                   or node.name!='plot_results']
        return ast.dump(tree,include_attributes=False)
    return Path(original).is_file() and without_plot(current)==without_plot(original)


def prepare(settings,project):
    base=Path(settings['base_run']).resolve()
    manifest=json.loads((base/'experiment.json').read_text(encoding='utf-8'))
    summary=json.loads((base/'train/summary.json').read_text(encoding='utf-8'))
    source=base/'input_equilibrium.bsm'
    if not summary.get('completed') or digest(source)!=manifest['source_sha256']:
        raise ValueError('Expected an intact, completed source experiment and frozen equilibrium')
    for name in REUSED_FILES:
        if digest(Path(project)/name)!=manifest['code_sha256'][name]:
            archived=base/'source_snapshot'/name
            plot_only=(name=='experimento_tren_micromagnum.py' and archived.is_file() and
                       digest(archived)==manifest['code_sha256'][name] and
                       same_acquisition_code(Path(project)/name,archived))
            if not plot_only:raise ValueError('Original simulation dependency changed: '+name)
    protocol=PulseProtocol(**manifest['protocol'])
    if len(protocol.sequence)!=400 or not np.isclose(len(protocol.sequence)*protocol.period_s,400e-9):
        raise ValueError('Expected the original 400 ns / 400-pulse sequence')
    config=dict(manifest['config']);config['linear_reference']=False
    plan=phase_plan(protocol,config)
    targets=target_samples(protocol,settings['offsets_ns'],plan['dt'])
    # Require existing update times: spatial sampling must not alter the trajectory.
    pending=set(targets);step=0
    while True:
        pending.discard(step)
        if step==plan['end']:break
        step+=next_block(step,plan)
    if pending:raise ValueError('Offsets do not coincide with existing coupling times; choose aligned offsets')
    grid=regions(settings['grid_columns'],settings['grid_rows'],settings['region_side_nm'],settings['region_gap_nm'])
    initial,header=read_ovf(base/'train/initial_M.ovf')
    regional_mz(initial,header,grid)  # Fail before a long run if the mask does not fit.
    raw_map_bytes=int(np.prod(initial.shape[:-1]))*4*len(targets)
    if len(grid)!=30:raise ValueError('Figure 6 uses exactly 30 spatial regions')
    if (settings['exclude_initial_pulses']<4 or settings['purge_pulses']<2 or settings['repeats']<1 or
        not np.isfinite(settings['svm_c']) or settings['svm_c']<=0):
        raise ValueError('Use at least four initial exclusions, two purge pulses, and positive repeats/C')
    early={protocol.sequence[k-2:k+1] for k in range(max(2,settings['exclude_initial_pulses']),settings['train_pool_end'])
           if k<len(protocol.sequence)}
    if len(early)!=8 or settings['train_pool_end']+settings['purge_pulses']>=len(protocol.sequence):
        raise ValueError('Need all eight histories in the early pool and a later test block')
    return dict(solver='micromagnum',config=config,protocol=vars(protocol),base_run=str(base),
        base_manifest_sha256=digest(base/'experiment.json'),source_sha256=manifest['source_sha256'],
        expected_initial_magnetization_sha256=summary['initial_magnetization_sha256'],
        driven_duration_ns=len(protocol.sequence)*protocol.period_s*1e9,train_duration_ns=protocol.duration_s*1e9,
        magnetic_steps=plan['end'],spatial=dict(offsets_ns=settings['offsets_ns'],regions=grid,
        save_mz_maps=settings.get('save_mz_maps',True),
        mz_map_raw_bytes_estimate=raw_map_bytes,
        subset_order=homogeneous_order(grid),expected_rows=len(targets),
        normalization='Per-cell mz = Mz/|M|; mean over region and all available FM z layers',
        geometry_note='Centred 6-column by 5-row grid; explicit 20 nm square sides and 20 nm edge gaps. Exact mask coordinates and subset order are reproduction choices.'),
        learning={k:settings[k] for k in ('exclude_initial_pulses','train_pool_end','purge_pulses','repeats','training_seed','svm_c')},
        acquisition_note='Same magnetic blocks, current refresh and midpoint drive as source; no isolated controls; readout is passive')


def acquire(ns,folder,manifest):
    if ns.isrunning():raise RuntimeError('BORIS is running; nothing was interrupted')
    folder=Path(folder);backup=folder/'live_backup';backup.mkdir()
    status=dict(state='running',phase='acquisition',pid=os.getpid(),last_time_ns=0.)
    start=time.perf_counter();last_write=-float('inf');captured=False;recorder=None
    def update(force=False,**extra):
        nonlocal last_write
        status.update(extra,elapsed_seconds=time.perf_counter()-start,updated_UTC=datetime.now(timezone.utc).isoformat())
        if force or time.perf_counter()-last_write>=1:
            atomic_json(folder/'job_status.json',status);last_write=time.perf_counter()
    try:
        ns.savesim(str(backup/'before_job.bsm'))
        original=dict(focus=ns.meshfocus(),time_s=float(values(ns,'time')[0]),cuda=ns.cuda(),currents=[])
        if original['focus'] in ('FM','Au','Au_1'):
            original.update(voltage=values(ns,'V')[0],transport_disabled=ns.disabletransportsolver())
            for mesh in ('FM','Au','Au_1'):
                ns.saveovf2(mesh,'Jc','bin8',str(backup/('before_J_'+mesh+'.ovf')));original['currents'].append(mesh)
        atomic_json(backup/'before_job.json',original);captured=True
        protocol=PulseProtocol(**manifest['protocol'])
        recorder=SpatialRecorder(folder,protocol,manifest['config']['dt_fs']*1e-15,
            manifest['spatial']['offsets_ns'],manifest['spatial']['regions'],read_ovf,
            save_maps=manifest['spatial'].get('save_mz_maps',True))
        update(True)
        def sample(row):
            recorder.sample(row)
            update(last_time_ns=row['time_s']*1e9,spatial_rows=recorder.count,R_ohm=row['R_ohm'])
        summary=run_phase(ns,folder/'train',folder/'input_equilibrium.bsm',protocol,manifest['config'],
            expected_initial_digest=manifest['expected_initial_magnetization_sha256'],on_sample=sample)
        recorder.close(complete=True)
        update(True,state='simulation_complete',last_time_ns=summary['duration_ns'],spatial_rows=recorder.count)
        atomic_json(folder/'acquisition_complete.json',dict(completed=True,spatial_rows=recorder.count,
            spatial_csv_sha256=digest(folder/'spatial_mz.csv'),elapsed_seconds=time.perf_counter()-start))
    except BaseException:
        from experimento_tren_micromagnum import StopRequested
        error=sys.exc_info()[1]
        update(True,state='stopped' if isinstance(error,StopRequested) else 'failed',error=traceback.format_exc())
        raise
    finally:
        if recorder is not None:recorder.close()
        try:
            if captured:
                ns.loadsim(str(backup/'before_job.bsm'))
                if original['currents']:
                    ns.setpotential(original['voltage'])
                    for mesh in original['currents']:ns.loadovf2curr(mesh,str(backup/('before_J_'+mesh+'.ovf')))
                    ns.disabletransportsolver(int(original['transport_disabled']))
                ns.cuda(int(original['cuda']))
                after=dict(focus=ns.meshfocus(),time_s=float(values(ns,'time')[0]),cuda=ns.cuda(),running=ns.isrunning())
                restored=(after['focus']==original['focus'] and after['cuda']==original['cuda'] and not after['running'] and
                          abs(after['time_s']-original['time_s'])<=max(1e-15,abs(original['time_s'])*1e-5))
                atomic_json(backup/'restoration_check.json',dict(passed=restored,before=original,after=after))
                if not restored:raise RuntimeError('Pre-job session restoration failed')
                update(True,restored_prejob_state=True)
        except BaseException:
            update(True,state='failed',restoration_error=traceback.format_exc());raise


def analysis_python(preferred):
    executable=str(preferred) if preferred and Path(preferred).is_file() else sys.executable
    subprocess.run([executable,'-c','import numpy,scipy,sklearn,matplotlib,joblib'],check=True)
    return executable


def analyze(folder,python,script):
    path=Path(folder)/'job_status.json'
    state=json.loads(path.read_text()) if path.exists() else {}
    state.update(analysis_state='running');atomic_json(path,state)
    try:
        subprocess.run([python,str(script),'--run-dir',str(folder)],check=True)
    except BaseException:
        state.update(analysis_state='failed',analysis_error=traceback.format_exc());atomic_json(path,state);raise
    state.update(state='complete',analysis_state='complete');atomic_json(path,state)


def main(defaults,driver,project):
    parser=argparse.ArgumentParser(description='Figure 6: acquire 400 ns regional mz, then train/plot offline')
    parser.add_argument('mode',nargs='?',choices=('run','plan','analyze'),default='run')
    parser.add_argument('--base-run',type=Path,default=defaults['base_run'])
    parser.add_argument('--output-dir',type=Path,default=defaults['output_root'])
    parser.add_argument('--analysis-python',type=Path,default=defaults['analysis_python'])
    parser.add_argument('--run-dir',type=Path)
    parser.add_argument('--skip-analysis',action='store_true')
    args=parser.parse_args();driver=Path(driver).resolve()
    if args.mode=='analyze':
        if args.run_dir is None:parser.error('analyze needs --run-dir <saved Figure 6 run>')
        analyze(args.run_dir.resolve(),analysis_python(args.analysis_python),driver.parent/'analizar_lectura_espacial.py');return
    if args.run_dir is not None:parser.error('--run-dir applies only to analyze')
    settings=dict(defaults,base_run=args.base_run)
    manifest=prepare(settings,project)
    if args.mode=='plan':
        print(json.dumps(dict(output_root=str(args.output_dir.resolve()),**manifest),indent=2));return
    python=analysis_python(args.analysis_python) if not args.skip_analysis else None
    if manifest['spatial']['save_mz_maps']:
        existing=args.output_dir.resolve()
        while not existing.exists():existing=existing.parent
        required=int(manifest['spatial']['mz_map_raw_bytes_estimate']*1.15)+512*1024**2
        if shutil.disk_usage(existing).free<required:
            raise RuntimeError('Insufficient free space for sampled mz maps and simulation outputs')
    ns=connect()
    if ns.isrunning():raise RuntimeError('BORIS is running; no simulation was interrupted')
    folder=args.output_dir.resolve()/('Fig6_micromagnum_'+stamp());folder.mkdir(parents=True)
    shutil.copy2(args.base_run/'input_equilibrium.bsm',folder/'input_equilibrium.bsm')
    shutil.copy2(args.base_run/'pulse_sequence.csv',folder/'pulse_sequence.csv')
    if digest(folder/'input_equilibrium.bsm')!=manifest['source_sha256']:raise RuntimeError('Frozen source copy differs')
    snapshot=folder/'source_snapshot';snapshot.mkdir()
    files=[driver.parent/n for n in CODE_FILES]+[Path(project)/n for n in REUSED_FILES]
    for file in files:shutil.copy2(file,snapshot/file.name)
    manifest.update(code_sha256={p.name:digest(p) for p in files},created_UTC=datetime.now(timezone.utc).isoformat())
    atomic_json(folder/'experiment.json',manifest)
    with (folder/'regions.csv').open('w',newline='',encoding='utf-8') as stream:
        writer=csv.DictWriter(stream,fieldnames=list(manifest['spatial']['regions'][0]));writer.writeheader();writer.writerows(manifest['spatial']['regions'])
    print('Run folder: '+str(folder),flush=True)
    acquire(ns,folder,manifest)
    if not args.skip_analysis:analyze(folder,python,driver.parent/'analizar_lectura_espacial.py')
    print('Completed: '+str(folder),flush=True)
