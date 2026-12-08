"""Compara 1 GHz con 5 GHz usando la misma textura con DMI gaussiana de desviación estándar 0.9 mJ/m².

A 1 GHz se aplica un seno de 0 a 1 ns y un cuadrado bipolar de 2 a 3 ns, con 1 ns de reposo después de cada pulso. Los modos plan y plot se ejecutan sin BORIS."""
from pathlib import Path
import os
for _key in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS'):os.environ[_key]='1'
import sys,argparse,json,time,shutil,traceback
import numpy as np
HERE=Path(__file__).resolve().parent
PROJECT=HERE
sys.path.append(str(PROJECT))
import simular_pulsos_contactos_circulares as pulse_job
import run_gaussian_dmi_sigma_sweep as sweep
from contact_transport import CircularContactTransport
from dmi_pinning_analysis import texture_features,compare_features
from boris_transport import connect,values
from transport_solver import read_ovf

BASELINE=Path(os.environ.get('GAUSSIAN_BASELINE', PROJECT/'data/gaussian_baseline'))
OUTPUT_ROOT=PROJECT/'Gaussian_0p9_1GHz_results'
FREQUENCY_GHZ=1.0
SNAPSHOTS_NS=(0.,1.,2.,3.,4.)
atomic_json=pulse_job.atomic_json
sha=pulse_job.sha
protocol=pulse_job.protocol
DEPENDENCIES=('run_gaussian_dmi_sigma_sweep.py','dmi_pinning_analysis.py',
    'simular_pulsos_contactos_circulares.py','contact_transport.py',
    'simular_pulsos_aislados.py','micromagnum_transport_solver.py',
    'boris_transport.py','transport_solver.py','gaussian_dmi.py')


def settings():
    config=pulse_job.settings();config['frequency_ghz']=FREQUENCY_GHZ
    return config


def plan():
    config=settings();dt,edges,drive,rest=protocol.schedule(config)
    old=json.loads((BASELINE/'pulse/summary.json').read_text())
    return dict(config=config,D0_J_per_m2=-.003,sigma_D_mJ_per_m2=.9,
        source=str(BASELINE/'prepared.bsm'),source_sha256=sha(BASELINE/'prepared.bsm'),
        baseline_case=str(BASELINE),initial_magnetization_sha256=old['initial_magnetization_sha256'],
        expected_R0_ohm=old['R0_ohm'],magnetic_grid_nm=[1.,1.,1.],electrical_grid_nm=[.5,.5,.5],
        Au_radius_nm=1.,magnetic_steps=edges[-1],pulse_samples_expected=501,
        zero_control_ns=4.,**protocol.protocol_times(config),
        scope='Same prepared M, DMI and geometry as the completed 5 GHz case; only pulse frequency changes; each ringdown stays 1 ns')


class FrequencyRecorder(sweep.Recorder):
    def observe(self,t,m,path):
        features=texture_features(m)
        self.stream.write(json.dumps(dict(time_ns=t,**features))+'\n');self.stream.flush()
        for target in SNAPSHOTS_NS:
            if abs(t-target)<1e-8:
                self.snapshots[target]=features
                shutil.copy2(path,self.folder/sweep.snapshot_name(target))
        return features


def verify_D(ns,folder,name):
    ns.saveovf2param('FM','bin8','D',str(folder/(name+'.ovf')))
    expected,_=read_ovf(folder/'input_D_scaling.ovf');actual,_=read_ovf(folder/(name+'.ovf'))
    base=float(ns.setparam('FM','D'))
    passed=actual.shape==expected.shape and np.allclose(actual,expected,rtol=1e-12,atol=1e-14) and np.isclose(base,-.003,rtol=1e-12,atol=0)
    physical=base*actual*1000
    atomic_json(folder/(name+'.json'),dict(passed=bool(passed),D0_J_per_m2=base,
        spatial_mean_D_mJ_per_m2=float(physical.mean()),spatial_std_D_mJ_per_m2=float(physical.std())))
    if not passed:raise RuntimeError('DMI map/base differs from the 5 GHz comparison case')


def load_prepared(ns,folder,manifest,geometry):
    ns.loadsim(str(folder/'input_prepared.bsm'));ns.savedataflag(0);ns.dataprecision(14);ns.cuda(1)
    for mesh in ('FM','Au','Au_1'):
        if not np.allclose(ns.ecellsize(mesh),geometry['steps'],rtol=1e-12,atol=0):raise RuntimeError('Electrical grid changed')
    if not np.allclose(ns.cellsize('FM'),[1e-9]*3,rtol=1e-12,atol=0):raise RuntimeError('Magnetic grid changed')
    sweep.zero_current(ns,folder,geometry)
    path=folder/'loaded_M.ovf';ns.saveovf2('FM','M','bin8',str(path))
    if pulse_job.magnetic_digest(read_ovf(path)[0])!=manifest['initial_magnetization_sha256']:
        raise RuntimeError('Starting M differs from the 5 GHz case')


def run_pulse(ns,folder,config,solver):
    recorder=FrequencyRecorder(folder/'pulse_snapshots')
    try:summary=pulse_job.run_pulses(sweep.ObservedClient(ns,recorder),folder/'pulse',config,solver)
    finally:recorder.close()
    if set(recorder.snapshots)!=set(SNAPSHOTS_NS):raise RuntimeError('Missing frequency-test snapshots')
    return summary,recorder.snapshots


def response_metrics(table,first_rest_end,final_time):
    response=table['R_ohm']/table['R_ohm'][0]-1
    a=int(np.argmin(abs(table['time_s']*1e9-first_rest_end)))
    b=int(np.argmin(abs(table['time_s']*1e9-final_time)))
    return dict(R0_ohm=float(table['R_ohm'][0]),peak_positive_percent=float(response.max()*100),
        peak_negative_percent=float(response.min()*100),peak_absolute_percent=float(abs(response).max()*100),
        peak_to_peak_percent=float(np.ptp(response)*100),
        sine_ringdown_end_percent=float(response[a]*100),square_ringdown_end_percent=float(response[b]*100))


def analyze(folder):
    manifest=json.loads((folder/'experiment.json').read_text());baseline=Path(manifest['baseline_case'])
    new=protocol.read_table(folder/'pulse/coupled.csv');old=protocol.read_table(baseline/'pulse/coupled.csv')
    initial=texture_features(read_ovf(folder/'pulse/initial_M.ovf')[0]);rings={}
    for t in (2.,4.):
        control=texture_features(read_ovf(folder/'zero_control'/sweep.snapshot_name(t))[0])
        driven=texture_features(read_ovf(folder/'pulse_snapshots'/sweep.snapshot_name(t))[0])
        rings[str(t)]=dict(driven_vs_control=compare_features(control,driven),
            driven_vs_initial=compare_features(initial,driven),control_vs_initial=compare_features(initial,control))
    features=[json.loads(line) for line in (folder/'pulse_snapshots/texture_features.jsonl').read_text().splitlines()]
    a=response_metrics(old,1.2,2.4);b=response_metrics(new,2.,4.)
    report=dict(response_5GHz=a,response_1GHz=b,
        peak_amplitude_ratio_1GHz_over_5GHz=b['peak_absolute_percent']/a['peak_absolute_percent'] if a['peak_absolute_percent']>1e-15 else None,
        ringdowns_1GHz=rings,max_abs_Q_change_1GHz=max(abs(f['Q']-initial['Q']) for f in features),
        baseline_pinning=json.loads((baseline/'case_summary.json').read_text()).get('score_max_excess_shift_nm'),
        initial_Q=initial['Q'],initial_selected_cores=initial['core_count'])
    atomic_json(folder/'comparison_metrics.json',report)
    plot_results(folder,old,new,report)
    return report


def plot_results(folder,old,new,report):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    traces=[(5.,old),(1.,new)]
    common=max(float(abs(d['R_ohm']/d['R_ohm'][0]-1).max()) for _,d in traces)*1.12
    common=max(common,1e-6)
    def draw(ax,f,data,limit):
        config=dict(frequency_ghz=f,ringdown_ns=1.);times=protocol.protocol_times(config)
        edges=np.array(list(times.values()));dense=np.unique(np.r_[np.linspace(0,times['duration_ns'],2401),edges,edges-1e-8]);dense=dense[dense>=0]
        v=[protocol.waveform(x*1e-9,.086,f,1.)*1000 for x in dense]
        other=ax.twinx();a,=ax.plot(data['time_s']*1e9,data['R_ohm']/data['R_ohm'][0]-1,color='#d62728',lw=1.3,label='Resistencia simulada')
        b,=other.plot(dense,v,color='#1456b8',ls='--',lw=1.15,alpha=.85,label='Voltaje aplicado')
        ax.set(xlabel='Tiempo (ns)',ylabel=r'Resistencia $R/R_0-1$',xlim=(0,times['duration_ns']),ylim=(-limit,limit))
        other.set(ylabel='Voltaje (mV)',ylim=(-103.2,103.2));other.tick_params(axis='y',labelcolor='#1456b8');other.yaxis.label.set_color('#1456b8')
        ax.axhline(0,color='gray',lw=.5);ax.grid(alpha=.15);ax.legend(handles=[a,b],loc='upper right',fontsize=8)
        ax.set_title(f'{f:g} GHz · 86 mV · relajaciones de 1 ns')
    fig,axes=plt.subplots(2,1,figsize=(12,9),layout='constrained')
    for ax,(f,d) in zip(axes,traces):draw(ax,f,d,common)
    fig.suptitle(r'Comparación de frecuencias: $D_0=-3$ mJ/m$^2$ · $\sigma_D=0.9$ mJ/m$^2$'+'\nMisma textura inicial y mismos contactos; escala vertical compartida')
    for ext in ('png','svg'):fig.savefig(folder/('comparison_1GHz_5GHz_es.'+ext),dpi=190)
    plt.close(fig)
    fig,ax=plt.subplots(figsize=(11,5),layout='constrained')
    draw(ax,1.,new,max(float(abs(new['R_ohm']/new['R_ohm'][0]-1).max())*1.12,1e-6))
    ax.set_title(r'Respuesta a 1 GHz: $D_0=-3$ mJ/m$^2$ · $\sigma_D=0.9$ mJ/m$^2$'+'\n86 mV · AMR 200 % · relajaciones de 1 ns · Au circular de radio 1 nm')
    for ext in ('png','svg'):fig.savefig(folder/('response_1GHz_es.'+ext),dpi=200)
    plt.close(fig)


def execute(ns,folder,manifest):
    if ns.isrunning():raise RuntimeError('BORIS is busy; nothing was interrupted')
    backup=folder/'live_backup';backup.mkdir();captured=False;start=time.perf_counter()
    state=dict(state='running',pid=os.getpid())
    def status(phase,**extra):
        state.update(phase=phase,elapsed_seconds=time.perf_counter()-start,**extra)
        atomic_json(folder/'job_status.json',state);print(json.dumps(state),flush=True)
    try:
        ns.savesim(str(backup/'before_job.bsm'))
        original=dict(focus=ns.meshfocus(),time_s=float(values(ns,'time')[0]),cuda=ns.cuda(),currents=[])
        if original['focus'] in ('FM','Au','Au_1'):
            original.update(voltage=values(ns,'V')[0],disabled=ns.disabletransportsolver())
            for mesh in ('FM','Au','Au_1'):
                ns.saveovf2(mesh,'Jc','bin8',str(backup/('before_J_'+mesh+'.ovf')));original['currents'].append(mesh)
        atomic_json(backup/'before_job.json',original);captured=True;ns.timeout_ms=3600000
        status('checking_prepared_state')
        solver=CircularContactTransport(amr=200.,cross_normalization='upstream',linear_tolerance=1e-12,preconditioning='reference_lu')
        load_prepared(ns,folder,manifest,solver.geometry);verify_D(ns,folder,'D_before_control')
        pulse_job.verify_native_contacts(ns,folder,solver)
        status('zero_current_control_4ns');sweep.zero_evolve(ns,folder/'zero_control',[1.,2.,3.,4.])
        load_prepared(ns,folder,manifest,solver.geometry);verify_D(ns,folder,'D_before_pulses')
        status('pulse_1GHz_4ns');summary,_=run_pulse(ns,folder,manifest['config'],solver)
        if summary['initial_magnetization_sha256']!=manifest['initial_magnetization_sha256']:raise RuntimeError('Initial texture mismatch')
        verify_D(ns,folder,'D_after_pulses');status('analysis');report=analyze(folder)
        status('complete',state='complete',pulse_runtime_seconds=summary['elapsed_seconds'],metrics=report)
    except BaseException:
        status(state.get('phase','failed'),state='failed',error=traceback.format_exc());raise
    finally:
        try:
            if captured:
                if ns.isrunning():ns.stop()
                ns.loadsim(str(backup/'before_job.bsm'))
                if original['currents']:
                    ns.setpotential(original['voltage'])
                    for mesh in original['currents']:ns.loadovf2curr(mesh,str(backup/('before_J_'+mesh+'.ovf')))
                    ns.disabletransportsolver(int(original['disabled']))
                ns.cuda(int(original['cuda']))
                after=dict(focus=ns.meshfocus(),time_s=float(values(ns,'time')[0]),cuda=ns.cuda(),running=ns.isrunning())
                passed=after['focus']==original['focus'] and after['cuda']==original['cuda'] and not after['running'] and abs(after['time_s']-original['time_s'])<=max(1e-15,abs(original['time_s'])*1e-5)
                atomic_json(backup/'restoration_check.json',dict(passed=passed,before=original,after=after))
                if not passed:raise RuntimeError('Original session restoration failed')
                state['restored_prejob_state']=True;atomic_json(folder/'job_status.json',state)
        except BaseException:
            state.update(state='failed',restoration_error=traceback.format_exc());atomic_json(folder/'job_status.json',state);raise


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode',nargs='?',choices=('run','plan','plot'),default='run')
    parser.add_argument('--run-dir',type=Path);parser.add_argument('--output-dir',type=Path,default=OUTPUT_ROOT)
    args=parser.parse_args()
    if args.mode=='plot':
        if args.run_dir is None:parser.error('plot requires --run-dir')
        print(json.dumps(analyze(args.run_dir),indent=2));return
    manifest=plan()
    if args.mode=='plan':print(json.dumps(manifest,indent=2));return
    ns=connect()
    if ns.isrunning():raise RuntimeError('BORIS is busy; nothing was interrupted')
    folder=args.output_dir.resolve()/('Gaussian0p9_1GHz_'+protocol.stamp());folder.mkdir(parents=True)
    snapshot=folder/'source_snapshot';snapshot.mkdir()
    files=[Path(__file__)]+[PROJECT/name for name in DEPENDENCIES]
    for file in files:shutil.copy2(file,snapshot/file.name)
    manifest['code_sha256']={p.name:sha(p) for p in files};atomic_json(folder/'experiment.json',manifest)
    shutil.copy2(BASELINE/'prepared.bsm',folder/'input_prepared.bsm')
    shutil.copy2(BASELINE/'D_scaling.ovf',folder/'input_D_scaling.ovf')
    print('Run folder: '+str(folder),flush=True);execute(ns,folder,manifest)


if __name__=='__main__':main()
