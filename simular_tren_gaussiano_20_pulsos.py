"""Simula 20 pulsos aleatorios a 5 GHz en una textura con DMI gaussiana de desviación estándar 0.9 mJ/m².

El tren y las dos referencias aisladas parten independientemente de la misma textura. Los modos plan y plot no se conectan a BORIS."""
from pathlib import Path
import os
for _key in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS'):os.environ[_key]='1'
import sys,argparse,json,csv,time,shutil,traceback
import numpy as np
HERE=Path(__file__).resolve().parent
PROJECT=HERE
sys.path.append(str(PROJECT))
import run_gaussian_0p9_1GHz as frozen
import run_gaussian_dmi_sigma_sweep as sweep
from protocolo_tren_pulsos import PulseProtocol,random_sequence
from circular_pulse_train import run_phase,scheduled_samples
from dmi_pinning_analysis import texture_features,compare_features
from boris_transport import connect,values

PULSE_COUNT=20
FREQUENCY_GHZ=5.
VOLTAGE_MV=86.
RANDOM_SEED=20261027
BASELINE=frozen.BASELINE
ZERO_CONTROL=PROJECT/'Gaussian_0p9_1GHz_results/Gaussian0p9_1GHz_20261201_223204_363034200Z/zero_control'
OUTPUT_ROOT=PROJECT/'Figure3e_gaussian_20pulses_results'
atomic_json=frozen.atomic_json;sha=frozen.sha;read_ovf=frozen.read_ovf;table=frozen.protocol.read_table;stamp=frozen.protocol.stamp
DEPENDENCIES=('run_gaussian_0p9_1GHz.py',*frozen.DEPENDENCIES,'protocolo_tren_pulsos.py','experimento_tren_micromagnum.py')


def settings():
    return dict(amr=200.,dt_fs=50.,update_ps=5.,rest_update_ps=5.,linear_tol=1e-12,
                cross_normalization='upstream',cuda=1,checkpoint_ps=1000.)


def protocols(sequence):
    return [('train',PulseProtocol(sequence,FREQUENCY_GHZ,VOLTAGE_MV/1000,0.,0.)),
            ('isolated_sine',PulseProtocol('S',FREQUENCY_GHZ,VOLTAGE_MV/1000,0.,len(sequence)-1)),
            ('isolated_square',PulseProtocol('Q',FREQUENCY_GHZ,VOLTAGE_MV/1000,0.,len(sequence)-1))]


def plan():
    if PULSE_COUNT<1 or int(PULSE_COUNT)!=PULSE_COUNT:raise ValueError('Positive integer pulse count required')
    duration=PULSE_COUNT/FREQUENCY_GHZ
    sequence=random_sequence(duration,FREQUENCY_GHZ,RANDOM_SEED);config=settings()
    baseline=json.loads((BASELINE/'pulse/summary.json').read_text())
    phases=[dict(name=n,protocol=vars(p),samples=scheduled_samples(p,config)) for n,p in protocols(sequence)]
    return dict(config=config,protocol=phases[0]['protocol'],phases=phases,pulse_count=PULSE_COUNT,
        sequence=sequence,seed=RANDOM_SEED,frequency_ghz=FREQUENCY_GHZ,voltage_mV=VOLTAGE_MV,duration_ns=duration,
        D0_J_per_m2=-.003,sigma_D_mJ_per_m2=.9,Au_radius_nm=1.,
        source=str(BASELINE/'prepared.bsm'),source_sha256=sha(BASELINE/'prepared.bsm'),
        initial_magnetization_sha256=baseline['initial_magnetization_sha256'],expected_R0_ohm=baseline['R0_ohm'],
        reused_zero_control=str(ZERO_CONTROL),
        reconstruction='Sum measured isolated delta-R kernels on the identical 5 ps grid; no fitting, interpolation or tail truncation',
        total_simulated_ns=3*duration,scope='20 contiguous random pulses only; two independent isolated controls measure the linear reconstruction')


class Recorder:
    def __init__(self,folder,protocol,train=False):
        self.folder=folder;self.folder.mkdir();self.protocol=protocol;self.train=train
        self.stream=(folder/'texture_features.jsonl').open('w',encoding='utf-8')
    def __call__(self,row,m,path):
        t=row['time_s'];features=texture_features(m)
        self.stream.write(json.dumps(dict(time_ns=t*1e9,**features))+'\n');self.stream.flush()
        if self.train:
            save=abs(t/self.protocol.period_s-round(t/self.protocol.period_s))<1e-8
        else:
            targets=[0.,self.protocol.period_s,1e-9,2e-9,3e-9,self.protocol.duration_s]
            save=any(abs(t-x)<1e-18 for x in targets)
        if save:shutil.copy2(path,self.folder/f'M_{int(round(t*1e12)):05d}ps.ovf')
    def close(self):self.stream.close()


def linear_reconstruction(train,references,protocol):
    """Suma las respuestas aisladas desplazadas por índices en la misma malla temporal."""
    t=train['time_s'];dt=float(np.median(np.diff(t)))
    if not np.allclose(np.diff(t),dt,rtol=1e-10,atol=1e-22):raise RuntimeError('Train sampling is not uniform')
    period_samples=int(round(protocol.period_s/dt))
    if not np.isclose(period_samples*dt,protocol.period_s,rtol=1e-10,atol=1e-22):raise RuntimeError('Pulse period does not align with sample grid')
    r0=train['R_ohm'][0];kernels={}
    for code,ref in references.items():
        if len(ref['time_s'])<len(t) or not np.allclose(ref['time_s'][:len(t)],t,rtol=1e-10,atol=1e-22):
            raise RuntimeError('Isolated kernel does not cover the train on the same sampling grid')
        if not np.isclose(ref['R_ohm'][0],r0,rtol=1e-10,atol=1e-8):raise RuntimeError('Isolated initial resistance differs')
        kernels[code]=(ref['R_ohm']-ref['R_ohm'][0])/r0
    result=np.zeros(len(t))
    for index,code in enumerate(protocol.sequence):
        start=index*period_samples;result[start:]+=kernels[code][:len(t)-start]
    return result


def plot_results(folder):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    manifest=json.loads((folder/'experiment.json').read_text());protocol=PulseProtocol(**manifest['protocol'])
    train=table(folder/'train/coupled.csv');r0=train['R_ohm'][0];response=train['R_ohm']/r0-1;linear=None
    refs={}
    for code,name in [('S','isolated_sine'),('Q','isolated_square')]:
        if (folder/name/'summary.json').exists():refs[code]=table(folder/name/'coupled.csv')
    if len(refs)==2:linear=linear_reconstruction(train,refs,protocol)
    metrics=dict(pulse_count=len(protocol.sequence),sequence=protocol.sequence,R0_ohm=float(r0),
        duration_ns=float(train['time_s'][-1]*1e9),samples=len(response),linear_reconstruction_available=linear is not None,
        max_abs_response_percent=float(abs(response).max()*100))
    if linear is not None:
        error=response-linear;den=float(np.sqrt(np.mean(response**2)))
        metrics.update(RMS_physical_minus_linear=float(np.sqrt(np.mean(error**2))),
            relative_RMS_error=float(np.sqrt(np.mean(error**2))/den) if den>0 else None,
            max_abs_physical_minus_linear=float(abs(error).max()),
            correlation=float(np.corrcoef(response,linear)[0,1]) if response.std()>0 and linear.std()>0 else None,
            isolated_sine_final_response=float((refs['S']['R_ohm'][-1]-refs['S']['R_ohm'][0])/r0),
            isolated_square_final_response=float((refs['Q']['R_ohm'][-1]-refs['Q']['R_ohm'][0])/r0))
        with (folder/'linear_reconstruction.csv').open('w',newline='',encoding='utf-8') as stream:
            writer=csv.writer(stream);writer.writerow(['time_ns','simulated_R_over_R0_minus_1','linear_R_over_R0_minus_1','voltage_mV'])
            writer.writerows(zip(train['time_s']*1e9,response,linear,train['V_V']*1000))
    fig,ax=plt.subplots(figsize=(14,5),layout='constrained');other=ax.twinx();handles=[]
    a,=ax.plot(train['time_s']*1e9,response,color='#d62728',lw=1.3,label='Resistencia simulada');handles.append(a)
    if linear is not None:
        a,=ax.plot(train['time_s']*1e9,linear,color='#b7ad00',lw=1.1,alpha=.75,label='Reconstrucción lineal');handles.append(a)
    edges=np.array(protocol.boundaries());dense=np.unique(np.r_[np.linspace(0,protocol.duration_s,6001),edges,edges-protocol.period_s*1e-8]);dense=dense[dense>=0]
    a,=other.plot(dense*1e9,[protocol.voltage(t)*1000 for t in dense],color='#1456b8',ls='--',lw=1.15,alpha=.85,label='Voltaje aplicado');handles.append(a)
    limit=max(float(abs(response).max()),float(abs(linear).max()) if linear is not None else 0.,1e-6)*1.12
    ax.set(xlabel='Tiempo (ns)',ylabel=r'Resistencia $R/R_0-1$',xlim=(0,protocol.duration_s*1e9),ylim=(-limit,limit))
    other.set(ylabel='Voltaje (mV)',ylim=(-1.2*protocol.amplitude*1000,1.2*protocol.amplitude*1000));other.tick_params(axis='y',labelcolor='#1456b8');other.yaxis.label.set_color('#1456b8')
    ax.axhline(0,color='gray',lw=.5);ax.grid(alpha=.15);ax.legend(handles=handles,loc='upper right',fontsize=9)
    ax.set_title(f'Primeros {len(protocol.sequence)} pulsos aleatorios · {protocol.frequency_ghz:g} GHz · {protocol.amplitude*1000:g} mV\n'+r'$D_0=-3$ mJ/m$^2$ · $\sigma_D=0.9$ mJ/m$^2$ · AMR 200 % · Au circular de radio 1 nm')
    name='tren_gaussiano' if linear is not None else 'tren_gaussiano_parcial'
    for ext in ('png','svg'):fig.savefig(folder/(name+'.'+ext),dpi=200)
    plt.close(fig);atomic_json(folder/'metricas_tren_gaussiano.json',metrics);return metrics


def analyze_texture(folder,manifest):
    initial=texture_features(read_ovf(folder/'train/initial_M.ovf')[0]);final=texture_features(read_ovf(folder/'train/final_M.ovf')[0])
    features=[json.loads(line) for line in (folder/'train/snapshots/texture_features.jsonl').read_text().splitlines()]
    report=dict(initial=initial,final=final,train_vs_initial=compare_features(initial,final),
        max_abs_Q_change_during_train=max(abs(f['Q']-initial['Q']) for f in features))
    control=Path(manifest['reused_zero_control'])/'M_04000ps.ovf'
    if control.exists():
        control_initial=read_ovf(control.parent/'M_00000ps.ovf')[0]
        if not np.array_equal(control_initial,read_ovf(folder/'train/initial_M.ovf')[0]):raise RuntimeError('Reused zero control has a different initial M')
        report['train_vs_zero_control']=compare_features(texture_features(read_ovf(control)[0]),final)
    atomic_json(folder/'texture_comparison.json',report)


def execute(ns,folder,manifest):
    if ns.isrunning():raise RuntimeError('BORIS is busy; nothing was interrupted')
    backup=folder/('session_'+stamp());backup.mkdir();captured=False;start=time.perf_counter();state=dict(state='running',pid=os.getpid())
    def status(phase,**extra):
        state.update(phase=phase,elapsed_seconds=time.perf_counter()-start,**extra);atomic_json(folder/'job_status.json',state)
        print('PHASE '+phase,flush=True)
    try:
        ns.savesim(str(backup/'before_job.bsm'))
        original=dict(focus=ns.meshfocus(),time_s=float(values(ns,'time')[0]),cuda=ns.cuda(),currents=[])
        if original['focus'] in ('FM','Au','Au_1'):
            original.update(voltage=values(ns,'V')[0],disabled=ns.disabletransportsolver())
            for mesh in ('FM','Au','Au_1'):
                ns.saveovf2(mesh,'Jc','bin8',str(backup/('before_J_'+mesh+'.ovf')));original['currents'].append(mesh)
        atomic_json(backup/'before_job.json',original);captured=True;ns.timeout_ms=3600000
        for phase in manifest['phases']:
            name=phase['name'];path=folder/name
            if (path/'summary.json').exists() and json.loads((path/'summary.json').read_text()).get('completed'):
                continue
            if path.exists():
                preserved=folder/('_incomplete_'+name+'_'+stamp())
                if path.resolve().parent!=folder.resolve() or preserved.resolve().parent!=folder.resolve():raise RuntimeError('Unsafe incomplete-phase move')
                path.rename(preserved)
            status(name);protocol=PulseProtocol(**phase['protocol']);recorder=None
            def loaded(client,phase_folder,solver):
                sweep.zero_current(client,folder,solver.geometry)
                frozen.verify_D(client,folder,'D_before_'+name)
                frozen.pulse_job.verify_native_contacts(client,phase_folder,solver)
            def sample(row,m,mpath):recorder(row,m,mpath)
            # The callback is first invoked only after run_phase has created path.
            def after_load(client,phase_folder,solver):
                nonlocal recorder
                loaded(client,phase_folder,solver);recorder=Recorder(phase_folder/'snapshots',protocol,name=='train')
            try:
                summary=run_phase(ns,path,folder/'input_prepared.bsm',protocol,manifest['config'],
                    expected_initial_digest=manifest['initial_magnetization_sha256'],after_load=after_load,on_sample=sample)
            finally:
                if recorder is not None:recorder.close()
            frozen.verify_D(ns,folder,'D_after_'+name)
            atomic_json(path/'protocol.json',phase)
            print(f'DONE {name}: {summary["samples"]} samples, {summary["elapsed_seconds"]/60:.1f} min',flush=True)
            plot_results(folder)
        status('analysis');metrics=plot_results(folder);analyze_texture(folder,manifest)
        status('complete',state='complete',metrics=metrics)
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
                if not passed:raise RuntimeError('BORIS session restoration failed')
                state['restored_prejob_state']=True;atomic_json(folder/'job_status.json',state)
        except BaseException:
            state.update(state='failed',restoration_error=traceback.format_exc());atomic_json(folder/'job_status.json',state);raise


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('mode',nargs='?',choices=('run','plan','plot','resume'),default='run')
    parser.add_argument('--run-dir',type=Path);parser.add_argument('--output-dir',type=Path,default=OUTPUT_ROOT);args=parser.parse_args()
    if args.mode=='plot':
        if args.run_dir is None:parser.error('plot needs --run-dir')
        print(json.dumps(plot_results(args.run_dir),indent=2));return
    manifest=plan()
    if args.mode=='plan':print(json.dumps(manifest,indent=2));return
    files=[Path(__file__),HERE/'circular_pulse_train.py']+[PROJECT/n for n in dict.fromkeys(DEPENDENCIES)]
    hashes={p.name:sha(p) for p in files}
    if args.mode=='resume':
        if args.run_dir is None:parser.error('resume needs --run-dir')
        folder=args.run_dir.resolve();manifest=json.loads((folder/'experiment.json').read_text())
        if manifest['code_sha256']!=hashes or manifest['source_sha256']!=sha(folder/'input_prepared.bsm'):raise RuntimeError('Resume source/code changed')
    else:
        folder=args.output_dir.resolve()/('Fig3e_20pulses_'+stamp());folder.mkdir(parents=True)
        snapshot=folder/'source_snapshot';snapshot.mkdir()
        for p in files:shutil.copy2(p,snapshot/p.name)
        manifest['code_sha256']=hashes;atomic_json(folder/'experiment.json',manifest)
        shutil.copy2(BASELINE/'prepared.bsm',folder/'input_prepared.bsm');shutil.copy2(BASELINE/'D_scaling.ovf',folder/'input_D_scaling.ovf')
        (folder/'pulse_sequence.txt').write_text(manifest['sequence']+'\n')
        with (folder/'pulse_table.csv').open('w',newline='',encoding='utf-8') as stream:
            w=csv.writer(stream);w.writerow(['pulse_index','type','start_ns','end_ns'])
            w.writerows((i,c,i/FREQUENCY_GHZ,(i+1)/FREQUENCY_GHZ) for i,c in enumerate(manifest['sequence']))
    ns=connect()
    if ns.isrunning():raise RuntimeError('BORIS is busy; nothing was interrupted')
    print('Run folder: '+str(folder),flush=True);execute(ns,folder,manifest)


if __name__=='__main__':main()
