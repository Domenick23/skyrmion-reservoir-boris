"""Compara el anclaje a distintos valores de desviación estándar de DMI, con media fija.

Cada caso tiene un control sin excitación y una prueba a 5 GHz. Para simular, abre BORIS y déjalo en reposo."""
from pathlib import Path
import os
for _key in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS'):
    os.environ[_key]='1'
import sys,argparse,json,csv,time,shutil,traceback
import numpy as np
HERE=Path(__file__).resolve().parent
PROJECT=HERE
sys.path.append(str(PROJECT))
import simular_pulsos_contactos_circulares as pulse_job
from contact_transport import CircularContactTransport,contact_geometry,resize_boris_contacts
from dmi_pinning_analysis import (D0,fixed_pattern,scaling_map,texture_features,
    compare_features,compare_fields,rank_cases)
from boris_transport import connect,values,check_time_advance
from transport_solver import read_ovf,write_ovf

SIGMAS_MJ_PER_M2=[.6,.9,1.2,1.5,1.8]
SOURCE=PROJECT/'equilibrium_400mT.bsm'
OUTPUT_ROOT=PROJECT/'Gaussian_DMI_sigma_sweep_results'
RELAX_TORQUE=1e-7
RELAX_ITERATIONS=2000000
SETTLE_NS=1.
ZERO_CORE_TOLERANCE_NM=.5
Q_CHANGE_TOLERANCE=.5
PREPARATION_Q_RETENTION=(.9,1.1)
SNAPSHOTS_NS=(0.,.2,1.2,1.4,2.4)
DEPENDENCIES=('simular_pulsos_contactos_circulares.py','contact_transport.py',
    'simular_pulsos_aislados.py','micromagnum_transport_solver.py','boris_transport.py',
    'transport_solver.py','gaussian_dmi.py')
atomic_json=pulse_job.atomic_json
sha=pulse_job.sha
protocol=pulse_job.protocol


def case_name(sigma):return 'sigma_'+f'{sigma:.3f}'.replace('.','p')+'_mJm2'
def snapshot_name(t):return f'M_{int(round(t*1000)):05d}ps.ovf'


def build_plan(sigmas):
    pattern=fixed_pattern(SOURCE)
    if not len(sigmas) or len(set(sigmas))!=len(sigmas):raise ValueError('Distinct sigma values required')
    cases=[]
    for s in sigmas:
        _,stats=scaling_map(pattern,s);cases.append(dict(name=case_name(s),**stats))
    config=pulse_job.settings();protocol.schedule(config)
    return dict(D0_J_per_m2=D0,cases=cases,config=config,source=str(SOURCE),source_sha256=sha(SOURCE),
        preparation=dict(torque=RELAX_TORQUE,max_iterations=RELAX_ITERATIONS,zero_settle_ns=SETTLE_NS),
        geometry=dict(contact_radius_nm=1.,contact_shape='circle',transport_cell_nm=[.5,.5,.5],magnetic_cell_nm=[1.,1.,1.]),
        pattern_normalization='One fixed grain pattern, area-weighted mean zero and variance one; physical spatial mean D=-3 mJ/m2 in every case',
        scope='Best tested suppression of core displacement for 5 GHz, 86 mV, 1 ns ringdowns; not an energy barrier or depinning-threshold measurement',
        eligibility=dict(preparation_Q_retention=PREPARATION_Q_RETENTION,maximum_Q_change=Q_CHANGE_TOLERANCE,
                         maximum_zero_current_core_shift_nm=ZERO_CORE_TOLERANCE_NM,
                         matching='Same selected-core count required; negative-mz regions need >=5 cells and |partial Q|>=0.2'),
        pattern_source=pattern['source_info']),pattern


def verify_map(ns,folder,field,name):
    path=folder/(name+'.ovf');ns.saveovf2param('FM','bin8','D',str(path))
    actual,_=read_ovf(path)
    passed=actual.shape==(*field.shape,1) and np.allclose(actual[...,0],field,rtol=1e-12,atol=1e-14)
    base=float(ns.setparam('FM','D'))
    passed=bool(passed and np.isclose(base,D0,rtol=1e-12,atol=0))
    atomic_json(folder/(name+'.json'),dict(passed=passed,base_D_J_per_m2=base))
    if not passed:raise RuntimeError('Base D or imported Gaussian multipliers differ from the plan')


def zero_current(ns,batch,geometry):
    ns.setpotential(0.)
    specs=[('FM',(*geometry['film_shape'],3),(0,0,0))]
    specs += [(a['mesh'],(*a['shape'],3),a['origin']) for a in geometry['contacts']]
    for mesh,shape,origin in specs:
        path=batch/('shared_zero_J_'+mesh+'.ovf')
        if not path.exists():write_ovf(path,np.zeros(shape),geometry['steps'],origin)
        ns.loadovf2curr(mesh,str(path))
    ns.disabletransportsolver(1)
    if max(abs(float(x)) for x in values(ns,'I'))>1e-18:raise RuntimeError('Injected zero current is not zero')


class Recorder:
    """Lee la magnetización guardada sin enviar comandos a BORIS ni alterar el tiempo magnético."""
    def __init__(self,folder):
        self.folder=Path(folder);self.folder.mkdir(exist_ok=True);self.snapshots={}
        self.stream=(self.folder/'texture_features.jsonl').open('w',encoding='utf-8')
    def observe(self,t,m,path):
        features=texture_features(m)
        self.stream.write(json.dumps(dict(time_ns=t,**features))+'\n');self.stream.flush()
        for target in SNAPSHOTS_NS:
            if abs(t-target)<1e-8:
                self.snapshots[target]=features
                shutil.copy2(path,self.folder/snapshot_name(target))
        return features
    def close(self):self.stream.close()


class ObservedClient:
    """Observa las exportaciones de M del controlador con su planificación RK4 original."""
    def __init__(self,ns,recorder):self.ns=ns;self.recorder=recorder;self.step=0;self.block=0;self.dt=50e-15
    def __getattr__(self,name):return getattr(self.ns,name)
    def setdt(self,value):self.dt=value;return self.ns.setdt(value)
    def reset(self):self.step=0;return self.ns.reset()
    def editstagestop(self,stage,mode,value):
        if mode=='iter':self.block=int(value)
        return self.ns.editstagestop(stage,mode,value)
    def Run(self,*args):
        result=self.ns.Run(*args);self.step+=self.block;return result
    def saveovf2(self,mesh,quantity,dtype,path):
        result=self.ns.saveovf2(mesh,quantity,dtype,path)
        if mesh=='FM' and quantity=='M' and Path(path).name=='live_M.ovf':
            self.recorder.observe(self.step*self.dt*1e9,read_ovf(path)[0],path)
        return result


def zero_evolve(ns,folder,targets_ns):
    """Integra con J=0 y paso RK4 de 50 fs, sin resolver de nuevo el transporte."""
    folder.mkdir();dt=50e-15
    ns.setode('LLG-STT','RK4');ns.setdt(dt);ns.setstage(meshname='FM',stagetype='Hxyz')
    ns.editstagevalue(0,[0,0,.4/(4*np.pi*1e-7)]);ns.editdatasave(0,'none');ns.reset()
    ns.disabletransportsolver(1);step=0;actual=float(values(ns,'time')[0]);features={}
    for t in [0.]+list(targets_ns):
        next_step=int(round(t*1e-9/dt));block=next_step-step
        if block:
            ns.editstagestop(0,'iter',block);ns.Run(0)
            now=float(values(ns,'time')[0]);check_time_advance(actual,now,next_step,block,dt)
            step=next_step;actual=now
        path=folder/snapshot_name(t);ns.saveovf2('FM','M','bin8',str(path))
        features[t]=texture_features(read_ovf(path)[0])
        if max(abs(float(x)) for x in values(ns,'I'))>1e-18:raise RuntimeError('Zero-drive control has nonzero current')
    ns.savesim(str(folder/'final.bsm'))
    atomic_json(folder/'features.json',{str(k):v for k,v in features.items()})
    return features


def prepare(ns,batch,folder,field,geometry):
    ns.loadsim(str(batch/'input_equilibrium.bsm'));ns.savedataflag(0);ns.dataprecision(14);ns.cuda(1)
    resize_boris_contacts(ns,geometry);zero_current(ns,batch,geometry)
    for parameter,value in [('A',10e-12),('Ms',956000.),('K1',717e3),('damping',.2),('P',.5),
                             ('beta',.004),('D',D0),('ea1',[0,0,1]),('amr',200.)]:
        ns.setparam('FM',parameter,value)
    ns.setparamvar('FM','D','ovf2',str(folder/'D_scaling.ovf'));verify_map(ns,folder,field,'D_import_check')
    ns.setangle('FM',0,0)
    for i in range(12):
        for j in range(8):
            x=500e-9*(i+1)/13+(1 if j%2==0 else -1)*500e-9/(4*13)
            ns.skyrmionbloch('FM',-1,-1,15e-9,[x,250e-9*(j+1)/9])
    path=folder/'lattice_M.ovf';ns.saveovf2('FM','M','bin8',str(path))
    lattice=texture_features(read_ovf(path)[0])
    ns.setode('LLGStatic','SDesc');ns.setstage(meshname='FM',stagetype='Hxyz')
    ns.editstagevalue(0,[0,0,.4/(4*np.pi*1e-7)]);ns.editdatasave(0,'none')
    ns.editstagestop(0,'mxh_iter',[RELAX_TORQUE,RELAX_ITERATIONS]);ns.reset();start=time.perf_counter();ns.Run(0)
    torque=float(values(ns,'mxh')[0]);passed=np.isfinite(torque) and torque<=RELAX_TORQUE*1.01
    atomic_json(folder/'relaxation.json',dict(passed=bool(passed),mxh=torque,iterations=values(ns,'iter')[0],elapsed_seconds=time.perf_counter()-start))
    if not passed:return lattice,None,'Relaxation did not reach the torque tolerance'
    zero_evolve(ns,folder/'settle',[SETTLE_NS])
    shutil.copy2(folder/'settle'/snapshot_name(SETTLE_NS),folder/'prepared_M.ovf')
    ns.savesim(str(folder/'prepared.bsm'))
    prepared=texture_features(read_ovf(folder/'prepared_M.ovf')[0]);verify_map(ns,folder,field,'D_prepared_check')
    ratio=abs(prepared['Q']/lattice['Q'])
    if not PREPARATION_Q_RETENTION[0]<=ratio<=PREPARATION_Q_RETENTION[1]:
        return lattice,prepared,'Prepared fabric charge differs by more than 10% from the initialized lattice'
    core_ratio=prepared['core_count']/max(lattice['core_count'],1)
    if not PREPARATION_Q_RETENTION[0]<=core_ratio<=PREPARATION_Q_RETENTION[1]:
        return lattice,prepared,'Prepared fabric core count differs by more than 10% from the initialized lattice'
    return lattice,prepared,None


def summarize_case(folder,sigma,lattice,prepared,control,pulse,solver):
    initial,_=read_ovf(folder/'prepared_M.ovf');r0=solver.solve(initial)['R_ohm']
    data=protocol.read_table(folder/'pulse/coupled.csv');reasons=[];rings={}
    for t in (1.2,2.4):
        cmp=compare_features(control[t],pulse[t]);ctrl=compare_features(prepared,control[t]);total=compare_features(prepared,pulse[t])
        if not cmp['same_core_count']:reasons.append(f'Core matching count differs at {t} ns')
        if abs(control[t]['Q']-prepared['Q'])>Q_CHANGE_TOLERANCE:reasons.append(f'Zero-drive Q changed at {t} ns')
        if abs(pulse[t]['Q']-prepared['Q'])>Q_CHANGE_TOLERANCE:reasons.append(f'Pulse Q changed at {t} ns')
        if not ctrl['same_core_count'] or ctrl.get('max_shift_nm',1e9)>ZERO_CORE_TOLERANCE_NM:
            reasons.append(f'Zero-drive texture not settled at {t} ns')
        path=folder/'zero_control'/snapshot_name(t);m_control,_=read_ovf(path)
        r_control=solver.solve(m_control)['R_ohm'];i=int(np.argmin(abs(data['time_s']*1e9-t)))
        m_pulse,_=read_ovf(folder/'pulse/snapshots'/snapshot_name(t))
        rings[str(t)]=dict(driven_vs_zero_control=cmp,zero_control_vs_initial=ctrl,pulse_vs_initial=total,
            unit_M_driven_vs_control_RMS=compare_fields(m_control,m_pulse),
            zero_control_R_change_percent=100*(r_control/r0-1),
            pulse_R_change_percent=100*(data['R_ohm'][i]/r0-1),
            excess_R_change_percent=100*(data['R_ohm'][i]-r_control)/r0)
    report=dict(state='complete',sigma_D_mJ_per_m2=sigma,eligible_for_ranking=not reasons,
        exclusion_reasons=sorted(set(reasons)),R0_ohm=r0,lattice=lattice,prepared=prepared,ringdowns=rings,
        score_max_excess_shift_nm=max(r['driven_vs_zero_control'].get('max_shift_nm',1e9) for r in rings.values()),
        score_rms_excess_shift_nm=max(r['driven_vs_zero_control'].get('rms_shift_nm',1e9) for r in rings.values()),
        score_max_total_shift_nm=max(r['pulse_vs_initial'].get('max_shift_nm',1e9) for r in rings.values()))
    atomic_json(folder/'case_summary.json',report);return report


def execute_case(ns,batch,folder,case,pattern,status):
    folder.mkdir();sigma=case['sigma_D_target_mJ_per_m2'];field,stats=scaling_map(pattern,sigma)
    atomic_json(folder/'map_statistics.json',stats)
    write_ovf(folder/'D_scaling.ovf',field[...,None],[1e-9]*3,quantity='D_multiplier',units='1')
    write_ovf(folder/'D_physical.ovf',(D0*field)[...,None],[1e-9]*3,quantity='D',units='J/m2')
    geometry=contact_geometry();status('relaxing',sigma=sigma)
    lattice,prepared,reason=prepare(ns,batch,folder,field,geometry)
    if reason:
        report=dict(state='excluded',sigma_D_mJ_per_m2=sigma,eligible_for_ranking=False,exclusion_reasons=[reason],lattice=lattice,prepared=prepared)
        atomic_json(folder/'case_summary.json',report);return report
    status('zero_current_control',sigma=sigma)
    control=zero_evolve(ns,folder/'zero_control',[.2,1.2,1.4,2.4])
    ns.loadsim(str(folder/'prepared.bsm'));zero_current(ns,batch,geometry)
    verify_map(ns,folder,field,'D_before_pulses_check')
    status('pulse_5GHz',sigma=sigma)
    solver=CircularContactTransport(amr=200.,cross_normalization='upstream',linear_tolerance=1e-12,preconditioning='reference_lu')
    pulse_job.verify_native_contacts(ns,folder,solver)
    recorder=Recorder(folder/'pulse_snapshots_work')
    try:summary=pulse_job.run_pulses(ObservedClient(ns,recorder),folder/'pulse',pulse_job.settings(),solver)
    finally:recorder.close()
    # Move only this direct child within its explicitly validated case directory.
    source=folder/'pulse_snapshots_work';target=folder/'pulse/snapshots'
    if source.resolve().parent!=folder.resolve() or target.resolve().parent!= (folder/'pulse').resolve():raise RuntimeError('Unsafe snapshot move')
    source.rename(target)
    if summary['initial_magnetization_sha256']!=pulse_job.magnetic_digest(read_ovf(folder/'prepared_M.ovf')[0]):raise RuntimeError('Pulse and control initial M differ')
    verify_map(ns,folder,field,'D_after_pulses_check')
    metadata=dict(config=pulse_job.settings(),frequency_ghz=5.,amplitude_mV=86.,amr_percent=200.,cross_normalization='upstream',sigma_D_mJ_per_m2=sigma)
    atomic_json(folder/'pulse/experiment.json',metadata);protocol.plot_case(folder/'pulse')
    return summarize_case(folder,sigma,lattice,prepared,control,recorder.snapshots,solver)


def plot_batch(batch):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    manifest=json.loads((batch/'experiment.json').read_text());reports=[]
    fig,axes=plt.subplots(3,1,figsize=(11,12),layout='constrained')
    for case in manifest['cases']:
        folder=batch/case['name'];path=folder/'case_summary.json'
        if not path.exists():continue
        r=json.loads(path.read_text());reports.append(r);s=r['sigma_D_mJ_per_m2']
        if r['state']!='complete':continue
        data=protocol.read_table(folder/'pulse/coupled.csv')
        line,=axes[0].plot(data['time_s']*1e9,data['R_ohm']/data['R_ohm'][0]-1,lw=1,label=f'$\sigma_D={s:g}$ mJ/m²')
        color=line.get_color();marker='o' if r['eligible_for_ranking'] else 'x'
        axes[1].plot(s,r['score_max_excess_shift_nm'],marker,color=color)
        axes[1].plot(s,r['score_max_total_shift_nm'],'s',mfc='none',color=color)
        axes[2].plot(s,r['ringdowns']['1.2']['excess_R_change_percent'],'o',color=color)
        axes[2].plot(s,r['ringdowns']['2.4']['excess_R_change_percent'],'s',mfc='none',color=color)
    axes[0].set(xlabel='Tiempo (ns)',ylabel=r'$R/R_0-1$',title='Respuestas: 5 GHz · 86 mV · DMI media −3 mJ/m²')
    if axes[0].lines:axes[0].legend(fontsize=8)
    axes[1].set(xlabel=r'$\sigma_D$ (mJ/m²)',ylabel='Desplazamiento máximo (nm)',title='Peor final de relajación: círculo = pulso frente a control; cuadrado = pulso frente al inicio; × = no comparable')
    axes[2].set(xlabel=r'$\sigma_D$ (mJ/m²)',ylabel='Cambio de resistencia adicional (%)',title='Pulso menos control sin corriente: círculo = seno; cuadrado = cuadrado')
    for ax in axes:ax.axhline(0,color='gray',lw=.5);ax.grid(alpha=.15)
    for ext in ('png','svg'):fig.savefig(batch/('sigma_comparison_es.'+ext),dpi=180)
    plt.close(fig)
    ranked=rank_cases(reports)
    result=dict(completed_cases=len(reports),requested_cases=len(manifest['cases']),
        ranked_sigmas_mJ_per_m2=[r['sigma_D_mJ_per_m2'] for r in ranked],
        best_tested_sigma_mJ_per_m2=ranked[0]['sigma_D_mJ_per_m2'] if ranked else None,
        practical_tie_tolerance_nm=.1,
        practically_tied_sigmas_mJ_per_m2=[r['sigma_D_mJ_per_m2'] for r in ranked if r['score_max_excess_shift_nm']<=ranked[0]['score_max_excess_shift_nm']+.1] if ranked else [],
        scope=manifest['scope'],ranking='Minimum worst-ringdown maximum core displacement relative to paired zero-current control; RMS shift breaks ties')
    atomic_json(batch/'ranking.json',result)
    with (batch/'summary.csv').open('w',newline='',encoding='utf-8') as stream:
        fields=['sigma_D_mJ_per_m2','state','eligible_for_ranking','R0_ohm','score_max_excess_shift_nm','score_rms_excess_shift_nm','score_max_total_shift_nm','exclusion_reasons']
        writer=csv.DictWriter(stream,fieldnames=fields);writer.writeheader()
        writer.writerows({k:r.get(k) for k in fields} for r in reports)
    return result


def execute_batch(batch,manifest,pattern):
    ns=connect()
    if ns.isrunning():raise RuntimeError('BORIS is busy; nothing was interrupted')
    backup=batch/('session_'+protocol.stamp());backup.mkdir();captured=False;start=time.perf_counter()
    state=dict(state='running',pid=os.getpid(),completed_cases=0,total_cases=len(manifest['cases']))
    def status(phase,**extra):
        state.update(phase=phase,elapsed_seconds=time.perf_counter()-start,**extra)
        atomic_json(batch/'batch_status.json',state);print(json.dumps(state),flush=True)
    try:
        ns.savesim(str(backup/'before_job.bsm'))
        original=dict(focus=ns.meshfocus(),time_s=float(values(ns,'time')[0]),cuda=ns.cuda(),currents=[])
        if original['focus'] in ('FM','Au','Au_1'):
            original.update(voltage=values(ns,'V')[0],disabled=ns.disabletransportsolver())
            for mesh in ('FM','Au','Au_1'):
                ns.saveovf2(mesh,'Jc','bin8',str(backup/('before_J_'+mesh+'.ovf')));original['currents'].append(mesh)
        atomic_json(backup/'before_job.json',original);captured=True;ns.timeout_ms=3600000
        for case in manifest['cases']:
            folder=batch/case['name'];summary=folder/'case_summary.json'
            if summary.exists() and json.loads(summary.read_text()).get('state') in ('complete','excluded'):
                state['completed_cases']+=1;continue
            if folder.exists():
                preserved=batch/('_incomplete_'+case['name']+'_'+protocol.stamp())
                if folder.resolve().parent!=batch.resolve() or preserved.resolve().parent!=batch.resolve():raise RuntimeError('Unsafe incomplete-case move')
                folder.rename(preserved)
            status('starting_case',case=case['name'])
            execute_case(ns,batch,folder,case,pattern,status)
            state['completed_cases']+=1;plot_batch(batch);status('case_complete')
        result=plot_batch(batch);status('complete',state='complete',ranking=result)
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
                state['restored_prejob_state']=True;atomic_json(batch/'batch_status.json',state)
        except BaseException:
            state.update(state='failed',restoration_error=traceback.format_exc());atomic_json(batch/'batch_status.json',state);raise


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode',nargs='?',choices=('run','plan','resume','plot'),default='run')
    parser.add_argument('--sigmas',nargs='+',type=float,default=SIGMAS_MJ_PER_M2)
    parser.add_argument('--batch',type=Path)
    parser.add_argument('--output-dir',type=Path,default=OUTPUT_ROOT)
    args=parser.parse_args()
    if args.mode=='plot':
        if args.batch is None:parser.error('plot needs --batch')
        print(json.dumps(plot_batch(args.batch),indent=2));return
    manifest,pattern=build_plan(args.sigmas)
    if args.mode=='plan':print(json.dumps(manifest,indent=2));return
    files=[Path(__file__),HERE/'dmi_pinning_analysis.py']+[PROJECT/name for name in DEPENDENCIES]
    hashes={file.name:sha(file) for file in files}
    if args.mode=='resume':
        if args.batch is None:parser.error('resume needs --batch')
        batch=args.batch.resolve();saved=json.loads((batch/'experiment.json').read_text())
        if saved['code_sha256']!=hashes or saved['source_sha256']!=sha(batch/'input_equilibrium.bsm'):
            raise RuntimeError('Resume source/code changed; preserve this batch and start a new one')
        manifest=saved;pattern=fixed_pattern(batch/'input_equilibrium.bsm')
    else:
        batch=args.output_dir.resolve()/('sigma_sweep_'+protocol.stamp());batch.mkdir(parents=True)
        snapshot=batch/'source_snapshot';snapshot.mkdir()
        for file in files:shutil.copy2(file,snapshot/file.name)
        manifest['code_sha256']=hashes;atomic_json(batch/'experiment.json',manifest)
        shutil.copy2(SOURCE,batch/'input_equilibrium.bsm')
        np.savez_compressed(batch/'fixed_grain_pattern.npz',z=pattern['z'],z_grain=pattern['z_grain'],grain_ids=pattern['labels'])
    print('Batch folder: '+str(batch),flush=True);execute_batch(batch,manifest,pattern)


if __name__=='__main__':main()
