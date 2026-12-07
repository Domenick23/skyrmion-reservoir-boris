"""Figure 3(d) protocol with ringdowns fixed in ns, independently of frequency.

Defaults: 86 mV, 5 GHz. Sine 0..0.2 ns, rest 0.2..1.2 ns, bipolar square
1.2..1.4 ns, rest 1.4..2.4 ns. Each pulse contains one complete period.
Run `plan` without connecting to BORIS; `plot --batch ...` regenerates figures.
Multiple VOLTAGES_MV are supported; each starts from the same frozen equilibrium.
The original Figure 3(a) and voltage-sweep scripts are not modified.
"""
from pathlib import Path
import os
for _key in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS'):
    os.environ[_key]='1'
import argparse,csv,hashlib,json,shutil,sys,time,traceback
import numpy as np

HERE=Path(__file__).resolve().parent
PROJECT=HERE
sys.path.insert(0,str(PROJECT))
from micromagnum_transport_solver import MicromagnumAMRTransport,UPSTREAM_COMMIT
from boris_transport import connect,values,BorisCurrentAdapter,check_time_advance
from transport_solver import read_ovf,write_ovf

# Main experiment settings. Voltage values here are in mV, not volts.
VOLTAGES_MV=np.array([86.0])
FREQUENCY_GHZ=5.0
RINGDOWN_NS=1.0  # Absolute duration AFTER EACH pulse; does not scale with frequency.
MAGNETIC_DT_FS=50.0
CURRENT_REFRESH_PS=5.0
RINGDOWN_SAMPLE_PS=20.0
AMR_PERCENT=200.0
CROSS_NORMALIZATION='upstream'
SOURCE_STATE=PROJECT/'equilibrium_400mT.bsm'
OUTPUT_ROOT=PROJECT/'Fig3d_fixed_ringdown_results'
DEPENDENCIES=('micromagnum_transport_solver.py','boris_transport.py','transport_solver.py')


def stamp():
    return time.strftime('%Y%m%d_%H%M%S',time.gmtime())+f'_{time.time_ns()%1000000000:09d}Z'


def atomic_json(path,data):
    temp=path.with_suffix('.tmp')
    temp.write_text(json.dumps(data,indent=2,default=str),encoding='utf-8')
    temp.replace(path)


def protocol_times(config):
    """Pulse length follows frequency; ringdown length is an independent input."""
    f=float(config['frequency_ghz']);rest=float(config['ringdown_ns'])
    if not np.isfinite([f,rest]).all() or min(f,rest)<=0:
        raise ValueError('Frequency and ringdown duration must be positive and finite')
    period=1/f
    return dict(sine_end_ns=period,square_start_ns=period+rest,
        square_mid_ns=1.5*period+rest,square_end_ns=2*period+rest,
        duration_ns=2*period+2*rest)


def waveform(time_s,amplitude_V,frequency_GHz,ringdown_ns=1.0):
    edges=protocol_times(dict(frequency_ghz=frequency_GHz,ringdown_ns=ringdown_ns))
    t=round(float(time_s)*1e9,12)
    # Rounded edge comparisons give the exact right-hand value at discontinuities.
    end,start,mid,stop=(round(edges[k],12) for k in
        ('sine_end_ns','square_start_ns','square_mid_ns','square_end_ns'))
    if 0<=t<end:return float(amplitude_V*np.sin(2*np.pi*t*frequency_GHz))
    if start<=t<mid:return float(amplitude_V)
    if mid<=t<stop:return float(-amplitude_V)
    return 0.0


def schedule(config):
    dt=config['dt_fs']*1e-15
    frequency=config['frequency_ghz']
    if not np.isfinite([dt,frequency,config['update_ps'],config['rest_update_ps']]).all() or min(dt,frequency,config['update_ps'],config['rest_update_ps'])<=0:
        raise ValueError('Frequency, timestep and refresh intervals must be positive and finite')
    def steps(seconds):
        n=int(round(seconds/dt))
        if n<1 or not np.isclose(n*dt,seconds,rtol=1e-10,atol=1e-22):
            raise ValueError('Pulse boundaries and refresh intervals must align with magnetic dt')
        return n
    times=protocol_times(config)
    edges=[steps(times[k]*1e-9) for k in
        ('sine_end_ns','square_start_ns','square_mid_ns','square_end_ns','duration_ns')]
    return dt,edges,steps(config['update_ps']*1e-12),steps(config['rest_update_ps']*1e-12)


def cases(config):
    amplitudes=np.asarray(config['voltages_mv'],float)
    if amplitudes.ndim!=1 or not len(amplitudes) or not np.isfinite(amplitudes).all() or np.any(amplitudes<=0) or len(np.unique(amplitudes))!=len(amplitudes):
        raise ValueError('Provide distinct, positive finite voltage amplitudes in mV')
    return [(f'{i+1:02d}_{amp:g}mV',float(amp)) for i,amp in enumerate(amplitudes)]


def read_table(path):
    with path.open(encoding='utf-8') as stream:rows=list(csv.DictReader(stream))
    if not rows:raise ValueError('Empty trace: '+str(path))
    return {k:np.array([float(row[k]) for row in rows]) for k in rows[0]}


def plot_case(folder):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    meta=json.loads((folder/'experiment.json').read_text())
    data=read_table(folder/'coupled.csv')
    t=data['time_s']*1e9;r=data['R_ohm'];response=r/r[0]-1
    frequency=meta['frequency_ghz'];amplitude=meta['amplitude_mV']
    times=protocol_times(meta['config']);ringdown=meta['config']['ringdown_ns']
    edges=np.array(list(times.values()))
    dense=np.unique(np.r_[np.linspace(0,times['duration_ns'],2401),edges,edges-1e-8])
    dense=dense[dense>=0]
    drive=np.array([waveform(x*1e-9,amplitude/1000,frequency,ringdown)*1000 for x in dense])
    fig,ax=plt.subplots(figsize=(10,4.6),constrained_layout=True);other=ax.twinx()
    red,=ax.plot(t,response,color='#d62728',lw=1.5,label='Resistencia simulada')
    blue,=other.plot(dense,drive,color='#1456b8',ls='--',lw=1.35,alpha=.9,label='Voltaje aplicado')
    limit=max(float(abs(response).max())*1.12,1e-6)
    ax.set(xlim=(0,times['duration_ns']),ylim=(-limit,limit),xlabel='Tiempo (ns)',ylabel=r'Resistencia $R/R_0-1$')
    other.set(ylim=(-1.2*amplitude,1.2*amplitude),ylabel='Voltaje (mV)')
    other.yaxis.label.set_color('#2166d1');other.tick_params(axis='y',labelcolor='#2166d1')
    ax.axhline(0,color='gray',lw=.5);ax.grid(alpha=.18)
    for a,b in ((times['sine_end_ns'],times['square_start_ns']),(times['square_end_ns'],times['duration_ns'])):
        ax.axvspan(a,b,color='gray',alpha=.04)
    mode='esténcil original' if meta['cross_normalization']=='upstream' else 'normalización tensorial corregida'
    ax.set_title(f'Figura 3(d): MicMag2, {mode}\n{frequency:g} GHz · {amplitude:g} mV · AMR {meta["amr_percent"]:g} % · relajación {ringdown:g} ns',fontsize=11)
    ax.legend(handles=[red,blue],loc='upper right',fontsize=9)
    for extension in ('png','svg'):fig.savefig(folder/('figure3d_es.'+extension),dpi=200)
    plt.close(fig)
    with (folder/'figure3d.csv').open('w',newline='',encoding='utf-8') as stream:
        writer=csv.writer(stream);writer.writerow(['time_ns','R_ohm','R_over_R0_minus_1','voltage_mV'])
        writer.writerows(zip(t,r,response,data['V_V']*1000))


def complete_case(folder,config,amplitude,source_sha):
    if not (folder/'summary.json').exists():return False
    meta=json.loads((folder/'experiment.json').read_text())
    summary=json.loads((folder/'summary.json').read_text())
    if meta['config']!=config or meta['amplitude_mV']!=amplitude or meta['source_sha256']!=source_sha:
        raise RuntimeError('Completed case settings differ from this batch: '+str(folder))
    if not summary.get('completed'):return False
    data=read_table(folder/'coupled.csv')
    if not all(np.isfinite(a).all() for a in data.values()) or np.any(np.diff(data['time_s'])<=0):
        raise RuntimeError('Invalid completed trace: '+str(folder))
    if abs(data['time_s'][-1]-protocol_times(config)['duration_ns']*1e-9)>1e-20:
        raise RuntimeError('Completed trace has wrong duration: '+str(folder))
    expected=np.array([waveform(t,amplitude/1000,config['frequency_ghz'],config['ringdown_ns']) for t in data['time_s']])
    if np.max(abs(data['V_V']-expected))>1e-12:
        raise RuntimeError('Completed waveform does not match recorded amplitude')
    return True


def plot_batch(batch):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.colors import Normalize
    manifest=json.loads((batch/'batch_manifest.json').read_text());config=manifest['config']
    completed=[]
    for name,amplitude in cases(config):
        folder=batch/name
        if complete_case(folder,config,amplitude,manifest['source_sha256']):
            plot_case(folder)
            completed.append((folder,amplitude,json.loads((folder/'summary.json').read_text())))
    if not completed:return
    fig,ax=plt.subplots(figsize=(11,5),constrained_layout=True)
    norm=Normalize(min(config['voltages_mv']),max(config['voltages_mv']))
    cmap=plt.get_cmap('viridis')
    for folder,amplitude,summary in completed:
        data=read_table(folder/'coupled.csv');r=data['R_ohm']
        ax.plot(data['time_s']*1e9,r/r[0]-1,color=cmap(norm(amplitude)),lw=.9)
    fig.colorbar(plt.cm.ScalarMappable(norm=norm,cmap=cmap),ax=ax,label='Amplitud del voltaje (mV)')
    ax.set(xlim=(0,protocol_times(config)['duration_ns']),xlabel='Tiempo (ns)',ylabel=r'Resistencia $R/R_0-1$',
           title=f'Figura 3(d): MicMag2 · {config["frequency_ghz"]:g} GHz · relajación {config["ringdown_ns"]:g} ns\n{len(completed)} amplitudes completadas; mismo equilibrio inicial')
    ax.axhline(0,color='gray',lw=.5);ax.grid(alpha=.18)
    for ext in ('png','svg'):fig.savefig(batch/('voltage_sweep_comparison_es.'+ext),dpi=200)
    plt.close(fig)
    with (batch/'sweep_summary.csv').open('w',newline='',encoding='utf-8') as stream:
        fields=['amplitude_mV','R0_ohm','response_min','response_max','final_response','peak_abs_current_A','elapsed_seconds','max_BORIS_abs_net_over_I']
        writer=csv.DictWriter(stream,fieldnames=fields);writer.writeheader()
        for folder,amplitude,summary in completed:writer.writerow({k:summary[k] for k in fields})


def run_case(ns,folder,source,config,amplitude,source_sha,initial_digest=None):
    """One independent physical trajectory; amplitude is explicitly passed in volts."""
    folder.mkdir()
    meta=dict(config=config,amplitude_mV=amplitude,amplitude_V=amplitude/1000,
        frequency_ghz=config['frequency_ghz'],amr_percent=config['amr_percent'],
        cross_normalization=config['cross_normalization'],source_sha256=source_sha,
        upstream_commit=UPSTREAM_COMMIT,source=str(source),**protocol_times(config),
        ringdown_ns=config['ringdown_ns'],protocol='one sine period - fixed rest - one bipolar square period - fixed rest',
        electrode_convention='Top Au cell-centre Dirichlet potentials',
        current_sign='Conventional sign; chosen CurrentPath stencil defines the flux')
    atomic_json(folder/'experiment.json',meta)
    dt,edges,refresh,rest_refresh=schedule(config);end=edges[-1]
    solver=MicromagnumAMRTransport(amr=config['amr_percent'],sigma_perp=5e6,
        cross_normalization=config['cross_normalization'],linear_tolerance=config['linear_tol'],
        preconditioning='reference_lu')
    # Loading this same frozen source resets the texture between voltages.
    ns.loadsim(str(source));ns.savedataflag(0);ns.dataprecision(14);ns.cuda(config['cuda'])
    if not np.allclose(ns.ecellsize('FM'),solver.steps,rtol=1e-12,atol=0):
        raise RuntimeError('Source electrical mesh differs from the transport solver')
    ns.setode('LLG-STT','RK4');ns.setdt(dt);ns.setstage(meshname='FM',stagetype='Hxyz')
    ns.editstagevalue(0,[0,0,.4/(4*np.pi*1e-7)]);ns.editdatasave(0,'none');ns.reset()
    ns.disabletransportsolver(1)
    adapter=BorisCurrentAdapter(ns,solver,folder,'current')
    mpath=folder/'live_M.ovf';step=0;previous_seconds=0.;last_voltage=None
    actual=float(values(ns,'time')[0]);clock=check_time_advance(0.,actual,0,0,dt)
    records=[];start=time.perf_counter()
    with (folder/'coupled.csv').open('w',newline='',encoding='utf-8') as stream:
        writer=None
        while True:
            ns.saveovf2('FM','M','bin8',str(mpath));m,header=read_ovf(mpath)
            if step==0:
                digest=hashlib.sha256(np.ascontiguousarray(m,dtype='<f8').tobytes()).hexdigest()
                if initial_digest is not None and digest!=initial_digest:
                    raise RuntimeError('Starting magnetization differs from the other voltage cases')
                write_ovf(folder/'initial_M.ovf',m,[float(header[a+'stepsize']) for a in 'xyz'],quantity='M',units='A/m')
            info=solver.solve(m)
            v=waveform(step*dt,amplitude/1000,config['frequency_ghz'],config['ringdown_ns'])
            if last_voltage==v==0.:current,net=values(ns,'I')
            else:current,net=adapter.inject(v);last_voltage=v
            expected=info['I']*v/solver.reference_voltage
            if abs(current-expected)>max(abs(expected)*1e-8,1e-15):raise RuntimeError('BORIS imported current mismatch')
            if abs(current)>1e-15 and abs(net/current)>1e-7:raise RuntimeError('BORIS terminal current imbalance')
            row=dict(time_s=step*dt,V_V=v,I_A=current,Net_I_A=net,R_ohm=info['R_ohm'],
                I_reference_A=info['I'],I_expected_A=expected,abs_net_over_I=info['abs_net_over_I'],
                gmres_iterations=info['gmres_iterations'],linear_relative_residual=info['linear_relative_residual'],
                max_cell_balance_relative_error=info['max_cell_balance_relative_error'],
                charge_seconds=info['charge_seconds'],BORIS_seconds_previous_block=previous_seconds,
                BORIS_time_s=actual,BORIS_time_error_s=clock['total_time_error_s'],
                Mx_A_per_m=m[...,0].mean(),My_A_per_m=m[...,1].mean(),Mz_A_per_m=m[...,2].mean())
            if writer is None:writer=csv.DictWriter(stream,fieldnames=list(row));writer.writeheader()
            writer.writerow(row);stream.flush();records.append(row)
            atomic_json(folder/'progress.json',dict(state='running',amplitude_mV=amplitude,time_ns=step*dt*1e9,
                elapsed_seconds=time.perf_counter()-start,R_ohm=info['R_ohm']))
            if step==end:break
            # Integer step edges keep resting classification independent of floating-point phase.
            resting=(edges[0]<=step<edges[1]) or step>=edges[3]
            block=min(rest_refresh if resting else refresh,end-step,min(k-step for k in edges if k>step))
            ns.editstagestop(0,'iter',block)
            mid=waveform((step+block/2)*dt,amplitude/1000,config['frequency_ghz'],config['ringdown_ns'])
            if mid!=last_voltage:adapter.inject(mid);last_voltage=mid
            before=time.perf_counter();ns.Run(0);previous_seconds=time.perf_counter()-before
            next_time=float(values(ns,'time')[0]);clock=check_time_advance(actual,next_time,step+block,block,dt)
            step+=block;actual=next_time
            if ns.disabletransportsolver()!=1:raise RuntimeError('Native transport unexpectedly enabled')
    ns.saveovf2('FM','M','bin8',str(folder/'final_M.ovf'))
    ns.saveovf2('FM','Jc','bin8',str(folder/'final_J.ovf'))
    ns.savesim(str(folder/'final.bsm'))
    np.savez_compressed(folder/'final_transport.npz',potential_reference_V=solver.potential,
        current_density_reference_A_per_m2=solver.cell_j,conductivity_tensor_S_per_m=solver.sigma_tensor,
        shared_face_current_reference_A=solver.face_current,reference_voltage_V=solver.reference_voltage)
    response=np.array([row['R_ohm'] for row in records]);response=response/response[0]-1
    summary=dict(completed=True,amplitude_mV=amplitude,duration_ns=records[-1]['time_s']*1e9,samples=len(records),
        initial_magnetization_sha256=digest,R0_ohm=records[0]['R_ohm'],response_min=float(response.min()),
        response_max=float(response.max()),final_response=float(response[-1]),
        peak_abs_current_A=max(abs(row['I_A']) for row in records),elapsed_seconds=time.perf_counter()-start,
        max_BORIS_abs_net_over_I=max((abs(row['Net_I_A']/row['I_A']) for row in records if abs(row['I_A'])>1e-15),default=0.),
        max_cell_balance_relative_error=max(row['max_cell_balance_relative_error'] for row in records),
        max_abs_BORIS_time_error_s=max(abs(row['BORIS_time_error_s']) for row in records))
    atomic_json(folder/'summary.json',summary)
    plot_case(folder)
    atomic_json(folder/'progress.json',dict(state='complete',amplitude_mV=amplitude,time_ns=summary['duration_ns']))
    return summary


def execute_batch(batch,manifest):
    config=manifest['config'];source=batch/'input_equilibrium.bsm'
    if hashlib.sha256(source.read_bytes()).hexdigest()!=manifest['source_sha256']:
        raise RuntimeError('Frozen equilibrium file has changed')
    pending=[];initial_digest=None
    for name,amplitude in cases(config):
        folder=batch/name
        if complete_case(folder,config,amplitude,manifest['source_sha256']):
            digest=json.loads((folder/'summary.json').read_text())['initial_magnetization_sha256']
            if initial_digest is not None and digest!=initial_digest:raise RuntimeError('Initial states differ between saved cases')
            initial_digest=digest
        else:pending.append((name,amplitude))
    if not pending:
        plot_batch(batch);print('All voltage cases already complete.');return
    ns=connect()
    if ns.isrunning():raise RuntimeError('BORIS is running; nothing was interrupted')
    invocation=batch/('session_'+stamp());invocation.mkdir()
    original=None;captured=False;completed=False;start=time.perf_counter();current_case=None
    state=dict(state='running',pid=os.getpid(),pending=len(pending),session=str(invocation))
    atomic_json(batch/'batch_status.json',state)
    try:
        ns.savesim(str(invocation/'before_job.bsm'))
        original=dict(focus=ns.meshfocus(),time_s=float(values(ns,'time')[0]),cuda=ns.cuda(),currents=[])
        if original['focus'] in ('FM','Au','Au_1'):
            original.update(voltage=values(ns,'V')[0],transport_disabled=ns.disabletransportsolver())
            for mesh in ('FM','Au','Au_1'):
                ns.saveovf2(mesh,'Jc','bin8',str(invocation/('before_J_'+mesh+'.ovf')));original['currents'].append(mesh)
        atomic_json(invocation/'before_job.json',original)
        captured=True
        for name,amplitude in pending:
            current_case=name;folder=batch/name
            if folder.exists():
                preserved=batch/('_incomplete_'+name+'_'+stamp())
                # Preserve, never delete, an incomplete attempt. Both resolved
                # paths must be direct children of this explicitly chosen batch.
                if folder.resolve().parent!=batch.resolve() or preserved.resolve().parent!=batch.resolve():
                    raise RuntimeError('Unsafe incomplete-attempt path')
                folder.rename(preserved)
                print('Preserved incomplete attempt: '+str(preserved),flush=True)
            state.update(current_case=name,amplitude_mV=amplitude)
            atomic_json(batch/'batch_status.json',state)
            print(f'START {name}: {amplitude:g} mV, {protocol_times(config)["duration_ns"]:g} ns',flush=True)
            summary=run_case(ns,folder,source,config,amplitude,manifest['source_sha256'],initial_digest)
            if initial_digest is None:initial_digest=summary['initial_magnetization_sha256']
            print(f'COMPLETE {name}; R0={summary["R0_ohm"]:.8f} ohm',flush=True)
        completed=True
    except BaseException:
        state.update(state='failed',failed_case=current_case,error=traceback.format_exc())
        raise
    finally:
        try:
            if captured:
                ns.loadsim(str(invocation/'before_job.bsm'))
                if original['currents']:
                    ns.setpotential(original['voltage'])
                    for mesh in original['currents']:ns.loadovf2curr(mesh,str(invocation/('before_J_'+mesh+'.ovf')))
                    if isinstance(original.get('transport_disabled'),(int,float)):ns.disabletransportsolver(int(original['transport_disabled']))
                ns.cuda(int(original['cuda']))
                after=dict(focus=ns.meshfocus(),time_s=float(values(ns,'time')[0]),cuda=ns.cuda(),running=ns.isrunning())
                tolerance=max(1e-15,abs(original['time_s'])*1e-5) # tolerate rounded pre-job readout
                restored=(after['focus']==original['focus'] and abs(after['time_s']-original['time_s'])<=tolerance and after['cuda']==original['cuda'] and after['running']==0)
                atomic_json(invocation/'restoration_check.json',dict(passed=restored,before=original,after=after))
                if not restored:raise RuntimeError('Pre-job BORIS restoration check failed')
                state['restored_prejob_state']=True
        except BaseException:
            completed=False;state.update(state='failed',restoration_error=traceback.format_exc());raise
        finally:
            state.update(state='complete' if completed else 'failed',elapsed_seconds=time.perf_counter()-start)
            atomic_json(batch/'batch_status.json',state)
    plot_batch(batch)
    print('SWEEP COMPLETE: '+str(batch),flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode',nargs='?',choices=('run','plan','plot'),default='run')
    parser.add_argument('--resume',type=Path,help='Resume an existing batch, using its saved settings')
    parser.add_argument('--batch',type=Path,help='Existing batch to plot; no BORIS connection')
    parser.add_argument('--output-dir',type=Path,default=OUTPUT_ROOT)
    parser.add_argument('--source',type=Path,default=SOURCE_STATE)
    parser.add_argument('--frequency-ghz',type=float,default=FREQUENCY_GHZ)
    parser.add_argument('--ringdown-ns',type=float,default=RINGDOWN_NS,help='Absolute zero-voltage rest duration after EACH pulse')
    parser.add_argument('--dt-fs',type=float,default=MAGNETIC_DT_FS)
    parser.add_argument('--update-ps',type=float,default=CURRENT_REFRESH_PS)
    parser.add_argument('--rest-update-ps',type=float,default=RINGDOWN_SAMPLE_PS)
    parser.add_argument('--cross-normalization',choices=('upstream','tensor_consistent'),default=CROSS_NORMALIZATION)
    args=parser.parse_args()
    if args.mode=='plot':
        if args.batch is None:parser.error('plot requires --batch <batch folder>')
        plot_batch(args.batch.resolve());return
    config=dict(voltages_mv=np.asarray(VOLTAGES_MV,float).tolist(),frequency_ghz=args.frequency_ghz,ringdown_ns=args.ringdown_ns,
        dt_fs=args.dt_fs,update_ps=args.update_ps,rest_update_ps=args.rest_update_ps,
        amr_percent=AMR_PERCENT,cross_normalization=args.cross_normalization,linear_tol=1e-12,cuda=1)
    schedule(config);case_list=cases(config)
    if args.mode=='plan':
        print(json.dumps(dict(output_root=str(args.output_dir.resolve()),source=str(args.source.resolve()),
            config=config,cases=[dict(folder=n,amplitude_mV=a,amplitude_V=a/1000) for n,a in case_list],
            **protocol_times(config),total_simulated_ns=protocol_times(config)['duration_ns']*len(case_list)),indent=2));return
    hashes={name:hashlib.sha256((PROJECT/name).read_bytes()).hexdigest() for name in DEPENDENCIES}
    hashes[Path(__file__).name]=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    if args.resume:
        batch=args.resume.resolve();manifest=json.loads((batch/'batch_manifest.json').read_text())
        if manifest['code_sha256']!=hashes:raise RuntimeError('Driver or solver files changed; use the original files to resume this batch')
    else:
        if not args.source.is_file():raise FileNotFoundError(args.source)
        batch=args.output_dir.resolve()/('Fig3d_'+stamp());batch.mkdir(parents=True)
        frozen=batch/'input_equilibrium.bsm';shutil.copy2(args.source,frozen)
        snapshot=batch/'source_snapshot';snapshot.mkdir()
        for name in DEPENDENCIES:shutil.copy2(PROJECT/name,snapshot/name)
        shutil.copy2(Path(__file__),snapshot/Path(__file__).name)
        manifest=dict(config=config,original_source=str(args.source.resolve()),source_sha256=hashlib.sha256(frozen.read_bytes()).hexdigest(),
            code_sha256=hashes,upstream_commit=UPSTREAM_COMMIT,independent_initial_states=True)
        atomic_json(batch/'batch_manifest.json',manifest)
    print('Batch folder: '+str(batch),flush=True)
    execute_batch(batch,manifest)


if __name__=='__main__':main()
