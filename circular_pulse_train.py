"""Continuous S/Q pulse protocols coupled to circular-contact MicMag2 transport.

The existing AMR tensor, flux stencil and linear solver are imported unchanged.
The integer scheduling and clock checks are shared with the older train driver.
No BORIS connection is made on import.
"""
from pathlib import Path
import csv,time,shutil
import numpy as np
from contact_transport import CircularContactTransport,ContactCurrentAdapter
from boris_transport import values,check_time_advance
from micromagnum_figure3b_experiment import phase_plan,next_block,atomic_json,replace_file
from run_micromagnum_figure3d_circular_contacts import magnetic_digest
from transport_solver import read_ovf


class StopRequested(Exception):pass


def scheduled_samples(protocol,config):
    schedule=phase_plan(protocol,config);step=0;count=1
    while step<schedule['end']:
        step+=next_block(step,schedule);count+=1
    return count


def run_phase(ns,folder,source,protocol,config,*,expected_initial_digest,
              after_load=None,on_sample=None):
    """One uninterrupted magnetic trajectory; load the equilibrium only once."""
    folder=Path(folder);folder.mkdir();schedule=phase_plan(protocol,config);dt=schedule['dt']
    solver=CircularContactTransport(amr=config['amr'],sigma_perp=5e6,
        cross_normalization=config['cross_normalization'],linear_tolerance=config['linear_tol'],
        preconditioning='reference_lu')
    ns.loadsim(str(source));ns.savedataflag(0);ns.dataprecision(14);ns.cuda(config['cuda'])
    for mesh in ('FM','Au','Au_1'):
        if not np.allclose(ns.ecellsize(mesh),solver.steps,rtol=1e-12,atol=0):
            raise RuntimeError('Electrical grid differs from the circular transport model')
    if after_load is not None:after_load(ns,folder,solver)
    ns.setode('LLG-STT','RK4');ns.setdt(dt);ns.setstage(meshname='FM',stagetype='Hxyz')
    ns.editstagevalue(0,[0,0,.4/(4*np.pi*1e-7)]);ns.editdatasave(0,'none');ns.reset();ns.disabletransportsolver(1)
    adapter=ContactCurrentAdapter(ns,solver,folder,'current')
    step=0;actual=float(values(ns,'time')[0]);clock=check_time_advance(0.,actual,0,0,dt)
    previous_seconds=0.;last_voltage=None;start=time.perf_counter();records=[]
    next_checkpoint=config['checkpoint_ps'];mpath=folder/'live_M.ovf'
    with (folder/'coupled.csv').open('w',newline='',encoding='utf-8') as stream:
        writer=None
        while True:
            ns.saveovf2('FM','M','bin8',str(mpath));m,_=read_ovf(mpath)
            if step==0:
                digest=magnetic_digest(m)
                if digest!=expected_initial_digest:raise RuntimeError('Phase initial M differs from the frozen equilibrium')
                shutil.copy2(mpath,folder/'initial_M.ovf')
            info=solver.solve(m);v=float(protocol.voltage(step*dt))
            if last_voltage==v==0.:current,net=values(ns,'I')
            else:current,net=adapter.inject(v);last_voltage=v
            expected=info['I']*v/solver.reference_voltage
            if abs(current-expected)>max(abs(expected)*1e-8,1e-15):raise RuntimeError('BORIS imported current mismatch')
            boris_balance=abs(net/current) if abs(current)>1e-15 else 0.
            if boris_balance>1e-7:raise RuntimeError('BORIS terminal current imbalance')
            row=dict(time_s=step*dt,V_V=v,I_A=current,Net_I_A=net,R_ohm=info['R_ohm'],
                I_reference_A=info['I'],I_expected_A=expected,abs_net_over_I=info['abs_net_over_I'],
                gmres_iterations=info['gmres_iterations'],linear_relative_residual=info['linear_relative_residual'],
                max_cell_balance_relative_error=info['max_cell_balance_relative_error'],charge_seconds=info['charge_seconds'],
                BORIS_seconds_previous_block=previous_seconds,BORIS_time_s=actual,BORIS_time_error_s=clock['total_time_error_s'],
                BORIS_block_time_error_s=clock['block_time_error_s'])
            if not np.isfinite(list(row.values())).all() or row['R_ohm']<=0:raise RuntimeError('Invalid transport diagnostics')
            if writer is None:writer=csv.DictWriter(stream,fieldnames=list(row));writer.writeheader()
            writer.writerow(row);stream.flush();records.append(row)
            if on_sample is not None:on_sample(row,m,mpath)
            stop=(folder.parent/'STOP_REQUESTED').exists()
            if step*dt*1e12+1e-7>=next_checkpoint or step==schedule['end'] or stop:
                temporary=folder/'checkpoint_new.bsm';ns.savesim(str(temporary));replace_file(temporary,folder/'last_checkpoint.bsm')
                atomic_json(folder/'last_checkpoint.json',dict(step=step,time_ns=step*dt*1e9,protocol=vars(protocol)))
                next_checkpoint=(int(step*dt*1e12/config['checkpoint_ps'])+1)*config['checkpoint_ps']
            atomic_json(folder/'progress.json',dict(state='running',time_ns=step*dt*1e9,samples=len(records),
                elapsed_seconds=time.perf_counter()-start,R_ohm=info['R_ohm']))
            if stop:raise StopRequested('STOP_REQUESTED found; CSV and recovery state saved')
            if step==schedule['end']:break
            block=next_block(step,schedule);ns.editstagestop(0,'iter',block)
            mid=float(protocol.voltage((step+block/2)*dt))
            if mid!=last_voltage:adapter.inject(mid);last_voltage=mid
            before=time.perf_counter();ns.Run(0);previous_seconds=time.perf_counter()-before
            now=float(values(ns,'time')[0]);clock=check_time_advance(actual,now,step+block,block,dt)
            step+=block;actual=now
            if ns.disabletransportsolver()!=1:raise RuntimeError('Native transport unexpectedly enabled')
    ns.saveovf2('FM','M','bin8',str(folder/'final_M.ovf'));ns.saveovf2('FM','Jc','bin8',str(folder/'final_J.ovf'))
    ns.savesim(str(folder/'final.bsm'))
    response=np.array([r['R_ohm'] for r in records]);response=response/response[0]-1
    summary=dict(completed=True,duration_ns=step*dt*1e9,samples=len(records),
        initial_magnetization_sha256=digest,R0_ohm=records[0]['R_ohm'],
        response_min=float(response.min()),response_max=float(response.max()),final_response=float(response[-1]),
        elapsed_seconds=time.perf_counter()-start,
        max_BORIS_abs_net_over_I=max((abs(r['Net_I_A']/r['I_A']) for r in records if abs(r['I_A'])>1e-15),default=0.),
        max_cell_balance_relative_error=max(r['max_cell_balance_relative_error'] for r in records),
        max_abs_BORIS_time_error_s=max(abs(r['BORIS_time_error_s']) for r in records))
    atomic_json(folder/'summary.json',summary);atomic_json(folder/'progress.json',dict(state='complete',time_ns=step*dt*1e9,samples=len(records)))
    return summary
