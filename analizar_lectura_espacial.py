"""Ajusta y evalúa los modelos lineales con la magnetización regional guardada. Se ejecuta sin BORIS."""
from pathlib import Path
import argparse
import csv
import hashlib
import json
import os
import time
from datetime import datetime,timezone
for _key in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS'):
    os.environ[_key]='1'
import numpy as np
import joblib
import sklearn
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from matplotlib.colors import Normalize
from lectura_regional_mz import load_spatial,homogeneous_order

TASKS=('present','latent','past')
SPANISH=('Presente','Latente','Pasado')


def save_json(path,data):
    path.write_text(json.dumps(data,indent=2,allow_nan=False),encoding='utf-8')


def write_rows(path,rows):
    with path.open('w',newline='',encoding='utf-8') as stream:
        writer=csv.DictWriter(stream,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)


def make_splits(index,triples,settings):
    if settings['exclude_initial_pulses']<4 or settings['purge_pulses']<2:
        raise ValueError('Keep the first-four-pulse exclusion and at least a two-pulse purge')
    pool=np.flatnonzero(index<settings['train_pool_end'])
    test=np.flatnonzero(index>=settings['train_pool_end']+settings['purge_pulses'])
    categories=sorted(set(triples))
    groups={c:pool[triples[pool]==c] for c in categories}
    if len(categories)!=8 or any(len(g)==0 for g in groups.values()) or not len(test):
        raise ValueError('Need all eight histories in the early training pool and later test examples')
    rng=np.random.default_rng(settings['training_seed']);selections=[]
    for _ in range(settings['repeats']):
        train=np.array([rng.choice(groups[c]) for c in categories])
        train_history={p for i in train for p in range(int(index[i])-2,int(index[i])+1)}
        test_history={p for i in test for p in range(int(index[i])-2,int(index[i])+1)}
        if train_history.intersection(test_history):raise ValueError('Training/test histories overlap')
        selections.append(train)
    return pool,test,selections


def grid_plot(ax,m,header,grid):
    norm=np.linalg.norm(m,axis=-1)
    mz=np.mean(m[...,2]/norm,axis=0)
    dx=float(header['xstepsize'])*1e9;dy=float(header['ystepsize'])*1e9
    xmin=float(header.get('xmin',0))*1e9;ymin=float(header.get('ymin',0))*1e9
    im=ax.imshow(mz,origin='lower',extent=(xmin,xmin+m.shape[2]*dx,ymin,ymin+m.shape[1]*dy),
                 cmap='RdBu_r',vmin=-1,vmax=1,interpolation='nearest')
    for roi in grid:
        ax.add_patch(Rectangle((roi['x0_nm'],roi['y0_nm']),roi['x1_nm']-roi['x0_nm'],roi['y1_nm']-roi['y0_nm'],
                               facecolor='white',alpha=.3,edgecolor='black',lw=1))
        ax.text((roi['x0_nm']+roi['x1_nm'])/2,(roi['y0_nm']+roi['y1_nm'])/2,str(roi['id']+1),
                fontsize=6,ha='center',va='center',color='black')
    ax.set(xlabel='x (nm)',ylabel='y (nm)',title='(a) 30 regiones de lectura: 6 columnas × 5 filas')
    return im


def curve_plot(ax,summary,task,offsets,cmap,norm):
    for j,offset in enumerate(offsets):
        rows=[r for r in summary if r['offset_index']==j]
        n=np.array([r['N'] for r in rows]);mean=np.array([r[task+'_mean'] for r in rows])*100
        std=np.array([r[task+'_std'] for r in rows])*100
        color=cmap(norm(offset))
        ax.plot(n,mean,color=color,lw=1.05,label=f'{offset:g} ns')
        ax.fill_between(n,np.maximum(0,mean-std),np.minimum(100,mean+std),color=color,alpha=.045)
    q=TASKS.index(task)
    ax.set(xlabel='Elementos de lectura, N',ylabel='Tasa de reconocimiento (%)',xlim=(1,30),ylim=(0,102),
           title=f'({chr(ord("b")+q)}) Pulso {SPANISH[q].lower()}')
    ax.axhline(50,color='gray',ls='--',lw=.6);ax.grid(alpha=.16)


def save_figure(fig,output,name):
    for extension in ('png','svg'):fig.savefig(output/(name+'.'+extension),dpi=200)
    plt.close(fig)


def plot_results(run,output,manifest,summary,read_ovf):
    m,header=read_ovf(run/'train/initial_M.ovf')
    offsets=manifest['spatial']['offsets_ns'];grid=manifest['spatial']['regions']
    norm=Normalize(min(offsets),max(offsets));cmap=plt.get_cmap('rainbow')
    fig,ax=plt.subplots(figsize=(10,5),constrained_layout=True)
    im=grid_plot(ax,m,header,grid);fig.colorbar(im,ax=ax,label=r'$m_z$')
    save_figure(fig,output,'regiones_lectura')
    for task in TASKS:
        fig,ax=plt.subplots(figsize=(8,5),constrained_layout=True)
        curve_plot(ax,summary,task,offsets,cmap,norm)
        fig.colorbar(plt.cm.ScalarMappable(norm=norm,cmap=cmap),ax=ax,label='Desfase desde el inicio del pulso (ns)',ticks=offsets)
        save_figure(fig,output,'fig6'+chr(ord('b')+TASKS.index(task))+'_'+task+'_es')
    fig,axes=plt.subplots(2,2,figsize=(13,9),layout='constrained')
    im=grid_plot(axes[0,0],m,header,grid);fig.colorbar(im,ax=axes[0,0],label=r'$m_z$',shrink=.7)
    for ax,task in zip((axes[0,1],axes[1,0],axes[1,1]),TASKS):curve_plot(ax,summary,task,offsets,cmap,norm)
    fig.colorbar(plt.cm.ScalarMappable(norm=norm,cmap=cmap),ax=list(axes.ravel()),location='bottom',
                 label='Desfase desde el inicio del pulso (ns)',ticks=offsets,shrink=.7,aspect=45)
    fig.suptitle('Lectura espacial con transporte MicMag2 · 400 ns · 86 mV\n'
                 'Primeros 4 pulsos excluidos · 8 ejemplos de entrenamiento · 318 de evaluación',fontsize=13)
    save_figure(fig,output,'lectura_espacial')


def analyze(run,read_ovf):
    start=time.perf_counter();run=Path(run)
    manifest=json.loads((run/'experiment.json').read_text(encoding='utf-8'))
    complete=json.loads((run/'acquisition_complete.json').read_text(encoding='utf-8'))
    sha=hashlib.sha256((run/'spatial_mz.csv').read_bytes()).hexdigest()
    if not complete.get('completed') or complete['spatial_csv_sha256']!=sha:
        raise ValueError('Acquisition is incomplete or its spatial CSV has changed')
    settings=manifest['learning'];sequence=manifest['protocol']['sequence']
    if len(sequence)!=400:raise ValueError('Expected the full 400-pulse experiment')
    if settings['repeats']<1 or settings['svm_c']<=0:raise ValueError('Positive repeat count and C required')
    full=load_spatial(run,manifest)
    index=np.arange(max(2,settings['exclude_initial_pulses']),len(sequence))
    x=full[index]
    triples=np.array([sequence[k-2:k+1] for k in index])
    y=np.array([[int(sequence[k-lag]=='Q') for lag in (0,1,2)] for k in index])
    order=np.array(manifest['spatial']['subset_order'])
    if not np.array_equal(order,homogeneous_order(manifest['spatial']['regions'])):
        raise ValueError('Saved subset order does not match the geometry-only rule')
    pool,test,selections=make_splits(index,triples,settings)
    output=run/'analysis'/('run_'+datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S_%fZ'));output.mkdir(parents=True)
    save_json(output/'experiment_used.json',manifest)
    np.savez_compressed(output/'prepared_spatial_features.npz',X_all_regions=x,Y=y,pulse_index=index,
                        triples=triples,subset_order=order,offsets_ns=manifest['spatial']['offsets_ns'])
    choices=[dict(repeat=r,triplet=triples[i],pulse_index=int(index[i])) for r,train in enumerate(selections) for i in train]
    write_rows(output/'training_examples.csv',choices)
    results=[];predictions=[];saved_models={}
    for j,offset in enumerate(manifest['spatial']['offsets_ns']):
        for n in range(1,len(order)+1):
            features=x[:,j,:][:,order[:n]]
            for repeat,train in enumerate(selections):
                row=dict(offset_index=j,offset_ns=offset,N=n,repeat=repeat,train_examples=8,test_examples=len(test))
                predicted=np.zeros((len(test),3),int);models=[]
                for q,task in enumerate(TASKS):
                    if not np.array_equal(np.bincount(y[train,q],minlength=2),[4,4]):raise ValueError('Unbalanced eight-example labels')
                    model=make_pipeline(StandardScaler(),SVC(kernel='linear',C=settings['svm_c'],tol=1e-6))
                    model.fit(features[train],y[train,q]);predicted[:,q]=model.predict(features[test])
                    row[task+'_accuracy']=float(np.mean(predicted[:,q]==y[test,q]))
                    row[task+'_train_accuracy']=float(np.mean(model.predict(features[train])==y[train,q]))
                    models.append(model)
                row['joint_accuracy']=float(np.mean(np.all(predicted==y[test],axis=1)));results.append(row)
                if n==len(order) and repeat==0:
                    saved_models[str(offset)]=models
                    predictions.extend(dict(offset_ns=offset,pulse_index=int(index[i]),
                        **{'true_'+t:int(y[i,q]) for q,t in enumerate(TASKS)},
                        **{'predicted_'+t:int(predicted[k,q]) for q,t in enumerate(TASKS)}) for k,i in enumerate(test))
        print(f'Offset {offset:g} ns: all 1..{len(order)} readout counts complete',flush=True)
    summary=[]
    for j,offset in enumerate(manifest['spatial']['offsets_ns']):
        for n in range(1,len(order)+1):
            selected=[r for r in results if r['offset_index']==j and r['N']==n]
            row=dict(offset_index=j,offset_ns=offset,N=n)
            for task in (*TASKS,'joint'):
                scores=np.array([r[task+'_accuracy'] for r in selected])
                row[task+'_mean']=float(scores.mean());row[task+'_std']=float(scores.std(ddof=1)) if len(scores)>1 else 0.
            summary.append(row)
    write_rows(output/'accuracy_runs.csv',results);write_rows(output/'accuracy_summary.csv',summary)
    write_rows(output/'predictions_N30_repeat0.csv',predictions)
    joblib.dump(dict(models=saved_models,subset_order=order,tasks=TASKS),output/'readouts_N30_repeat0.joblib')
    write_rows(output/'region_subsets.csv',[dict(N=n,region_ids_1_based=' '.join(str(q+1) for q in order[:n])) for n in range(1,len(order)+1)])
    plot_results(run,output,manifest,summary,read_ovf)
    info=dict(completed=True,source_spatial_sha256=sha,usable_examples=len(index),first_usable_pulse=int(index[0]),
        candidate_training_examples=len(pool),training_examples_per_trial=8,test_examples=len(test),
        first_test_pulse=int(index[test[0]]),last_test_pulse=int(index[test[-1]]),
        svm_kernel='linear',svm_C=settings['svm_c'],repeats=settings['repeats'],training_seed=settings['training_seed'],
        standardization='Fitted only on the eight training rows; applied unchanged to test rows',
        feature_definition='Regional mean mz at ONE offset in the present pulse; no concatenation across times or previous pulses',
        subset_rule='Nested farthest-point geometry-only order, centre first; no test-label selection',
        bands='Standard deviation across training selections, not confidence intervals',
        test_labels_used_for_tuning=False,BORIS_connection=False,fit_count=len(results)*3,
        elapsed_seconds=time.perf_counter()-start,versions=dict(numpy=np.__version__,sklearn=sklearn.__version__),
        script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    save_json(output/'analysis_metadata.json',info)
    (run/'analysis/latest_run.txt').write_text(str(output),encoding='utf-8')
    print(json.dumps(dict(output=str(output),**info),indent=2));return output


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--run-dir',type=Path,required=True)
    args=parser.parse_args()
    # The OVF parser has no connection side effects; no transport solver is run.
    import sys
    here=Path(__file__).resolve().parent
    project=here
    sys.path.insert(0,str(project))
    from transport_solver import read_ovf
    analyze(args.run_dir,read_ovf)
