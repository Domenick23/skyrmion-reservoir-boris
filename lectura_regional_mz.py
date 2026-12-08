"""Define la geometría y los instantes de muestreo de la lectura espacial."""
from pathlib import Path
import csv
import numpy as np


def regions(nx=6, ny=5, side_nm=20., gap_nm=20., film_nm=(500.,250.)):
    """Define una cuadrícula centrada de seis columnas en x y cinco filas en y."""
    size=np.array([nx,ny])*side_nm+(np.array([nx,ny])-1)*gap_nm
    origin=(np.array(film_nm)-size)/2
    if min(nx,ny)<1 or side_nm<=0 or gap_nm<0 or np.any(origin<0):
        raise ValueError('Invalid spatial readout geometry')
    result=[]
    for y in range(ny):
        for x in range(nx):
            a,b=origin+np.array([x,y])*(side_nm+gap_nm)
            result.append(dict(id=len(result),x0_nm=float(a),x1_nm=float(a+side_nm),
                               y0_nm=float(b),y1_nm=float(b+side_nm)))
    return result


def regional_mz(m,header,grid):
    """Promedia la componente z de la magnetización unitaria en cada región y en todas las capas z."""
    m=np.asarray(m)
    if m.ndim!=4 or m.shape[-1]!=3 or not np.isfinite(m).all():
        raise ValueError('Expected a finite OVF vector field (z,y,x,3)')
    norm=np.linalg.norm(m,axis=-1)
    if np.any(norm<=0):raise ValueError('Empty/nonmagnetic cells in the FM readout')
    mz=m[...,2]/norm
    coordinates=[]
    for axis,n in (('x',m.shape[2]),('y',m.shape[1])):
        step=float(header[axis+'stepsize'])*1e9
        first=float(header.get(axis+'base',float(header.get(axis+'min',0.))+step*1e-9/2))*1e9
        coordinates.append(first+np.arange(n)*step)
    values=[]
    for roi in grid:
        x=np.flatnonzero((coordinates[0]>=roi['x0_nm']-1e-7)&(coordinates[0]<roi['x1_nm']-1e-7))
        y=np.flatnonzero((coordinates[1]>=roi['y0_nm']-1e-7)&(coordinates[1]<roi['y1_nm']-1e-7))
        if not len(x) or not len(y):raise ValueError('Readout region is outside the magnetic mesh')
        values.append(float(mz[:,y[:,None],x].mean()))
    return np.array(values)


def homogeneous_order(grid):
    """Ordena las regiones agregando la más alejada del conjunto seleccionado, según la geometría."""
    xy=np.array([[(r['x0_nm']+r['x1_nm'])/2,(r['y0_nm']+r['y1_nm'])/2] for r in grid])
    chosen=[int(np.argmin(np.sum((xy-xy.mean(axis=0))**2,axis=1)))]
    while len(chosen)<len(grid):
        distance=np.min(np.sum((xy[:,None,:]-xy[chosen][None,:,:])**2,axis=2),axis=1)
        distance[chosen]=-1
        chosen.append(int(np.argmax(distance)))
    return chosen


def target_samples(protocol,offsets_ns,dt_s):
    offsets=np.asarray(offsets_ns,float)
    period_ns=protocol.period_s*1e9
    if offsets.ndim!=1 or not len(offsets) or not np.isfinite(offsets).all() or len(set(offsets))!=len(offsets) or np.any(offsets<0) or np.any(offsets>=period_ns):
        raise ValueError('Offsets must be distinct and inside [0, pulse period)')
    targets={}
    for k in range(len(protocol.sequence)):
        for j,offset in enumerate(offsets):
            seconds=(protocol.initial_delay_periods+k)*protocol.period_s+offset*1e-9
            step=int(round(seconds/dt_s))
            if not np.isclose(step*dt_s,seconds,atol=1e-22,rtol=1e-11):
                raise ValueError('Spatial sample times must align with magnetic dt')
            if step in targets:raise ValueError('Two spatial samples share a timestep')
            targets[step]=(k,j)
    return targets


class SpatialRecorder:
    """Guarda 30 valores regionales por pulso y desfase. Los mapas completos son opcionales."""
    def __init__(self,folder,protocol,dt_s,offsets_ns,grid,read_ovf,save_maps=False):
        self.folder=Path(folder);self.protocol=protocol;self.dt=dt_s
        self.offsets=list(offsets_ns);self.grid=grid;self.read=read_ovf
        self.targets=target_samples(protocol,offsets_ns,dt_s);self.count=0;self.seen=set()
        self.save_maps=save_maps
        if save_maps:(self.folder/'mz_snapshots').mkdir()
        self.stream=(self.folder/'spatial_mz.csv').open('w',newline='',encoding='utf-8')
        self.writer=csv.writer(self.stream)
        self.writer.writerow(['pulse_index','offset_index','offset_ns','time_ns','past_latent_present',
                              'present_Q','latent_Q','past_Q','map_file']+[f'mz_{r["id"]:02d}' for r in grid])
        self.stream.flush()

    def sample(self,row):
        step=int(round(row['time_s']/self.dt))
        if step not in self.targets:return
        if step in self.seen:raise ValueError('Duplicate spatial sample')
        m,header=self.read(self.folder/'train/live_M.ovf')
        values=regional_mz(m,header,self.grid)
        k,j=self.targets[step];sequence=self.protocol.sequence
        map_file=''
        if self.save_maps:
            map_file=f'mz_snapshots/pulse_{k:03d}_offset_{j:02d}.npz'
            path=self.folder/map_file;temporary=path.with_suffix('.tmp')
            import json
            with temporary.open('wb') as stream:
                np.savez_compressed(stream,mz=(m[...,2]/np.linalg.norm(m,axis=-1)).astype(np.float32),
                    header_json=json.dumps(header),pulse_index=k,offset_index=j,offset_ns=self.offsets[j],time_ns=step*self.dt*1e9)
            temporary.replace(path)
        labels=[int(sequence[k-lag]=='Q') if k>=lag else '' for lag in (0,1,2)]
        self.writer.writerow([k,j,self.offsets[j],step*self.dt*1e9,sequence[max(0,k-2):k+1],*labels,map_file,*values])
        self.stream.flush();self.count+=1;self.seen.add(step)

    def close(self,complete=False):
        self.stream.close()
        if complete and self.seen!=set(self.targets):
            raise RuntimeError(f'Missing spatial samples: {self.count}/{len(self.targets)}')


def load_spatial(folder,manifest):
    """Verifica la correspondencia entre muestras, tiempos, etiquetas e identificadores de región."""
    sequence=manifest['protocol']['sequence'];offsets=manifest['spatial']['offsets_ns']
    count=len(manifest['spatial']['regions']);period=1/manifest['protocol']['frequency_ghz']
    x=np.full((len(sequence),len(offsets),count),np.nan)
    with (Path(folder)/'spatial_mz.csv').open(encoding='utf-8') as stream:
        for row in csv.DictReader(stream):
            k,j=int(row['pulse_index']),int(row['offset_index'])
            if not 0<=k<len(sequence) or not 0<=j<len(offsets) or np.isfinite(x[k,j]).any():
                raise ValueError('Out-of-range or duplicate spatial row')
            expected=(manifest['protocol']['initial_delay_periods']+k)*period+offsets[j]
            if row['past_latent_present']!=sequence[max(0,k-2):k+1]:
                raise ValueError('Spatial history does not match saved sequence')
            if manifest['spatial'].get('save_mz_maps',False):
                expected_map=f'mz_snapshots/pulse_{k:03d}_offset_{j:02d}.npz'
                if row.get('map_file')!=expected_map or not (Path(folder)/expected_map).is_file():
                    raise ValueError('Missing sampled mz map')
            if abs(float(row['time_ns'])-expected)>1e-7 or abs(float(row['offset_ns'])-offsets[j])>1e-10:
                raise ValueError('Spatial timestamp/offset does not match pulse schedule')
            for lag,name in enumerate(('present_Q','latent_Q','past_Q')):
                expected_label=str(int(sequence[k-lag]=='Q')) if k>=lag else ''
                if row[name]!=expected_label:raise ValueError('Spatial labels do not match saved sequence')
            x[k,j]=[float(row[f'mz_{q:02d}']) for q in range(count)]
    if not np.isfinite(x).all() or np.max(abs(x))>1+1e-10:
        raise ValueError('Incomplete/nonfinite/out-of-range spatial magnetization data')
    return x
