"""Frozen Voronoi extraction and paired uniform-to-Gaussian DMI conversion.

Pure file/array operations: importing this module never connects to BORIS.
"""
from pathlib import Path
import hashlib,re
import numpy as np
from scipy.special import ndtri


def extract_saved_grains(source):
    """Read the exact native 3.80 Voronoi scaling field; do not regenerate geometry."""
    data=Path(source).read_bytes()
    if not data.startswith(b'Boris simulation file version 380\n'):
        raise ValueError('Expected a BORIS 3.80 frozen equilibrium')
    matches=re.finditer(rb'start complex type\nD\nvalue_at_0K\n([^\n]+)\ncurrent_value\n([^\n]+)\n',data)
    candidates=[]
    for match in matches:
        begin=data.find(b'\ns_scaling\n',match.end())+1
        header=re.match(rb's_scaling\n(\d+), (\d+), (\d+)\nbin data\n(\d+)\n',data[begin:begin+120])
        if header is None:continue
        nx,ny,nz,nbytes=map(int,header.groups());start=begin+header.end()
        suffix=data[start+nbytes:start+nbytes+350]
        info=re.search(rb's_scaling_info\n(vor2D;[^\n]+)',suffix)
        if info is None or (nz,ny,nx)!=(1,250,500):continue
        if nbytes!=nx*ny*nz*8:raise ValueError('Invalid stored scalar-array length')
        scaling=np.frombuffer(data,dtype='<f8',count=nx*ny*nz,offset=start).copy().reshape(nz,ny,nx)
        candidates.append((float(match.group(1)),scaling,info.group(1).decode()))
    if len(candidates)!=1:raise ValueError('Expected exactly one FM DMI Voronoi field')
    base,scaling,info=candidates[0]
    if not np.isfinite(scaling).all() or scaling.min()<.6-1e-12 or scaling.max()>1.4+1e-12:
        raise ValueError('Expected the original bounded 0.6..1.4 DMI multipliers')
    return base,scaling,dict(source_sha256=hashlib.sha256(data).hexdigest(),native_generator=info)


def gaussian_from_uniform(scaling,relative_sigma=.4,low=.6,high=1.4):
    """Probability integral transform, one value per original grain.

    U=(s-low)/(high-low), Z=Phi^-1(U), s_new=1+relative_sigma*Z.
    This preserves grain geometry and the rank ordering of stronger/weaker DMI.
    Gaussian tails and possible sign reversals are retained; no DMI clipping.
    """
    if not np.isfinite(relative_sigma) or relative_sigma<=0:raise ValueError('Positive finite Gaussian standard deviation required')
    values,labels=np.unique(np.asarray(scaling,float),return_inverse=True)
    if not np.isfinite(values).all() or values.min()<low-1e-12 or values.max()>high+1e-12:
        raise ValueError('Source multipliers outside the specified uniform support')
    u=(values-low)/(high-low)
    clipped=np.clip(u,1e-12,1-1e-12)
    gaussian=1+relative_sigma*ndtri(clipped)
    field=gaussian[labels].reshape(scaling.shape)
    return field,labels.reshape(scaling.shape),values,gaussian,dict(
        conversion='Inverse-normal CDF of saved uniform grain values; same geometry and rank order',
        relative_sigma_target=relative_sigma,relative_variance_target=relative_sigma**2,
        old_grain_mean=float(values.mean()),old_grain_std=float(values.std()),
        gaussian_grain_mean=float(gaussian.mean()),gaussian_grain_std=float(gaussian.std()),
        gaussian_area_mean=float(field.mean()),gaussian_area_std=float(field.std()),
        gaussian_min=float(gaussian.min()),gaussian_max=float(gaussian.max()),
        grain_count=len(values),negative_multiplier_grains=int(np.count_nonzero(gaussian<0)),
        endpoint_probability_regularizations=int(np.count_nonzero(clipped!=u)))


def core_motion(initial,final):
    """Approximate negative-mz core tracking, not a topological-charge calculation."""
    from scipy.ndimage import label,center_of_mass
    from scipy.optimize import linear_sum_assignment
    def positions(m):
        normalized=m/np.linalg.norm(m,axis=-1)[...,None]
        mz=normalized[...,2].mean(axis=0)
        labels,n=label(mz<0,structure=np.ones((3,3)));count=np.bincount(labels.ravel())
        ids=[i for i in range(1,n+1) if count[i]>=5]
        xy=np.array(center_of_mass(np.maximum(-mz,0),labels,ids)).reshape(-1,2)
        return normalized,xy  # Source magnetic xy spacing is exactly 1 nm.
    a,pa=positions(initial);b,pb=positions(final)
    result=dict(initial_negative_mz_components=len(pa),final_negative_mz_components=len(pb),
                unit_M_difference_RMS=float(np.sqrt(np.mean(np.sum((a-b)**2,axis=-1)))))
    if len(pa) and len(pb):
        distance=np.linalg.norm(pa[:,None,:]-pb[None,:,:],axis=-1)
        i,j=linear_sum_assignment(distance);d=distance[i,j]
        result.update(median_matched_core_shift_nm=float(np.median(d)),max_matched_core_shift_nm=float(d.max()))
    return result
