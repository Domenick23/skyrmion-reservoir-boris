"""Pure map/statistical and magnetic-texture analysis for a paired DMI sweep.

Lengths in this module's texture metrics are nm: magnetic xy cells are 1 nm.
Core centroids are an operational displacement metric, not an energy barrier.
"""
from pathlib import Path
import numpy as np
from scipy.special import ndtri
from scipy.ndimage import label, center_of_mass
from scipy.optimize import linear_sum_assignment
from gaussian_dmi import extract_saved_grains

D0 = -3e-3
CORE_MIN_AREA = 5
CORE_MIN_ABS_CHARGE = .2  # A skyrmion's mz<0 half normally carries about |Q|/2.


def fixed_pattern(source):
    base, old, info = extract_saved_grains(source)
    if not np.isclose(base, D0, rtol=1e-12, atol=0):
        raise ValueError('Expected original base D=-0.003 J/m2')
    values, labels = np.unique(old, return_inverse=True)
    p = (values-.6)/.8
    raw_grain = ndtri(np.clip(p, 1e-12, 1-1e-12))
    raw = raw_grain[labels].reshape(old.shape)
    mean, std = float(raw.mean()), float(raw.std())
    z_grain = (raw_grain-mean)/std
    z = z_grain[labels].reshape(old.shape)
    return dict(z=z, z_grain=z_grain, labels=labels.reshape(old.shape),
                source_info=info, area_centering_mean=mean, area_centering_std=std,
                endpoint_regularizations=int(np.count_nonzero((p<=0)|(p>=1))))


def scaling_map(pattern, sigma_mJ_per_m2):
    sigma = float(sigma_mJ_per_m2)
    if not np.isfinite(sigma) or sigma < 0:
        raise ValueError('Nonnegative finite DMI standard deviation required')
    relative = sigma/3.
    field = 1+relative*pattern['z']
    grains = 1+relative*pattern['z_grain']
    physical_mj = D0*field*1000
    return field, dict(D0_J_per_m2=D0, sigma_D_target_mJ_per_m2=sigma,
        relative_sigma=relative, spatial_mean_D_mJ_per_m2=float(physical_mj.mean()),
        spatial_std_D_mJ_per_m2=float(physical_mj.std()),
        D_min_mJ_per_m2=float(physical_mj.min()), D_max_mJ_per_m2=float(physical_mj.max()),
        grain_count=len(grains), opposite_sign_grains=int(np.count_nonzero(grains<0)),
        opposite_sign_area_fraction=float(np.mean(field<0)),
        normalization='Same inverse-CDF grain pattern, area-centred and unit-area-variance; no tail clipping')


def unit_layer(m):
    a = np.asarray(m, float)
    if a.shape != (1, 250, 500, 3):
        raise ValueError('Expected the original 1 nm magnetic grid (1,250,500,3)')
    norm = np.linalg.norm(a[0], axis=-1)
    if not np.isfinite(a).all() or np.any(norm<=0):
        raise ValueError('Invalid or empty magnetic cell')
    return a[0]/norm[..., None]


def solid_angle_density(unit):
    """Berg-Luescher solid angles on two triangles per open-boundary plaquette.

    The plaquette charge is shared equally by its four vertices. Q need not
    be an integer because the film has open boundaries and DMI edge tilts.
    """
    def angle(a, b, c):
        triple = np.einsum('...i,...i->...', a, np.cross(b, c))
        denominator = 1+np.einsum('...i,...i->...', a, b)+np.einsum('...i,...i->...', b, c)+np.einsum('...i,...i->...', c, a)
        return 2*np.arctan2(triple, denominator)
    a, b, c, d = unit[:-1, :-1], unit[:-1, 1:], unit[1:, 1:], unit[1:, :-1]
    plaquette = (angle(a, b, c)+angle(a, c, d))/(4*np.pi)
    sites = np.zeros(unit.shape[:2])
    for y, x in ((slice(None,-1),slice(None,-1)), (slice(None,-1),slice(1,None)),
                 (slice(1,None),slice(1,None)), (slice(1,None),slice(None,-1))):
        sites[y, x] += plaquette/4
    return sites


def texture_features(m):
    a = unit_layer(m); mz = a[..., 2]; density = solid_angle_density(a)
    labels, n = label(mz<0, structure=np.ones((3,3)))
    counts = np.bincount(labels.ravel(), minlength=n+1)
    charge = np.bincount(labels.ravel(), weights=density.ravel(), minlength=n+1)
    raw_ids = [i for i in range(1, n+1) if counts[i]>=CORE_MIN_AREA]
    ids = [i for i in raw_ids if abs(charge[i])>=CORE_MIN_ABS_CHARGE]
    centres = np.array(center_of_mass(np.maximum(-mz,0), labels, ids)).reshape(-1,2)+.5 if ids else np.empty((0,2))
    return dict(Q=float(density.sum()), negative_mz_components=len(raw_ids),
                core_count=len(ids), positions_yx_nm=centres.tolist(),
                core_half_charges=[float(charge[i]) for i in ids],
                core_areas_nm2=[int(counts[i]) for i in ids])


def compare_features(a, b):
    pa = np.array(a['positions_yx_nm']).reshape(-1,2)
    pb = np.array(b['positions_yx_nm']).reshape(-1,2)
    report = dict(reference_core_count=len(pa), target_core_count=len(pb),
                  same_core_count=len(pa)==len(pb), Q_change=b['Q']-a['Q'])
    if len(pa) and len(pb):
        distance = np.linalg.norm(pa[:,None,:]-pb[None,:,:], axis=-1)
        i, j = linear_sum_assignment(distance); shift = distance[i,j]
        report.update(matched_cores=len(i), max_shift_nm=float(shift.max()),
            rms_shift_nm=float(np.sqrt(np.mean(shift**2))),
            p95_shift_nm=float(np.percentile(shift,95)), median_shift_nm=float(np.median(shift)),
            shifted_over_1nm=int(np.count_nonzero(shift>1)),
            matching_yx_nm=np.column_stack((pa[i],pb[j],shift)).tolist())
    return report


def compare_fields(a, b):
    return float(np.sqrt(np.mean(np.sum((unit_layer(a)-unit_layer(b))**2,axis=-1))))


def rank_cases(reports):
    """Best tested operational pinning, prioritizing worst core displacement.

    Qualify only approximately retained fabrics and stable zero-drive controls.
    The primary score is the worst of the two driven-vs-control maximum shifts.
    These are finite-pulse displacements, not measured depinning thresholds.
    """
    eligible = [r for r in reports if r.get('eligible_for_ranking')]
    return sorted(eligible, key=lambda r:(r['score_max_excess_shift_nm'],
                  r['score_rms_excess_shift_nm'],r['score_max_total_shift_nm']))
