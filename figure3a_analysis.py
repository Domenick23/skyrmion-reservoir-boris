"""Offline plots and validation for conservative BORIS transport experiments.

These functions read saved outputs; they never connect to or modify BORIS.
Existing Figure 3(a) curves, CSV columns, normalization, and comparison metrics
are retained. Pass output_dir explicitly to avoid relying on the working folder.
"""
from pathlib import Path
import csv
import json
import numpy as np
from transport_solver import read_ovf

def coupled_analysis(args, *, output_dir):
    OUT = Path(output_dir)
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    summaries = []
    for path in OUT.glob('*_coupled_summary.json'):
        summaries.append(json.loads(path.read_text(encoding='utf-8')))
    (OUT / 'coupled_summaries.json').write_text(json.dumps(summaries, indent=2), encoding='utf-8')
    on_path = OUT / 'coupled_fastcheck_final_M.ovf'
    off_path = OUT / 'coupled_zero_final_M.ovf'
    if on_path.exists() and off_path.exists():
        (on, _) = read_ovf(on_path)
        (off, _) = read_ovf(off_path)
        (initial, _) = read_ovf(OUT / 'tight_sor19_amr200p0_M.ovf')

        def rms_m(a, b):
            return float(np.sqrt(np.mean(np.sum((a - b) ** 2, axis=-1))) / 956000.0)
        stimulus = {'positive_current_M_response_RMS_over_Ms': rms_m(on, initial), 'zero_current_M_response_RMS_over_Ms': rms_m(off, initial), 'positive_vs_zero_M_difference_RMS_over_Ms': rms_m(on, off)}
        (OUT / 'coupled_STT_control.json').write_text(json.dumps(stimulus, indent=2), encoding='utf-8')
    reference_tag = args.reference_tag
    comparisons = []
    if reference_tag:
        reference_config = json.loads((OUT / (reference_tag + '_coupled_config.json')).read_text(encoding='utf-8'))
        reference = list(csv.DictReader((OUT / (reference_tag + '_coupled.csv')).open(encoding='utf-8')))
        tr = np.array([float(row['time_s']) for row in reference])
        rr = np.array([float(row['R_ohm']) for row in reference])
        (mr, _) = read_ovf(OUT / (reference_tag + '_final_M.ovf'))
        (fig, axes) = plt.subplots(2, 1, figsize=(10, 7), constrained_layout=True)
        for summary in summaries:
            tag = summary['tag']
            config = json.loads((OUT / (tag + '_coupled_config.json')).read_text(encoding='utf-8'))
            if any((config[key] != reference_config[key] for key in ['drive', 'frequency_ghz', 'voltage', 'amr'])):
                continue
            if summary['duration_ps'] != float(reference[-1]['time_s']) * 1000000000000.0 and abs(summary['duration_ps'] - tr[-1] * 1000000000000.0) > 1e-08:
                continue
            if config.get("transport_model", "scalar") != reference_config.get("transport_model", "scalar"):
                continue
            rows = list(csv.DictReader((OUT / (tag + '_coupled.csv')).open(encoding='utf-8')))
            t = np.array([float(row['time_s']) for row in rows])
            r = np.array([float(row['R_ohm']) for row in rows])
            (mm, _) = read_ovf(OUT / (tag + '_final_M.ovf'))
            difference = np.linalg.norm(mm - mr, axis=-1) / 956000.0
            comparison = {'tag': tag, 'reference': reference_tag, 'update_ps': summary['update_ps'], 'dt_fs': summary['dt_fs'], 'max_R_relative_difference_at_own_samples': float(np.max(abs(r - np.interp(t, tr, rr)) / np.interp(t, tr, rr))), 'final_M_RMS_difference_over_Ms': float(np.sqrt(np.mean(difference ** 2))), 'final_M_max_difference_over_Ms': float(difference.max())}
            comparisons.append(comparison)
            axes[0].plot(t * 1000000000000.0, r, label=tag)
            axes[1].semilogy(t * 1000000000000.0, [max(abs(float(row['Net_I_A']) / float(row['I_A'])), 1e-16) if abs(float(row['I_A'])) > 1e-15 else np.nan for row in rows], label=tag)
        axes[0].set(ylabel='Resistance (ohm)', title='Conservative transport coupled to BORIS')
        axes[1].set(xlabel='Time (ps)', ylabel='BORIS |Net I / I|')
        for ax in axes:
            ax.grid(alpha=0.25)
            ax.legend(fontsize=8)
        fig.savefig(OUT / (reference_tag + '_comparison.png'), dpi=170)
        plt.close(fig)
        (OUT / (reference_tag + '_convergence.json')).write_text(json.dumps(comparisons, indent=2), encoding='utf-8')
    print(json.dumps({'summaries': summaries, 'comparisons': comparisons}, indent=2), flush=True)

def coupled_plot(args, *, output_dir):
    OUT = Path(output_dir)
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    path = OUT / (args.tag + '_coupled.csv')
    rows = list(csv.DictReader(path.open(encoding='utf-8')))

    def column(name):
        return np.array([float(row[name]) for row in rows])
    t = column('time_s') * 1000000000.0
    voltage = column('V_V')
    current = column('I_A')
    net = column('Net_I_A')
    ratio = np.divide(abs(net), abs(current), out=np.full_like(net, np.nan), where=abs(current) > 1e-15)
    (fig, axes) = plt.subplots(2, 2, figsize=(12, 7), constrained_layout=True)
    axes[0, 0].step(t, voltage * 1000.0, where='post')
    axes[0, 0].set(ylabel='Voltage (mV)', title='Applied voltage')
    axes[0, 1].plot(t, current * 1000000.0, label='BORIS readout')
    axes[0, 1].plot(t, column('I_conservative_A') * 1000000.0, '--', label='Conservative solver')
    axes[0, 1].set(ylabel='Current (µA)', title='Terminal current')
    axes[0, 1].legend(fontsize=9)
    axes[1, 0].plot(t, column('R_ohm'))
    axes[1, 0].set(ylabel='Resistance (ohm)', title='Evolving magnetic texture')
    if np.isfinite(ratio).any():
        axes[1, 1].semilogy(t, np.where(ratio > 0, ratio, np.nan))
    else:
        axes[1, 1].text(0.5, 0.5, 'Zero-current control', ha='center', va='center', transform=axes[1, 1].transAxes)
    axes[1, 1].set(ylabel='|Net I / I|', title='BORIS current balance')
    for ax in axes.flat:
        ax.set_xlabel('Time (ns)')
        ax.grid(alpha=0.25)
    fig.suptitle(args.tag)
    fig.savefig(OUT / (args.tag + '_result.png'), dpi=180)
    plt.close(fig)
    (magnetization, _) = read_ovf(OUT / (args.tag + '_final_M.ovf'))
    (j, meta) = read_ovf(OUT / (args.tag + '_final_J.ovf'))
    last_i = current[-1]
    flux = j[..., 0].sum(axis=(0, 1)) * float(meta['ystepsize']) * float(meta['zstepsize'])
    relative_flux = float(np.max(abs(flux[70:430] - last_i)) / abs(last_i)) if abs(last_i) > 1e-15 else 0.0 if np.max(abs(flux[70:430])) <= 1e-15 else float('inf')
    magnitude = np.linalg.norm(magnetization, axis=-1)
    validation = {'tag': args.tag, 'last_time_s': float(t[-1] * 1e-09), 'rows': len(rows), 'max_BORIS_abs_net_over_I': float(np.nanmax(ratio)) if np.isfinite(ratio).any() else None, 'max_imported_I_relative_error': float(np.max(abs(current - column('I_conservative_A'))) / max(np.max(abs(current)), 1e-30)), 'final_interior_flux_relative_mismatch': relative_flux, 'final_M_magnitude_relative_error': float(np.max(abs(magnitude / 956000.0 - 1))), 'all_data_finite': bool(all((np.isfinite(column(name)).all() for name in rows[0])))}
    if not validation['all_data_finite'] or relative_flux > 1e-06:
        raise RuntimeError('Coupled result verification failed')
    (OUT / (args.tag + '_validation.json')).write_text(json.dumps(validation, indent=2), encoding='utf-8')
    (fig, ax) = plt.subplots(figsize=(10, 5), constrained_layout=True)
    image = ax.imshow(magnetization[..., 2].mean(axis=0) / 956000.0, origin='lower', extent=[0, 500, 0, 250], vmin=-1, vmax=1, cmap='RdBu_r')
    fig.colorbar(image, ax=ax, label='M_z / M_s')
    ax.set(xlabel='x (nm)', ylabel='y (nm)', title='Magnetization after ' + str(t[-1]) + ' ns')
    fig.savefig(OUT / (args.tag + '_magnetization.png'), dpi=180)
    plt.close(fig)
    mean_j = j.mean(axis=0)
    inplane_j = np.hypot(mean_j[..., 0], mean_j[..., 1]) / 1000000000000.0
    (fig, ax) = plt.subplots(figsize=(10, 5), constrained_layout=True)
    image = ax.imshow(inplane_j, origin='lower', extent=[0, 500, 0, 250], cmap='inferno', vmin=0)
    fig.colorbar(image, ax=ax, label='In-plane current density (10^12 A/m²)')
    ax.set(xlabel='x (nm)', ylabel='y (nm)', title='Final current density, averaged through thickness')
    fig.savefig(OUT / (args.tag + '_current_density.png'), dpi=180)
    plt.close(fig)
    print(json.dumps(validation, indent=2), flush=True)

def figure3a_plot(args, *, output_dir):
    """Plot unscaled R/R0-1, including a virtual linear-response resistance at V=0.
    R is computed on frozen M, so the zero-voltage probe never drives the texture.
    """
    OUT = Path(output_dir)
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    rows = list(csv.DictReader((OUT / (args.tag + '_coupled.csv')).open(encoding='utf-8')))
    column = lambda name: np.array([float(row[name]) for row in rows])
    t = column('time_s') * 1000000000.0
    r = column('R_ohm')
    r0 = r[0]
    response = r / r0 - 1
    v = column('V_V') * 1000.0
    config = json.loads((OUT / (args.tag + '_coupled_config.json')).read_text(encoding='utf-8'))
    period_ns = 1 / config['frequency_ghz']
    model_name = "tensor AMR" if config.get("transport_model", "scalar") == "tensor" else "scalar AMR"
    model_label = "BORIS + conservative " + model_name
    control_t = None
    control_response = None
    control_rows = None
    if args.reference_tag:
        control_rows = list(csv.DictReader((OUT / (args.reference_tag + '_coupled.csv')).open(encoding='utf-8')))
        control_t = np.array([float(row['time_s']) * 1000000000.0 for row in control_rows])
        control_r = np.array([float(row['R_ohm']) for row in control_rows])
        control_response = control_r / control_r[0] - 1
    phase = np.round(t / period_ns, 12)
    expected_voltage = np.zeros_like(t)
    sine = phase < 1
    expected_voltage[sine] = config['voltage'] * np.sin(2 * np.pi * phase[sine])
    expected_voltage[(phase >= 2) & (phase < 2.5)] = config['voltage']
    expected_voltage[(phase >= 2.5) & (phase < 3)] = -config['voltage']
    waveform_error = float(np.max(abs(column('V_V') - expected_voltage)))
    if waveform_error > 1e-10:
        raise RuntimeError('Recorded drive differs from the Figure 3(a) protocol')
    input_t = np.r_[np.linspace(0, 1, 401), [2, 2, 2.5, 2.5, 3, 3, 4]] * period_ns
    input_v = np.r_[np.sin(2 * np.pi * np.linspace(0, 1, 401)), [0, 1, 1, -1, -1, 0, 0]] * config['voltage'] * 1000.0
    (fig, ax) = plt.subplots(figsize=(9, 5), constrained_layout=True)
    voltage_axis = ax.twinx()
    ax.plot(t, response, color='red', lw=1.5, label=model_label)
    voltage_axis.plot(input_t, input_v, color='blue', ls=':', lw=1.2, label='Applied voltage')
    ax.axhline(0, color='black', lw=0.5, alpha=0.4)
    ax.set(xlabel='Time (ns)', ylabel='Resistance $R/R_0-1$', xlim=(0, 4 * period_ns), title='Figure 3(a): ' + str(config['frequency_ghz']) + ' GHz sine pulse, rest, square pulse, rest')
    ax.tick_params(axis='y', labelcolor='red')
    ax.yaxis.label.set_color('red')
    voltage_axis.set_ylabel('Voltage (mV)', color='blue')
    voltage_axis.tick_params(axis='y', labelcolor='blue')
    voltage_axis.set_ylim(-125, 125)
    ax.grid(alpha=0.18)
    response_limit = max(float(np.max(abs(response))) * 1.18, 1e-05)
    ax.set_ylim(-response_limit, response_limit)
    ax.text(0.015, 0.98, "Existing BORIS texture; " + model_name + "; response shown without amplitude fitting", transform=ax.transAxes, va='top', fontsize=8)
    fig.savefig(OUT / (args.tag + '_figure3a.png'), dpi=220)
    fig.savefig(OUT / (args.tag + '_figure3a.svg'))
    plt.close(fig)
    reference_path = OUT / 'figure3a_reference_curve.csv'
    if reference_path.exists():
        reference = np.genfromtxt(reference_path, delimiter=',', names=True)
        (fig, axes) = plt.subplots(2, 1, figsize=(10, 7), sharex=True, constrained_layout=True)
        axes[0].plot(t, response, color='firebrick', label=model_label)
        axes[0].plot(reference['time_ns'], reference['R_over_R0_minus_1'], color='black', ls='--', label='Paper Fig. 3(a), approximate digitization')
        if control_t is not None:
            axes[0].plot(control_t, control_response, color='gray', ls=':', label='BORIS zero-current control')
        axes[0].set(ylabel='$R/R_0-1$', title='Figure 3(a) comparison: raw normalized response, no fitted amplitude')
        axes[0].legend(fontsize=9)
        axes[0].axhline(0, color='black', lw=0.5)
        axes[1].plot(input_t, input_v, color='blue', ls=':')
        axes[1].set(xlabel='Time (ns)', ylabel='Voltage (mV)', xlim=(0, 4 * period_ns))
        for axis in axes:
            for boundary in [1, 2, 3]:
                axis.axvline(boundary * period_ns, color='gray', lw=0.6, alpha=0.5)
            axis.grid(alpha=0.2)
        fig.savefig(OUT / (args.tag + '_comparison.png'), dpi=220)
        plt.close(fig)
    with (OUT / (args.tag + '_figure3a.csv')).open('w', newline='', encoding='utf-8') as stream:
        writer = csv.writer(stream)
        writer.writerow(['time_ns', 'voltage_mV', 'R_ohm', 'R0_ohm', 'R_over_R0_minus_1'])
        writer.writerows(zip(t, v, r, np.full_like(r, r0), response))

    def interval_stats(start, end):
        selected = response[(t >= start * period_ns) & (t < end * period_ns)]
        if not len(selected):
            return None
        return {'min': float(selected.min()), 'max': float(selected.max()), 'peak_abs': float(np.max(abs(selected)))}
    results = {'tag': args.tag, 'R0_ohm': float(r0), 'last_time_ns': float(t[-1]), 'sample_count': len(t), 'complete_protocol': bool(t[-1] >= 4 * period_ns - 1e-12), 'max_recorded_voltage_error_V': waveform_error, 'sine_response': interval_stats(0, 1), 'first_rest': interval_stats(1, 2), 'square_response': interval_stats(2, 3), 'last_rest': interval_stats(3, 4), 'final_response': float(response[-1]), 'normalization': 'Initial frozen-texture linear resistance. No gain fitting or baseline detrending.', 'model': ("Full conductivity tensor AMR, " + str(config['amr'][0]) + " percent.") if model_name == "tensor AMR" else ("BORIS scalar AMR, " + str(config['amr'][0]) + "%; paper uses conductivity tensor."), 'reference': 'https://doi.org/10.1103/PhysRevApplied.14.054020'}
    for (name, start, end) in [('sine', 0, 1), ('square', 2, 3)]:
        active = (t >= start * period_ns) & (t < end * period_ns)
        after = (t >= end * period_ns) & (t <= (end + 1) * period_ns + 1e-12)
        if not np.any(active) or not np.any(after):
            continue
        recovery_time = t[after]
        recovery = response[after]
        threshold = 0.05 * float(np.max(abs(response[active])))
        settled = np.flatnonzero(np.maximum.accumulate(abs(recovery)[::-1])[::-1] <= threshold)
        results[name + '_settling_5pct'] = {'threshold_abs_R_over_R0_minus_1': threshold, 'time_after_pulse_ns': float(recovery_time[settled[0]] - end * period_ns) if len(settled) else None, 'definition': 'First sampled time after which all remaining rest samples stay within 5% of the active-pulse peak of the initial R0.'}
    results['peak_abs_applied_current_uA'] = float(np.max(abs(column('I_A'))) * 1000000.0)
    active_current = abs(column('I_A')) > 1e-15
    results['max_active_R_V_over_I_relative_error'] = float(np.max(abs(column('V_V')[active_current] / column('I_A')[active_current] / r[active_current] - 1)))
    if results['max_active_R_V_over_I_relative_error'] > 1e-08:
        raise RuntimeError('Frozen-texture resistance disagrees with applied V / BORIS I')
    if control_rows is not None:
        (control_final_m, _) = read_ovf(OUT / (args.reference_tag + '_final_M.ovf'))
        (driven_final_m, _) = read_ovf(OUT / (args.tag + '_final_M.ovf'))
        (control_initial_m, _) = read_ovf(OUT / (args.reference_tag + '_initial_M.ovf'))
        results['zero_current_control'] = {'tag': args.reference_tag, 'final_response': float(control_response[-1]), 'max_abs_response': float(np.max(abs(control_response))), 'initial_R_relative_difference': float(control_r[0] / r0 - 1), 'duration_ns': float(control_t[-1]), 'control_M_RMS_change_over_Ms': float(np.sqrt(np.mean(np.sum((control_final_m - control_initial_m) ** 2, axis=-1))) / 956000.0), 'driven_vs_control_final_M_RMS_over_Ms': float(np.sqrt(np.mean(np.sum((driven_final_m - control_final_m) ** 2, axis=-1))) / 956000.0)}
    initial_m_path = args.initial_m or OUT / (args.tag + '_initial_M.ovf')
    if initial_m_path.exists() and (OUT / (args.tag + '_final_M.ovf')).exists():
        from scipy.ndimage import label, center_of_mass
        from scipy.optimize import linear_sum_assignment
        (initial_m, _) = read_ovf(initial_m_path)
        (final_m, _) = read_ovf(OUT / (args.tag + '_final_M.ovf'))

        def core_centers(m):
            (labels, count) = label(m[..., 2].mean(axis=0) < 0, structure=np.ones((3, 3)))
            areas = np.bincount(labels.ravel())
            ids = np.flatnonzero(areas >= 4)
            ids = ids[ids > 0]
            return np.array(center_of_mass(np.ones_like(labels), labels, ids)).reshape(-1, 2)
        centers0 = core_centers(initial_m)
        centers1 = core_centers(final_m)
        distances = np.linalg.norm(centers0[:, None, :] - centers1[None, :, :], axis=-1)
        (indices0, indices1) = linear_sum_assignment(distances)
        displacement = distances[indices0, indices1]
        results['texture_check'] = {'initial_M_file': str(initial_m_path), 'initial_negative_Mz_cores': len(centers0), 'final_negative_Mz_cores': len(centers1), 'matched_mean_centroid_displacement_nm': float(np.mean(displacement)) if len(displacement) else None, 'matched_max_centroid_displacement_nm': float(np.max(displacement)) if len(displacement) else None, 'matched_centroids_over_2nm': int(np.count_nonzero(displacement > 2)), 'matched_centroids_over_5nm': int(np.count_nonzero(displacement > 5)), 'matched_centroids_over_10nm': int(np.count_nonzero(displacement > 10)), 'final_M_RMS_difference_over_Ms': float(np.sqrt(np.mean(np.sum((final_m - initial_m) ** 2, axis=-1))) / 956000.0), 'note': 'Connected negative-Mz cores with area >=4 magnetic cells, on the original 1 nm xy grid. A morphology diagnostic, not a topological-charge proof.'}
        (fig, axes) = plt.subplots(2, 1, figsize=(10, 9), sharex=True, sharey=True, constrained_layout=True)
        for (axis, mag, title) in zip(axes, [initial_m, final_m], ['Initial equilibrium texture', 'After the 4 ns pulse/rest protocol']):
            im = axis.imshow(mag[..., 2].mean(axis=0) / 956000.0, origin='lower', extent=[0, 500, 0, 250], vmin=-1, vmax=1, cmap='RdBu_r')
            axis.set(xlabel='x (nm)', ylabel='y (nm)', title=title)
        visible = displacement > 1
        origins = centers0[indices0[visible]] + 0.5
        ends = centers1[indices1[visible]] + 0.5
        axes[1].quiver(origins[:, 1], origins[:, 0], ends[:, 1] - origins[:, 1], ends[:, 0] - origins[:, 0], angles='xy', scale_units='xy', scale=1, color='black', width=0.002)
        fig.colorbar(im, ax=axes, label='$M_z/M_s$', shrink=0.8)
        fig.suptitle('Initial/final texture; arrows show centroid assignment differences, not tracked trajectories', fontsize=11)
        fig.savefig(OUT / (args.tag + '_texture_comparison.png'), dpi=190)
        plt.close(fig)
    if reference_path.exists():
        results['approximate_paper_sine_peak'] = float(np.max(reference['R_over_R0_minus_1'][(reference['time_ns'] >= 0) & (reference['time_ns'] < 1)]))
        results['approximate_paper_square_peak'] = float(np.max(reference['R_over_R0_minus_1'][(reference['time_ns'] >= 2) & (reference['time_ns'] < 3)]))
    rests = (t >= period_ns) & (t < 2 * period_ns) | (t >= 3 * period_ns)
    results['max_rest_voltage_V'] = float(np.max(abs(column('V_V')[rests])))
    results['max_rest_current_A'] = float(np.max(abs(column('I_A')[rests])))
    if results['max_rest_voltage_V'] > 1e-12 or results['max_rest_current_A'] > 1e-15:
        raise RuntimeError('Figure 3(a) rest interval contains a nonzero drive')
    (OUT / (args.tag + '_figure3a_metrics.json')).write_text(json.dumps(results, indent=2), encoding='utf-8')
    print(json.dumps(results, indent=2), flush=True)

def figure3a_reference(args, *, output_dir):
    """Approximate digitization of the supplied published PDF's rendered page 4.
    This never supplies or fits simulation data; raw pixel calibration is saved.
    """
    OUT = Path(output_dir)
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    if not args.paper_page_image:
        raise ValueError('Provide the rendered published page 4 with --paper-page-image')
    page = plt.imread(args.paper_page_image)[..., :3]
    (height, width) = page.shape[:2]
    sx = width / 1391
    sy = height / 1800
    (xmin, xmax) = (224 * sx, 460 * sx)
    (ymin, ymax) = (133 * sy, 381 * sy)
    origin_y = 257 * sy
    positive_tick_y = 166 * sy
    points = []
    for x in range(int(round(xmin)) + 1, int(round(xmax))):
        strip = page[int(ymin):int(ymax), x]
        red = (strip[:, 0] > 0.65) & (strip[:, 1] < 0.5) & (strip[:, 2] < 0.5) & (strip[:, 0] > 1.6 * strip[:, 1])
        ys = np.flatnonzero(red) + int(ymin)
        if len(ys):
            points.append(((x - xmin) / (xmax - xmin) * 4, (origin_y - float(np.median(ys))) / (origin_y - positive_tick_y) * 0.004))
    points = np.asarray(points)
    if len(points) < 100:
        raise RuntimeError('Reference digitization failed to identify the red trace')
    np.savetxt(OUT / 'figure3a_reference_curve.csv', points, delimiter=',', header='time_ns,R_over_R0_minus_1', comments='')
    calibration = {'source_page_image': str(args.paper_page_image), 'reference_render_size': [1391, 1800], 'time_axis_pixel_bounds': [224, 460], 'time_axis_ns': [0, 4], 'zero_response_pixel_y': 257, 'positive_0p004_pixel_y': 166, 'points': len(points), 'approx_time_resolution_ns': 4 / (xmax - xmin), 'approx_response_resolution': 0.004 / (origin_y - positive_tick_y), 'note': 'Approximate raster digitization, not author-supplied numerical data. No adjustment to BORIS data.'}
    (OUT / 'figure3a_reference_calibration.json').write_text(json.dumps(calibration, indent=2), encoding='utf-8')
    (fig, axes) = plt.subplots(1, 2, figsize=(11, 4), constrained_layout=True)
    axes[0].imshow(page[int(100 * sy):int(440 * sy), int(135 * sx):int(545 * sx)])
    axes[0].axis('off')
    axes[0].set_title('Published Figure 3(a), supplied PDF')
    axes[1].plot(points[:, 0], points[:, 1], color='red')
    axes[1].set(xlabel='Time (ns)', ylabel='$R/R_0-1$', title='Approximate reference trace', xlim=(0, 4), ylim=(-0.0055, 0.0055))
    axes[1].grid(alpha=0.2)
    fig.savefig(OUT / 'figure3a_reference_check.png', dpi=200)
    plt.close(fig)
    print(json.dumps(calibration, indent=2), flush=True)

