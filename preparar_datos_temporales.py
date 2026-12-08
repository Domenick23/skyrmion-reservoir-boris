"""Construye vectores de resistencia y etiquetas a partir de la traza y la secuencia guardadas."""
from pathlib import Path
import csv
import hashlib
import json
import numpy as np
import config_lectura_temporal as cfg


def sample_offsets(n, period_ns):
    """Devuelve los centros de intervalos equidistantes dentro del pulso."""
    return (np.arange(n) + 0.5) * period_ns / n


def build_features(time_ns, resistance_response, starts, ends, n):
    offsets = sample_offsets(n, float(ends[0] - starts[0]))
    target = starts[:, None] + offsets[None, :]
    right = np.searchsorted(time_ns, target)
    if np.any(right == 0) or np.any(right >= len(time_ns)):
        raise ValueError('Sampling would extrapolate beyond the recorded trace')
    # No interpolation bracket may use a time beyond the present pulse.
    if (np.any(time_ns[right - 1] < starts[:, None] - 1e-9)
            or np.any(time_ns[right] > ends[:, None] + 1e-9)):
        raise ValueError('Interpolation crosses a pulse boundary')
    values = np.interp(target.ravel(), time_ns, resistance_response)
    return values.reshape(len(starts), n), offsets


def main():
    manifest_path = cfg.RUN_DIR / 'experiment.json'
    manifest = json.loads(manifest_path.read_text(encoding='utf-8'))
    trace_path = cfg.RUN_DIR / 'train' / cfg.TRACE_FILENAME
    summary_path = cfg.RUN_DIR / 'train' / 'summary.json'
    if not json.loads(summary_path.read_text(encoding='utf-8')).get('completed'):
        raise ValueError('This analysis requires a completed main pulse train')
    labels_path = cfg.RUN_DIR / 'pulse_sequence.csv'
    raw = trace_path.read_bytes()
    # A partial final line is ignored if somebody is appending to a trace.
    import io
    rows = list(csv.DictReader(io.StringIO(raw[:raw.rfind(b'\n')+1].decode('utf-8'))))
    t = np.array([float(row['time_s']) * 1e9 for row in rows])
    r = np.array([float(row['R_ohm']) for row in rows])
    v = np.array([float(row['V_V']) for row in rows])
    if not (np.isfinite(t).all() and np.isfinite(r).all() and np.isfinite(v).all()
            and np.all(np.diff(t) > 0) and np.all(r > 0)):
        raise ValueError('Invalid or unordered trace data')
    response = r / r[0] - 1.0
    with labels_path.open(encoding='utf-8') as stream:
        pulse_rows = list(csv.DictReader(stream))
    sequence = manifest['protocol']['sequence']
    period_ns = 1.0 / manifest['protocol']['frequency_ghz']
    delay_ns = manifest['protocol']['initial_delay_periods'] * period_ns
    if len(sequence) != 400 or not np.isclose(len(sequence)*period_ns, 400., atol=1e-9, rtol=0):
        raise ValueError('Expected the complete 400-pulse, 400 ns experiment')
    if len(pulse_rows) != len(sequence):
        raise ValueError('Pulse label table length differs from saved sequence')
    windows = []
    complete = []
    for row in pulse_rows:
        k = int(row['pulse_index'])
        if k != len(complete):
            raise ValueError('Pulse labels must be contiguous and ordered')
        start, end = float(row['start_ns']), float(row['end_ns'])
        assert row['type'] == sequence[k]
        assert np.isclose(start, delay_ns + k * period_ns, rtol=0, atol=1e-9)
        assert np.isclose(end, start + period_ns, rtol=0, atol=1e-9)
        if end > t[-1] + 1e-9:
            continue
        complete.append(k)
        if k < max(2, cfg.WASHOUT_PULSES):
            continue
        labels = [int(sequence[k-lag] == 'Q') for lag in (0, 1, 2)]
        if all(row.get(key, '') != '' for key in ('present_Q', 'latent_Q', 'past_Q')):
            assert labels == [int(row[key]) for key in ('present_Q', 'latent_Q', 'past_Q')]
        windows.append((k, start, end, sequence[k-2:k+1], *labels))
    expected_windows = 400-max(2, cfg.WASHOUT_PULSES)
    if len(complete) != 400 or len(windows) != expected_windows:
        raise ValueError(f'Expected 400 complete pulses and {expected_windows} windows after exclusions')
    active = (t >= delay_ns-1e-9) & (t <= delay_ns+400*period_ns+1e-9)
    if np.max(np.diff(t[active])) > manifest['config']['update_ps']*1e-3+1e-9:
        raise ValueError('Missing resistance samples inside the driven train')
    indices = np.array([row[0] for row in windows], dtype=int)
    starts = np.array([row[1] for row in windows])
    ends = np.array([row[2] for row in windows])
    triples = np.array([row[3] for row in windows])
    y = np.array([row[4:] for row in windows], dtype=int)
    active_times = t[t >= delay_ns - 1e-9]
    recorded_spacing_ns = float(np.median(np.diff(active_times)))
    max_native_samples = int(np.floor(period_ns / recorded_spacing_ns + 1e-5))
    n_values = sorted(set(cfg.N_VALUES + [cfg.N_FOR_EXAMPLES]))
    if any(not isinstance(n, int) or n < 1 or n > max_native_samples for n in n_values):
        raise ValueError(f'N must be an integer from 1 to {max_native_samples}')
    arrays = {'pulse_index': indices, 'start_ns': starts, 'end_ns': ends,
              'triplet': triples, 'Y': y}
    for n in n_values:
        arrays[f'X_{n:03d}'], arrays[f'offsets_{n:03d}_ns'] = build_features(t, response, starts, ends, n)
    cfg.RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(cfg.RESULTS_DIR / 'prepared_features.npz', **arrays)
    # Voltage is kept in a separate plotting-only file, never used as a feature.
    np.savez_compressed(cfg.RESULTS_DIR / 'trace_for_plotting.npz', time_ns=t,
                        R_ohm=r, R_over_R0_minus_1=response, voltage_mV=v*1000)
    with (cfg.RESULTS_DIR / 'pulse_windows.csv').open('w', newline='', encoding='utf-8') as stream:
        writer = csv.writer(stream)
        writer.writerow(['pulse_index', 'start_ns', 'end_ns', 'past_latent_present', 'present_Q', 'latent_Q', 'past_Q'])
        writer.writerows(windows)
    counts = {key: int(np.sum(triples == key)) for key in sorted(set(triples))}
    report = {'trace_file': str(trace_path), 'trace_sha256': hashlib.sha256(raw).hexdigest(),
              'source_manifest_sha256': hashlib.sha256(manifest_path.read_bytes()).hexdigest(),
              'source_summary_sha256': hashlib.sha256(summary_path.read_bytes()).hexdigest(),
              'solver': manifest['solver'], 'amplitude_mV': manifest['protocol']['amplitude']*1000,
              'driven_duration_ns': len(sequence)*period_ns,
              'pulse_sequence_sha256': hashlib.sha256(labels_path.read_bytes()).hexdigest(),
              'last_recorded_time_ns': float(t[-1]), 'complete_pulses': len(complete),
              'usable_windows': len(windows), 'triplet_counts': counts, 'R0_ohm': float(r[0]),
              'excluded_initial_present_pulses': max(2, cfg.WASHOUT_PULSES),
              'period_ns': period_ns, 'initial_delay_ns': delay_ns,
              'recorded_spacing_ns': recorded_spacing_ns,
              'max_samples_at_recorded_spacing_per_pulse': max_native_samples,
              'N_values': n_values, 'target_order': ['present', 'latent', 'past'],
              'label_encoding': {'S': 0, 'Q': 1},
              'sampling': 'Equally spaced bin centers within the present pulse; linear interpolation',
              'feature_columns': ['R_over_R0_minus_1'], 'BORIS_connection': False}
    (cfg.RESULTS_DIR / 'preparation_report.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()

