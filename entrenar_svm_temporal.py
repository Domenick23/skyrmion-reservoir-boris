"""Entrena y evalúa tres SVM lineales con ocho ejemplos por selección."""
import os
for key in ('OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'OMP_NUM_THREADS'):
    os.environ[key] = '1'
from pathlib import Path
from datetime import datetime, timezone
import csv
import hashlib
import json
import platform
import time
import numpy as np
import scipy
import sklearn
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
import joblib
import config_lectura_temporal as cfg

TASKS = ['present', 'latent', 'past']


def make_splits(pulse_index, triples):
    if cfg.PURGE_PULSES < 2:
        raise ValueError('Use at least a two-pulse purge to avoid shared three-pulse histories')
    pool = np.flatnonzero(pulse_index < cfg.TRAIN_POOL_END_PULSE)
    test = np.flatnonzero(pulse_index >= cfg.TRAIN_POOL_END_PULSE + cfg.PURGE_PULSES)
    categories = sorted(set(triples))
    groups = {category: pool[triples[pool] == category] for category in categories}
    if len(categories) != 8 or any(len(group) == 0 for group in groups.values()):
        raise ValueError('The early training pool does not contain all eight triples')
    if len(test) == 0:
        raise ValueError('No later test windows remain')
    rng = np.random.default_rng(cfg.TRAINING_SELECTION_SEED)
    selections = []
    for repeat in range(cfg.REPEATS):
        train = np.array([rng.choice(groups[category]) for category in categories])
        train_history = {k for i in train for k in range(int(pulse_index[i])-2, int(pulse_index[i])+1)}
        test_history = {k for i in test for k in range(int(pulse_index[i])-2, int(pulse_index[i])+1)}
        assert not train_history.intersection(test_history)
        selections.append(train)
    return pool, test, selections


def main():
    start_clock = time.perf_counter()
    if cfg.REPEATS < 1 or cfg.SVM_C <= 0:
        raise ValueError('REPEATS and SVM_C must be positive')
    data = np.load(cfg.RESULTS_DIR / 'prepared_features.npz')
    prep = json.loads((cfg.RESULTS_DIR / 'preparation_report.json').read_text())
    for n in cfg.N_VALUES + [cfg.N_FOR_EXAMPLES]:
        if f'X_{n:03d}' not in data:
            raise ValueError(f'N={n} is not prepared; rerun preparar_datos_temporales.py')
    index, triples, y = data['pulse_index'], data['triplet'], data['Y']
    pool, test, selections = make_splits(index, triples)
    run = cfg.RESULTS_DIR / ('run_' + datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S_%fZ'))
    run.mkdir()
    # Freeze the exact prepared arrays/config with each experiment.
    import shutil
    shutil.copy2(cfg.RESULTS_DIR / 'prepared_features.npz', run / 'prepared_features.npz')
    shutil.copy2(cfg.RESULTS_DIR / 'preparation_report.json', run / 'preparation_report.json')
    shutil.copy2(cfg.RESULTS_DIR / 'trace_for_plotting.npz', run / 'trace_for_plotting.npz')
    shutil.copy2(Path(cfg.__file__), run / 'config_lectura_temporal_usada.py')
    snapshot = run / 'source_snapshot'
    snapshot.mkdir()
    for name in ('config_lectura_temporal.py','preparar_datos_temporales.py','entrenar_svm_temporal.py','graficar_lectura_temporal.py','analizar_lectura_temporal.py','requirements.txt'):
        shutil.copy2(Path(__file__).parent/name, snapshot/name)
    with (run / 'training_examples.csv').open('w', newline='', encoding='utf-8') as stream:
        writer = csv.writer(stream)
        writer.writerow(['repeat', 'triplet_past_latent_present', 'pulse_index'])
        for repeat, train in enumerate(selections):
            writer.writerows((repeat, triples[i], int(index[i])) for i in train)
    results = []
    example = None
    for n in sorted(set(cfg.N_VALUES + [cfg.N_FOR_EXAMPLES])):
        x = data[f'X_{n:03d}']
        for repeat, train in enumerate(selections):
            predicted = np.zeros((len(test), 3), dtype=int)
            scores = np.zeros((len(test), 3))
            models, weights, biases = [], [], []
            record = {'N': n, 'repeat': repeat, 'train_examples': len(train), 'test_examples': len(test)}
            for task, name in enumerate(TASKS):
                assert np.array_equal(np.bincount(y[train, task], minlength=2), [4, 4])
                estimator = SVC(kernel='linear', C=cfg.SVM_C, tol=1e-6, probability=False)
                model = make_pipeline(StandardScaler(), estimator) if cfg.STANDARDIZE_FEATURES else make_pipeline(estimator)
                model.fit(x[train], y[train, task])
                predicted[:, task] = model.predict(x[test])
                scores[:, task] = model.decision_function(x[test])
                record[name + '_accuracy'] = float(np.mean(predicted[:, task] == y[test, task]))
                record[name + '_train_accuracy'] = float(np.mean(model.predict(x[train]) == y[train, task]))
                majority = int(np.argmax(np.bincount(y[train, task], minlength=2)))
                record[name + '_majority_baseline'] = float(np.mean(y[test, task] == majority))
                svc = model.steps[-1][1]
                w, b = svc.coef_[0].copy(), float(svc.intercept_[0])
                if cfg.STANDARDIZE_FEATURES:
                    scaler = model.steps[0][1]
                    w = w / scaler.scale_
                    b -= float(np.sum(svc.coef_[0] * scaler.mean_ / scaler.scale_))
                assert np.allclose(x[test] @ w + b, scores[:, task], rtol=1e-8, atol=1e-8)
                models.append(model); weights.append(w); biases.append(b)
            record['joint_three_bit_accuracy'] = float(np.mean(np.all(predicted == y[test], axis=1)))
            results.append(record)
            if n == cfg.N_FOR_EXAMPLES and repeat == 0:
                model_path = run / f'readout_N{n}_repeat0.joblib'
                joblib.dump({'models': models, 'tasks': TASKS, 'N': n, 'R0_ohm': prep['R0_ohm'],
                             'sample_offsets_ns': data[f'offsets_{n:03d}_ns'],
                             'feature_definition': 'R/R0-1 in chronological sample order'}, model_path)
                with (run / 'predictions_example.csv').open('w', newline='', encoding='utf-8') as stream:
                    writer = csv.writer(stream)
                    writer.writerow(['pulse_index', 'triplet_past_latent_present',
                                     *['true_'+task for task in TASKS], *['predicted_'+task for task in TASKS],
                                     *['decision_'+task for task in TASKS]])
                    writer.writerows([int(index[i]), triples[i], *y[i], *predicted[k], *scores[k]] for k, i in enumerate(test))
                with (run / 'readout_weights_example.csv').open('w', newline='', encoding='utf-8') as stream:
                    writer = csv.writer(stream)
                    writer.writerow(['sample_1_based', 'offset_ns', *[task+'_weight_Rnorm' for task in TASKS]])
                    writer.writerows([j+1, data[f'offsets_{n:03d}_ns'][j], *[weights[q][j] for q in range(3)]] for j in range(n))
                example = {'N': n, 'repeat': 0, 'pulse_index': int(index[test[0]]),
                           'true_present_latent_past': y[test[0]].tolist(),
                           'predicted_present_latent_past': predicted[0].tolist(),
                           'decision_scores': scores[0].tolist(), 'biases_Rnorm': biases,
                           'train_pulse_indices': index[train].tolist(),
                           'test_accuracies': {task: record[task+'_accuracy'] for task in TASKS}}
        print(f'Finished N={n}: {cfg.REPEATS} choices of eight training examples', flush=True)
    with (run / 'accuracy_runs.csv').open('w', newline='', encoding='utf-8') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(results[0]))
        writer.writeheader(); writer.writerows(results)
    summary = []
    for n in sorted(set(cfg.N_VALUES)):
        selected = [row for row in results if row['N'] == n]
        row = {'N': n}
        for task in TASKS + ['joint_three_bit']:
            values = np.array([entry[task+'_accuracy'] for entry in selected])
            row[task+'_mean'] = float(values.mean())
            row[task+'_std'] = float(values.std(ddof=1)) if len(values) > 1 else 0.0
        summary.append(row)
    with (run / 'accuracy_summary.csv').open('w', newline='', encoding='utf-8') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(summary[0]))
        writer.writeheader(); writer.writerows(summary)
    metadata = {'elapsed_seconds': time.perf_counter()-start_clock, 'SVM_C': cfg.SVM_C,
                'standardize_features': cfg.STANDARDIZE_FEATURES, 'kernel': 'linear',
                'training_examples_per_repeat': 8, 'candidate_training_windows': len(pool),
                'candidate_pool_end_pulse_exclusive': cfg.TRAIN_POOL_END_PULSE,
                'test_first_pulse_index': int(index[test[0]]), 'test_last_pulse_index': int(index[test[-1]]),
                'test_examples': len(test), 'purge_pulses': cfg.PURGE_PULSES,
                'training_selection_seed': cfg.TRAINING_SELECTION_SEED, 'repeats': cfg.REPEATS,
                'N_values': cfg.N_VALUES, 'example': example,
                'bands': 'Standard deviation across training-example choices; not confidence intervals',
                'test_labels_used_for_model_selection': False, 'BORIS_connection': False,
                'source_solver': prep['solver'], 'amplitude_mV': prep['amplitude_mV'],
                'driven_duration_ns': prep['driven_duration_ns'],
                'versions': {'python': platform.python_version(), 'numpy': np.__version__,
                             'scipy': scipy.__version__, 'sklearn': sklearn.__version__},
                'script_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
    (run / 'run_metadata.json').write_text(json.dumps(metadata, indent=2), encoding='utf-8')
    (cfg.RESULTS_DIR / 'latest_run.txt').write_text(str(run), encoding='utf-8')
    print(json.dumps(metadata, indent=2))


if __name__ == '__main__':
    main()

