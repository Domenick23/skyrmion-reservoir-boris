"""Genera el esquema de muestreo, el diagrama de la capa de lectura y las curvas de reconocimiento."""
from pathlib import Path
import argparse
import csv
import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
import config_lectura_temporal as cfg

TASKS = ['present', 'latent', 'past']
SPANISH = ['Presente', 'Latente', 'Pasado']
COLORS = ['#00b950', 'black', '#ef8b2c']


def save(fig, run, name):
    for extension in ('png', 'svg'):
        fig.savefig(run / (name + '.' + extension), dpi=200)
    plt.close(fig)


def sampling_plot(run, data, trace, info):
    example = info['example']
    k, n = example['pulse_index'], example['N']
    row = int(np.flatnonzero(data['pulse_index'] == k)[0])
    start, end = data['start_ns'][row], data['end_ns'][row]
    period = end - start
    lo = start - 2*period
    keep = (trace['time_ns'] >= lo) & (trace['time_ns'] <= end)
    sample_times = start + data[f'offsets_{n:03d}_ns']
    prep = json.loads((run/'preparation_report.json').read_text())
    sample_r = (data[f'X_{n:03d}'][row]+1)*prep['R0_ohm']
    fig, axes = plt.subplots(2, 1, figsize=(12, 6), sharex=True, constrained_layout=True)
    axes[0].plot(trace['time_ns'][keep], trace['R_ohm'][keep], lw=1, color='#2166d1')
    axes[0].scatter(sample_times, sample_r, color='red', s=21, zorder=4,
                    label=f'{n} muestras del pulso presente: vector de entrada')
    axes[1].plot(trace['time_ns'][keep], trace['voltage_mV'][keep], color='#2166d1', lw=1)
    for offset, name, color in [(2, 'Pasado', COLORS[2]), (1, 'Latente', COLORS[1]), (0, 'Presente', COLORS[0])]:
        a, b = start-offset*period, start+(1-offset)*period
        for ax in axes:
            ax.axvspan(a, b, color=color, alpha=.06)
        axes[0].text((a+b)/2, .98, name, transform=axes[0].get_xaxis_transform(),
                     ha='center', va='top', color=color, fontsize=11)
    axes[0].set(ylabel='Resistencia (Ω)')
    axes[0].legend(loc='lower left', fontsize=9)
    axes[1].set(ylabel='Voltaje (mV)', xlabel='Tiempo (ns)', xlim=(lo, end))
    for ax in axes: ax.grid(alpha=.18)
    fig.suptitle(f'Muestreo temporal de la resistencia, pulso índice {k}')
    save(fig, run, 'muestreo_temporal')


def readout_plot(run, data, info):
    example = info['example']
    n, k = example['N'], example['pulse_index']
    row = int(np.flatnonzero(data['pulse_index'] == k)[0])
    x = data[f'X_{n:03d}'][row]
    fig, ax = plt.subplots(figsize=(11, 5), constrained_layout=True)
    ax.set(xlim=(0, 1), ylim=(0, 1)); ax.axis('off')
    ax.add_patch(FancyBboxPatch((.02, .28), .25, .43, boxstyle='round,pad=.02',
                               facecolor='#e9f2fb', edgecolor='#2166d1'))
    ax.text(.145, .62, f'Entrada: {n} resistencias\ndel pulso presente', ha='center', fontsize=12)
    values = '\n'.join(f'$x_{{{j+1}}}={x[j]:+.4f}$' for j in range(min(3, n)))
    ax.text(.145, .44, values + '\n⋮', ha='center', va='center', fontsize=12)
    for q, (name, color, ypos) in enumerate(zip(SPANISH, COLORS, [.79, .49, .19])):
        ax.annotate('', xy=(.40, ypos), xytext=(.29, .50),
                    arrowprops={'arrowstyle':'->', 'lw':1.3, 'color':color})
        ax.add_patch(FancyBboxPatch((.41, ypos-.09), .32, .18, boxstyle='round,pad=.02',
                                   facecolor='white', edgecolor=color, lw=1.4))
        ax.text(.57, ypos+.025, f'SVM lineal: {name.lower()}', color=color, ha='center', fontsize=12)
        ax.text(.57, ypos-.04, r'$f(\mathbf{x})=\mathbf{w}^{T}\mathbf{x}+b$', ha='center', fontsize=12)
        ax.annotate('', xy=(.80, ypos), xytext=(.75, ypos), arrowprops={'arrowstyle':'->', 'color':color})
        pred, truth = example['predicted_present_latent_past'][q], example['true_present_latent_past'][q]
        ax.text(.82, ypos+.025, f'Predicción: {"Q" if pred else "S"} ({pred})', fontsize=11)
        ax.text(.82, ypos-.035, f'Real: {"Q" if truth else "S"}; f={example["decision_scores"][q]:+.3f}', fontsize=10)
    ax.set_title('Tres clasificadores; solo se entrenan los pesos de lectura', fontsize=13)
    save(fig, run, 'esquema_svm_temporal')


def accuracy_plot(run, info):
    with (run/'accuracy_summary.csv').open() as stream: rows=list(csv.DictReader(stream))
    n = np.array([int(row['N']) for row in rows])
    fig, ax = plt.subplots(figsize=(8.5, 5.5), constrained_layout=True)
    lower = 45.
    for task, name, color in zip(TASKS, SPANISH, COLORS):
        mean = np.array([float(row[task+'_mean'])*100 for row in rows])
        std = np.array([float(row[task+'_std'])*100 for row in rows])
        ax.plot(n, mean, color=color, lw=1.4, label=name)
        ax.fill_between(n, np.maximum(0, mean-std), np.minimum(100, mean+std), color=color, alpha=.12)
        lower = min(lower, float(np.min(mean-std))-3)
    ax.axhline(50, color='gray', ls='--', lw=.9, label='Azar binario: 50 %')
    ax.set(xlabel='Muestras de resistencia por pulso, N', ylabel='Tasa de reconocimiento (%)',
           xlim=(n.min(), n.max()), ylim=(max(0, lower), 102))
    ax.grid(alpha=.2); ax.legend(title='Pulso', fontsize=10)
    ax.set_title(f'Reconocimiento temporal · transporte MicMag2\n'
                 f'{info["driven_duration_ns"]:g} ns de excitación · {info["amplitude_mV"]:g} mV', fontsize=13)
    ax.text(.5, -.18, f'8 ejemplos de entrenamiento; {info["test_examples"]} de evaluación; '
            f'{info["repeats"]} selecciones. Bandas: desviación estándar entre selecciones.',
            transform=ax.transAxes, ha='center', fontsize=8.5)
    save(fig, run, 'exactitud_temporal')


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-dir', type=Path)
    args=parser.parse_args()
    run=args.run_dir or Path((cfg.RESULTS_DIR/'latest_run.txt').read_text().strip())
    data=np.load(run/'prepared_features.npz')
    trace=np.load(run/'trace_for_plotting.npz')
    info=json.loads((run/'run_metadata.json').read_text())
    sampling_plot(run,data,trace,info)
    readout_plot(run,data,info)
    accuracy_plot(run,info)
    print('Plots saved in:',run)


if __name__=='__main__':
    main()
