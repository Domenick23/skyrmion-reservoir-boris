"""Run the 400 ns Figure 3(b) experiment using MicMag2 CurrentPath transport.

Run normally with BORIS open and idle. Use `plan` to inspect the experiment
without connecting to BORIS. Results are saved in a new timestamped folder.
"""
from pathlib import Path
import os

for _name in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[_name] = "1"

# Editable experiment parameters. Voltage is expressed in VOLTS.
RUN_PULSE_TRAIN_NS = 400.0       # Driven duration, excluding zero-voltage rests.
RUN_VOLTAGE_V = 0.086           # 86 mV peak; square pulse is +86 / -86 mV.
RUN_FREQUENCY_GHZ = 1.0
RUN_AMR_PERCENT = 200.0
RUN_MAGNETIC_DT_FS = 50.0
RUN_CURRENT_REFRESH_PS = 5.0
RUN_REST_CURRENT_REFRESH_PS = 20.0
RANDOM_SEED = 20261027         # Same random S/Q sequence as the tensor experiment.
PULSE_SEQUENCE = None          # Optional explicit S/Q string; overrides duration.
INITIAL_DELAY_PERIODS = 0.25
FINAL_REST_PERIODS = 1.0
FIGURE_WINDOW_NS = 20.0
CHECKPOINT_INTERVAL_PS = 1000.0
CROSS_NORMALIZATION = "upstream"  # Same literal public stencil as Figure 3(a).
GENERATE_LINEAR_REFERENCES = True

from micromagnum_figure3b_experiment import main

if __name__ == "__main__":
    main({
        "duration_ns": RUN_PULSE_TRAIN_NS, "voltage": RUN_VOLTAGE_V,
        "frequency_ghz": RUN_FREQUENCY_GHZ, "amr": RUN_AMR_PERCENT,
        "dt_fs": RUN_MAGNETIC_DT_FS, "update_ps": RUN_CURRENT_REFRESH_PS,
        "rest_update_ps": RUN_REST_CURRENT_REFRESH_PS, "seed": RANDOM_SEED,
        "sequence": PULSE_SEQUENCE, "initial_delay_periods": INITIAL_DELAY_PERIODS,
        "final_rest_periods": FINAL_REST_PERIODS, "figure_window_ns": FIGURE_WINDOW_NS,
        "checkpoint_ps": CHECKPOINT_INTERVAL_PS, "cross_normalization": CROSS_NORMALIZATION,
        "linear_reference": GENERATE_LINEAR_REFERENCES,
    }, Path(__file__))
