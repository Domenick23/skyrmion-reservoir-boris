"""Offline Figure 5 readouts of the completed 400 ns, 86 mV MicMag2 run."""
from pathlib import Path

RUN_DIR = Path(__file__).resolve().parent / 'data/temporal_86mv'
TRACE_FILENAME = 'coupled.csv'
RESULTS_DIR = Path(__file__).resolve().parent / 'results'
N_VALUES = list(range(1, 51))
N_FOR_EXAMPLES = 10

# Same fixed protocol as the earlier tensor analysis; no test-set tuning.
TRAIN_POOL_END_PULSE = 80
WASHOUT_PULSES = 4  # Exclude present-pulse indices 0..3 from learning/evaluation.
PURGE_PULSES = 2
TRAINING_SELECTION_SEED = 42
REPEATS = 20
SVM_C = 1.0
STANDARDIZE_FEATURES = True
