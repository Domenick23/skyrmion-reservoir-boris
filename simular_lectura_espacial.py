"""Repite el tren de 400 ns para adquirir muestreos regionales de magnetización.

Por defecto adquiere datos en BORIS, restaura la sesión y ejecuta el ajuste. El modo plan prepara el protocolo y analyze procesa una ejecución guardada."""
from pathlib import Path
import os
for _key in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS'):
    os.environ[_key]='1'
import sys

HERE=Path(__file__).resolve().parent
PROJECT=HERE
sys.path.insert(0,str(PROJECT))
BASE_RUN=PROJECT/'data/temporal_86mv'
OUTPUT_ROOT=PROJECT/'figure6_results/micromagnum'
ANALYSIS_PYTHON=Path(sys.executable)
OFFSETS_NS=[i/10 for i in range(10)]
GRID_COLUMNS=6
GRID_ROWS=5
REGION_SIDE_NM=20.0
REGION_GAP_NM=20.0
SAVE_MZ_MAPS=True  # Retain compressed maps so the spatial mask can be revised offline.
EXCLUDE_INITIAL_PULSES=4
TRAIN_POOL_END_PULSE=80
PURGE_PULSES=2
REPEATS=20
TRAINING_SEED=42
SVM_C=1.0

if __name__=='__main__':
    from experimento_lectura_espacial import main
    main(dict(base_run=BASE_RUN,output_root=OUTPUT_ROOT,analysis_python=ANALYSIS_PYTHON,
        offsets_ns=OFFSETS_NS,grid_columns=GRID_COLUMNS,grid_rows=GRID_ROWS,
        region_side_nm=REGION_SIDE_NM,region_gap_nm=REGION_GAP_NM,
        save_mz_maps=SAVE_MZ_MAPS,
        exclude_initial_pulses=EXCLUDE_INITIAL_PULSES,train_pool_end=TRAIN_POOL_END_PULSE,
        purge_pulses=PURGE_PULSES,repeats=REPEATS,training_seed=TRAINING_SEED,svm_c=SVM_C),Path(__file__),PROJECT)
