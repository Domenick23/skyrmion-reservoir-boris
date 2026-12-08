"""Ejecuta la preparación de datos, el entrenamiento y la graficación sin abrir BORIS."""
from pathlib import Path
import subprocess
import sys

if __name__ == '__main__':
    folder = Path(__file__).resolve().parent
    for script in ('preparar_datos_temporales.py', 'entrenar_svm_temporal.py', 'graficar_lectura_temporal.py'):
        subprocess.run([sys.executable, str(folder/script)], cwd=folder, check=True)
