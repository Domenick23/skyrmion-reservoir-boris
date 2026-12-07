"""Execute preparation, training, and plots in sequence. Never connects to BORIS."""
from pathlib import Path
import subprocess
import sys

if __name__ == '__main__':
    folder = Path(__file__).resolve().parent
    for script in ('prepare_fig5_data.py', 'train_fig5_readout.py', 'plot_fig5.py'):
        subprocess.run([sys.executable, str(folder/script)], cwd=folder, check=True)
