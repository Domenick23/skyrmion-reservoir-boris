# Reservorio de skyrmiones en BORIS

Material suplementario del informe *Taller de Investigación*. Los scripts reproducen, con BORIS y un solucionador tensorial de transporte en Python, ensayos del trabajo de [Pinna et al., Phys. Rev. Applied 14, 054020 (2020)](https://doi.org/10.1103/PhysRevApplied.14.054020).

## Repetir el entrenamiento con los datos guardados

Desde la carpeta del repositorio, usa Python 3.10 y ejecuta:

```sh
python -m pip install -r requirements.txt
python -m zipfile -e datos_reproducibilidad.zip .
python run_fig5.py
python figure6_analysis.py --run-dir data/espacial_86mv
```

Estos comandos usan los resultados de 400 pulsos a 86 mV y 1 GHz. El primero de los análisis reconstruye los vectores temporales a partir de la resistencia, entrena tres SVM lineales y escribe las tasas y figuras en `results/`. `data/temporal_86mv/prepared_features.npz` contiene los vectores del análisis original. El análisis espacial usa los promedios regionales de la magnetización y escribe resultados en `data/espacial_86mv/analysis/`. Los ajustes del SVM se ejecutan sin abrir BORIS.

También se incluyen las tres trazas de resistencia para el tren y los dos pulsos aislados a 5 GHz. Para rehacer la reconstrucción de los primeros 20 pulsos y su gráfica:

```sh
python run_figure3e_gaussian_20pulses.py plot --run-dir data/figura3e_86mv
```

El ZIP incluye los valores numéricos usados en estos análisis y una instantánea OVF de la textura inicial para dibujar las regiones de lectura. Las trazas se exportaron con las columnas necesarias para el análisis. Los archivos JSON conservan la configuración pertinente y omiten las rutas locales. Los datos incluidos corresponden a 86 mV.

## Scripts del apéndice

| Tarea | Archivos principales |
|---|---|
| Preparación inicial de la textura | [`short_pulses_RC.py`](short_pulses_RC.py) |
| Transporte con AMR tensorial | [`micromagnum_transport_solver.py`](micromagnum_transport_solver.py) |
| Pulsos individuales | [`run_micromagnum_figure3d.py`](run_micromagnum_figure3d.py) |
| Tren de 400 ns y reconstrucción | [`run_figure3b_micromagnum.py`](run_figure3b_micromagnum.py), [`micromagnum_figure3b_experiment.py`](micromagnum_figure3b_experiment.py) |
| Primeros 20 pulsos a 5 GHz | [`run_figure3e_gaussian_20pulses.py`](run_figure3e_gaussian_20pulses.py) |
| Clasificación temporal | [`prepare_fig5_data.py`](prepare_fig5_data.py), [`train_fig5_readout.py`](train_fig5_readout.py), [`fig5_config.py`](fig5_config.py), [`run_fig5.py`](run_fig5.py) |
| Adquisición y clasificación espacial | [`run_figure6_micromagnum.py`](run_figure6_micromagnum.py), [`figure6_spatial.py`](figure6_spatial.py), [`figure6_analysis.py`](figure6_analysis.py) |

## Volver a simular

Para nuevas trayectorias se necesita [BORIS](https://www.boris-spintronics.uk/download/) y su interfaz Python `NetSocks`. Los controladores acoplados cargan un estado `.bsm` compatible. Genera o proporciona `equilibrium_400mT.bsm` para los ensayos a 1 GHz, o usa `--source` cuando el controlador lo admita. La adquisición espacial requiere `--base-run` apuntando a una ejecución completa del tren con su estado de equilibrio y manifiesto originales. El tren de 5 GHz requiere la carpeta del caso gaussiano de desviación estándar 0.9 mJ/m², que se puede indicar con la variable `GAUSSIAN_BASELINE`. Esta carpeta se genera con `run_gaussian_dmi_sigma_sweep.py` y contiene el estado preparado, el mapa de DMI y el resumen del pulso de referencia. Los estados `.bsm` se generan localmente. Los datos del ZIP bastan para los análisis de lectura descritos arriba.

El solucionador de transporte implementa en Python la metodología de `CurrentPath`, tomando como referencia el [código de MicMag2](https://github.com/MicMag2/MicMag2/tree/495a9a9a930dd7bb0fb33b611b9ba8e2e1141098/src/magneto/mmm/amr).
