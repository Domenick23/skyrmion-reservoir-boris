# Reservorio de skyrmiones en BORIS

Material suplementario del informe *Taller de Investigación*. Los scripts reproducen, con BORIS y un solucionador tensorial de transporte en Python, ensayos del trabajo de [Pinna et al., Phys. Rev. Applied 14, 054020 (2020)](https://doi.org/10.1103/PhysRevApplied.14.054020).

## Repetir el entrenamiento con los datos guardados

Desde la carpeta del repositorio, usa Python 3.10 y ejecuta:

```sh
python -m pip install -r requirements.txt
python -m zipfile -e datos_reproducibilidad.zip .
python analizar_lectura_temporal.py
python analizar_lectura_espacial.py --run-dir data/espacial_86mv
```

Estos comandos usan los resultados de 400 pulsos a 86 mV y 1 GHz. El primero de los análisis reconstruye los vectores temporales a partir de la resistencia, entrena tres SVM lineales y escribe las tasas y figuras en `results/`. `data/temporal_86mv/prepared_features.npz` contiene los vectores del análisis original. El análisis espacial usa los promedios regionales de la magnetización y escribe resultados en `data/espacial_86mv/analysis/`. Los ajustes del SVM se ejecutan sin abrir BORIS.

También se incluyen las tres trazas de resistencia para el tren y los dos pulsos aislados a 5 GHz. Para rehacer la reconstrucción de los primeros 20 pulsos y su gráfica:

```sh
python simular_tren_gaussiano_20_pulsos.py plot --run-dir data/tren_20_pulsos_86mv
```

El ZIP incluye los valores numéricos usados en estos análisis y una instantánea OVF de la textura inicial para dibujar las regiones de lectura. Las trazas se exportaron con las columnas necesarias para el análisis. Los archivos JSON conservan la configuración pertinente y omiten las rutas locales. Los datos incluidos corresponden a 86 mV.

## Scripts del apéndice

| Tarea | Archivos principales |
|---|---|
| Preparación inicial de la textura | [`preparar_textura_boris.py`](preparar_textura_boris.py) |
| Transporte con AMR tensorial | [`micromagnum_transport_solver.py`](micromagnum_transport_solver.py) |
| Pulsos individuales | [`simular_pulsos_aislados.py`](simular_pulsos_aislados.py) |
| Tren de 400 ns y reconstrucción | [`simular_tren_400ns.py`](simular_tren_400ns.py), [`experimento_tren_micromagnum.py`](experimento_tren_micromagnum.py) |
| Primeros 20 pulsos a 5 GHz | [`simular_tren_gaussiano_20_pulsos.py`](simular_tren_gaussiano_20_pulsos.py) |
| Clasificación temporal | [`preparar_datos_temporales.py`](preparar_datos_temporales.py), [`entrenar_svm_temporal.py`](entrenar_svm_temporal.py), [`config_lectura_temporal.py`](config_lectura_temporal.py), [`analizar_lectura_temporal.py`](analizar_lectura_temporal.py) |
| Adquisición y clasificación espacial | [`simular_lectura_espacial.py`](simular_lectura_espacial.py), [`lectura_regional_mz.py`](lectura_regional_mz.py), [`analizar_lectura_espacial.py`](analizar_lectura_espacial.py) |

## Volver a simular

Para nuevas trayectorias se necesita [BORIS](https://www.boris-spintronics.uk/download/) y su interfaz Python `NetSocks`. Los controladores acoplados cargan un estado `.bsm` compatible. Genera o proporciona `equilibrium_400mT.bsm` para los ensayos a 1 GHz, o usa `--source` cuando el controlador lo admita. La adquisición espacial requiere `--base-run` apuntando a una ejecución completa del tren con su estado de equilibrio y manifiesto originales. El tren de 5 GHz requiere la carpeta del caso gaussiano de desviación estándar 0.9 mJ/m², que se puede indicar con la variable `GAUSSIAN_BASELINE`. Esta carpeta se genera con `run_gaussian_dmi_sigma_sweep.py` y contiene el estado preparado, el mapa de DMI y el resumen del pulso de referencia. Los estados `.bsm` se generan localmente. Los datos del ZIP bastan para los análisis de lectura descritos arriba.

El solucionador de transporte implementa en Python la metodología de `CurrentPath`, tomando como referencia el [código de MicMag2](https://github.com/MicMag2/MicMag2/tree/495a9a9a930dd7bb0fb33b611b9ba8e2e1141098/src/magneto/mmm/amr).

En el modo `upstream`, los términos mixtos del esquema siguen la normalización de `CurrentPath` por la conductividad media. El modo `tensor_consistent` normaliza por la componente diagonal correspondiente. Los ensayos documentados usan `upstream`. Los contactos de oro son isótropos.
