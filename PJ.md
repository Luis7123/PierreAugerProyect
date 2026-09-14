# Manual de usuario — Pipeline de detección y predicción de crisis epilépticas

Dos modelos independientes sobre CHB-MIT (o cualquier EEG compatible): **detección**
(¿está ocurriendo una crisis ahora?) y **predicción** (¿se aproxima una crisis?).
Comparten la carga de datos, las 459 características por ventana y la arquitectura
LSTM con Monte Carlo Dropout; no comparten etiquetas, lógica de alarma ni umbral.

---

## 1. Instalación

```bash
pip install -r requirements.txt
```

Incluye `mne` (lectura de EDF), `tensorflow` (o `tensorflow-cpu`), `scipy`, `pandas`,
`scikit-learn`, `matplotlib`. Si vas a usar `tests/make_synthetic_chbmit.py`, hace
falta además `edfio` (exportar EDF sintéticos).

Verifica que todo funciona sin necesitar datos reales ni GPU:

```bash
python tests/test_common.py     # ~70 pruebas, unos segundos, sin TensorFlow
python tests/test_model_tf.py   # pruebas del modelo/MC Dropout, necesita TensorFlow
```

Si alguna falla, no continúes — es más fácil arreglarlo antes que perseguir un
resultado extraño después.

---

## 2. Datos que necesitas

- **Archivos EDF**, uno por registro, organizados por paciente:
  `data/chbmit/chb01/chb01_01.edf`, `chb01_02.edf`, ...
- **Anotaciones de crisis**, en una de dos formas:
  - Un CSV con columnas `patient`, `file` (o `path`), `seizure_start_times`,
    `seizure_end_times` (listas de segundos entre corchetes: `[2996]`).
  - O los `chbXX-summary.txt` originales de CHB-MIT dentro de cada carpeta de
    paciente (se usan automáticamente si el CSV no existe).
- **Muestreo a 256 Hz.** Si tu EEG está a otra frecuencia, cambia `SFREQ` en
  `config.py` (y revisa `WELCH_NPERSEG`, ver Sección 9).
- **18 canales bipolares**, seleccionados **por nombre** (no por posición):

  ```
  FP1-F7  F7-T7  T7-P7  P7-O1
  FP1-F3  F3-C3  C3-P3  P3-O1
  FP2-F4  F4-C4  C4-P4  P4-O2
  FP2-F8  F8-T8  T8-P8  P8-O2
  FZ-CZ   CZ-PZ
  ```

  Si tu montaje es distinto, cambia `CHANNELS` en `config.py` con los nombres
  reales de tus archivos (ver Sección 9).

Variables de entorno para apuntar a tus rutas:

```bash
export CHBMIT_DATA=/ruta/a/chbmit
export CHBMIT_SUMMARY=/ruta/a/dataset_summary.csv   # opcional
export FEATURE_CACHE=/ruta/a/cache_features         # opcional, compartida entre tareas
```

---

## 3. Arranque rápido

```bash
# Detección — ¿está ocurriendo una crisis ahora?
python detect_seizures.py --patients chb01 chb02 chb03

# Predicción — ¿se aproxima una crisis? (ventana de anticipación obligatoria)
python predict_seizures.py --preictal 300 --sph 30 --patients chb01 chb02 chb03

# Inferencia segundo a segundo sobre un archivo completo, incluida la crisis
python infer_file.py --edf chb01_03.edf --model-dir resultados_deteccion \
    --onset 2996 --end 3036
```

Cada script imprime 6 etapas por consola (carga, features/etiquetas, partición,
entrenamiento, umbral/evaluación, reporte) y termina con la ruta del reporte HTML.

---

## 4. Cuántos pacientes / cuántas crisis hacen falta

**Mínimo absoluto: 3 crisis** con secuencias positivas válidas (una para cada
partición train/val/test). Si no las hay, el script para con un error explicando
qué falta — no intenta adivinar ni reintenta particiones al azar.

Con pocas crisis totales, la partición deja muy pocas en entrenamiento:

| Crisis totales | Train / Val / Test aprox. | Fiabilidad |
|---|---|---|
| 3 | 1 / 1 / 1 | Muy inestable — resultado depende mucho de qué crisis tocó dónde |
| 4-6 | 2 / 1 / 1-2 | Todavía inestable, trátalo como orientativo |
| ≥15-20 | proporcional | Razonable para reportar un número serio |

La palanca real cuando un paciente tiene pocas crisis es **sumar pacientes en la
misma ejecución**, no ajustar hiperparámetros:

```bash
python detect_seizures.py --patients chb02 chb01 chb03 chb05
```

---

## 5. Referencia completa de flags

### 5.1 Comunes a `detect_seizures.py` y `predict_seizures.py`

| Flag | Default | Qué hace |
|---|---|---|
| `--patients P1 P2 ...` | todos | Pacientes a incluir en esta ejecución |
| `--data-dir` | `$CHBMIT_DATA` | Carpeta con los EDF |
| `--summary-csv` | `$CHBMIT_SUMMARY` | CSV de anotaciones (si no existe, usa `summary.txt`) |
| `--seq-len` | 10 | Segundos de contexto que ve el LSTM antes de decidir (*LSTM input size*) |
| `--layers U1 U2 ...` | `[64]` | Unidades por capa LSTM apilada. `128 64 32` reproduce la arquitectura del artículo de 15 pacientes |
| `--dropout` | 0.20 | Tasa base de MC Dropout (decreciente entre capas) |
| `--focal-alpha` | 0.50 | Peso de la clase positiva en la pérdida (0.5=neutro; sube a 0.7-0.8 para penalizar más los falsos negativos) |
| `--epochs` | 30 | Épocas máximas (con *early stopping*, paciencia 8) |
| `--batch-size` | 64 | Tamaño de lote de entrenamiento |
| `--mc-passes` | 30 | Pasadas de Monte Carlo Dropout en la evaluación final |
| `--undersample` | 10 | Negativos por positivo en **entrenamiento** (nunca en val/test) |
| `--undersample-strategy` | `antes_de_crisis` | Ver Sección 6 |
| `--horas-antes-crisis` | 4.0 | Solo con `antes_de_crisis`: ventana previa a cada crisis de la que se priorizan negativos |
| `--margen-post-otras-crisis` | 1800.0 | Solo con `antes_de_crisis`: excluye de ese pool el post-ictal de *otras* crisis cercanas |
| `--min-consec` | 3 (detección) / 2 (predicción) | Secuencias consecutivas por encima del umbral para declarar alarma |
| `--refractory` | 60 (detección) / 30 (predicción) | Segundos mínimos entre dos falsas alarmas distintas |
| `--max-fa` | 0.2 | FA/h admisible en validación (criterio `fa`, y techo también para `youden`) |
| `--threshold-metric` | `fa` | `fa` o `youden` — ver Sección 7 |
| `--threshold` | *(ninguno)* | Fija el umbral a mano; se salta la búsqueda en validación |
| `--no-connectivity` | desactivado | Quita las 153 features de conectividad (queda en 306) |
| `--out` | `./resultados_deteccion` / `./resultados_prediccion` | Carpeta de salida |
| `--seed` | 42 | Semilla aleatoria |
| `--verbose` | 1 | 0=silencioso, 1=resumen por época, 2=barra completa de Keras |

### 5.2 Solo `detect_seizures.py`

| Flag | Default | Qué hace |
|---|---|---|
| `--margin-pre` | 0 | Segundos descartados antes del inicio anotado |
| `--margin-post` | 30 | Segundos descartados tras el fin anotado (sube esto si ves falsas alarmas justo después de cada crisis — es la cola post-ictal, no ruido) |

### 5.3 Solo `predict_seizures.py`

| Flag | Default | Qué hace |
|---|---|---|
| `--preictal` | **obligatorio** | Ventana de anticipación en segundos. Sin valor por defecto a propósito: es el parámetro que define el experimento |
| `--sph` | 0 | Zona muerta justo antes del inicio (*seizure prediction horizon*) |
| `--postictal` | 1800 | Segundos excluidos tras el fin de cada crisis |

### 5.4 `infer_file.py`

| Flag | Qué hace |
|---|---|
| `--edf` (obligatorio) | Ruta al EDF a analizar |
| `--model-dir` (obligatorio) | Carpeta de resultados de un entrenamiento previo (`resultados_deteccion` o `resultados_prediccion`) |
| `--onset`, `--end` | Segundos de inicio/fin de crisis conocidas en ese archivo (para sombrear y calcular latencia/anticipación) |
| `--threshold` | Por defecto usa el guardado en el entrenamiento |
| `--mc-passes` | Por defecto usa el guardado en el entrenamiento |
| `--out` | Carpeta de salida (por defecto, `<model-dir>/inferencia`) |

---

## 6. Estrategias de muestreo de negativos (`--undersample-strategy`)

- **`antes_de_crisis`** (por defecto): prioriza negativos de entrenamiento dentro
  de las `--horas-antes-crisis` horas anteriores a cada crisis, excluyendo el
  post-ictal de crisis vecinas (`--margen-post-otras-crisis`). Motivo: el
  interictal lejano (sueño profundo, REM, movimientos oculares) es
  fisiológicamente heterogéneo y le da al modelo ruido en vez de contraste útil.
- **`aleatorio`**: negativos al azar en todo el registro (comportamiento de
  versiones anteriores del pipeline; útil para comparar).
- **`dificiles`**: prioriza negativos parecidos a la clase positiva en el
  espacio de features (más caro de calcular; experimental).

```bash
python detect_seizures.py --patients chb04 --undersample-strategy aleatorio
```

---

## 7. Cómo se elige el umbral (`--threshold-metric`)

El umbral **siempre** se elige sobre el conjunto de **validación**, nunca sobre
test. Dos criterios:

- **`fa`** (por defecto): el umbral más bajo cuya tasa de falsas alarmas en
  validación es ≤ `--max-fa`. Si ninguno de la rejilla lo cumple, el de menor
  FA/h.
- **`youden`**: maximiza el índice de Youden $J = \text{SEN}+\text{SPEC}-1$ por
  segmento, **restringido al mismo techo `--max-fa`** — sin esa restricción,
  con el desbalance extremo de este problema, Youden puede preferir un umbral
  con FA/h mucho más alta porque una diferencia de especificidad casi invisible
  para $J$ (99.5 % vs 99.9 %) se traduce en varias veces más falsas alarmas
  absolutas.

Hay una salvaguarda automática en los dos criterios: se descarta cualquier
umbral que marque más del 20 % de las secuencias de validación como positivas
(señal inequívoca de un modelo degenerado que dice "crisis" casi siempre).

Para fijar el umbral a mano (sin buscar nada, típicamente tras revisar
`curva_umbral_validacion.csv` de una corrida anterior):

```bash
python detect_seizures.py --patients chb01 --threshold 0.7
```

Con `--threshold` fijo no se genera la figura ni el CSV de la curva de umbral
(no hay nada que buscar); el resto del reporte sale igual.

---

## 8. El reporte (`reporte.html`)

Cada ejecución deja en `--out`:

- `reporte.html` — el reporte completo (ver estructura abajo).
- `metricas.json`, `metricas_resumen.csv`, `classification_report.csv`.
- `curva_umbral_validacion.csv` (si no usaste `--threshold` fijo).
- `modelo.keras`, `scaler.npz`, `modelo_info.json` — para usar con `infer_file.py`.
- `figuras/` — todas las imágenes del reporte, también sueltas en PNG.

Secciones del reporte:

1. **Información del experimento**: tarea, pregunta, arquitectura, épocas, alarma.
2. **Partición**: crisis y grupos de archivos en train/val/test.
3. **Features utilizados**: las 7 familias y sus 459 columnas.
4. **Datos**: ventanas y secuencias por clase.
5. **Resultados (test)**: la tabla completa de métricas — ver Sección 9 para qué
   significa cada una.
6. **Validación frente a test**: mismas métricas en las dos particiones, para que
   veas si hay una brecha grande (señal de sobreajuste o de muy pocas crisis).
7. **Classification report y matrices de confusión** (predicciones aisladas *y*
   alarmas — son distintas, ver Sección 9).
8. **Gráficas**: umbral, **probabilidad del modelo frente a la amplitud real del
   EEG (RMS)** en archivos de test con tramo positivo — la más útil para
   entender qué está haciendo el modelo —, curvas ROC/PR, distribución,
   incertidumbre, historial de entrenamiento.
9. **Cómo leer estos resultados**: explicación fija, específica de cada tarea.

---

## 9. Glosario de métricas

| Término | Significado |
|---|---|
| **SEN** (segmento) | Sensibilidad = recall. De todas las ventanas de 10 s realmente positivas, cuántas marcó el modelo. |
| **SPEC** (segmento) | Especificidad. De todas las ventanas realmente negativas, cuántas marcó bien. Casi siempre >95 % por el desbalance — no es la métrica que cuesta. |
| **AUC-ROC** | Capacidad de ordenar positivos por encima de negativos, independiente del umbral. Con pocas crisis en test, muy ruidosa. |
| **AUC-PR** | Igual pero sobre precisión-recall — mucho más informativa que AUC-ROC bajo desbalance severo (que es siempre el caso aquí). |
| **SEN por crisis (evento)** | De las crisis completas, ¿hubo al menos una **alarma** dentro? No exige acertar todo el tramo, solo un acierto sostenido en algún momento. |
| **Latencia / Anticipación** | Segundos entre el inicio anotado y la primera alarma (detección) o entre la primera alarma y el inicio (predicción). |
| **FA/h** | Falsas alarmas por hora, agrupando alarmas cercanas en el tiempo (`--refractory`) como un solo evento — no es lo mismo que "segundos falsos positivos". |
| **Predicción aislada vs. alarma** | Una secuencia sola por encima del umbral no es una alarma; hacen falta `--min-consec` seguidas. Las dos matrices de confusión del reporte corresponden a cada una. |
| **Cobertura del tramo** | Fracción de las ventanas positivas de una crisis que quedaron marcadas — puede ser baja aunque la crisis cuente como "detectada". |
| **Incertidumbre (MC)** | Desviación típica entre las `--mc-passes` pasadas de Monte Carlo Dropout — alta incertidumbre = el modelo no está seguro, no necesariamente que esté equivocado. |

---

## 10. Diagnóstico rápido de problemas

| Síntoma | Causa probable | Qué hacer |
|---|---|---|
| `[ERROR] Solo hay N crisis...` | Menos de 3 crisis con secuencias positivas | Suma pacientes con `--patients` |
| Precisión ~0 %, casi todas las secuencias marcadas positivas | Colapso de umbral (modelo sin discriminar) | Revisa el AUC antes que el umbral — si AUC~0.5, es un problema de datos, no de umbral |
| AUC en test muy por debajo del de validación | Muy pocas crisis en val/test, alta varianza | Prueba con otra `--seed`; si cambia mucho, no confíes en el número |
| Muchas falsas alarmas justo tras cada crisis | Post-ictal mal excluido | Sube `--margin-post` (detección) o `--postictal` (predicción) |
| El proceso muere sin mensaje de error | Memoria insuficiente (el pipeline avisa si estima >4 GB) | Baja `--undersample`, usa menos `--patients`, o baja `--mc-passes` |
| `--threshold` fijo y el reporte revienta | Bug ya corregido — actualiza `common/report.py` | Ver el manual técnico / changelog del proyecto |
| Youden da FA/h disparada | Ya corregido: Youden respeta `--max-fa` desde la versión actual | Confirma que no estás en una copia vieja del código |

---

## 11. Recomendaciones generales

- **Cambia una sola cosa a la vez.** Si tocas `--undersample` y `--focal-alpha`
  juntos y algo mejora (o empeora), no vas a saber cuál lo causó.
- **No confíes en un resultado de un paciente con pocas crisis y una sola
  semilla.** Corre 2-3 semillas distintas antes de reportar nada.
- **Revisa siempre la gráfica de fisiología vs. modelo**, no solo los números:
  te dice si el modelo sigue la amplitud real del EEG o dispara por otra cosa.
- **La arquitectura y los márgenes elegidos "mirando el resultado" inflan el
  número.** Si vas a comparar pacientes entre sí, fija una sola configuración
  para todos antes de ver ningún resultado — si no, no sabes cuánto de la
  mejora es el pipeline y cuánto es haber probado varias opciones.

---

## 12. Extender el pipeline a un EEG que no es CHB-MIT

Ver también la Sección 2. Resumen de lo que hay que tocar:

1. `CHANNELS` en `config.py` — nombres reales de tus canales (`N_CHANNELS` se
   recalcula solo).
2. `SFREQ` si no está a 256 Hz (y revisa `WELCH_NPERSEG` para mantener 1 Hz de
   resolución espectral).
3. Anotaciones en formato CSV compatible, o adapta `common/io.py` si tu formato
   de anotación es distinto al de CHB-MIT.
4. Al menos 3 crisis por paciente (o combina varios) para que la partición
   funcione.

Esto entrena un modelo **desde cero** para esos datos — no reutiliza nada
aprendido de CHB-MIT.
