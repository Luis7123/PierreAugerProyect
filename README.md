# El pipeline en detalle

Documento de referencia. Para ejecutar, `INICIO_RAPIDO.md`.

---

## Visión general

```
   EDF (~40 GB)              features.npy (~1.9 GB)         lotes (10 MB)
        │                            │                            │
  ┌─────┴──────┐            ┌────────┴────────┐          ┌────────┴────────┐
  │ ETAPA 1    │            │ ETAPA 2         │          │ ETAPA 3         │
  │ extract    │───────────▶│ dataset         │─────────▶│ train           │
  │            │            │                 │          │                 │
  │ · memmap   │            │ · sliding view  │          │ · LOSO anidada  │
  │ · float32  │            │ · 0 bytes extra │          │ · umbral en VAL │
  │ · trozos   │            │ · normalización │          │ · MC Dropout    │
  │ 200 MB/proc│            │                 │          │ ~lote           │
  └────────────┘            └─────────────────┘          └────────┬────────┘
   UNA sola vez              cambiar SOP/arch                     │
                             no relee ningún EDF          ┌───────┴────────┐
                                                          │ ETAPA 4        │
                                                          │ diagnose+report│
                                                          └────────────────┘
```

La separación en etapas no es estética: la etapa 1 es la única que toca los EDF.
Después de ejecutarla una vez, cambiar la ventana preictal, la arquitectura o el
umbral cuesta minutos en vez de horas.

---

## Etapa 0 — Metadatos (`source/chbmit_meta.py`)

**Entrada**: `dataset_summary.csv` (o los `chbXX-summary.txt` si existen).
**Salida**: `records.csv`, `seizures.csv` con un **eje temporal global por paciente**.

### Por qué un eje global

Con una ventana preictal de 30 min y archivos de 1 h, el preictal de una crisis
que ocurre en el minuto 10 de `chb01_21.edf` cae **dentro del archivo anterior**.
Un pipeline que etiqueta archivo por archivo pierde esos segmentos, o peor, los
etiqueta como interictal y enseña al modelo a llamarles negativos.

Cada registro recibe un `t_start` absoluto en segundos desde la primera grabación
del paciente. Las crisis se expresan en ese mismo eje.

### Lo que resuelve el parser

| Problema | Solución |
|---|---|
| El CSV no está en orden cronológico | Reordena por número de archivo (`chb11_07` antes que `chb11_16`) |
| Horas de pared que cruzan medianoche | Detecta el salto hacia atrás y suma 24 h |
| Horas tipo `24:07:07` (válidas en CHB-MIT) | Parser propio, no `datetime.time` |
| Duraciones inconsistentes en el summary | Lee la cabecera del EDF real (256 bytes, instantáneo) |
| Huecos de grabación de horas | `gap_before` por registro; no cuentan en el denominador de la FPR |

---

## Etapa 1 — Extracción (`source/stages/extract.py`)

**Entrada**: EDF. **Salida**: `chbXX.npy` (float32, memmap) + `chbXX_index.csv`.

### Lectura de EDF sin MNE (`source/edf_io.py`)

`mne.io.read_raw_edf(preload=True)` carga el archivo completo, todos los canales,
en float64. Un registro de 4 h son 2.7 GB antes de extraer una sola feature.

El lector propio:
- mapea el archivo a disco (`np.memmap`), no lo copia a RAM;
- devuelve solo los 18 canales del montaje;
- convierte a float32 (mitad de memoria; el ADC original es de 16 bits);
- entrega la señal en trozos de 10 min con **11 MB de pico**, sea el archivo de
  1 h o de 4.

### Montaje de 18 canales

CHB-MIT no es consistente: hay registros con 23, 24 o 26 canales, con `T8-P8`
duplicado y montajes que cambian a mitad de paciente. Fijar un subconjunto común
es lo que permite que un mismo vector de features signifique lo mismo en todos
los archivos. Los registros incompletos se saltan y se reportan.

### Filtrado

Notch a 60 Hz (red eléctrica de Boston) + paso banda 0.5-120 Hz, con
`sosfiltfilt` (fase cero). Que sea de fase cero importa: un filtro causal
desplazaría el onset en el tiempo y sesgaría las etiquetas.

Cada trozo se lee con **10 s de margen a cada lado** y se recorta después, para
que el filtro nunca vea un borde artificial. Verificado en tests: procesar por
trozos da exactamente el mismo resultado que procesar el archivo entero.

### Ventaneo

5 s sin solape (Tsiouris et al. 2018). `sliding_window_view` genera las ventanas
como **vista con strides**, sin copiar datos.

### Las 662 features

| Familia | Nº | Contenido |
|---|---|---|
| Tiempo | 144 | media, varianza, asimetría, curtosis, cruces por cero, pico-a-pico, área, tiempo de decorrelación |
| Espectro | 162 | log-energía total, % en δ/θ/α/β/γ1/γ2, frecuencia de borde espectral 95 %, entropía espectral |
| Wavelet | 144 | log-energía de 7 detalles db4 + aproximación |
| Conectividad | 153 | máx. \|correlación cruzada\| con desfase, por par de canales |
| Grafo | 59 | fuerza, clustering (Onnela), excentricidad por nodo; camino característico, eficiencia global, diámetro, radio, clustering medio |

**Todo opera sobre lotes**: `(B, C, W) → (B, F)`. Ni un bucle de Python por
ventana ni por canal.

Trucos que se reutilizan entre familias:

- Una sola rFFT por lote sirve para energía total, bandas, SEF95 y entropía. El
  planteamiento habitual llama a `welch` una vez por ventana × canal × banda:
  para CHB-MIT completo son ~63 millones de llamadas.
- **El tensor de correlaciones cruzadas por desfase da la autocorrelación gratis**:
  es su diagonal. De ahí sale el tiempo de decorrelación sin coste extra.
- La matriz de correlación máxima es a la vez feature bivariada (153 pares) y
  matriz de adyacencia del grafo.
- Conectividad sobre señal decimada a 64 Hz, recorriendo los desfases como
  productos matriciales (BLAS) en vez de 153 FFT independientes: ~16× más barato.
- DWT con vista deslizante + producto matricial: calcula solo las muestras que
  sobreviven al submuestreo, la mitad que `lfilter`.
- Momentos estadísticos con `einsum`, sin materializar `x**3` ni `x**4` (dos
  arrays temporales de ~66 MB cada uno por lote de 1 h).

**Coste medido sobre datos reales**: 1.3 s por hora de EEG, un proceso, portátil
moderno. CHB-MIT completo con 6 procesos: menos de 10 min. Salida: 1.9 MB/hora.

---

## Etapa 2 — Etiquetado y datos (`source/labeling.py`, `source/dataset.py`)

### La línea de tiempo del problema

```
... interictal ...| SOP (preictal) | SPH |  ICTAL  | postictal | ... interictal
                  |<-- --pre-ictal -->|<-sph->|
                                          ^
                                     onset real
```

- **SPH** (`--sph`, por defecto 300 s): margen que se **excluye**. Sin él, el
  modelo aprende los cambios que ya son el comienzo de la crisis: eso es
  detección, no predicción, y una alarma 10 s antes no sirve clínicamente.
- **SOP** (`--pre-ictal`, por defecto 1800 s): la clase positiva.
- **Postictal**: 1 h tras el offset, descartada.
- **Interictal**: ≥ 4 h de cualquier crisis. Lo que queda en medio se descarta;
  meterlo en la clase negativa enseñaría al modelo a ignorar la transición.

### Crisis líder

Una crisis a menos de 30 min de la anterior tiene su preictal dentro del
ictal/postictal previo. Contarla como predicha infla la sensibilidad. Solo las
líder cuentan.

### Validación leave-one-seizure-out anidada

```
fold k:  TEST  = crisis k
         VAL   = crisis (k+1) mod N      → early stopping + umbral de alarma
         TRAIN = las N-2 restantes
```

El umbral se fija **con la crisis de validación** y se aplica tal cual a test.
Es lo único que hace que el número final estime lo que pasaría con una crisis
futura. Requiere ≥ 3 crisis líder.

`check_no_leakage()` falla ruidosamente si un fold comparte ventanas.

### Secuencias sin copiar datos

Materializar `(n_secuencias, 30, 662)` para un paciente de 100 h son **5.7 GB**.
Con `sliding_window_view` el coste es cero (las secuencias k y k+1 comparten 29
de sus 30 pasos) y solo se copia el lote en curso: **10 MB**. Verificado con
`tracemalloc` en los tests.

Las secuencias **nunca cruzan límites de archivo**: pegar el final de un
registro con el principio del siguiente crea una trayectoria que no existió.

### Normalización

| Modo | Qué hace | Cuándo |
|---|---|---|
| `global` | Mediana/IQR ajustadas **solo con el train del fold** | Por defecto |
| `per-file` | Mediana/IQR del **propio archivo** de cada ventana | Cuando `diagnose` detecta confound |

Mediana/IQR en vez de media/desviación: un artefacto de electrodo de 10.000 µV
destroza un z-score y la mediana ni se entera.

---

## Etapa 3 — Modelo (`source/model.py`)

```
Entrada (30 pasos, 662 features)
   │
   ├─ Dense(128) por paso temporal + LayerNorm        ← un solo matmul
   │
   ├─ Conv1D causal dilatada ×2 (d=1, d=2)            ← patrones locales
   │
   ├─ LSTM(128) → residual → LSTM(64)                 ← kernel cuDNN
   │
   ├─ Atención multi-cabeza + pooling ponderado       ← qué instantes importan
   │     ⊕ último paso
   │
   └─ Dense(64) → Dropout(MC) → sigmoid
```

| Pieza | Por qué |
|---|---|
| **Proyección Dense** | Con 662 entradas, una LSTM de 128 tendría 405 k parámetros y un matmul de 662×512 en **cada uno de los 30 pasos**. La recurrencia es secuencial: ese coste se paga 30 veces. La proyección lo deja en 131 k y se ejecuta como un único matmul. Además actúa como selección de features aprendida. |
| **Conv causal dilatada** | Captura cambios bruscos entre ventanas contiguas mucho más barato que la LSTM. `padding='causal'` garantiza que la salida en *t* solo depende de *t* y anteriores: es lo que hace el modelo utilizable en tiempo real. |
| **Residual** | Con 2-3 capas apiladas el gradiente se degrada. |
| **Atención** | La mejora que más cambia el resultado. Una LSTM normal entrega solo su último estado: 150 s comprimidos en un vector donde el final pesa mucho más. La atención aprende **qué instantes importan**, y la transición preictal no ocurre a ritmo fijo. |
| **MC Dropout** | Dropout activo en inferencia, T pasadas. La media es la predicción; la desviación mide la confianza. Una probabilidad de 0.6 con sd 0.02 y otra de 0.6 con sd 0.25 no son lo mismo, y sin esto se ven iguales. |
| **cuDNN** | `recurrent_dropout=0`, `tanh`, `sigmoid`, `unroll=False`. Incumplir cualquiera desactiva el kernel fusionado **en silencio**: 5-10× más lento en GPU, sin aviso. |

### Presets (`--arch`)

| | conv | LSTM | atención | parámetros |
|---|---|---|---|---|
| `small` | no | 64, 32 | no | ~100 k |
| `base` | no | 128, 64 | 4 cabezas | ~350 k |
| `attention` | sí | 128, 64 | 4 cabezas | ~500 k |
| `deep` | sí | 256, 128, 64 | 8 cabezas | ~1.5 M |

Con validación honesta el número de ejemplos independientes es el número de
crisis del paciente (3-20). `deep` sobreajusta con facilidad; empieza por
`attention`.

### Desbalance

Un solo mecanismo: pesos por muestra en el generador, **no** `class_weight` en
`fit()` (Keras 3 lo rechaza con `tf.data.Dataset`). O focal loss, nunca ambos.

### Métrica vigilada: AUPRC

Con 1 positivo por cada 20-100 negativos, la accuracy de un modelo que siempre
dice "interictal" ya es del 95-99 %, y el AUC-ROC también se ve optimista. El
AUPRC sí se degrada cuando falla la clase rara.

---

## Etapa 3b — De probabilidades a alarmas (`source/postproc.py`)

Un sistema de predicción no clasifica ventanas: **emite alarmas**. Dos modelos
con la misma accuracy pueden ser radicalmente distintos: uno reparte sus falsos
positivos (24 alarmas al día, inutilizable) y el otro los agrupa (1 al día).

```
probabilidad → media móvil causal → regla "k de n" → periodo refractario → alarma
```

- **Media móvil causal**: solo mira al pasado. Un filtro centrado usaría valores
  futuros y adelantaría artificialmente las alarmas.
- **Regla k de n**: exige k de las últimas n ventanas por encima del umbral.
  Filtra los picos aislados, que en EEG casi siempre son artefactos.
- **Periodo refractario**: impide contar como 50 falsas alarmas lo que es un
  único episodio sostenido.

### Métricas de evento

| Métrica | Definición |
|---|---|
| Sensibilidad | % de crisis líder con alarma dentro de su SOP |
| FPR/h | Falsas alarmas por hora de interictal **grabado** |
| Tiempo en alarma | Fracción del tiempo bajo aviso |
| Anticipación | Segundos entre la primera alarma y el onset |
| **p-valor** | Contra un predictor aleatorio con la **misma** FPR (Schelter et al.) |

El p-valor es el que impide engañarse: una sensibilidad del 100 % disparando
cada 12 min no demuestra nada, y el p-valor lo dice.

---

## Etapa 4 — Control negativo (`source/stages/diagnose.py`)

**Un AUC de 1.000 no es un éxito, es un síntoma.** Con validación honesta lo
publicable está entre 0.65 y 0.85.

La causa habitual no es la validación cruzada:

> El preictal de cada crisis vive en 1-2 archivos concretos. El interictal, por
> definición (≥ 4 h de distancia), vive en archivos **completamente distintos**.

Entre dos sesiones cambian cosas que no son fisiológicas: impedancia de
electrodos, ganancia, hora del día. Si alguna deja huella, el clasificador separa
las clases **reconociendo la grabación**. Leave-one-seizure-out no protege: al
modelo le basta con aprender "así suenan los archivos cercanos a una crisis".

### Las tres pruebas

1. **AUC univariante**. Si una sola feature separa con AUC > 0.95, no hay patrón
   temporal que aprender: hay un desplazamiento de línea base.
2. **Solape de archivos**. Si cero archivos contienen ambas clases, "preictal" y
   "archivo distinto" son la misma variable.
3. **Control negativo** (el decisivo). Se **desplaza el patrón temporal real**
   hacia zonas de puro interictal y se entrena el mismo clasificador. Cualquier
   AUC por encima del azar ahí mide solo el confound.

El desplazamiento temporal conserva agrupamiento, espaciado y estructura de
archivo. Una versión anterior colocaba las crisis falsas al azar y no detectaba
el caso realista (crisis agrupadas + deriva lenta).

### Veredictos

| | Significa |
|---|---|
| `confound total` | El control negativo iguala o supera al real: no queda nada |
| `confound dominante` | > 50 % del rendimiento es espurio |
| `confound parcial` | 20-50 % espurio |
| `señal real` | < 20 % espurio |
| `sin senal` | El AUC real ya está cerca del azar |

### Validación del detector

Contra confounds sintéticos con la respuesta conocida:

| Escenario | AUC real | AUC falso | Veredicto |
|---|---|---|---|
| Señal preictal auténtica | 1.000 | 0.502 | señal real (0 %) |
| Deriva + crisis agrupadas | 1.000 | 0.813 | **confound dominante (63 %)** |

Ambos dan 1.000. Solo el control negativo los distingue.

### La mitigación

`--normalize per-file` resta la mediana/IQR de cada grabación a sus propias
ventanas:

| Escenario | Global | Por archivo |
|---|---|---|
| Señal preictal real | 1.000 | **0.970** — sobrevive |
| Deriva de sesión pura | 1.000 | **0.525** — eliminada |
| Deriva + señal real | 1.000 | **0.970** — rescata lo real |

Dos advertencias: también atenúa señal real si el cambio preictal es un
desplazamiento constante que ocupa gran parte del archivo, y no es causal. Un
AUC que **cae** al normalizar no prueba que fuera falso; uno que **se mantiene**
sí prueba que no era solo línea base.

---

## Etapa 5 — Informe (`source/report.py`)

`python main.py report` genera en `resultados/<run>/`:

```
informe.html      documento autocontenido (imágenes en base64)
figuras/*.png     cada gráfica suelta, para un paper
metricas.json     todos los números
*.csv             tablas por paciente y por fold
```

| Gráfica | Qué responde |
|---|---|
| `traza_probabilidad` | **La principal.** Probabilidad en el tiempo con onset, SOP y alarmas. La única que distingue un modelo que se dispara *cuando toca* de otro que pasa el rato por encima del umbral. |
| `sensibilidad_fpr` | Un punto por paciente. Revela si la media esconde que unos funcionan y otros no. |
| `roc_pr` | Con clases desbalanceadas la PR es la informativa. |
| `varianza_folds` | Con 3-7 crisis la media es frágil, y esto lo hace evidente. |
| `incertidumbre` | MC Dropout: separa "0.6 seguro" de "0.6 porque no sé". |
| `curvas_entrenamiento` | Sobreajuste. |
| `diagnostico` | AUC real vs control negativo. La diagonal es la mala noticia. |

---

## Sobre `--pre-ictal`

`--pre-ictal` fija la clase positiva **en segundos**. Antes de entrenar,
`check_preictal_viable()` comprueba tres cosas y aborta si alguna falla
(`--force` para saltarlo):

1. **¿Sigue siendo predicción?** Con `--pre-ictal 5` y el SPH por defecto de
   300 s, la clase positiva queda en `[onset-305s, onset-300s)`: cinco segundos
   situados **cinco minutos antes** del onset. Si querías los 5 s inmediatamente
   previos, hace falta `--sph 0`, y entonces la tarea es **detección de onset**.
2. **¿Caben secuencias?** Un preictal de 5 s es **una** ventana; una secuencia
   son 30. En modo `homogeneous` no existiría ni una secuencia positiva. El modo
   `last-window` lo resuelve (la etiqueta la da la última ventana) a costa de que
   el contexto anterior sea interictal.
3. **¿Hay ejemplos suficientes?** 7 crisis × 5 s = **35 segundos** de clase
   positiva. Ninguna red aprende de eso.

| `--pre-ictal` | Ventanas positivas (7 crisis) | Viable |
|---|---|---|
| 5 s | 7 | no |
| 60 s | 84 | no |
| 300 s | 420 | justo |
| 900 s | 1.260 | sí |
| 1800 s | 2.520 | sí (por defecto) |

---

## Qué esperar

El artículo de Tsiouris et al. (2018) reporta 100 % de sensibilidad con
0.02-0.11 FP/h. **No es comparable**: barajan los segmentos EEG *antes* de la
validación cruzada, así que segmentos de la misma crisis, separados por segundos,
acaban unos en entrenamiento y otros en test. Los propios autores admiten en
limitaciones que por eso no pueden calcular el tiempo de anticipación.

Con leave-one-seizure-out, en CHB-MIT lo razonable es:

| Métrica | Rango esperable |
|---|---|
| Sensibilidad de evento | 65-85 %, con varianza enorme entre pacientes |
| FPR | 0.1-0.3 falsas alarmas/h |
| Pacientes con p < 0.05 | aproximadamente la mitad |
| AUC por ventana | 0.65-0.85 |

Un paciente con 3 crisis y sensibilidad del 100 % significa "acertó 3 de 3": el
intervalo de confianza va de 0.29 a 1.00. Por eso `per_fold.csv` guarda cada fold
por separado y el resumen agrega ponderando por horas y crisis.
