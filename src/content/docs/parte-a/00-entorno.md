---
title: "0 · Configuración del entorno"
kicker: "Parte A · Fundamentos del manual"
chapterMeta: "1 ejercicio"
---


Todo el código del documento comparte este preámbulo: librerías, semilla para reproducibilidad, paleta y un helper para dibujar fronteras de decisión que reutilizaremos en casi todos los algoritmos de clasificación.

:::note[CONCEPTO CLAVE]
Un *preámbulo* común no es un capricho estético: es la primera práctica de **reproducibilidad** del curso. Si todo el código comparte imports, semilla y estilo gráfico, cualquier resultado del documento puede ser regenerado de forma idéntica por otra persona (o por ti mismo dentro de seis meses). Chip Huyen lo eleva a requisito de diseño de sistemas de ML: "el código, los datos y los artefactos deben versionarse, y los modelos deben ser suficientemente reproducibles para que otros puedan continuar el trabajo aunque los autores originales no estén" (Huyen, cap. 2).
:::

```python
import warnings; warnings.filterwarnings("ignore")
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
SEMILLA = 42
np.random.seed(SEMILLA)
plt.rcParams.update({
    "figure.figsize": (8.6, 4.4), "axes.grid": True, "grid.alpha": 0.3,
    "axes.spines.top": False, "axes.spines.right": False,
    "font.size": 10, "axes.titlesize": 11, "axes.titleweight": "bold"})
AZUL, ROJO, VERDE, MORADO, NARANJA, GRIS = ("#2f7df6", "#e23b3b", "#27a35a",
                                            "#8e44ad", "#f0a800", "#7a7a7a")
def frontera_decision(modelo, X, y, ax=None, titulo="", cmap="coolwarm"):
    # Región de decisión de cualquier modelo con .predict sobre 2 features
    if ax is None:
        _, ax = plt.subplots(figsize=(6.4, 4.6))
    x1a, x1b = X[:, 0].min() - .7, X[:, 0].max() + .7
    x2a, x2b = X[:, 1].min() - .7, X[:, 1].max() + .7
    xx1, xx2 = np.meshgrid(np.linspace(x1a, x1b, 240), np.linspace(x2a, x2b, 240))
    Z = np.asarray(modelo.predict(np.c_[xx1.ravel(), xx2.ravel()]), dtype=float)
    ax.contourf(xx1, xx2, Z.reshape(xx1.shape), alpha=.25, cmap=cmap)
    ax.scatter(X[:, 0], X[:, 1], c=y, cmap=cmap, edgecolor="k", s=30)
    ax.set_title(titulo); return ax
print("Entorno listo · numpy", np.__version__, "· pandas", pd.__version__)
```

**Salida**

```text
Entorno listo · numpy 2.4.4 · pandas 3.0.2
```

Las subsecciones siguientes amplían el preámbulo pieza a pieza: qué hace cada línea, por qué está ahí y qué prácticas profesionales hay detrás.

## El preámbulo, línea a línea

**`warnings.filterwarnings("ignore")`.** Silencia *todos* los avisos de Python para que las salidas del documento queden limpias. Es una decisión pedagógica razonable en unas notas, pero conviene saber que existe una versión más quirúrgica: filtrar solo el módulo y el mensaje concretos que molestan. Albon, por ejemplo, suprime únicamente un aviso inocuo de SciPy con `warnings.filterwarnings(action="ignore", module="scipy", message="^internal gelsd")` (Albon, cap. 10). En código de producción la supresión selectiva es preferible, porque los warnings (`FutureWarning`, `ConvergenceWarning`...) son a menudo la única señal temprana de que algo va a romperse en la próxima versión de una librería o de que un modelo no ha convergido.

:::caution[ERROR TÍPICO]
Copiar `warnings.filterwarnings("ignore")` a proyectos reales "porque sale en los apuntes". Los modelos de ML *fallan en silencio*: el código compila, la pérdida baja, las predicciones se generan... pero son erróneas y nadie lo nota (Huyen, cap. 6). Suprimir globalmente los avisos elimina una de las pocas alarmas que sí suenan. En producción: filtra warnings concretos, nunca todos.
:::

**Los imports y sus alias.** `np`, `pd` y `plt` no son una elección personal del profesor: son las convenciones de nomenclatura adoptadas por toda la comunidad Python de datos (McKinney, cap. 1). Cuando leas `np.arange` en cualquier libro, blog o repositorio, sabrás que se refiere a la función `arange` de NumPy. McKinney señala además que se considera mala práctica importar todo el contenido de un paquete grande con `from numpy import *`, porque contamina el espacio de nombres y oculta de dónde viene cada función.

| Librería | Alias convencional | Papel en el stack |
|---|---|---|
| `numpy` | `np` | arrays n-dimensionales, álgebra lineal, generación aleatoria |
| `pandas` | `pd` | datos tabulares con etiquetas (`DataFrame`, `Series`) |
| `matplotlib.pyplot` | `plt` | visualización 2D de referencia |
| `seaborn` | `sns` | gráficos estadísticos de alto nivel (no se usa en este documento; se menciona en la sección 3) |
| `statsmodels` | `sm` | inferencia estadística clásica |

**`ListedColormap`.** Permite construir mapas de color discretos a partir de una lista de colores concretos (como nuestra paleta `AZUL, ROJO, ...`), útil cuando las clases de un problema de clasificación deben pintarse siempre con los mismos colores.

**`print` final de versiones.** No es decorativo: deja constancia escrita de con qué versiones de NumPy y pandas se generaron los resultados. Si alguien obtiene cifras distintas al re-ejecutar el documento, lo primero que debe comparar es esa línea. Es la versión artesanal de lo que en un equipo profesional hace un `requirements.txt` con versiones fijadas (ver más abajo).

## La semilla y la reproducibilidad

La línea más importante del preámbulo es probablemente la más corta:

```python
SEMILLA = 42
np.random.seed(SEMILLA)
```

Los números "aleatorios" de NumPy son en realidad **pseudoaleatorios**: los produce un algoritmo determinista cuyo estado inicial queda fijado por la semilla (McKinney, cap. 4). Formalmente, un generador pseudoaleatorio es una recurrencia determinista

$$x_{n+1} = f(x_n), \qquad x_0 = \text{semilla},$$

de modo que toda la secuencia queda completamente determinada por $x_0$. Dos procesos con la misma semilla producen *exactamente* la misma secuencia de números; por eso Albon fija `np.random.seed(0)` en prácticamente todas sus recetas: "usaremos semillas a lo largo del libro para que el código que ves y el código que ejecutas produzcan los mismos resultados" (Albon, cap. 1, receta 1.21). El valor 42 es pura convención cultural (la "respuesta a todo" de *The Hitchhiker's Guide to the Galaxy*); cualquier entero sirve, lo importante es fijarlo y documentarlo.

¿Por qué importa tanto en ML? Porque la aleatoriedad está por todas partes: inicialización de pesos, barajado de datos, particiones train/test, *dropout*, submuestreo en ensembles... Sin semilla fija, es imposible saber si la mejora de un experimento se debe a tu cambio en el modelo o simplemente a otra tirada de dados. Fijar la semilla garantiza consistencia entre ejecuciones, permite **reproducir errores** y permite que otras personas reproduzcan tus resultados — Huyen la incluye entre las tres técnicas de debugging de modelos más contrastadas, junto a "empieza simple y añade componentes gradualmente" y "sobreajusta un único batch" (Huyen, cap. 6).

:::note[CONCEPTO CLAVE]
La semilla convierte un experimento estocástico en un experimento **repetible**. Comparar dos modelos con semillas distintas es comparar peras con manzanas: parte de la diferencia de rendimiento puede ser ruido aleatorio y no mérito del algoritmo.
:::

:::tip[NIVEL EXPERTO]
`np.random.seed` fija el estado de un generador **global** compartido por todas las funciones de `numpy.random`. Para evitar ese estado global —que cualquier librería puede alterar sin que lo sepas— McKinney recomienda crear generadores aislados con `numpy.random.RandomState(1234)`. En NumPy moderno (≥ 1.17, incluida la 2.x que usan estas notas) la API recomendada es `rng = np.random.default_rng(42)` y luego `rng.normal(...)`, que es más rápida, estadísticamente mejor y no interfiere con el generador global. El preámbulo usa la API clásica porque sklearn y muchos materiales docentes todavía se apoyan en ella, y sigue plenamente soportada.
:::

```python
# Adicional: generador aislado (API moderna), no interfiere con el estado global
rng = np.random.default_rng(SEMILLA)
rng.normal(0, 1, 3)          # siempre los mismos 3 números para la misma semilla
```

Dos matices que evitan disgustos:

1. **El estado avanza.** Tras llamar a `np.random.seed(42)`, cada llamada a `np.random.*` consume y avanza el estado. Si re-ejecutas una celda intermedia de un notebook sin re-ejecutar la semilla, obtendrás números distintos: la reproducibilidad exige ejecutar *todo* en el mismo orden desde el preámbulo.
2. **La semilla de NumPy no lo cubre todo.** El módulo `random` de la librería estándar, los frameworks de deep learning (PyTorch, TensorFlow) y las operaciones en GPU tienen sus propios generadores y fuentes de no determinismo. Huyen advierte que ni siquiera un tracking exhaustivo de experimentos garantiza reproducibilidad total: "los frameworks y el hardware pueden introducir no determinismo en los resultados, haciendo imposible replicar un experimento sin conocer todo sobre el entorno en que se ejecutó". En scikit-learn, además, muchos objetos aceptan su propio parámetro `random_state`, que veremos constantemente a partir de la sección de train/test split.

:::note[PRACTÍCALO]
Ejecuta `np.random.seed(42); np.random.rand(3)` dos veces seguidas en celdas separadas y comprueba que obtienes el mismo vector. Después ejecuta `np.random.rand(3)` una segunda vez *sin* re-sembrar y observa que el resultado cambia: el estado global ha avanzado.
:::

## La configuración global de matplotlib

El bloque `plt.rcParams.update({...})` ajusta los **parámetros globales** de matplotlib de una sola vez. Casi todo el comportamiento por defecto de la librería —tamaño de figura, espaciado, colores, tipografías, rejillas— es personalizable a través de este sistema de configuración; la alternativa equivalente es el método `plt.rc('figure', figsize=(10, 10))`, y para una personalización permanente existe el fichero `matplotlibrc` en el directorio del usuario, que se carga automáticamente en cada sesión (McKinney, cap. 9).

Qué hace cada parámetro del preámbulo:

| Parámetro | Valor | Efecto |
|---|---|---|
| `figure.figsize` | `(8.6, 4.4)` | tamaño por defecto de las figuras, en pulgadas (ancho × alto) |
| `axes.grid` | `True` | dibuja rejilla de fondo en todos los gráficos |
| `grid.alpha` | `0.3` | rejilla translúcida, que guía la lectura sin competir con los datos |
| `axes.spines.top` / `axes.spines.right` | `False` | elimina los bordes superior y derecho del marco (estilo minimalista) |
| `font.size` | `10` | tamaño base de la tipografía |
| `axes.titlesize` / `axes.titleweight` | `11` / `"bold"` | títulos algo mayores y en negrita |

La tupla `AZUL, ROJO, VERDE, MORADO, NARANJA, GRIS` define una **paleta corporativa** del documento en formato hexadecimal. Fijar la paleta una vez tiene la misma motivación que fijar la semilla: consistencia. En todos los gráficos del curso, la clase "positiva" tendrá siempre el mismo color, lo que reduce la carga cognitiva al estudiar.

## El helper `frontera_decision`, explicado

Este helper es la herramienta de visualización más reutilizada del curso: pinta la **región de decisión** de cualquier clasificador entrenado sobre 2 features. Merece la pena entender su mecánica, porque es un patrón estándar que verás en infinidad de tutoriales y documentación de sklearn:

1. **Ampliar el rango.** `x1a, x1b = X[:,0].min() - .7, X[:,0].max() + .7` añade un margen de 0.7 unidades alrededor de los datos para que ningún punto quede pegado al borde del gráfico.
2. **Construir una rejilla densa.** `np.meshgrid` toma dos arrays 1D y produce dos matrices 2D con todas las parejas $(x_1, x_2)$ posibles (McKinney, cap. 4). Con 240 puntos por eje se obtienen $240 \times 240 = 57\,600$ puntos que cubren el plano.
3. **Predecir sobre toda la rejilla de una vez.** `np.c_[xx1.ravel(), xx2.ravel()]` aplana las dos matrices y las apila por columnas, formando una matriz de forma $(57600, 2)$ — el mismo formato `(n_muestras, n_features)` que espera cualquier modelo de sklearn. Una única llamada vectorizada a `modelo.predict` clasifica los 57 600 puntos.
4. **Pintar regiones y datos.** `Z.reshape(xx1.shape)` devuelve las predicciones a la forma de la rejilla y `contourf` colorea cada región según la clase predicha (con `alpha=.25` para que sea un fondo suave); `scatter` superpone los puntos reales coloreados por su etiqueta verdadera `y`.

La **frontera de decisión** es, geométricamente, el lugar donde el modelo cambia de predicción: la curva (o recta, o región fractal, según el algoritmo) que separa las zonas de distinto color. Comparar la forma de esa frontera entre modelos —lineal en regresión logística, escalonada en árboles, suave en KNN con k grande— será uno de los hilos conductores visuales del curso.

Dos detalles de diseño elegantes del helper:

- **Duck typing.** El comentario del código lo dice: funciona con "cualquier modelo con `.predict`". No exige que el modelo sea de sklearn; cualquier objeto que implemente ese método (incluida una clase escrita por nosotros) puede visualizarse. Es el estilo de diseño flexible que hace de Python un buen "pegamento" entre herramientas (McKinney, cap. 1).
- **Vectorización.** Clasificar 57 600 puntos en un bucle Python sería lentísimo; hacerlo en una llamada vectorizada es órdenes de magnitud más rápido. McKinney lo ilustra con un benchmark de generación de un millón de números normales: el bucle Python puro tarda ~1.77 s frente a ~62 ms de la versión NumPy, unas 30 veces más rápido. La regla general del curso será: *si estás escribiendo un bucle sobre filas de un array, probablemente exista una operación vectorizada mejor*.

:::tip[NIVEL EXPERTO]
La resolución de la rejilla (240) es un compromiso entre suavidad visual y coste: el número de predicciones crece cuadráticamente con ella. Para modelos caros de evaluar (SVM con kernel sobre muchos vectores de soporte, ensembles grandes) puede convenir bajarla a 100–150; para fronteras muy intrincadas (KNN con k=1), subirla.
:::

## El ecosistema científico de Python: contexto

El preámbulo importa solo tres librerías, pero conviene situarlas en el mapa completo del *stack* científico de Python (McKinney, cap. 1):

- **NumPy** es la piedra angular: aporta el `ndarray` (array multidimensional rápido y eficiente), operaciones elemento a elemento, álgebra lineal y generación aleatoria. Su papel más importante en análisis de datos es servir de *contenedor común* para pasar datos entre algoritmos y librerías sin copiarlos: casi todas las herramientas numéricas de Python asumen arrays NumPy o interoperan con ellos.
- **pandas** combina las ideas de computación sobre arrays de NumPy con la manipulación flexible de hojas de cálculo y bases de datos relacionales: `DataFrame` (tabla con etiquetas de filas y columnas) y `Series` (array 1D etiquetado). Nació en 2008 en el mundo de las finanzas cuantitativas, de la mano del propio Wes McKinney.
- **matplotlib** es la librería de visualización 2D de referencia, pensada para figuras con calidad de publicación y con la mejor integración con el resto del ecosistema.
- **scikit-learn** —protagonista de este curso— es el toolkit de ML de propósito general por excelencia: clasificación, regresión, clustering, reducción de dimensionalidad, selección de modelos y preprocesado bajo una API uniforme.
- **SciPy** cubre los dominios clásicos del cálculo científico (integración, optimización, señal, matrices dispersas, estadística con `scipy.stats`); junto con NumPy forma la base computacional de todo lo demás.
- **statsmodels** ofrece estadística clásica frecuentista: regresiones con p-valores, ANOVA, series temporales. La distinción que da McKinney es muy útil para un Data Analyst en transición: *statsmodels se centra en **inferencia** (incertidumbre y p-valores de los parámetros); scikit-learn se centra en **predicción***.

Parte del éxito de Python en datos es que resuelve el **problema de los dos lenguajes**: tradicionalmente se investigaba en R/SAS/MATLAB y luego se reescribía todo en Java o C++ para producción; con Python, investigación y sistema productivo pueden compartir lenguaje y herramientas. Para el perfil "de Data Analyst a ML Engineer" este argumento es central: el mismo entorno que usas para explorar datos sirve para desplegar modelos.

## Entornos virtuales, versiones y trabajo en notebooks

El preámbulo asume que las librerías ya están instaladas. Cómo llegar a ese punto de forma robusta es, en sí mismo, una competencia profesional:

- **Distribución y gestor de paquetes.** McKinney recomienda la distribución Anaconda (o Miniconda) y el gestor `conda`: `conda install paquete`, `conda update paquete`; `pip install paquete` y `pip install --upgrade paquete` como alternativa (McKinney, cap. 1). Advertencia importante del propio McKinney: **no actualices con pip paquetes instalados con conda**, porque puede corromper el entorno; en entornos conda, intenta primero `conda update`.
- **Entornos virtuales y versiones fijadas.** Huyen relata cómo en su startup los bugs "fantasma" desaparecieron al adoptar tres reglas: un entorno virtual estandarizado por equipo (conda), un `requirements.txt` donde cada paquete se apunta **con su versión exacta** (`torch==1.10.0+cpu`, no solo `torch`), y la misma versión de Python para todos —un bug de concurrencia que solo existía en Python ≤ 3.8 les costó horas porque un compañero tenía 3.9 y no podía reproducirlo— (Huyen, cap. 10). El `print` de versiones del preámbulo es el eco minimalista de esta disciplina.
- **Notebooks: poder y peligro.** Los notebooks de Jupyter son *stateful*: conservan el estado entre ejecuciones, lo que permite reanudar tras un fallo sin recargar datos. Pero esa misma propiedad permite ejecutar celdas fuera de orden, lo que dificulta enormemente reproducir un notebook ajeno. La defensa estándar: ejecutar el preámbulo siempre primero y, antes de dar por buenos los resultados, usar *Restart & Run All*.
- **IPython/Jupyter como entorno de trabajo.** El flujo *ejecutar-explorar* de IPython (frente al clásico editar-compilar-ejecutar) es la forma natural de hacer análisis de datos. Algunos comandos mágicos que usarás constantemente: `%timeit` (cronometrar una sentencia con promedios robustos), `%debug` (depurador post-mortem tras una excepción), `%run script.py` (ejecutar un script dentro de la sesión) y `%matplotlib inline` (mostrar las figuras dentro del notebook) (McKinney, cap. 2). Curiosidad útil: el sistema de perfiles de IPython permite ejecutar automáticamente una lista de sentencias al arrancar —por ejemplo, los imports que usas siempre—, es decir, podrías institucionalizar este preámbulo en tu configuración (McKinney, Apéndice B).

:::tip[NIVEL EXPERTO]
El siguiente escalón de la estandarización es trasladar el entorno completo a la nube: mismo SO, mismas versiones y misma máquina para todo el equipo (GitHub Codespaces, Amazon SageMaker Studio, una EC2 con VS Code por SSH). Huyen lo adoptó cuando los chips Apple M1 rompieron el setup local de su equipo. Para este curso basta un entorno conda local bien fijado, pero el concepto reaparecerá al hablar de MLOps.
:::

```python
# Adicional: receta mínima de entorno reproducible (terminal, no notebook)
# conda create -n ml-curso python=3.12
# conda activate ml-curso
# pip install "numpy==2.4.4" "pandas==3.0.2" matplotlib scikit-learn
# pip freeze > requirements.txt   # congela TODAS las versiones exactas
```

## Aplicaciones reales

- **Onboarding de equipos de datos.** Un preámbulo/entorno estandarizado (versiones fijadas, misma versión de Python, mismo estilo gráfico) es exactamente lo que las empresas montan para que un nuevo miembro reproduzca cualquier análisis el primer día (Huyen, cap. 10).
- **Comparación honesta de experimentos.** En proyectos reales de ML, los experimentos se comparan con la misma semilla y los mismos datos; de lo contrario no se puede atribuir una mejora al modelo y no al azar (Huyen, cap. 6). Las plataformas de experiment tracking (MLflow, Weights & Biases) registran la semilla como un hiperparámetro más.
- **Auditoría y regulación.** En sectores regulados (banca, salud) la reproducibilidad no es opcional: hay que poder regenerar exactamente el modelo que tomó una decisión. Semillas, versiones y datos versionados son parte del expediente.
- **Identidad visual de informes.** Los equipos de analítica definen `rcParams`/paletas corporativas compartidas para que todos los dashboards e informes tengan el mismo aspecto, igual que hace el preámbulo con su paleta de seis colores (mecanismo descrito en McKinney, cap. 9).

## Errores comunes y malinterpretaciones

- **"Fijé `np.random.seed` y ya todo es reproducible."** Falso: solo fija el generador global de NumPy. El `random` estándar de Python, los `random_state` de sklearn y los frameworks de deep learning tienen generadores propios, y frameworks/hardware pueden introducir no determinismo adicional (Huyen, cap. 6).
- **Re-ejecutar celdas sueltas y esperar los mismos números.** El estado del generador avanza con cada llamada; la reproducibilidad exige re-ejecutar desde la semilla, en orden. Ligado a esto: ejecutar celdas fuera de orden es la causa número uno de notebooks irreproducibles (Huyen, cap. 10).
- **Silenciar todos los warnings en código de producción.** Aceptable en apuntes; peligroso en sistemas reales, donde los avisos son señales tempranas de fallos silenciosos. Preferible el filtrado selectivo por módulo y mensaje (Albon, cap. 10).
- **Actualizar con `pip` paquetes de un entorno conda.** Puede dejar el entorno inconsistente; primero `conda update` (McKinney, cap. 1).
- **`requirements.txt` sin versiones.** "Funciona en mi máquina" casi siempre se reduce a versiones distintas de un mismo paquete; fija siempre `paquete==versión`.
- **Confundir aleatorio con pseudoaleatorio.** Los números de `np.random` salen de un algoritmo determinista sembrado; esa es precisamente la propiedad que explotamos para reproducir resultados (McKinney, cap. 4; Albon, cap. 1).

## Conexiones con otros temas

- **Train/test split y validación cruzada:** el parámetro `random_state` de sklearn es la versión local de `SEMILLA`; sin él, cada partición sería distinta y las métricas no serían comparables entre ejecuciones.
- **Clasificación (KNN, regresión logística, SVM, árboles, ensembles):** `frontera_decision` se reutilizará para *ver* el sesgo inductivo de cada algoritmo — fronteras lineales vs. escalonadas vs. suaves — y para diagnosticar overfitting visualmente (fronteras muy retorcidas).
- **EDA y visualización:** los `rcParams` y la paleta del preámbulo son la base estética de todos los gráficos del curso; el mecanismo general de configuración de matplotlib se amplía en McKinney, cap. 9.
- **NumPy y vectorización:** el patrón meshgrid → ravel → predict → reshape del helper es un ejemplo canónico de *array-oriented programming* (McKinney, cap. 4), el estilo que reaparecerá en el cálculo de métricas y en el preprocesado.
- **MLOps:** entornos estandarizados, versiones fijadas y reproducibilidad de experimentos son los cimientos de los temas finales del itinerario hacia ML Engineer (Huyen, caps. 6 y 10).

## Ideas clave para recordar

- El preámbulo común implementa tres disciplinas profesionales en miniatura: **reproducibilidad** (semilla + versiones impresas), **convenciones compartidas** (alias `np`/`pd`/`plt`) y **consistencia visual** (rcParams + paleta).
- Los números de NumPy son **pseudoaleatorios**: misma semilla ⇒ misma secuencia, siempre. Esa es la base para comparar experimentos y reproducir errores.
- `np.random.seed` fija un estado **global** que avanza con cada llamada; los generadores aislados (`RandomState`, `default_rng`) evitan el estado global.
- La semilla de NumPy **no garantiza** reproducibilidad total de un sistema de ML: hay otras fuentes de aleatoriedad y de no determinismo (frameworks, hardware).
- `frontera_decision` = meshgrid denso + una predicción vectorizada + `contourf`: funciona con cualquier objeto que tenga `.predict` sobre 2 features.
- La vectorización NumPy es típicamente uno o dos órdenes de magnitud más rápida que los bucles Python equivalentes.
- Entorno profesional: entorno virtual estandarizado, versiones exactas en `requirements.txt`, misma versión de Python, y *Restart & Run All* antes de dar por bueno un notebook.

## Preguntas de estudio

1. **¿Qué significa que los números de `np.random` sean pseudoaleatorios y qué papel juega la semilla?** *Los genera un algoritmo determinista cuyo estado inicial es la semilla: la secuencia completa queda determinada por ella, de modo que la misma semilla reproduce exactamente los mismos números (McKinney, cap. 4; Albon, cap. 1).*
2. **¿Por qué fijar una semilla es una técnica de debugging en ML?** *Porque la aleatoriedad (inicialización de pesos, barajado de datos, particiones) impide saber si un cambio de rendimiento se debe al modelo o al azar; con semilla fija las ejecuciones son comparables y los errores, reproducibles (Huyen, cap. 6).*
3. **¿Fijar `np.random.seed(42)` garantiza que todo el pipeline sea reproducible? ¿Por qué?** *No: solo fija el generador global de NumPy; el `random` estándar, los `random_state` de sklearn, los frameworks de DL y el propio hardware pueden introducir aleatoriedad o no determinismo adicionales.*
4. **¿Qué hace exactamente `frontera_decision` para pintar la región de decisión?** *Construye con `meshgrid` una rejilla de 240×240 puntos que cubre el plano de las 2 features (con margen ±0.7), clasifica los 57 600 puntos con una sola llamada vectorizada a `modelo.predict`, devuelve las predicciones a forma de rejilla con `reshape` y colorea las regiones con `contourf`, superponiendo los datos reales con `scatter`.*
5. **¿Por qué `np.c_[xx1.ravel(), xx2.ravel()]` tiene forma `(n, 2)`?** *Porque `ravel` aplana cada matriz de la rejilla a un vector y `np.c_` los apila como columnas: el resultado es la matriz estándar (n_muestras, n_features) que esperan los modelos de sklearn.*
6. **¿Qué diferencia hay entre el generador global y `np.random.default_rng` / `RandomState`?** *El global es un estado compartido que cualquier llamada a `np.random.*` modifica; los generadores instanciados son objetos aislados con su propio estado, lo que evita interferencias entre partes del código.*
7. **¿Por qué es mala idea `warnings.filterwarnings("ignore")` en producción y cuál es la alternativa?** *Suprime señales tempranas de fallos en sistemas que ya fallan silenciosamente; la alternativa es filtrar selectivamente por módulo y mensaje, como hace Albon con un warning concreto de SciPy (Albon, cap. 10).*
8. **Cita tres prácticas de estandarización de entorno que eliminan bugs del tipo "en mi máquina funciona".** *Entorno virtual común (p. ej. conda), versiones exactas fijadas en `requirements.txt` (`paquete==versión`) y la misma versión de Python para todo el equipo (Huyen, cap. 10).*
9. **¿Qué riesgo de reproducibilidad introduce la statefulness de los notebooks y cómo se mitiga?** *Permite ejecutar celdas fuera de orden, de modo que el estado en memoria no se corresponde con el orden del documento; se mitiga ejecutando el preámbulo primero y validando con Restart & Run All.*
10. **¿Para qué sirve el `print` de versiones al final del preámbulo?** *Documenta con qué versiones de NumPy y pandas se generaron los resultados: es el primer punto de comparación si otra persona obtiene salidas distintas, y la versión mínima de la disciplina de fijar versiones del entorno.*
