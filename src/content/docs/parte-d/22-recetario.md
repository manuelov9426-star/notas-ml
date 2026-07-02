---
title: "22 · Apéndice: recetario sklearn por familia"
kicker: "Parte D · Complementos y cierre"
chapterMeta: "2 ejercicios"
---


Las líneas exactas para arrancar cada familia de modelos con valores por defecto sensatos. Todas asumen el preámbulo de la sección 0 y, donde aplica, un `Pipeline` con escalado:

```python
# ---------- REGRESIÓN ----------
from sklearn.linear_model import LinearRegression, RidgeCV, LassoCV
reg  = LinearRegression()                              # baseline en 1 línea
reg2 = RidgeCV(alphas=np.logspace(-3, 3, 13))          # elige alpha con CV interna
reg3 = LassoCV(cv=5, max_iter=20000)                   # idem + selección de features

# ---------- CLASIFICACIÓN LINEAL ----------
from sklearn.linear_model import LogisticRegression
clf = Pipeline([("e", StandardScaler()),
                ("m", LogisticRegression(max_iter=2000, C=1.0,
                                         class_weight="balanced"))])
# class_weight="balanced": re-pondera clases raras sin tocar los datos

# ---------- NAIVE BAYES (texto) ----------
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
nb = Pipeline([("vec", TfidfVectorizer(min_df=2, ngram_range=(1, 2))),
               ("m", MultinomialNB(alpha=1.0))])

# ---------- ÁRBOLES Y ENSAMBLES ----------
from sklearn.ensemble import (RandomForestClassifier,
                              HistGradientBoostingClassifier)
rf = RandomForestClassifier(n_estimators=300, max_features="sqrt",
                            oob_score=True, n_jobs=-1, random_state=42)
gb = HistGradientBoostingClassifier(learning_rate=0.08, max_iter=500,
                                    early_stopping=True,        # frena solo
                                    validation_fraction=0.15, random_state=42)

# ---------- SVM ----------
from sklearn.svm import SVC
svm = Pipeline([("e", StandardScaler()),
                ("m", SVC(kernel="rbf", C=1.0, gamma="scale",
                          probability=False))])   # probability=True es CARO

# ---------- RED NEURONAL (tabular) ----------
from sklearn.neural_network import MLPClassifier
red = Pipeline([("e", StandardScaler()),
                ("m", MLPClassifier(hidden_layer_sizes=(64, 32),
                                    early_stopping=True, n_iter_no_change=15,
                                    learning_rate_init=1e-3, max_iter=600,
                                    random_state=42))])

# ---------- CLUSTERING ----------
from sklearn.cluster import KMeans, DBSCAN
from sklearn.mixture import GaussianMixture
Xz = StandardScaler().fit_transform(X)                  # ¡escala SIEMPRE!
km = KMeans(n_clusters=4, n_init=10, random_state=42).fit(Xz)
gmm = GaussianMixture(4, covariance_type="full", n_init=5,
                      random_state=42).fit(Xz)          # elige K con .bic(Xz)
db = DBSCAN(eps=0.5, min_samples=5).fit(Xz)             # eps: k-distancias (16.4)

# ---------- REDUCCIÓN + MODELO ----------
from sklearn.decomposition import PCA
pipe_pca = Pipeline([("e", StandardScaler()),
                     ("pca", PCA(n_components=0.95)),   # 95% de varianza
                     ("m", LogisticRegression(max_iter=2000))])

# ---------- PERSISTIR ----------
import joblib
joblib.dump(pipe_pca, "modelo.joblib"); modelo = joblib.load("modelo.joblib")
```

:::note[CONCEPTO CLAVE]
El patrón que une todas las recetas es el `Pipeline`: encadena cada paso que *aprende algo de los datos* (escalado, vectorización, PCA, imputación, encoding) con el modelo final en un solo objeto que expone `fit` / `predict`. Esto no es estética: es la garantía estructural de que el preprocesamiento se ajusta solo con el train de cada fold (evita data leakage), de que en producción se aplican *exactamente* las mismas transformaciones que en entrenamiento, y de que el artefacto que persistes con joblib contiene el flujo completo, no solo el modelo. Huyen advierte que mantener dos pipelines separados —uno para entrenar y otro para servir— es una de las fuentes clásicas de bugs silenciosos en sistemas ML reales (Huyen, cap. 6-7).
:::

:::caution[ERROR TÍPICO]
`probability=False` en la receta de SVM no es una omisión: activar `probability=True` obliga a sklearn a entrenar una validación cruzada interna adicional (escalado de Platt) solo para estimar probabilidades, multiplicando el costo de entrenamiento. Si necesitas probabilidades de un SVM, la vía preferible es envolverlo en `CalibratedClassifierCV` (ver receta adicional más abajo). Ojo con el motivo: no es que `probability=True` no calibre —de hecho aplica el *mismo* escalado de Platt, con un costo del mismo orden que la propia `CalibratedClassifierCV`—; la ventaja de esta última es que es más general (sirve para cualquier estimador, ofrece regresión isotónica además de sigmoid, y te deja controlar la CV interna y diagnosticar con `calibration_curve`) y evita la conocida inconsistencia de `SVC(probability=True)`, donde `predict` y `predict_proba` pueden discrepar sobre la clase predicha.
:::

### Recetas adicionales que completan el recetario (complemento)

Las siguientes cuatro recetas no estaban en el recetario original pero son las que más se usan al pasar de notebook a proyecto real. Provienen del recetario de Albon y de la práctica de producción de Huyen; mantienen el mismo formato denso: copiar, pegar, ajustar.

**Receta A — Datos mixtos (numéricos + categóricos): `ColumnTransformer` + `Pipeline`.** Es la receta que resuelve la última fila de la guía de diagnóstico (22.1) *antes* de que el problema aparezca:

```python
# ---------- PREPROCESAMIENTO POR COLUMNAS (datos tabulares reales) ----------
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline

num_cols = ["edad", "ingreso", "antiguedad"]
cat_cols = ["ciudad", "canal", "segmento"]

pre = ColumnTransformer([
    ("num", Pipeline([("imp", SimpleImputer(strategy="median")),
                      ("esc", StandardScaler())]), num_cols),
    ("cat", Pipeline([("imp", SimpleImputer(strategy="most_frequent")),
                      ("ohe", OneHotEncoder(handle_unknown="ignore"))]), cat_cols),
])
modelo_completo = Pipeline([("pre", pre),
                            ("m", LogisticRegression(max_iter=2000,
                                                     class_weight="balanced"))])
modelo_completo.fit(X_train, y_train)        # acepta el DataFrame directamente
```

Dos detalles que evitan errores en producción: `SimpleImputer` dentro del pipeline aprende la mediana/moda *solo del train* y la reutiliza al predecir (sklearn no acepta NaN en la mayoría de los estimadores, como recuerda McKinney al preparar el dataset del Titanic: imputar es paso obligado antes de modelar — McKinney, cap. 13); y `handle_unknown="ignore"` hace que una categoría nunca vista en entrenamiento se codifique como vector de ceros en lugar de lanzar una excepción a las 3 de la mañana.

Nota bibliográfica: Albon (1.ª ed., 2018) resuelve este problema con `FeatureUnion`, que aplica *varios* transformadores a *todas* las columnas y concatena los resultados (Albon, cap. 12). `ColumnTransformer`, incorporado a sklearn poco después (v0.20), aplica transformadores distintos a *subconjuntos* de columnas, que es lo que un dataset tabular mixto realmente necesita. Hoy `ColumnTransformer` es el estándar para datos heterogéneos y `FeatureUnion` queda para el caso minoritario de combinar representaciones paralelas de las mismas features (p. ej., escalado + PCA en paralelo). Las notas del curso, que usan `ColumnTransformer` (sección 18.2), reflejan la práctica actual.

**Receta B — Búsqueda de hiperparámetros sobre el pipeline COMPLETO.** La regla de Albon: el preprocesamiento debe ser parte de las acciones que ejecuta `GridSearchCV` dentro de cada fold; preprocesar primero y buscar después contamina los folds de validación con información del fold reservado (Albon, cap. 12):

```python
# ---------- GRIDSEARCH SOBRE PIPELINE (sin fugas) ----------
from sklearn.model_selection import GridSearchCV, RandomizedSearchCV

pipe = Pipeline([("e", StandardScaler()),
                 ("pca", PCA()),
                 ("m", LogisticRegression(max_iter=2000))])

# convención de nombres: paso__hiperparámetro (doble guion bajo)
search_space = {"pca__n_components": [0.80, 0.90, 0.95],
                "m__C": np.logspace(-2, 2, 9)}

gs = GridSearchCV(pipe, search_space, cv=5, scoring="f1",
                  n_jobs=-1, verbose=1)        # n_jobs=-1: todos los núcleos
gs.fit(X_train, y_train)

gs.best_params_          # mejor combinación encontrada
gs.best_estimator_       # pipeline ya REENTRENADO con todo X_train
```

Tres apuntes de Albon que ahorran horas: (1) la sintaxis `paso__parametro` permite incluso poner **el propio algoritmo** como hiperparámetro — una lista de diccionarios donde un diccionario propone `{"m": [LogisticRegression()], "m__C": ...}` y otro `{"m": [RandomForestClassifier()], "m__n_estimators": ...}` compara familias enteras en una sola búsqueda (Albon, cap. 12); (2) por defecto, tras encontrar la mejor combinación, `GridSearchCV` reentrena automáticamente ese modelo con *todo* el conjunto de entrenamiento (`refit=True`) — `best_estimator_` ya está listo para usar; (3) cuando la rejilla crece, `RandomizedSearchCV` muestrea un número fijo de combinaciones (`n_iter`) de distribuciones de parámetros y suele encontrar configuraciones casi tan buenas con una fracción del costo (Albon, cap. 12).

:::tip[NIVEL EXPERTO]
El score que reporta `gs.best_score_` está *sesgado al alza*: usaste esos mismos folds para elegir los hiperparámetros, así que la mejor combinación lo es en parte por azar de los folds (es exactamente la fila "CV excelente, test mediocre" de la guía 22.1). La evaluación honesta del *procedimiento* de selección es la **CV anidada**: envolver el `GridSearchCV` (CV interna, que elige) dentro de un `cross_val_score` (CV externa, que evalúa): `cross_val_score(gs, X, y, cv=5).mean()`. Con 5 folds externos × 5 internos × k combinaciones, el número de modelos entrenados se dispara — es el precio de un número insesgado (Albon, cap. 12; coincide con la sección 5.3 del curso).
:::

**Receta C — Probabilidades calibradas con `CalibratedClassifierCV`.** Un modelo está *calibrado* si, de todas las veces que predice "70 % de probabilidad", el evento ocurre efectivamente el 70 % de las veces. Naive Bayes es el caso extremo: su *ranking* de clases es válido, pero sus `predict_proba` crudas se pegan a 0 y 1 y no significan nada como frecuencias (Albon, cap. 18). SVM y boosting también devuelven scores descalibrados.

```python
# ---------- CALIBRAR PROBABILIDADES ----------
from sklearn.calibration import CalibratedClassifierCV, calibration_curve
from sklearn.naive_bayes import GaussianNB

base = GaussianNB()
calibrado = CalibratedClassifierCV(base, cv=5, method="sigmoid")  # Platt
calibrado.fit(X_train, y_train)
calibrado.predict_proba(X_nuevo)     # ahora sí son probabilidades usables

# Diagnóstico visual: fracción real de positivos vs probabilidad predicha
prob_pos = calibrado.predict_proba(X_val)[:, 1]
frac_real, prob_media = calibration_curve(y_val, prob_pos, n_bins=10)
# un modelo perfecto dibuja la diagonal y = x
```

Cómo funciona: `CalibratedClassifierCV` hace k-fold internamente — entrena el modelo base en k−1 folds y usa el fold restante para ajustar una función que mapea scores a probabilidades reales; las probabilidades devueltas son el promedio de los k calibradores (Albon, cap. 18). El parámetro `method` ofrece dos opciones: `"sigmoid"` (escalado de Platt, paramétrico, robusto con pocos datos) e `"isotonic"` (regresión isotónica, no paramétrica, más flexible pero que **sobreajusta con muestras pequeñas**, del orden de cientos de observaciones — Albon recomienda sigmoid salvo que haya datos abundantes). Huyen eleva la calibración de detalle técnico a propiedad de primer orden de cualquier sistema predictivo: si las probabilidades alimentan decisiones cuantitativas (cuántos clics esperar de un anuncio, qué proporción de recomendaciones de cada género mostrar, qué umbral de riesgo dispara una intervención), un modelo descalibrado da números sistemáticamente equivocados aunque ordene bien — y cita la curva de calibración de sklearn como la herramienta estándar de diagnóstico (Huyen, cap. 6).

**Receta D — Persistencia robusta con joblib.** La línea del recetario original funciona; la versión profesional añade trazabilidad (Albon, cap. 21):

```python
# ---------- PERSISTIR CON TRAZABILIDAD ----------
import joblib, sklearn

version = sklearn.__version__
joblib.dump(gs.best_estimator_, f"modelo_v{version}.joblib")
# ... meses después, en la aplicación destino:
modelo = joblib.load(f"modelo_v{version}.joblib")
modelo.predict(X_nuevo)
```

Por qué joblib y no pickle a secas: joblib extiende pickle optimizando la serialización de arrays NumPy grandes — exactamente lo que contienen los modelos entrenados de sklearn (Albon, cap. 21). Por qué la versión en el nombre del archivo: los modelos serializados **no garantizan compatibilidad entre versiones de sklearn**; cargar un `.joblib` de la versión 1.2 con la 1.5 puede fallar o, peor, comportarse distinto en silencio. Registrar la versión convierte un misterio futuro en un diagnóstico de un minuto (Albon, cap. 21). (La ruta `from sklearn.externals import joblib` de Albon 2018 está obsoleta, como se señaló en 18.4; hoy `import joblib` directo.) Y persiste siempre el **pipeline completo** (preprocesamiento incluido), nunca el modelo suelto: el escalador ajustado es tan parte del modelo como los coeficientes.

:::note[PRACTÍCALO]
Toma cualquier dataset tabular con columnas numéricas y categóricas y encadena las cuatro recetas en orden: (1) construye el `ColumnTransformer` + modelo, (2) optimízalo con `GridSearchCV` sobre el pipeline completo incluyendo un hiperparámetro del preprocesamiento, (3) calibra el mejor modelo y dibuja su `calibration_curve` antes y después, (4) persiste el resultado con la versión en el nombre, reinicia el kernel y verifica que el `.joblib` cargado reproduce las predicciones. Ese circuito completo es, en miniatura, un proyecto de ML entregable.
:::

## 22.1 · Guía de diagnóstico: síntoma → causa probable → remedio

| Síntoma | Causa probable | Primer remedio |
|---|---|---|
| Train alto, validación baja | Sobreajuste (varianza) | Regularizar / simplificar / más datos / ensamblar (secciones 4, 7, 14) |
| Train Y validación bajos | Subajuste (sesgo) | Modelo más expresivo, mejores features, menos regularización |
| Métricas perfectas "demasiado pronto" | Fuga de datos casi seguro | Audita el pipeline: ¿algo se ajustó antes del split? ¿hay una feature que "conoce" el target? (5, ejercicio 2) |
| CV excelente, test mediocre | Sobre-elección de hiperparámetros sobre los mismos folds | CV anidada (5.3); menos combinaciones; test intocable |
| Producción peor que test | Drift de datos o split que no respetó la estructura | Compara distribuciones; revisa el splitter (5.4); reentrena (19.4) |
| Accuracy alta, clase rara invisible | Desbalance | F1/PR como métrica, `class_weight`, umbral de negocio (6) |
| Coeficientes gigantes con signos absurdos | Colinealidad entre features | Ridge; elimina redundantes; PCA (7, 17) |
| El gradiente no baja / oscila | Tasa de aprendizaje mala o datos sin escalar | Estandariza; baja γ ×10; prueba Adam (8.2, 13.5) |
| k-medias da grupos distintos cada corrida | Mínimos locales por inicialización | k-means++ con `n_init=10`; o GMM con `n_init` (15.3) |
| DBSCAN marca casi todo como ruido | Eps demasiado chico para la densidad real | Gráfica de k-distancias y sube Eps (16.4) |
| NaN o error de categoría nueva al predecir | Preprocesamiento fuera del pipeline | `ColumnTransformer` + `handle_unknown='ignore'` (18.2) |

### Por qué depurar modelos de ML es distinto a depurar software (Huyen, cap. 6)

La tabla anterior funciona porque ataca el rasgo más peligroso de los bugs de ML, que Huyen resume en tres frustraciones:

1. **Los modelos de ML fallan en silencio.** El código compila, la pérdida baja, las predicciones se generan... pero son incorrectas, y ni el desarrollador ni el usuario lo notan. No hay traceback que te avise de un escalador ajustado con datos de test. Por eso la guía diagnostica por *síntomas estadísticos* (métricas sospechosamente buenas, brechas train/val) y no por errores de ejecución.
2. **El ciclo de validación es lento.** En software tradicional cambias una línea y ves el efecto al instante; en ML, verificar si un arreglo funcionó puede exigir reentrenar y esperar a la convergencia — a veces horas, a veces hasta el despliegue. Conclusión práctica: cada hipótesis de la columna "causa probable" debe comprobarse con el experimento más barato posible antes de reentrenar a lo grande.
3. **Complejidad transversal.** Un sistema ML mezcla datos, etiquetas, features, algoritmo, código e infraestructura, a menudo propiedad de equipos distintos; cuando algo falla, puede ser cualquiera de esas capas o una combinación. La tabla del curso cubre sobre todo las capas de datos y algoritmo, que son las que controla quien modela.

Huyen cataloga además las cinco causas de fallo más frecuentes, que conviene recorrer mentalmente cuando un síntoma no encaja en la tabla: **restricciones teóricas** (los datos violan los supuestos del modelo — p. ej., frontera no lineal con modelo lineal: es el "subajuste" de la fila 2 visto desde otro ángulo), **mala implementación del modelo**, **mala elección de hiperparámetros** (el mismo modelo puede pasar de estado del arte a no converger solo por ellos), **problemas de datos** (pares muestra-etiqueta mal emparejados, etiquetas ruidosas, features normalizadas con estadísticas desactualizadas) y **mala elección de features** (demasiadas → overfitting o leakage; muy pocas → sin poder predictivo) (Huyen, cap. 6).

### Tres técnicas de depuración probadas en batalla (Huyen, cap. 6)

Como complemento curativo a la tabla, tres procedimientos que Huyen recoge de la práctica de ingenieros e investigadores (en la línea de la conocida "Recipe for Training Neural Networks" de Karpathy):

| Técnica | En qué consiste | Qué bug detecta |
|---|---|---|
| **Empieza simple y añade componentes de uno en uno** | Arranca con el modelo mínimo (una capa, sin regularización, sin trucos) y agrega cada pieza midiendo si ayuda o estorba. Lo contrario —clonar una implementación estado-del-arte y enchufar tus datos— hace imposible saber qué componente falla. | Aísla el componente culpable en arquitecturas compuestas |
| **Sobreajusta un lote pequeño** | Entrena con ~10-100 ejemplos y evalúa sobre esos mismos: debes alcanzar pérdida ≈ 0 / accuracy ≈ 100 %. Si un modelo no puede memorizar 10 ejemplos, hay un bug de implementación, no un problema de datos o capacidad. | Bugs de implementación (pérdida mal conectada, etiquetas desalineadas, gradientes que no fluyen) |
| **Fija la semilla aleatoria** | Inicialización, dropout y barajado introducen aleatoriedad; sin semilla fija no sabes si una mejora se debe a tu cambio o al azar, y nadie puede reproducir tus errores ni tus resultados. | Resultados no comparables / no reproducibles entre experimentos |

Observa que el recetario del curso ya practica la tercera: todos los `random_state=42` no son superstición, son reproducibilidad.

### Síntomas adicionales que la tabla del curso no cubre (extensión con Huyen, cap. 6)

| Síntoma | Causa probable | Primer remedio |
|---|---|---|
| El modelo no logra sobreajustar ni un lote diminuto | Bug de implementación (no de datos ni de capacidad) | Técnica "overfit a single batch": arregla el código antes de tocar hiperparámetros |
| Resultados distintos en cada corrida del mismo experimento | Semillas no fijadas (inicialización, shuffling, dropout) | Fija `random_state`/semillas en TODO; solo entonces compara experimentos |
| Buen promedio global, pero mal en un subgrupo crítico | Métrica agregada esconde rendimiento por segmento | Evaluación por *slices*: calcula la métrica por subgrupo relevante (clase, región, dispositivo) y no solo la global |
| Probabilidades extremas o que no coinciden con frecuencias reales | Modelo descalibrado (típico en NB, SVM, boosting) | `calibration_curve` para diagnosticar; `CalibratedClassifierCV` para corregir (receta C) |
| La predicción cambia al alterar un atributo que NO debería importar | Sesgo aprendido sobre una variable sensible | *Invariance test*: permuta el atributo sensible y exige salida idéntica; mejor aún, exclúyelo de las features |
| La predicción se mueve en dirección absurda al variar una feature | El modelo no aprendió la relación correcta | *Directional expectation test*: sube el tamaño del lote de una casa y verifica que el precio predicho no baje; si falla, no despliegues |
| Excelente con datos limpios, aleatorio con datos de usuarios | Datos de producción más ruidosos que los de entrenamiento | *Perturbation test*: añade ruido realista al test y elige el modelo que mejor resiste, no el mejor en datos limpios |

:::note[CONCEPTO CLAVE]
La depuración en ML debe ser **preventiva y curativa** a la vez (Huyen, cap. 6): la parte preventiva son los hábitos del recetario (pipeline para todo, semillas fijas, test intocable, baseline obligatorio); la curativa es esta guía síntoma → causa → remedio. Ninguna de las dos basta sola: sin prevención depurarás siempre, sin procedimiento curativo cada bug será una investigación desde cero.
:::

## 22.2 · Checklist final antes de entregar cualquier proyecto

| ✓ | Pregunta de control |
|---|---|
| 1 | ¿El test se usó UNA sola vez, después de congelar todas las decisiones? |
| 2 | ¿Todo lo que aprende de los datos (escala, imputación, encoding, selección, PCA) vive dentro del Pipeline? |
| 3 | ¿La métrica elegida refleja el desbalance y el costo real de cada error — y el umbral lo decidió el negocio? |
| 4 | ¿La validación respeta la estructura: grupos, tiempo, estratos? |
| 5 | ¿Hay un baseline tonto (media / clase mayoritaria / regla simple) contra el cual el modelo demuestre que aporta? |
| 6 | ¿Las importancias o coeficientes tienen sentido para alguien del dominio? |
| 7 | ¿Semillas fijadas, versiones registradas y el .joblib reproduce las predicciones del notebook? |
| 8 | ¿Sabes qué monitorear en producción y cuándo dispara un reentrenamiento? |

Si las ocho respuestas son sí, el proyecto está listo para ojos ajenos — que es la única prueba que importa.

### El punto 5, ampliado: la jerarquía de baselines de Huyen

"Una métrica, por sí misma, significa poco": la anécdota del F1 = 0.90 con un 90 % de positivos y los cinco baselines de Huyen (aleatorio → regla cero → heurística → humano → solución existente) ya se desplegaron en 19.1–19.2 y en el Ejercicio 1 de la sección 20; el "baseline tonto" del punto 5 del checklist es exactamente esa jerarquía, recorrida de más barato a más exigente. Lo que conviene añadir aquí, en clave de entrega, es el matiz del nivel 5 (soluciones existentes: lo que ya esté en producción, sean cascadas de if/else o un proveedor externo): tu modelo *no necesita superarlas* para ser útil si es mucho más barato o simple de operar — Huyen distingue entre un sistema "bueno" (mejor que el estado anterior) y un sistema "útil" (que merece desplegarse) (Huyen, cap. 6).

:::caution[ERROR TÍPICO]
Sobre el punto 2 del checklist: la fuente clásica de incumplimiento es imputar o escalar "rápidamente" sobre el DataFrame completo con pandas antes del split. McKinney mismo, al imputar la edad en el Titanic con la mediana, subraya que usa la mediana *del train* para rellenar train y test (McKinney, cap. 13) — incluso fuera de un Pipeline, la estadística debe aprenderse solo del train. El Pipeline simplemente hace imposible olvidarlo.
:::

:::tip[NIVEL EXPERTO]
El punto 8 (monitoreo y reentrenamiento) conecta con el hecho de que los modelos fallan en silencio también *después* del despliegue: el drift no lanza excepciones (Huyen, caps. 6 y 8). Mínimo viable de monitoreo: distribución de las features de entrada vs las de entrenamiento, distribución de las predicciones, y la métrica de negocio cuando las etiquetas reales llegan con retraso. El checklist del curso convierte esto en pregunta de entrega porque definirlo *después* de desplegar es definirlo tarde.
:::

## 22.3 · Plan de repaso de 7 días (45-60 min/día)

| Día | Foco | Tarea concreta (activa, cronómetro en mano) |
|---|---|---|
| 1 | Transversales | Secciones 4-6: redibuja la curva en U, el flujo train/val/test y la matriz de confusión con sus 4 métricas, de memoria, en papel. |
| 2 | Lineal + logística | Reproduce las derivaciones 8.3 y 9.1; resuelve los ejercicios 4 y 5 sin mirar; explica en voz alta por qué el gradiente de ambas tiene la misma forma. |
| 3 | Bayes + neuronas | Ejercicios de posterior (sección 10) y del perceptrón (sección 11) a mano; recita la tabla Perceptrón/Adaline/Logística completa. |
| 4 | Redes | Cuenta parámetros de 3 arquitecturas inventadas; explica gradiente desvaneciente con la figura 12.4 tapada; escribe la receta 13.7 de memoria. |
| 5 | Ensambles | Bagging vs boosting en 4 frases; ejecuta mentalmente AdaBoost sobre 5 puntos; repasa la tabla de costos de la sección 19. |
| 6 | No supervisado | k-medias a mano (ejercicio de la sección 15) y los dos pasos de EM sobre 4 puntos; dibuja núcleo/borde/ruido de DBSCAN. |
| 7 | Simulacro | V/F de la sección 20 + preguntas de entrevista, todo tapado; lo fallado marca la relectura de la mañana del examen. |

Y la regla final, heredada del manual: el día del parcial no se estudia nada nuevo — se duerme bien, que la consolidación también es descenso de gradiente.

:::note[PRACTÍCALO]
Añade al simulacro del día 7 un ejercicio de esta sección: con la tabla 22.1 tapada, que alguien te lea solo la columna "Síntoma" y tú respondas causa y remedio en voz alta. Es el formato exacto en que estos contenidos aparecen tanto en exámenes como en entrevistas técnicas ("tu modelo da 99 % de accuracy en validación al primer intento, ¿qué sospechas?").
:::

## Aplicaciones reales

- **Entrega de un modelo a un equipo de software.** El flujo recetario → GridSearch sobre pipeline → calibración → `joblib.dump` del pipeline completo con versión en el nombre es, literalmente, el protocolo con el que un modelo pasa de notebook a una aplicación web o un microservicio: la aplicación destino solo necesita `joblib.load` y `predict` (Albon, cap. 21).
- **Scoring de riesgo y pricing.** Cuando la probabilidad alimenta una decisión cuantitativa (prima de seguro, provisión de impago, número esperado de clics de una campaña), la calibración deja de ser opcional: un modelo que ordena bien pero predice 10 % donde la frecuencia real es 5 % duplica sistemáticamente la estimación de eventos (Huyen, cap. 6).
- **Auditoría de equidad antes de desplegar.** Los invariance tests de la tabla extendida reproducen el hallazgo del estudio de Berkeley sobre hipotecas: solicitudes rechazadas que, al eliminar las features identificadoras de raza, eran aceptadas. Permutar atributos sensibles y exigir salida idéntica es hoy práctica de auditoría estándar en crédito, contratación y salud (Huyen, cap. 6).
- **Triage de incidentes en producción.** La guía 22.1 es el runbook de guardia: "producción peor que test" y "NaN o categoría nueva al predecir" son, en la experiencia de sistemas reales, los dos tickets más frecuentes de un modelo recién desplegado, y ambos se previenen con el mismo artefacto — el pipeline completo persistido.
- **Competencia y benchmark interno.** Los cinco baselines de Huyen estructuran cualquier evaluación de "¿merece la pena este modelo?": en muchos proyectos corporativos el modelo no compite contra el estado del arte sino contra la heurística de negocio existente, y el umbral de adopción es superarla *lo suficiente* como para pagar el costo de operarlo.

## Errores comunes y malinterpretaciones

- **Usar el recetario como sustituto del diagnóstico.** Las recetas dan puntos de partida sensatos, no resultados finales: copiar `HistGradientBoostingClassifier(learning_rate=0.08, ...)` y no mirar nunca las curvas de validación es cargo cult. La receta arranca; la tabla 22.1 corrige el rumbo.
- **Preprocesar fuera del pipeline "porque es solo una vez".** Cada `fit_transform` sobre el dataset completo antes del split es leakage; cada transformación manual no persistida es una discrepancia futura entre entrenamiento y producción. Es la causa raíz de tres filas distintas de la guía de diagnóstico.
- **Confundir `gs.best_score_` con el rendimiento esperado.** Es el score de la mejor combinación *sobre los folds que la eligieron*: optimista por construcción. El número honesto sale de la CV anidada o del test final intocado (Albon, cap. 12).
- **Tratar `predict_proba` como probabilidad real sin verificar calibración.** Especialmente con Naive Bayes (valores pegados a 0 y 1) y SVM (scores, no probabilidades). Verifica con `calibration_curve` antes de usar los números para decidir (Albon, cap. 18; Huyen, cap. 6).
- **Calibrar con `method="isotonic"` con pocos datos.** La regresión isotónica es no paramétrica y sobreajusta con muestras del orden de cientos de observaciones; con datos escasos, sigmoid/Platt (Albon, cap. 18).
- **Compartir un `.pkl`/`.joblib` sin registrar la versión de sklearn.** La compatibilidad entre versiones no está garantizada; el fallo puede ser silencioso. Versión en el nombre del archivo y en un registro de experimentos (Albon, cap. 21).
- **Celebrar una métrica sin baseline.** F1 = 0.90 puede ser azar puro si la clase positiva es el 90 % de los datos. Primero el baseline aleatorio y la regla cero; después el champán (Huyen, cap. 6).
- **Depurar cambiando tres cosas a la vez.** Con la lentitud del ciclo entrenar-validar, cambiar hiperparámetros, features y arquitectura simultáneamente garantiza no saber qué funcionó. Un cambio por experimento, semilla fija, registro de cada corrida (Huyen, cap. 6).

## Conexiones con otros temas

- **Secciones 4-5 (sobreajuste, validación y leakage):** la guía 22.1 es la versión operativa de esos capítulos — la curva en U se convierte en las filas 1-2; el protocolo train/val/test y la CV anidada, en las filas 3-4.
- **Sección 6 (métricas y desbalance):** la fila "accuracy alta, clase rara invisible" y el punto 3 del checklist aplican directamente F1/PR y el umbral de negocio; la calibración (receta C) es el paso siguiente cuando el umbral se fija sobre probabilidades.
- **Secciones 7 y 17 (regularización y PCA):** remedio de la fila de colinealidad; la receta `pipe_pca` muestra cómo PCA entra al pipeline como un paso más, con `n_components` tratable como hiperparámetro en la búsqueda (Albon, cap. 12).
- **Secciones 15-16 (clustering):** las filas de k-means y DBSCAN remiten a la inicialización k-means++ y a la gráfica de k-distancias; la regla "¡escala SIEMPRE!" del recetario es la misma lección de distancias de esos capítulos.
- **Sección 18.2 (ColumnTransformer):** la receta A de esta sección es su despliegue completo, con imputación y `handle_unknown="ignore"`.
- **Sección 19.4 (drift y reentrenamiento):** la fila "producción peor que test" y el punto 8 del checklist son la puerta de entrada al monitoreo continuo que Huyen desarrolla como disciplina propia (Huyen, cap. 8).
- **Hacia MLOps:** todo el apéndice es el eslabón entre el curso y la ingeniería de sistemas ML — pipeline persistido, versiones registradas, baselines documentados y monitoreo definido son los prerequisitos de cualquier plataforma de despliegue.

## Ideas clave para recordar

- El recetario existe para que el arranque de cualquier proyecto cueste minutos, no días: valores por defecto sensatos + Pipeline + semilla fija.
- Todo lo que aprende de los datos vive dentro del Pipeline; el Pipeline completo es la unidad que se valida, se busca con GridSearch, se calibra y se persiste.
- En `GridSearchCV`, el preprocesamiento es parte del espacio de búsqueda (`paso__parametro`), y el score de la búsqueda es optimista: la evaluación honesta exige CV anidada o test virgen (Albon, cap. 12).
- Los modelos de ML fallan en silencio, su ciclo de validación es lento y su complejidad es transversal: por eso se depura por síntomas estadísticos, con la tabla síntoma → causa → remedio.
- Tres técnicas curativas universales: empieza simple y añade de uno en uno; sobreajusta un lote pequeño para descartar bugs de implementación; fija las semillas para poder comparar.
- Una métrica sin baseline no significa nada: aleatorio → regla cero → heurística → humano → solución existente, en ese orden.
- Probabilidad ≠ score: verifica calibración con `calibration_curve` y corrige con `CalibratedClassifierCV` (sigmoid con pocos datos, isotonic con muchos) (Albon, cap. 18).
- Persiste con joblib el pipeline completo, registra la versión de sklearn, y comprueba que el artefacto cargado reproduce las predicciones del notebook (Albon, cap. 21).
- El checklist de 8 preguntas es el contrato de entrega: si una respuesta es "no", el proyecto no está listo para ojos ajenos.

## Preguntas de estudio

1. **¿Por qué la receta de SVM lleva `probability=False` y qué alternativa hay si necesitas probabilidades?**
   *Porque `probability=True` entrena una CV interna adicional (escalado de Platt) solo para estimar probabilidades, encareciendo el ajuste. La alternativa preferible es envolver el clasificador en `CalibratedClassifierCV`: a un costo del mismo orden es más general (cualquier estimador, isotonic además de sigmoid, diagnóstico con `calibration_curve`) y evita la inconsistencia entre `predict` y `predict_proba` de `SVC(probability=True)`.*

2. **¿Qué diferencia a `ColumnTransformer` de `FeatureUnion` y cuál usarías para un dataset con columnas numéricas y categóricas?**
   *`FeatureUnion` aplica varios transformadores a todas las columnas y concatena resultados; `ColumnTransformer` aplica transformadores distintos a subconjuntos de columnas. Para datos mixtos, `ColumnTransformer` (con imputación + escalado en numéricas e imputación + one-hot en categóricas).*

3. **¿Por qué el preprocesamiento debe ir dentro del pipeline cuando usas `GridSearchCV`?**
   *Porque la CV trata cada fold reservado como datos no vistos: si escalas o reduces dimensión antes de la búsqueda, esos pasos ya vieron el fold de validación y el score queda contaminado (leakage). Dentro del pipeline, cada fold reajusta el preprocesamiento solo con su porción de entrenamiento (Albon, cap. 12).*

4. **Tu CV interna da 0.95 pero el test final da 0.88. ¿Qué pasó y cómo se obtiene un número honesto?**
   *Sobre-elección de hiperparámetros sobre los mismos folds: la mejor combinación lo es en parte por azar de esos folds. El número insesgado sale de la CV anidada (GridSearchCV envuelto en `cross_val_score`) o del test usado una única vez.*

5. **Define modelo calibrado y da un caso donde el ranking correcto no basta.**
   *Un modelo está calibrado si, cuando predice probabilidad X, el evento ocurre con frecuencia X. Para estimar cuántos clics recibirá un anuncio no basta ordenar bien los anuncios: si predice 10 % donde la realidad es 5 %, la estimación de volumen sale el doble de lo real (Huyen, cap. 6).*

6. **¿Cuáles son los cinco baselines de Huyen y por qué un F1 de 0.90 puede no significar nada?**
   *Aleatorio, regla cero (clase mayoritaria), heurística simple, humano y solución existente. Con una clase positiva al 90 %, predecir al azar según la distribución de etiquetas ya da F1 ≈ 0.90: sin baseline, la cifra no demuestra aprendizaje.*

7. **¿Qué diagnostica la técnica "sobreajustar un lote pequeño" y qué concluyes si falla?**
   *Entrenar y evaluar sobre ~10-100 ejemplos debe dar pérdida casi nula. Si el modelo no puede memorizar un puñado de ejemplos, hay un bug de implementación (pérdida mal conectada, etiquetas desalineadas), no un problema de capacidad ni de datos (Huyen, cap. 6).*

8. **¿Por qué se incluye la versión de sklearn en el nombre del `.joblib` y qué debe contener exactamente el archivo?**
   *Porque los modelos serializados no garantizan compatibilidad entre versiones de sklearn y el fallo puede ser silencioso; la versión en el nombre acelera el diagnóstico (Albon, cap. 21). El archivo debe contener el pipeline completo —preprocesamiento incluido—, no solo el modelo.*

9. **En producción el modelo lanza un error al recibir una categoría nueva. ¿Causa y prevención?**
   *El encoding se hizo fuera del pipeline o sin tolerancia a categorías no vistas. Prevención: `OneHotEncoder(handle_unknown="ignore")` dentro de un `ColumnTransformer` en el pipeline persistido — la categoría nueva se codifica como vector de ceros en lugar de romper el servicio.*

10. **¿Qué es un invariance test y qué revela el caso de las hipotecas de Berkeley?**
    *Consiste en cambiar un atributo que no debería influir (raza, género, nombre) y exigir que la predicción no cambie. En el estudio de Berkeley, solicitudes hipotecarias rechazadas eran aceptadas al eliminar las features identificadoras de raza: el modelo había aprendido un sesgo que lo hacía inutilizable por buena que fuera su métrica global (Huyen, cap. 6).*

---

*Curso de Aprendizaje de Máquina — Andrés Moreno Barbosa · Documento de repaso integrado (manual + Clases 1–12) · figuras y salidas generadas por el código del propio documento.*
