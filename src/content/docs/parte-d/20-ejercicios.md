---
title: "20 · Ejercicios integradores (con solución)"
kicker: "Parte D · Complementos y cierre"
chapterMeta: "3 ejercicios"
---


Esta sección es el cierre activo del curso: ejercicios que cruzan varias clases a la vez (métricas + desbalance, pipelines + fugas, clustering + criterio de diseño, gradiente + cálculo a mano), preguntas exprés de entrevista, una ruta de estudio para el parcial y una batería de verdadero/falso. La forma correcta de usarla no es leerla: es **taparte cada solución, producir la tuya por escrito y solo entonces comparar**. El error que cometas aquí, donde no cuesta nada, es el que ya no cometerás en el examen ni en producción.

:::note[PRACTÍCALO]
Antes de mirar ninguna solución, responde los 7 ejercicios en papel con un límite de 10 minutos por ejercicio. Anota no solo tu respuesta sino tu *nivel de confianza* (alta/media/baja). Los fallos con confianza alta son los más valiosos: señalan conceptos que crees dominar y no dominas — exactamente lo que un examen (o una entrevista) está diseñado para encontrar.
:::

Cada solución original del profesor se conserva íntegra y se acompaña de tres añadidos editoriales: **el porqué a fondo** (la teoría que sostiene la respuesta), **dónde tropieza un estudiante** (los errores típicos al resolverlo) y **variantes** (el mismo ejercicio con un giro, para verificar que entendiste el principio y no memorizaste la respuesta). Al final, y claramente marcados como **[NUEVOS]**, hay cuatro ejercicios integradores adicionales inspirados en el recetario de Chris Albon (pipelines completos, `GridSearchCV`, comparación de modelos) y en las preguntas de diseño de sistemas de Chip Huyen (framing, leakage, métricas de negocio).

## Ejercicio 1 · El clasificador 'excelente' que no sirve

**Enunciado.** Un compañero entrena un detector de fraude (0.8% de fraudes) y celebra: «accuracy de 99.2%». ¿Qué está mal, qué métricas pedirías y qué umbral usarías?

**SOLUCIÓN**

Predecir 'no fraude' siempre ya da 99.2% de accuracy: la métrica no distingue su modelo del modelo trivial. Hay que pedir la matriz de confusión y la pareja precision/recall sobre la clase fraude (y la curva P-R, cuya línea base es 0.008). El umbral no es 0.5: se baraja con la curva F1-vs-umbral o, mejor, ponderando el costo de un fraude no detectado contra el de bloquear una transacción legítima — decisión de negocio (sección 6.4).

**El porqué a fondo.** La accuracy falla en datos desbalanceados por una razón estructural: trata a todas las clases por igual, así que el desempeño sobre la clase mayoritaria *domina* la métrica — y eso es especialmente grave cuando la clase mayoritaria es justo la que no te interesa (Huyen, cap. 4). El desbalance, además, no es una rareza: en el mundo real es la norma — la mayoría de los visitantes no hace clic en "comprar" y la mayoría de los cánceres son, afortunadamente, raros (Albon, cap. 5). Y los eventos raros suelen ser los *más* interesantes de predecir, porque cada fraude detenido es dinero contante ahorrado: el detector de fraude es uno de los casos de uso favoritos de la industria precisamente porque su métrica de ML se traduce directamente en una métrica de negocio (Huyen, cap. 2). Hay una tercera razón de fondo: los costos de error son **asimétricos** — clasificar mal un fraude (FN) cuesta mucho más que revisar de más una transacción legítima (FP), y la accuracy es ciega a esa asimetría.

La disciplina correcta ante cualquier métrica es preguntar primero: **¿comparada contra qué baseline?** Los cinco baselines de Huyen (cap. 6) están definidos en la tabla canónica de 19.1; aquí basta aterrizarlos al caso de fraude:

| Baseline (ver 19.1) | En este ejercicio |
|---|---|
| **Aleatorio** | Con 0.8% de positivos, predecir según la distribución da F1 ≈ 0.008 |
| **Regla cero** (*zero rule*) | "Nunca es fraude" → accuracy 99.2%: exactamente lo que celebra el compañero |
| **Heurística simple** | P. ej., "monto > 3σ del histórico del cliente" |
| **Humano** | Lo que hoy logra el equipo antifraude |
| **Solución existente** | El motor de reglas que el modelo pretende reemplazar |

El peligro inverso también existe — el caso del F1 de 0.90 citado en 19.2, alcanzable por puro azar cuando la clase positiva es el 90% — y su lección es simétrica a la del ejercicio: ni una accuracy alta ni un F1 alto significan nada sin la prevalencia y el baseline al lado.

El siguiente código adicional muestra el "modelo trivial" del ejercicio hecho objeto de sklearn — `DummyClassifier`, pensado exactamente para materializar baselines (Albon, cap. 11):

```python
# ADICIONAL: el modelo trivial del ejercicio, como objeto de sklearn
from sklearn.dummy import DummyClassifier
# un "fraude" sintético con la prevalencia del enunciado (0.8% de positivos)
X_f, y_f = make_classification(n_samples=10000, weights=[0.992],
                               flip_y=0, random_state=SEMILLA)
Xtr, Xte, ytr, yte = train_test_split(X_f, y_f, stratify=y_f, random_state=SEMILLA)
trivial = DummyClassifier(strategy="most_frequent")   # regla cero: siempre 'no fraude'
trivial.fit(Xtr, ytr)
print(f"accuracy del modelo que no hace nada: {trivial.score(Xte, yte):.3f}")
# → 0.992 con 0.8% de fraudes: el listón real que hay que superar
```

Las estrategias útiles son `most_frequent` (regla cero), `stratified` (predice respetando las proporciones de clase del train) y `uniform` (azar puro 50/50) (Albon, cap. 11). Si tu modelo de verdad no supera con claridad a este objeto de tres líneas, no tienes modelo.

**¿Y después del diagnóstico, qué?** El recetario ordena las estrategias contra el desbalance en una escalera de preferencia (Albon, cap. 5): (1) **conseguir más datos** de la clase minoritaria — la mejor opción y la menos disponible; (2) **cambiar la métrica** (matriz de confusión, precision, recall, F1, curvas); (3) usar el parámetro `class_weight` de los modelos que lo ofrecen — `class_weight="balanced"` genera pesos inversamente proporcionales a las frecuencias de clase, encareciendo los errores sobre la clase rara; (4) **remuestrear**: *downsampling* de la mayoritaria (muestrear sin reemplazo hasta igualar a la minoritaria) o *upsampling* de la minoritaria (muestrear con reemplazo hasta igualar a la mayoritaria).

:::caution[ERROR TÍPICO]
Hacer *upsampling* (o SMOTE) **antes** del split pone clones del mismo dato en ambos lados y las métricas se inflan: el remuestreo va después de dividir y solo sobre el train (§5).
:::

:::tip[NIVEL EXPERTO]
¿Por qué la curva P-R y no la ROC en desbalance extremo? Porque la ROC usa la tasa de falsos positivos FP/(FP+TN), y con 992 negativos por cada 8 positivos, el denominador gigante hace que miles de falsas alarmas apenas muevan la curva: la ROC luce espléndida mientras la precision se hunde. La curva P-R, en cambio, tiene a los positivos en ambos ejes y su línea base es la prevalencia (0.008): cualquier mejora visible sobre esa línea es mejora real. Regla práctica: prevalencia < 5% → mira P-R primero.
:::

**Variantes para practicar.** (a) Si la prevalencia fuera 50%, ¿la accuracy sería una métrica razonable? — *Sí: el modelo trivial daría 50% y cualquier accuracy claramente superior indica aprendizaje real; el problema de la accuracy no es la métrica en sí sino el desbalance.* (b) Calcula el F1 del baseline aleatorio uniforme con 0.8% de positivos — *precision ≈ 0.008 (de lo que marca positivo, acierta la prevalencia), recall = 0.5 (marca positivo la mitad de las veces), F1 ≈ 0.0157: ese es el "cero efectivo" de la tarea.* (c) Tu jefe pregunta "¿cuánto dinero ahorra el modelo?": traduce precision/recall a términos de negocio — *recall × (fraudes/mes) × (costo medio por fraude) = ahorro bruto; (1 − precision) × alarmas/mes × costo de revisión = costo operativo; el umbral óptimo maximiza la diferencia (sección 6.4; Huyen, cap. 2).*

## Ejercicio 2 · ¿Dónde está la fuga?

```python
# ¿Qué está mal en este flujo? (pista: hay DOS fugas)
X_all = StandardScaler().fit_transform(X_bc)            # (1)
sel = np.argsort(np.abs(np.corrcoef(X_all.T, y_bc)[-1, :-1]))[-10:]  # (2)
Xtr, Xte, ytr, yte = train_test_split(X_all[:, sel], y_bc, random_state=SEMILLA)
```

**SOLUCIÓN**

(1) El escalador se ajustó con TODO X: la media y desviación del test contaminaron el train. (2) Peor aún: las 10 features se eligieron por su correlación con y usando todos los datos — el test participó en la selección. Ambos pasos van después del split y dentro de un Pipeline (StandardScaler + SelectKBest + modelo) para que la validación cruzada los reajuste en cada fold. Las métricas de un flujo con fugas son ciencia ficción.

**El porqué a fondo.** *Data leakage* es el fenómeno por el cual una forma de la etiqueta "se filtra" en las features usadas para predecir, estando esa información **no disponible en inferencia** (Huyen, cap. 5). La fuga (1) es el caso de libro: escalar exige estadísticas *globales* — media, varianza — y calcularlas con todo el dataset filtra la distribución del test hacia el entrenamiento, permitiendo al modelo "ajustarse" a datos que se supone no ha visto; en producción esa información no existe, y el rendimiento cae (Huyen, cap. 5). La regla es siempre la misma (la receta canónica, en §5). Huyen señala que algunos practicantes recomiendan dividir incluso *antes del análisis exploratorio*, para no ganar accidentalmente ninguna información del test.

La fuga (2) es más grave porque no contamina un par de estadísticas: contamina la **estructura misma del modelo**. Elegir las features por su correlación con $y$ usando todos los datos significa que el test votó sobre qué información ve el modelo; el conjunto "independiente" ya no lo es. Y el remedio del Pipeline no es cosmético: cuando `GridSearchCV` o `cross_val_score` evalúan con validación cruzada, *fingen* que el fold apartado no se ha visto — y por tanto el fold apartado no puede haber participado en el ajuste de **ningún** paso de preprocesamiento. Por eso no se puede preprocesar y luego cruzar-validar: el preprocesamiento debe formar parte de las acciones que la validación cruzada repite dentro de cada fold, que es exactamente lo que el Pipeline le delega a sklearn (Albon, caps. 11 y 12).

¿Cuánto infla la fuga? Depende de dónde muerda. En un dataset holgado y con señal genuina —como el de cáncer de mama del curso, 569 muestras y 30 features informativas— la selección por correlación apenas cambia: las mismas features ganadoras salen elegidas con el test delante o sin él, y la fuga (2) vale casi cero. Donde de verdad muerde es en el régimen opuesto, tristemente común en genómica y en cualquier problema *ancho*: **muchísimas más features que muestras (p ≫ n) y poca o ninguna señal**. Llevémoslo al extremo —2000 features de puro ruido, 60 muestras, etiqueta lanzada a cara o cruz— y comparemos los dos flujos **con el mismo protocolo de validación cruzada**, de modo que la única diferencia sea *dónde* ocurre la selección. Es el experimento clásico de ESL (§7.10.2), el mismo que la sección 5 usa como advertencia central:

```python
# ADICIONAL: ¿cuánto vale la mentira? El régimen p ≫ n donde la fuga SÍ muerde
import numpy as np
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.model_selection import cross_val_score, RepeatedStratifiedKFold

rng = np.random.default_rng(SEMILLA)
X_ruido = rng.standard_normal((60, 2000))             # 2000 features de PURO ruido
y_ruido = rng.permutation(np.tile([0, 1], 30))        # 30 vs 30, azar: nada que aprender

# MISMO protocolo en ambos flujos: la única diferencia es DÓNDE se seleccionan las features
cv = RepeatedStratifiedKFold(n_splits=5, n_repeats=20, random_state=SEMILLA)

# flujo CON fuga: elegir las 10 "mejores" mirando TODO el dataset y solo después cruzar-validar
top10 = SelectKBest(f_classif, k=10).fit(X_ruido, y_ruido).transform(X_ruido)
fuga = cross_val_score(LogisticRegression(max_iter=5000), top10, y_ruido, cv=cv)

# flujo SIN fuga: la selección vive DENTRO del Pipeline y se rehace en cada fold
pipe = Pipeline([("sel", SelectKBest(f_classif, k=10)),
                 ("clf", LogisticRegression(max_iter=5000))])
limpio = cross_val_score(pipe, X_ruido, y_ruido, cv=cv)

print(f"accuracy con fuga (selección global, luego CV):    {fuga.mean():.3f} +/- {fuga.std():.3f}")
print(f"accuracy sin fuga (selección dentro del Pipeline): {limpio.mean():.3f} +/- {limpio.std():.3f}")
```

**Salida**
```text
accuracy con fuga (selección global, luego CV):    0.853 +/- 0.097
accuracy sin fuga (selección dentro del Pipeline): 0.558 +/- 0.118
```

Casi treinta puntos de accuracy de pura ficción. La etiqueta era una moneda al aire —**no hay absolutamente nada que aprender**— y el flujo honesto lo confirma quedándose clavado en el azar (0.558, a un paso del 0.5). Pero basta con dejar que las 10 features "ganadoras" se eligieran mirando también los folds que luego harán de test para fabricar un 85% que no significa nada: el test votó qué features ve el modelo, y esos folds ya no son ciegos. Fíjate en que ambos números salen del *mismo* `cross_val_score` con la *misma* CV repetida: la brecha no es el artefacto de comparar un split contra una validación cruzada —esa es justo la trampa que enseña a evitar el Ejercicio B, donde todo se juzga con un único protocolo—, sino el precio real de la fuga (2), aislado y medido como-con-como. Y este es su hábitat: cuantas más features y menos muestras, más grande el "descubrimiento" inventado (ESL, §7.10.2).

**El mapa completo de las fugas.** El escalado-antes-del-split es solo una especie de un género amplio: la taxonomía de las seis causas — con los casos reales que la ilustran, de los modelos COVID que aprendían la postura del paciente o la fuente tipográfica del hospital hasta la fuga reversible de Ion Switching en Kaggle — vive en §5.

:::tip[NIVEL EXPERTO]
¿Cómo se *detecta* una fuga que no se ve? Tres prácticas profesionales (Huyen, cap. 5): (1) mide la correlación de cada feature con la etiqueta — una correlación inusualmente alta merece investigación, y ojo: dos features inocentes por separado pueden filtrar juntas (fecha de inicio y fecha de fin no dicen nada del tenure de un empleado por separado; juntas, lo delatan); (2) haz *estudios de ablación* — si quitar una feature derrumba el modelo, entiende por qué era tan importante; (3) desconfía de la feature nueva que dispara la métrica: o es buenísima, o contiene la etiqueta. Y trata cada mirada al test como material radiactivo: usarlo para cualquier cosa que no sea reportar el desempeño final — ideas de features, ajuste de hiperparámetros — es fuga del futuro hacia tu entrenamiento. (La detección, sistematizada junto a la receta y la taxonomía, en §5.)
:::

:::caution[ERROR TÍPICO]
El `Pipeline` solo previene las fugas **de preprocesamiento**; el split temporal, los duplicados, los grupos y la fuga de generación se resuelven con el diseño del split y conocimiento del dominio (ver §5).
:::

**Variantes para practicar.** (a) Añade al flujo del enunciado una línea `X_bc = SimpleImputer(strategy="mean").fit_transform(X_bc)` al inicio: ¿cuántas fugas hay ahora? — *Tres: la imputación con la media global es la misma enfermedad que el escalado (§5); va dentro del Pipeline.* (b) El dataset son precios diarios de acciones de 2019–2024 y el split es `train_test_split(shuffle=True)`: ¿qué está mal aunque uses Pipeline? — *Fuga temporal: días del futuro entrenan al modelo que predice el pasado; partir por tiempo.* (c) ¿Por qué `cross_val_score` sobre un Pipeline que incluye `StandardScaler` (como el remedio canónico de arriba) reajusta el escalador 5 veces y no 1? — *Porque en cada fold el conjunto de validación cambia, y el escalador solo puede ver el train de* ese *fold: una sola pasada de escalado contaminaría los 5 folds con información cruzada.*

## Ejercicio 3 · Elegir el algoritmo de clustering

**Enunciado.** Tienes coordenadas GPS de incidentes urbanos: zonas densas con formas que siguen avenidas, mucho punto suelto. ¿k-medias, jerárquico, GMM o DBSCAN? ¿Cómo fijas los hiperparámetros?

**SOLUCIÓN**

DBSCAN: las formas siguen calles (no son esferas ni elipses), hay ruido que debe quedar fuera y no sabes k. k-medias partiría las avenidas en pedazos y tragaría los outliers; GMM ayuda con elipses pero no con formas arbitrarias. Eps y MinPts salen de la gráfica de distancias al k-ésimo vecino (codo) vista en 16.4; si hay barrios con densidades muy distintas, HDBSCAN. Validación: silueta con cautela + inspección en el mapa.

**El porqué a fondo.** La motivación de DBSCAN es exactamente la del enunciado: los clústeres son **zonas donde muchas observaciones se apiñan**, sin ningún supuesto sobre su forma (Albon, cap. 19). Su mecánica en cuatro pasos: se elige una observación al azar; si tiene un mínimo de vecinos cercanos se considera parte de un clúster; el paso se repite recursivamente sobre los vecinos, los vecinos de los vecinos, etc. — esos son los puntos *núcleo* del clúster; cuando se agotan los vecinos, se reinicia con otro punto. Al terminar, los puntos cercanos a un clúster pero no-núcleo se anexan como *borde*, y lo que no está cerca de ningún clúster queda etiquetado como **outlier con el valor −1** en `labels_`. Sus tres hiperparámetros: `eps` (distancia máxima para que otra observación cuente como vecina), `min_samples` (vecinos mínimos a distancia ≤ eps para ser punto núcleo) y `metric` (la métrica de distancia que da sentido a eps).

Eso explica el descarte de los demás candidatos pieza por pieza. **k-medias** minimiza inercia hacia centroides: sus clústeres son celdas de Voronoi convexas, así que una avenida de 3 km se partiría en perlas de collar, y como *todo* punto se asigna a algún centroide, los outliers no solo entran — *arrastran* los centroides hacia ellos. **GMM** generaliza a elipses con orientación libre, pero una calle que dobla no es una elipse, y la verosimilitud gaussiana sigue obligada a explicar cada punto suelto. **Jerárquico** (aglomerativo con single linkage) sí puede seguir formas encadenadas, pero es $O(n^2)$ en memoria y no tiene noción explícita de ruido. DBSCAN da las tres cosas que el problema pide: formas arbitrarias, ruido de primera clase y ningún k a priori.

:::caution[ERROR TÍPICO]
Aplicar DBSCAN sobre latitud/longitud **en grados con distancia euclídea**. Un grado de longitud mide ~111 km en el ecuador (y ~111 km también en Bogotá, a ~4.6°N), pero solo ~78 km en Montreal (~45.5°N)... y sigue encogiéndose hacia los polos, así que el mismo `eps` significa distancias físicas distintas según la zona del mapa. Para GPS de una sola ciudad el error es tolerable; para datos extensos, usa `metric="haversine"` con coordenadas en radianes (eps queda en radianes: metros deseados / 6 371 000). Y el reflejo general de "estandariza antes de agrupar" (Albon, cap. 19) tiene aquí su excepción instructiva: estandarizar lat/lon por separado *deformaría* el mapa — la unidad correcta no es "desviaciones estándar", es metros.
:::

:::caution[ERROR TÍPICO]
Tratar el −1 de DBSCAN como un clúster más: incluirlo en la silueta, en los tamaños de clúster o en el conteo de "zonas calientes" contamina el análisis. Es la etiqueta de *no pertenencia*; fíltralo antes de validar o perfilar.
:::

**Variantes para practicar.** (a) Marketing te pide exactamente 5 "territorios" que cubran *todos* los incidentes, sin ruido — *k-medias (o GMM si quieres fronteras blandas): ahora el requisito es una partición exhaustiva con k fijo, que es justo lo que DBSCAN no da.* (b) El centro histórico es densísimo y la periferia dispersa: ¿qué falla y qué usas? — *Un solo eps no sirve para dos densidades: o la periferia entera es ruido o el centro se fusiona en un mega-clúster; HDBSCAN explora todas las escalas de densidad y extrae los clústeres estables.* (c) Tu jefe pide "la accuracy del clustering" — *no existe sin etiquetas: ofrece silueta (geometría interna, con cautela), estabilidad ante remuestreo y, sobre todo en datos espaciales, la inspección visual en el mapa que la solución del profesor pone como validación final.*

## Ejercicio 4 · Un paso de gradiente, a mano

**Enunciado.** Con un solo dato x=2, y=7, modelo ŷ = θ₀ + θ₁x, θ inicial (1, 1) y η = 0.1, calcula θ tras UNA actualización con J = (ŷ−y)².

**SOLUCIÓN**

ŷ = 1 + 1·2 = 3; error = ŷ − y = −4. Gradientes: ∂J/∂θ₀ = 2·(ŷ−y) = −8; ∂J/∂θ₁ = 2·(ŷ−y)·x = −16. Actualización: θ₀ = 1 − 0.1·(−8) = 1.8; θ₁ = 1 − 0.1·(−16) = 2.6. Nueva predicción: 1.8 + 2.6·2 = 7.0 — con un solo dato, un paso bien dado casi clava la respuesta (con n datos, el gradiente promedia y avanza más suave).

**El porqué a fondo.** Los dos gradientes salen de una sola aplicación de la regla de la cadena, y vale la pena escribirla porque es *la misma* derivación de la sección 8 y, con otra función de pérdida, la de la logística (sección 9):

$$\frac{\partial J}{\partial \theta_j} = \frac{\partial J}{\partial \hat{y}} \cdot \frac{\partial \hat{y}}{\partial \theta_j} = \underbrace{2(\hat{y}-y)}_{\text{qué tan mal}} \cdot \underbrace{\frac{\partial \hat{y}}{\partial \theta_j}}_{\text{quién es responsable}}$$

Como $\hat{y} = \theta_0 + \theta_1 x$, se tiene $\partial \hat{y}/\partial \theta_0 = 1$ y $\partial \hat{y}/\partial \theta_1 = x$: el sesgo siempre es "responsable" con peso 1, y la pendiente con peso $x$ — por eso el gradiente de $\theta_1$ es el doble del de $\theta_0$ cuando $x=2$. La actualización resta el gradiente ($\theta \leftarrow \theta - \eta \nabla J$) porque el gradiente apunta hacia donde el costo *crece*; restar baja la colina. Y nota la elegancia del resultado: el error era −4 (predijo de menos), ambos gradientes salen negativos, y restar un negativo *sube* ambos parámetros — el álgebra empuja en la dirección que el sentido común pediría.

Esta receta — modelo con parámetros + costo diferenciable + paso contra el gradiente — es el motor único del curso, y también la práctica estándar de la industria: la mayoría de los ingenieros no inventa funciones objetivo, usa las consagradas — MSE/RMSE o MAE para regresión, pérdida logística para clasificación binaria, entropía cruzada para multiclase — precisamente porque diseñar objetivos nuevos con buen comportamiento exige matemática fina (Huyen, cap. 2).

**¿Qué pasa con otros η?** El ejercicio es un laboratorio perfecto para el papel de la tasa de aprendizaje:

| η | θ₀ nuevo | θ₁ nuevo | ŷ nuevo | Lectura |
|---|---|---|---|---|
| 0.05 | 1.4 | 1.8 | 5.0 | Avanza a medio camino: convergerá, despacio |
| **0.1** | **1.8** | **2.6** | **7.0** | El caso del enunciado: casi exacto en un paso |
| 0.25 | 3.0 | 5.0 | 13.0 | Se pasa de largo: error +6, oscilará |
| 1.0 | 9.0 | 17.0 | 43.0 | Error +36 (¡9× peor que el inicial!): **diverge** |

Con η = 1 el error pasa de −4 a +36: cada paso amplifica el anterior y el costo explota. La frontera exacta en este problema 1-dato es analizable: el paso multiplica el error por $1 - 2\eta(1 + x^2) = 1 - 10\eta$, así que converge si $|1-10\eta| < 1$, es decir $0 < \eta < 0.2$, y η = 0.1 anula el error *exactamente en un paso* — por eso "casi clava" la respuesta (clava: 7.0). Con $n$ datos no existe en general un η mágico, pero la intuición sobrevive: η chico = lento y seguro; η grande = oscila o diverge.

:::caution[ERROR TÍPICO]
Tres tropiezos de examen, por frecuencia: (1) **signo** — actualizar con $\theta + \eta\nabla J$ en vez de restar (si tu error empeora, revisa esto primero); (2) **el factor 2** de derivar el cuadrado — olvidarlo no rompe la convergencia (lo absorbe η) pero sí la respuesta numérica del examen; (3) **olvidar la x** en $\partial J/\partial \theta_1$ — el síntoma es que ambos parámetros reciben el mismo gradiente, cosa que solo pasaría si $x=1$.
:::

**Variantes para practicar.** (a) Ejecuta el *segundo* paso con η = 0.1 — *ŷ = 7.0, error 0, ambos gradientes 0: el algoritmo se queda quieto; con un dato y MSE, llegar es quedarse.* (b) Repite el primer paso con η = 0.5 y verifica que diverge — *θ = (5, 9), ŷ = 23, error +16: cuatro veces el error inicial en magnitud.* (c) Mismo dato pero pérdida MAE, $J = |\hat{y}-y|$ — *el gradiente es $\pm 1$ (por $x$ para $\theta_1$) sin importar el tamaño del error: paso constante que no se suaviza al acercarse — por eso MAE necesita η decreciente y MSE no.*

## Ejercicio 5 · Métricas desde la matriz, sin sklearn

**Enunciado.** Un detector dio: TP = 30, FP = 20, FN = 10, TN = 940. Calcula accuracy, precision, recall y F1. ¿Es buen modelo?

**SOLUCIÓN**

Accuracy = 970/1000 = 0.97 (espejismo: la prevalencia es 4%). Precision = 30/50 = 0.60; recall = 30/40 = 0.75; F1 = 2·(0.6·0.75)/(0.6+0.75) ≈ 0.667. Lectura: detecta 3 de cada 4 positivos pero el 40% de sus alarmas son falsas — si cada falsa alarma cuesta una llamada, quizá subir el umbral; si dejar escapar es lo caro, bajarlo. El 0.97 no cuenta esa historia.

**El porqué a fondo.** El cálculo merece verse con los denominadores explícitos, porque ahí es donde se confunden precision y recall:

$$\text{precision} = \frac{TP}{TP+FP} = \frac{30}{50} \qquad \text{recall} = \frac{TP}{TP+FN} = \frac{30}{40}$$

La precision divide por **lo que el modelo declaró positivo** (50 alarmas: ¿cuántas eran verdad?); el recall divide por **lo que realmente era positivo** (40 casos: ¿cuántos cazó?). El F1 es su media *armónica*, no aritmética: castiga el desequilibrio — un modelo con precision 1.0 y recall 0.1 tiene media aritmética 0.55 pero F1 ≈ 0.18, que refleja mejor su inutilidad práctica.

Ahora apliquemos la disciplina del baseline (Huyen, cap. 6): la prevalencia es 40/1000 = 4%, así que la **regla cero** ("nunca positivo") da accuracy = 960/1000 = **0.96**. El "97% de accuracy" del detector es exactamente *un punto* mejor que no hacer nada — el espejismo del enunciado, cuantificado. En cambio el F1 de la regla cero es 0 (no hay TP), y el de un baseline aleatorio que respete la prevalencia rondaría 0.04: contra eso, el 0.667 sí demuestra señal real. La moraleja operativa: **reporta siempre la métrica junto al baseline que la pone en escala**.

Dos métricas más completan el cuadro desde la misma matriz: la **specificity** = TN/(TN+FP) = 940/960 ≈ 0.979 (de los negativos reales, cuántos respeta) y, si los FN cuestan más que los FP, la familia $F_\beta$, que pesa el recall $\beta$ veces más que la precision:

$$F_\beta = (1+\beta^2)\,\frac{P \cdot R}{\beta^2 P + R} \qquad F_2 = 5 \cdot \frac{0.6 \times 0.75}{4(0.6) + 0.75} \approx 0.714$$

El F2 > F1 aquí porque este detector es mejor recordando que precisando — si tu negocio castiga el escape (fraude, cáncer), el F2 lo premia como corresponde.

**La lectura de negocio** es la mitad de la respuesta que los exámenes olvidan y las empresas no: a la organización no le importa el F1 — le importa la métrica de negocio que el F1 mueva (Huyen, cap. 2). La solución del profesor hace la traducción: 20 falsas alarmas = 20 llamadas de verificación (costo operativo medible); 10 escapes = 10 fraudes consumados (pérdida directa). Con esos dos precios, el umbral deja de ser una decisión estadística y se vuelve una resta: mover el umbral intercambia FP por FN y el óptimo es el que maximiza el ahorro neto — por eso la sección 6.4 insiste en que el umbral es decisión de negocio, no default de sklearn.

:::note[CONCEPTO CLAVE]
La matriz de confusión es la **fuente primaria**; todas las métricas escalares son resúmenes con pérdida de información. Ante cualquier métrica sospechosa, vuelve a la matriz: cuatro números que no saben mentir. Y al reportar, acompáñala de la prevalencia y de un baseline — sin esas dos anclas, ni la accuracy ni el F1 significan nada (Huyen, cap. 6).
:::

**Variantes para practicar.** (a) Baja el umbral hasta que el detector marque 100 positivos y supón TP = 36: recalcula — *precision = 36/100 = 0.36, recall = 36/40 = 0.9: compraste recall pagando precision, la curva P-R hecha aritmética.* (b) ¿Qué métrica reportarías si los FP costaran 10 veces más que los FN? — *Precision al frente (o $F_{0.5}$): cada alarma falsa es lo caro; sube el umbral.* (c) Calcula el *balanced accuracy* = (recall + specificity)/2 — *(0.75 + 0.979)/2 ≈ 0.865: corrige el espejismo del 0.97 promediando el desempeño por clase en vez de por muestra.*

## Ejercicio 6 · ¿Quién necesita escalado?

**Enunciado.** Clasifica estos modelos según si estandarizar las features cambia su resultado: regresión logística regularizada, árbol de decisión, k-medias, SVM, Random Forest, red neuronal, Naive Bayes gaussiano.

**SOLUCIÓN**

Sensibles (usan distancias, gradientes o penalizan coeficientes): logística regularizada, k-medias, SVM, red neuronal — y PCA. Insensibles (deciden por umbrales por feature o por densidades propias): árbol, Random Forest, gradient boosting, GaussianNB (estima su propia μ y σ por feature). Regla rápida: si aparece una distancia, una norma o un γ, escala.

**El porqué a fondo.** Hay tres mecanismos distintos detrás de "sensible", y distinguirlos es lo que pide un examen bien puesto:

1. **Distancias.** k-medias, SVM (vía el kernel RBF, que es una distancia disfrazada: $e^{-\gamma\lVert x - x'\rVert^2}$), k-NN, DBSCAN, PCA (la varianza es distancia al cuadrado a la media). Si una feature está en pesos y otra en metros, la de magnitud grande secuestra la distancia: el algoritmo agrupa/separa por unidades, no por estructura. Es la razón por la que las recetas de clustering estandarizan *siempre* antes de ajustar (Albon, cap. 19).
2. **Gradientes.** Redes neuronales, y cualquier modelo entrenado por descenso de gradiente: features en escalas dispares crean un paisaje de costo con valles alargados (curvatura desigual por dirección), donde un η único es demasiado grande para una dirección y demasiado chico para otra — converge a tirones o no converge. Estandarizar redondea los valles.
3. **Penalización de coeficientes.** La regularización L1/L2 castiga $\lVert\theta\rVert$, y el tamaño "justo" de un coeficiente depende de la escala de su feature: la misma relación real necesita un coeficiente 1000 veces mayor si la feature está en kilómetros en vez de metros — y la penalización lo aplasta injustamente. Sin escalar, la regularización no reparte el castigo por relevancia sino por unidades. Este caso es traicionero porque la logística *sin* regularizar es casi insensible a la escala (solo cambia el camino del optimizador, no el óptimo); el `C` de sklearn — que regulariza por defecto — la vuelve sensible.

Los insensibles lo son por motivos igual de concretos: un **árbol** pregunta "¿$x_j > 5.3$?" y cualquier transformación monótona de $x_j$ solo renombra el umbral (5.3 pasa a ser otro número) sin alterar qué muestras van a cada lado — por herencia, Random Forest y gradient boosting heredan la inmunidad. **GaussianNB** estima su propia $\mu_j$ y $\sigma_j$ por feature y clase: estandarizar solo desplaza esos parámetros estimados; las verosimilitudes relativas no cambian.

:::note[CONCEPTO CLAVE]
El escalado tiene dos caras en este curso: la *algorítmica* (este ejercicio: a quién le cambia el resultado) y la *de diseño experimental* (Ejercicio 2: divide primero, ajusta solo con train — §5). En la práctica: el escalador *siempre* dentro del Pipeline, y deja que un modelo insensible lo ignore — un `StandardScaler` de más nunca rompe un Random Forest; uno de menos sí rompe una SVM.
:::

:::tip[NIVEL EXPERTO]
¿`StandardScaler` o `MinMaxScaler`? La estandarización (μ=0, σ=1) es la opción por defecto para modelos de gradiente y distancias y resiste mejor los outliers moderados; el reescalado min-max a [0,1] es común cuando el rango acotado importa (capas de salida, imágenes). Con outliers severos, `RobustScaler` (mediana y rango intercuartílico) evita que un solo punto extremo aplaste al resto de la feature (Albon, cap. 4). El criterio de elección es del modelo de aguas abajo, no estético — y si dudas, mete ambos escaladores como alternativas en la malla del `GridSearchCV` y deja decidir a la validación cruzada (Albon, cap. 12).
:::

**Variantes para practicar.** (a) ¿Estandarizar *daña* a un Random Forest? — *No: es una transformación monótona; los splits se renombran y el bosque da exactamente las mismas predicciones. Costo: cero; beneficio: cero.* (b) ¿Y a k-NN con una feature binaria {0,1} y otra en [0, 10⁶]? — *Sin escalar, la binaria es invisible en la distancia: k-NN decide solo por la grande; tras estandarizar, ambas votan.* (c) ¿Por qué PCA aparece en los sensibles si no usa distancias "entre puntos"? — *Maximiza varianza, y la varianza está en unidades al cuadrado de cada feature: sin estandarizar, la feature de unidades grandes se convierte en PC1 por decreto de sus unidades (sección 17.1).*

## Preguntas exprés de entrevista (con la respuesta de 20 segundos)

| Pregunta | Respuesta corta |
|---|---|
| ¿Bias-variance trade-off? | Error = sesgo² + varianza + ruido; complejidad baja sesgo y sube varianza; se gestiona con validación, regularización y ensambles. |
| ¿Por qué la logística no usa MSE? | Con la sigmoide, MSE da un costo no convexo y gradientes diminutos en los extremos; la entropía cruzada es convexa y castiga la confianza errada. |
| ¿Bagging vs boosting en una frase? | Bagging promedia modelos fuertes independientes para bajar varianza; boosting suma débiles secuenciales que corrigen residuos para bajar sesgo. |
| ¿Qué es data leakage y el ejemplo clásico? | Información del test influye al entrenar; el clásico: escalar o seleccionar features con TODO el dataset antes del split (§5). |
| ¿k-medias vs GMM? | k-medias asigna duro al centroide más cercano (esferas); GMM asigna probabilidades con gaussianas de covarianza libre; k-medias es su caso límite. |
| ¿Por qué ReLU y no sigmoide en capas ocultas? | La derivada de la sigmoide ≤ 0.25 desvanece el gradiente en redes profundas; ReLU deja pasar gradiente 1 en su zona activa y es más barata. |

**[ADICIONAL]** Seis preguntas exprés más, del mismo formato, cosechadas de los libros de referencia:

| Pregunta | Respuesta corta |
|---|---|
| ¿`GridSearchCV` vs `RandomizedSearchCV`? | Grid prueba *todas* las combinaciones de una malla; Randomized muestrea `n_iter` — mismo resultado práctico a una fracción del costo (§19.3). |
| ¿Qué hace `GridSearchCV` al terminar la búsqueda? | Reentrena el mejor modelo con **todos** los datos — eso es `best_estimator_` (§19.3). |
| ¿Primer número antes de celebrar una métrica? | El baseline: aleatorio, regla cero, heurística, humano o solución existente (la tabla canónica, en §19.1; el caso F1=0.90, en §19.2). |
| ¿Cómo partes datos temporales y por qué? | Por tiempo (pasado entrena, futuro evalúa): el split aleatorio filtra las condiciones del futuro al train — fuga clásica en precios, clics y demanda (Huyen, cap. 5). |
| ¿Qué pides primero ante clases desbalanceadas? | Más datos de la minoritaria; si no hay: métricas adecuadas (P/R, F1), luego `class_weight`, y remuestreo como último recurso — siempre después del split (Albon, cap. 5). |
| ¿"Buen sistema" = "sistema útil"? | No: un sistema puede ser mejor que el estado del arte e inútil (nadie confía en él) o peor que un humano y útil (autocompletar que a veces acelera). La utilidad se mide contra la alternativa real, no contra el benchmark (Huyen, cap. 6). |

## Ruta de estudio sugerida para el parcial

| Orden | Qué repasar | Cómo (activo, no pasivo) |
|---|---|---|
| 1 | Secciones 4-7 (transversales) | Redibuja de memoria la curva en U y el flujo train/val/test; recita las 4 métricas de la matriz |
| 2 | Las 2 derivaciones estrella | Ecuación normal (8.3) y costo de la logística (9.1): reproduce los pasos en papel |
| 3 | Reglas de actualización | Tabla de 11: perceptrón vs Adaline vs logística — escríbelas sin mirar |
| 4 | Algoritmos no supervisados | Ejecuta los 3 pasos de k-medias y los 2 de EM sobre 6 puntos inventados, a mano |
| 5 | Código | Reescribe el recetario de 19.3 y el pipeline del caso 18 desde cero, sin copiar |
| 6 | Ejercicios 1-6 | Tápate las soluciones; lo que falles marca tu siguiente vuelta |

:::note[PRACTÍCALO]
La ruta funciona por una razón documentada: el repaso *generativo* (producir desde la memoria) consolida mucho más que releer. Como vuelta extra después del paso 6, resuelve los cuatro ejercicios nuevos A–D de esta sección: cubren justo lo que el parcial clásico bordea y la práctica profesional exige — pipelines con búsqueda de hiperparámetros, comparación de modelos contra baselines, framing y auditoría de fugas. Si te atascas en A o B, vuelve al paso 5; si te atascas en C o D, relee el Ejercicio 2 y la sección 6.
:::

## Verdadero o falso (tipo parcial)

| # | Afirmación | V/F y por qué |
|---|---|---|
| 1 | Si el error de entrenamiento es muy bajo, el modelo es bueno. | **F.** Puede ser memoria pura (varianza alta): el veredicto lo da validación/test — la curva en U de la sección 4. |
| 2 | La ecuación normal siempre da la misma solución que el descenso de gradiente bien convergido (en regresión lineal sin regularizar). | **V.** J(θ) es convexa con un único mínimo global; son dos caminos al mismo punto (sección 8). |
| 3 | El perceptrón converge en cualquier dataset si bajas suficiente la tasa de aprendizaje. | **F.** Sin separabilidad lineal no converge con ningún η (XOR, sección 11.3): el problema es geométrico, no de paso. |
| 4 | Agregar features a una regresión nunca baja el R² de entrenamiento. | **V.** Más libertad nunca ajusta peor el train — exactamente por eso el R² de train no sirve para elegir modelos (8.5). |
| 5 | En Naive Bayes, el suavizado de Laplace es opcional si el vocabulario es grande. | **F.** Al revés: cuanto más vocabulario, más palabras con conteo cero por clase, y un solo cero anula el producto (10.4). |
| 6 | Random Forest suele necesitar escalar las features. | **F.** Los árboles deciden por umbrales por feature, invariantes a escala (ejercicio 6 de la sección 20). |
| 7 | Bajar el umbral de decisión de 0.5 a 0.3 sube el recall (o lo deja igual). | **V.** Más casos se marcan positivos: los FN solo pueden bajar; el precio se paga en precision (6.4). |
| 8 | k-medias con k-means++ garantiza encontrar el óptimo global de la inercia. | **F.** Mejora la siembra y las cotas esperadas, pero sigue siendo búsqueda local: por eso n_init > 1 (15.3). |
| 9 | Un GMM con covarianza esférica y asignaciones endurecidas se comporta como k-medias. | **V.** k-medias es el caso límite 'duro' del GMM (16.1). |
| 10 | PCA usa las etiquetas y para encontrar las direcciones más discriminativas. | **F.** Es no supervisado: maximiza varianza de X, no separación de clases (para eso existe LDA) (17.1). |

**[ADICIONAL]** Cinco afirmaciones más, mismo formato, sobre el material que enriquece esta sección:

| # | Afirmación | V/F y por qué |
|---|---|---|
| A | Tras `GridSearchCV.fit`, `best_estimator_` quedó entrenado solo con k−1 folds. | **F.** Al terminar, sklearn reentrena el mejor modelo con todos los datos; los folds solo puntúan candidatos (§19.3). |
| B | Usar un `Pipeline` garantiza que no hay data leakage en el proyecto. | **F.** Solo cubre fugas de preprocesamiento; las demás viven en el diseño del split (§5). |
| C | Con un 90% de etiquetas positivas, un modelo aleatorio puede lograr F1 ≈ 0.9. | **V.** Prediciendo positivo el 90% de las veces, precision ≈ recall ≈ 0.9 (§19.2). |
| D | El upsampling de la clase minoritaria debe hacerse antes del split para que ambos lados queden balanceados. | **F.** Al revés: antes del split pone copias del mismo dato en train y test; se remuestrea después de dividir, solo el train (§5). |
| E | En `GridSearchCV` con 10 valores de C, 2 penalizaciones y cv=5, se entrenan 100 modelos candidatos. | **V.** 10 × 2 × 5 = 100 modelos, más el reentrenamiento final del ganador (§19.3). |

## Ejercicio 7 · Pacientes con varias filas: ¿cómo partes?

**Enunciado.** Tienes 5.000 registros de 800 pacientes (varias visitas por paciente) para predecir reingreso hospitalario. ¿Qué tiene de malo train_test_split normal y qué usarías?

**SOLUCIÓN**

Visitas del mismo paciente caerían unas en train y otras en test: el modelo 'reconoce' al paciente (sus constantes, su historia) en vez de aprender medicina — fuga por identidad, métricas infladas que se desploman con pacientes nuevos. La partición debe ser por grupo: GroupShuffleSplit / GroupKFold(groups=paciente_id), que garantizan que cada paciente vive completo en un solo lado. La pregunta general antes de todo split: ¿cuál es la unidad que debe ser independiente entre train y test?

**El porqué a fondo.** Esto es la **fuga por grupo** (*group leakage*): un conjunto de ejemplos con etiquetas fuertemente correlacionadas queda repartido entre splits distintos (Huyen, cap. 5). El ejemplo canónico de Huyen es médico, como el del ejercicio: un paciente con dos tomografías de pulmón tomadas con una semana de diferencia — casi seguro con la misma etiqueta — donde una cae en train y la otra en test. Y la misma trampa aparece en visión por computador con fotos del mismo objeto tomadas con milisegundos de diferencia: unas entrenan, otras "evalúan", y el modelo brilla reconociendo el fotograma vecino. La fuga es pariente cercana del problema de los **duplicados**: si hay filas repetidas o casi repetidas y no se deduplican antes de partir, la misma muestra vive en ambos lados (los casos CIFAR, en §5). La defensa es de doble verificación: revisar duplicados *antes y después* de dividir.

¿Por qué las métricas se inflan exactamente? Porque la validación responde una pregunta distinta de la que crees hacer. Con visitas mezcladas, el test estima "¿qué tal predice el modelo *nuevas visitas de pacientes que ya conoce*?" — y en producción la pregunta real es "¿qué tal predice con *pacientes nuevos*?". El modelo puede lograr lo primero memorizando las constantes de cada paciente (edad, condición crónica, hospital) sin aprender nada de medicina transferible. La validación cruzada estándar asume observaciones independientes e idénticamente distribuidas — la letra pequeña que las recetas de CV recuerdan antes de barajar los folds (Albon, cap. 11) — y aquí las visitas de un mismo paciente violan la independencia de la manera más directa posible.

```python
# ADICIONAL: partición por grupo, con verificación explícita
import numpy as np
from sklearn.model_selection import GroupShuffleSplit

rng = np.random.default_rng(SEMILLA)
paciente_id = rng.integers(0, 800, size=5000)      # 800 pacientes, varias visitas
X_demo = rng.normal(size=(5000, 6))

gss = GroupShuffleSplit(n_splits=1, test_size=0.25, random_state=SEMILLA)
idx_tr, idx_te = next(gss.split(X_demo, groups=paciente_id))

pac_tr = set(paciente_id[idx_tr]); pac_te = set(paciente_id[idx_te])
print("visitas en train/test:  ", len(idx_tr), "/", len(idx_te))
print("pacientes en train/test:", len(pac_tr), "/", len(pac_te))
print("pacientes en AMBOS lados:", len(pac_tr & pac_te))   # debe ser 0
```

**Salida**
```text
visitas en train/test:   3734 / 1266
pacientes en train/test: 597 / 199
pacientes en AMBOS lados: 0
```

Nota el detalle operativo: el split por grupo controla el número de **pacientes** por lado, no el de visitas — el 25% de test pidió 200 de 800 pacientes (quedaron 199 por redondeo de grupos) y eso arrastró las 1266 visitas que les pertenecen. Para auditar esto mismo en un DataFrame real, las herramientas son las de pandas: `df.duplicated()` / `drop_duplicates()` para cazar filas repetidas antes del split (McKinney, cap. 7) y un `groupby("paciente_id")` para inspeccionar cuántas visitas aporta cada paciente y detectar grupos gigantes que desequilibren los folds (McKinney, cap. 10).

:::note[CONCEPTO CLAVE]
La pregunta final de la solución del profesor — *¿cuál es la unidad que debe ser independiente entre train y test?* — es la pregunta más rentable de todo el diseño experimental, porque cambia de disfraz en cada dominio: pacientes en medicina, usuarios en recomendación, tiendas en demanda minorista, moléculas (¡y sus análogos químicos!) en farmacología, días en series de tiempo. El split honesto se diseña respondiéndola *antes* de escribir `train_test_split`, no después de ver métricas sospechosamente buenas.
:::

**Variantes para practicar.** (a) Además de varias visitas por paciente, las visitas tienen fecha y el reingreso se predice *a futuro*: ¿basta GroupKFold? — *No: ahora hay dos ejes de fuga; agrupa por paciente Y ordena por tiempo (entrenar con 2019–2022, evaluar con 2023), porque GroupKFold solo no impide entrenar con visitas de 2023 para predecir 2020 (Huyen, cap. 5).* (b) ¿Cómo harías validación cruzada completa respetando grupos? — *`GroupKFold(n_splits=5)` con `groups=paciente_id` dentro de `cross_val_score` o `GridSearchCV(cv=GroupKFold(...))`: cada paciente visita exactamente un fold.* (c) ¿Y si el desempeño con split por grupo cae 15 puntos respecto al split ingenuo? — *Celebra: acabas de medir el tamaño de la fuga. El número honesto es el bajo; el alto era ciencia ficción, y descubrirlo antes de producción es exactamente el propósito del ejercicio.*

---

*Los cuatro ejercicios siguientes son **[NUEVOS]** — no estaban en las notas originales. Integran las recetas de Albon (pipelines, búsqueda de hiperparámetros, comparación de modelos) y las preguntas de diseño de Huyen (framing, fugas, métricas de negocio) con el material del curso, y están pensados como segunda vuelta de estudio tras los ejercicios 1–7.*

## Ejercicio nuevo A · Pipeline anti-fugas con GridSearchCV **[NUEVO]**

**Enunciado.** Con el dataset de cáncer de mama (30 features), construye el flujo completo y honesto: escalar, reducir con PCA y clasificar con regresión logística regularizada, eligiendo a la vez el número de componentes de PCA y la fuerza de regularización C por validación cruzada, sin que ninguna decisión toque el test. Reporta el F1 de validación y el del test apartado, y explica por qué pueden diferir.

**SOLUCIÓN**

```python
import numpy as np
from sklearn.datasets import load_breast_cancer
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.model_selection import train_test_split, GridSearchCV

SEMILLA = 42
X_bc, y_bc = load_breast_cancer(return_X_y=True)

# 1) Apartar el test ANTES de tocar nada
Xtr, Xte, ytr, yte = train_test_split(X_bc, y_bc, test_size=0.2,
                                      stratify=y_bc, random_state=SEMILLA)

# 2) Pipeline: cada paso se reajusta dentro de cada fold
pipe = Pipeline([("escala", StandardScaler()),
                 ("pca",    PCA(random_state=SEMILLA)),
                 ("clf",    LogisticRegression(max_iter=5000))])

# 3) La malla cruza hiperparámetros del preprocesado y del modelo
malla = {"pca__n_components": [5, 10, 15, 30],
         "clf__C": np.logspace(-2, 2, 5)}

busqueda = GridSearchCV(pipe, malla, cv=5, scoring="f1", n_jobs=-1)
busqueda.fit(Xtr, ytr)

print("mejores hiperparámetros:", busqueda.best_params_)
print(f"F1 medio en validación cruzada: {busqueda.best_score_:.3f}")
print(f"F1 en el test apartado:         {busqueda.score(Xte, yte):.3f}")
print("modelos entrenados en la búsqueda:",
      len(busqueda.cv_results_['params']) * 5)
```

**Salida**
```text
mejores hiperparámetros: {'clf__C': np.float64(0.1), 'pca__n_components': 10}
F1 medio en validación cruzada: 0.986
F1 en el test apartado:         0.979
modelos entrenados en la búsqueda: 100
```

**Lectura de la solución.** Aquí están, encajadas, todas las piezas del curso. (1) `GridSearchCV` es la búsqueda de fuerza bruta con validación cruzada: define conjuntos de valores candidatos, entrena un modelo por cada combinación y se queda con el de mejor puntaje — 4 valores de componentes × 5 de C × 5 folds = los 100 modelos que imprime la última línea (Albon, cap. 12). (2) El preprocesamiento **dentro** del pipeline no es estilo: como la CV finge que el fold apartado no se ha visto, ese fold no puede participar en el ajuste del escalador ni de PCA (ver §5). (3) Los hiperparámetros del preprocesado — `pca__n_components`, con la sintaxis `paso__parametro` — se buscan *igual que los del modelo*. (4) Al terminar, la combinación ganadora se reentrena con todo el train — el refit canónico de §19.3.

¿Por qué el F1 de CV (0.986) difiere del de test (0.979)? Porque el 0.986 es un máximo *seleccionado*: entre 20 candidatos, el ganador lo es en parte por mérito y en parte por suerte con esos folds concretos — un sesgo optimista pequeño pero sistemático conocido como el sesgo de selección del ganador. El test apartado, que no votó en ninguna decisión, da la estimación honesta. Si la brecha fuera grande (no es el caso), sospecharías de una malla enorme sobre pocos datos: con suficientes candidatos, alguno "gana" por azar.

:::tip[NIVEL EXPERTO]
Malla chica y discreta → Grid; espacio grande o continuo → `RandomizedSearchCV` con presupuesto fijo; y para reportar el desempeño del procedimiento completo sin sesgo, CV anidada — los tres patrones, desarrollados en §19.3.
:::

## Ejercicio nuevo B · Torneo de modelos con baseline **[NUEVO]**

**Enunciado.** El equipo no sabe si usar regresión logística o Random Forest para el dataset de cáncer de mama. Diseña UNA sola búsqueda que compare ambas familias con sus respectivos hiperparámetros, declara el ganador y — antes de celebrarlo — di contra qué baselines hay que compararlo y por qué.

**SOLUCIÓN**

```python
import numpy as np
from sklearn.datasets import load_breast_cancer
from sklearn.dummy import DummyClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import Pipeline
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.metrics import f1_score

SEMILLA = 42
X_bc, y_bc = load_breast_cancer(return_X_y=True)
Xtr, Xte, ytr, yte = train_test_split(X_bc, y_bc, test_size=0.2,
                                      stratify=y_bc, random_state=SEMILLA)

# Baselines primero: sin esto, "0.95" no significa nada
for estrategia in ["most_frequent", "stratified"]:
    base = DummyClassifier(strategy=estrategia, random_state=SEMILLA).fit(Xtr, ytr)
    print(f"baseline {estrategia:>13}: accuracy {base.score(Xte, yte):.3f} | "
          f"F1 {f1_score(yte, base.predict(Xte)):.3f}")

# Un solo GridSearchCV que compara DOS familias de modelos
pipe = Pipeline([("escala", StandardScaler()),
                 ("clf", LogisticRegression())])      # marcador de posición
espacio = [
    {"clf": [LogisticRegression(max_iter=5000)],
     "clf__C": np.logspace(-2, 2, 5)},
    {"clf": [RandomForestClassifier(random_state=SEMILLA)],
     "clf__n_estimators": [100, 300],
     "clf__max_depth": [None, 5]},
]
busqueda = GridSearchCV(pipe, espacio, cv=5, scoring="f1", n_jobs=-1)
busqueda.fit(Xtr, ytr)
ganador = busqueda.best_estimator_.named_steps["clf"]
ajustes = {k.replace("clf__", ""): v for k, v in busqueda.best_params_.items()
           if k != "clf"}
print(f"\nganador: {ganador.__class__.__name__} con {ajustes}")
print(f"F1 CV del ganador:   {busqueda.best_score_:.3f}")
print(f"F1 test del ganador: {busqueda.score(Xte, yte):.3f}")
```

**Salida**
```text
baseline most_frequent: accuracy 0.632 | F1 0.774
baseline    stratified: accuracy 0.596 | F1 0.689

ganador: LogisticRegression con {'C': np.float64(0.1)}
F1 CV del ganador:   0.985
F1 test del ganador: 0.979
```

**Lectura de la solución.** El patrón — una **lista de diccionarios** con el propio estimador como hiperparámetro `"clf"` — se explicó en §19.3; aquí basta verlo en acción: "¿qué familia?" y "¿con qué ajustes?" se responden con el mismo protocolo de validación cruzada, en una sola pasada. Nota que el `StandardScaler` del pipeline acompaña a ambas familias: a la logística regularizada la beneficia (Ejercicio 6) y al bosque ni lo toca — el costo de escalar de más es cero, el de escalar de menos no.

La parte conceptual pesa tanto como la técnica. Primero, los baselines de `DummyClassifier` (Albon, cap. 11) ponen escala: la regla cero ya da F1 = 0.774 *gratis* en este dataset (63% de las muestras son benignas: prediciéndolo siempre, la precision es 0.632 y el recall 1.0), así que la diferencia que el modelo tiene que justificar no es "0.979 contra 0", es "0.979 contra 0.774". Segundo, los baselines de máquina no agotan la lista: el desempeño humano (¿qué F1 logra un patólogo?) y la solución existente (¿qué usa hoy el hospital?) son las otras dos varas relevantes, y un modelo no necesita superar a todas para ser útil — uno ligeramente peor que el humano pero instantáneo y barato puede ser valiosísimo como prefiltro (Huyen, cap. 6).

Tercero: el ganador fue el modelo *simple*. No es anécdota — es patrón: empieza por el modelo más simple posible (las tres razones, en §19.1 consejo 2 y §8.2). Un Random Forest que empata con una logística pierde el torneo aunque empate: a igualdad de métrica, gana el que es más barato de servir y explicar.

:::caution[ERROR TÍPICO]
Comparar familias con protocolos distintos — la logística con CV de 5 folds y el bosque con un split simple, o cada una con semillas distintas — y concluir del ruido. La virtud de la lista-de-diccionarios es que impone *el mismo* cv, la misma métrica y los mismos folds a todos los candidatos: cualquier otra cosa es comparar peras con manzanas medidas con reglas diferentes.
:::

## Ejercicio nuevo C · Framing: predecir la siguiente app **[NUEVO]**

**Enunciado.** (Diseño, sin código.) Tu empresa quiere "usar ML para que el teléfono sugiera la siguiente app que el usuario va a abrir". (a) Convierte ese deseo en un problema de ML bien planteado: define entrada, salida y función objetivo. (b) Un compañero propone un clasificador multiclase con una clase por app instalada. Señala los dos defectos graves de ese framing y propón uno mejor. (c) ¿Qué métrica de ML usarías y a qué métrica de negocio la atarías?

**SOLUCIÓN**

**(a) Plantear el problema.** Un deseo de negocio no es un problema de ML: un problema de ML queda definido por **entradas, salidas y la función objetivo** que guía el aprendizaje, y ninguna de las tres viene dada en la frase del jefe — extraerlas es trabajo del ingeniero (Huyen, cap. 2). Aquí: entrada = features del usuario y del contexto (demografía, hora, ubicación, apps usadas recientemente); salida = la app (o un puntaje por app); objetivo = minimizar la discrepancia entre lo predicho y la app realmente abierta — con entropía cruzada si la salida es una distribución, como corresponde a clasificación multiclase (Huyen, cap. 2).

**(b) El framing multiclase y sus dos defectos.** El planteo ingenuo — salida: distribución de probabilidad sobre las N apps del teléfono — tiene dos problemas estructurales (Huyen, cap. 2):

1. **N es inestable.** Cada vez que el usuario instala una app nueva, la dimensión de salida cambia: hay que reentrenar el modelo desde cero, o al menos toda la parte cuyos parámetros dependen de N. Un modelo cuya arquitectura depende del catálogo es un modelo que envejece con cada actualización del catálogo.
2. **No aprovecha las features del candidato.** En el framing multiclase, la app es solo un índice de la salida: el modelo no puede usar *lo que sabe de la app* (categoría, frecuencia de uso, hora típica) para generalizar a apps nuevas.

El framing mejor: **regresión/puntuación por candidato**. Entrada = features del usuario + contexto + *features de la app candidata*; salida = un único valor en [0, 1]: la probabilidad de que esa app sea la siguiente. Para predecir, se puntúan las N candidatas y se ordenan. Ahora una app nueva no exige reentrenar nada: es solo una entrada nueva con sus features (Huyen, cap. 2). El precio es hacer N predicciones por sugerencia en vez de una — un trade-off de cómputo en inferencia contra mantenibilidad, que casi siempre conviene pagar.

Este patrón — convertir "clasifica sobre un catálogo móvil" en "puntúa cada par (usuario, candidato)" — es el esqueleto de los sistemas de recomendación y ranking modernos, y la lección examinable es general: **la manera de plantear el problema puede hacerlo significativamente más difícil o más fácil**; antes de discutir algoritmos, discute framings (Huyen, cap. 2).

**(c) Métricas.** De ML: accuracy@k o recall@k (¿la app abierta estaba entre las k sugeridas?) sobre un split **temporal** — partir por tiempo, no al azar, porque el uso de apps es datos time-correlated (§5). De negocio: la tasa de aceptación de la sugerencia (el usuario abre lo sugerido) y, aguas arriba, el tiempo ahorrado o la retención. La conexión no es decorativa: la mayoría de las empresas no se emociona porque la accuracy suba de 94% a 94.2% — se emociona si eso mueve una métrica de negocio, y los proyectos de ML que no logran demostrar ese vínculo mueren prematuramente (Huyen, cap. 2). Netflix lo institucionalizó creando una métrica puente, el *take-rate* (reproducciones de calidad / recomendaciones mostradas), y verificando que se mueve junto con horas de streaming y cancelaciones. El equivalente aquí: definir el "take-rate de sugerencias" y validar con un experimento A/B que el modelo nuevo lo mejora — eligiendo el modelo que gana en negocio, aunque no sea el de mejor métrica de ML.

:::note[CONCEPTO CLAVE]
Antes de toda elección de algoritmo hay tres preguntas de framing, en orden: ¿qué tipo de tarea es (clasificación binaria / multiclase / multilabel / regresión)? ¿la salida está bien definida y es estable en el tiempo? ¿el objetivo de ML está atado a un objetivo de negocio medible? Una respuesta floja en cualquiera de las tres condena al proyecto antes de la primera línea de sklearn (Huyen, cap. 2). Y recuerda la pasarela de ida y vuelta: una regresión se vuelve clasificación discretizando la salida en cubetas, y una clasificación se vuelve regresión prediciendo un puntaje continuo más un umbral — elegir el lado conveniente del puente es una decisión de diseño, no una propiedad del problema.
:::

**Variantes para practicar.** (a) Clasificar artículos en {tecnología, entretenimiento, finanzas, política} donde un artículo puede ser de tecnología *y* finanzas a la vez: ¿qué tipo de tarea es y qué la hace difícil? — *Multilabel: el número de etiquetas varía por ejemplo, lo que complica la anotación (los anotadores discrepan en cuántas etiquetas lleva cada uno) y la extracción de predicciones desde las probabilidades crudas — con [0.45, 0.2, 0.02, 0.33], ¿tomas las 2 mejores o las 3? La salida típica: un clasificador binario por etiqueta (Huyen, cap. 2).* (b) Tu ranker de contenido debe maximizar engagement Y minimizar desinformación: ¿un modelo o dos? — *Mejor dos modelos, cada uno optimizando su pérdida, combinados con pesos ponderados en el puntaje final: si mañana cambia el balance deseado, ajustas los pesos sin reentrenar nada; con una sola pérdida combinada, cada retoque exige reentrenar ("decoupling objectives").* (c) Diagnóstico con miles de enfermedades posibles: ¿qué problema práctico aparece primero? — *Alta cardinalidad: se necesitan ~100 ejemplos por clase para aprenderla, y con miles de clases las raras no los tienen; la clasificación jerárquica (primero el grupo grande, luego la subclase) es el paliativo estándar.*

## Ejercicio nuevo D · Auditoría de un proyecto: encuentra los 6 defectos **[NUEVO]**

**Enunciado.** (Diseño, sin código.) Un equipo presenta su proyecto de predicción de *churn* (cancelación de clientes) con este resumen — encuentra los **seis** defectos de diseño y propón la corrección de cada uno:

> «Tomamos 24 meses de datos de clientes (90% no cancela). Normalizamos todas las columnas con StandardScaler y rellenamos los nulos con la media de cada columna. Partimos 80/20 con `train_test_split(shuffle=True)`. Como había clientes repetidos por tener varios contratos, no los tocamos para no perder datos. Nuestro modelo logra 95% de accuracy — el proyecto es un éxito y pedimos presupuesto para desplegarlo.»

**SOLUCIÓN**

**Defecto 1 — Accuracy sin baseline en datos desbalanceados.** Con 90% de no-cancelación, la regla cero ya da 90%. *Corrección:* matriz de confusión, precision/recall/F1 sobre "cancela", curva P-R y baselines explícitos (§19.1).

**Defecto 2 — Split aleatorio de datos temporales.** El churn es time-correlated: barajar 24 meses mezcla el futuro en el train. *Corrección:* partir por tiempo (§5).

**Defecto 3 — Escalar antes de partir.** *Corrección:* dividir primero; escalador dentro del `Pipeline` (§5).

**Defecto 4 — Imputar con la media global.** La misma fuga que el escalado. *Corrección:* `SimpleImputer` dentro del Pipeline (§5).

**Defecto 5 — Duplicados/grupos ignorados.** Clientes con varios contratos = fuga por grupo (Ejercicio 7). *Corrección:* deduplicar antes y después del split, y partir por grupo (`GroupShuffleSplit` con `groups=cliente_id`), combinado con el split temporal del defecto 2.

**Defecto 6 — Ninguna conexión con el negocio.** "95% de accuracy" no responde cuántos clientes retiene esto y a qué costo. *Corrección:* traducir — recall × cancelaciones/mes × valor del cliente = ingreso salvable; (1 − precision) × alertas × costo de la oferta = costo de campaña — y proponer un A/B test, eligiendo el modelo por la métrica de negocio (Huyen, cap. 2).

**El patrón detrás de los seis.** Tres son fugas (2, 3, 4 — más la 5, que es fuga por identidad), una es ceguera métrica (1) y una es ceguera de negocio (6): exactamente el checklist anti-fuga de §5 más las dos preguntas que abren todo proyecto — ¿contra qué baseline? y ¿qué métrica de negocio mueve? Auditar un proyecto ajeno con esa lista es, probablemente, la habilidad de mayor valor por minuto de todo este curso.

:::note[PRACTÍCALO]
Reescribe el resumen del enunciado en versión corregida (5–7 líneas), como si fuera el plan de tu propio proyecto. Si puedes redactarlo sin mirar la solución — split temporal y por grupo, Pipeline con imputación y escalado, métricas P/R contra tres baselines, A/B test con métrica de negocio — esta sección cumplió su trabajo.
:::

## Cierre: el mapa del curso en un párrafo

Todo el curso es una sola historia. Python, NumPy y pandas preparan la matriz X (Parte A). Un modelo es una función con parámetros θ que se aprenden minimizando un costo; si el costo es diferenciable, el descenso de gradiente lo optimiza — esa receta única conecta la regresión lineal y logística, Adaline, las redes y hasta el gradient boosting. El diseño experimental (splits honestos, validación cruzada, pipelines sin fugas) y las métricas correctas deciden si lo que aprendiste generaliza, y la regularización y los ensambles manejan el trade-off sesgo–varianza desde dos frentes opuestos. Cuando no hay y, el mismo instinto de optimizar un objetivo produce k-medias (inercia), GMM (verosimilitud vía EM) y DBSCAN (densidad). Quien domina ese hilo no memoriza doce clases: entiende una idea con doce disfraces.

**Y donde termina el curso, empieza el oficio.** El párrafo del profesor describe el *desarrollo* de modelos; la práctica profesional le añade un anillo exterior: atar cada modelo a un objetivo de negocio antes de entrenarlo, blindar los datos contra fugas durante todo el ciclo de vida — no solo en el split —, exigir baselines antes de celebrar métricas (Huyen, caps. 2, 5 y 6) y empaquetar cada flujo en pipelines reproducibles donde la búsqueda de hiperparámetros es protocolo y no artesanía (Albon, caps. 11–12). Los ejercicios A–D de esta sección son exactamente ese anillo: si los ejercicios 1–7 preparan el parcial, los nuevos preparan el primer día de trabajo.

## Aplicaciones reales

- **Detección de fraude (Ejercicios 1 y 5).** El caso de uso favorito de la industria porque la traducción métrica→dinero es directa: cada fraude detenido es dinero salvado, cada falsa alarma es una llamada o una transacción bloqueada (Huyen, cap. 2). Los umbrales en producción se fijan por costos asimétricos, se revisan cuando cambia el patrón de ataque, y la prevalencia bajísima hace que la curva P-R — no la ROC — sea el tablero de control.
- **ML médico (Ejercicios 2 y 7).** Los fracasos documentados de los modelos COVID — postura del paciente como predictor, fuentes tipográficas de hospital, máquinas de escaneo distintas según la sospecha del médico (Huyen, cap. 5) — son el argumento definitivo para splits por grupo, auditorías de fuga y participación de expertos clínicos en el diseño: la métrica de validación no detecta lo que el split no separó.
- **Sistemas de recomendación y ranking (Ejercicio C).** El framing por puntuación de candidatos (usuario + contexto + features del ítem → puntaje) es el esqueleto de la recomendación de apps, productos, canciones y feeds; las métricas puente como el take-rate de Netflix muestran cómo una empresa conecta su recall@k con horas de streaming y cancelaciones (Huyen, cap. 2).
- **Competencia y producción.** Hasta Kaggle padece fugas (Ion Switching 2020: el test era reversible desde el train), y los datasets académicos también (los casos CIFAR, en §5). La moraleja profesional: la honestidad del split es una propiedad que se verifica, no que se asume — con `duplicated()` de pandas (McKinney, cap. 7) y verificaciones de intersección de grupos como la del Ejercicio 7.
- **El torneo de modelos como rutina (Ejercicios A y B).** En equipos maduros, cada problema nuevo arranca con el mismo molde: baselines `Dummy`, pipeline anti-fugas, una búsqueda que compara 2–3 familias con el mismo protocolo (Albon, cap. 12), y el modelo simple como campeón a derrotar (Huyen, cap. 6). La plantilla de esta sección es directamente reutilizable en el trabajo.

## Errores comunes y malinterpretaciones

- **Celebrar una métrica sin baseline ni prevalencia.** El 99.2% del Ejercicio 1 y el caso F1=0.90 (§19.2) son la misma trampa con disfraz opuesto: accuracy y F1 solo significan algo contra la regla cero, el azar y la solución existente.
- **Creer que el Pipeline inmuniza contra todas las fugas.** Cubre el preprocesamiento; el resto se resuelve en el diseño del split (§5).
- **Remuestrear o deduplicar en el orden equivocado.** Orden correcto: deduplicar, partir, remuestrear solo el train, verificar (§5).
- **Confundir los denominadores de precision y recall.** Precision divide por lo declarado positivo; recall por lo realmente positivo. El error contrario más sutil: promediarlas aritméticamente en vez de armónicamente y reportar un "F1" inflado.
- **Olvidar que el umbral es una decisión de negocio.** El 0.5 de sklearn es un default, no una recomendación: el umbral óptimo sale de los costos relativos de FP y FN (sección 6.4), y cambia cuando cambian los costos aunque el modelo no cambie.
- **Buscar hiperparámetros sin pipeline.** Preprocesar todo el dataset y luego correr `GridSearchCV` reintroduce la fuga del Ejercicio 2 dentro de cada fold de la búsqueda; el preprocesado debe ser parte de lo que la búsqueda reajusta (§19.3).
- **Confiar en el puntaje de CV del ganador de una búsqueda.** Sesgo optimista del máximo seleccionado: se reporta el test apartado o una CV anidada (§19.3).
- **Elegir el modelo complejo "porque es más potente".** A igualdad de métrica gana el simple (§8.2).

## Conexiones con otros temas

- **Sección 4–7 (diseño experimental y métricas).** Esta sección es su examen final encubierto: los Ejercicios 1, 5 y D aplican la matriz de confusión y el umbral (6.4); los Ejercicios 2, 7, A y D aplican splits honestos y pipelines. Si fallaste alguno, la relectura empieza ahí.
- **Sección 8–9 (regresión y logística).** El Ejercicio 4 es la versión de bolsillo de las dos derivaciones estrella: la misma regla de la cadena que produce la ecuación normal (8.3) y el gradiente de la entropía cruzada (9.1).
- **Secciones 7 y 14 (regularización y ensambles).** El `C` de los Ejercicios A y B es la perilla de regularización de la sección 7; el Random Forest del torneo de B es el bagging de 14; el ganador simple confirma el mensaje del curso: complejidad solo si la validación la justifica.
- **Secciones 15–16 (clustering).** El Ejercicio 3 condensa la decisión k-medias/GMM/DBSCAN con los criterios de 15.3, 16.1 y 16.2; la mecánica de eps/min_samples viene del recetario (Albon, cap. 19).
- **Sección 17 (PCA).** PCA aparece dos veces aquí: como sensible al escalado (Ejercicio 6) y como paso de pipeline con `n_components` en la malla (Ejercicio A) — el cierre del arco que 17.1 dejó abierto.
- **Secciones 18–19 (caso integrador y recetario).** Los Ejercicios A y B son el caso 18 con esteroides: mismo dataset, mismo pipeline, más la búsqueda de hiperparámetros y el torneo de familias que el recetario de 19.3 deja preparados.
- **Hacia el ML de producción.** Los temas de Huyen que esta sección roza — framing (cap. 2), datos de entrenamiento y desbalance (cap. 4), feature engineering y fugas (cap. 5), evaluación offline y baselines (cap. 6) — son los primeros capítulos del siguiente curso natural: el que convierte modelos que validan bien en sistemas que funcionan en el mundo.

## Ideas clave para recordar

- **Ninguna métrica significa nada sin prevalencia y baseline.** Las cinco varas, en la tabla canónica de §19.1; `DummyClassifier` las materializa en tres líneas (Albon, cap. 11).
- **El data leakage tiene seis caras** — la taxonomía completa y su detección, en §5; el Pipeline solo cura las de preprocesamiento.
- **La pregunta maestra del split**: ¿cuál es la unidad que debe ser independiente entre train y test? Paciente, usuario, tienda, día — respóndela antes de `train_test_split`.
- **Descenso de gradiente en una línea**: $\theta \leftarrow \theta - \eta \nabla J$; el gradiente factoriza en "qué tan mal" × "quién es responsable", η chico es lento, η grande diverge, y con MSE el error se auto-amortigua al acercarse.
- **Escala si hay distancias, normas o gradientes** (k-medias, SVM, k-NN, PCA, redes, logística regularizada); no hace falta con umbrales por feature o densidades propias (árboles, bosques, boosting, GaussianNB). Y siempre con estadísticas solo del train.
- **GridSearchCV = fuerza bruta + CV**: malla × folds = modelos entrenados; al final reentrena el ganador con todo; el preprocesado va dentro del pipeline y sus parámetros (`pca__n_components`) dentro de la malla (§19.3). Para espacios grandes, `RandomizedSearchCV`.
- **Las familias de modelos se comparan en una sola búsqueda** (§19.3), con el mismo protocolo para todos; a igualdad de métrica gana el modelo simple (§8.2).
- **Un problema de ML son tres cosas**: entrada, salida, función objetivo — y el framing correcto (¿multiclase o puntuación por candidato?) puede valer más que cualquier algoritmo (Huyen, cap. 2).
- **El umbral es negocio, no estadística**: se fija con los costos de FP y FN, y la métrica de ML solo importa si mueve una métrica de negocio que alguien pueda señalar (Huyen, cap. 2).
- **El curso entero es una idea con doce disfraces**: parámetros + costo + optimización, vigilados por un diseño experimental honesto.

## Preguntas de estudio

1. **Un detector de spam reporta accuracy 98% con 2% de spam. ¿Qué tres números pides antes de opinar?** — *La matriz de confusión (o precision y recall sobre la clase spam) y el baseline de regla cero: predecir "nunca spam" ya da 98%, así que la accuracy reportada es exactamente la del modelo trivial; sin P/R no hay evidencia de aprendizaje (Ejercicio 1; Huyen, cap. 6).*

2. **¿Cuáles eran las dos fugas del Ejercicio 2 y cuál es la corrección estructural común?** — *El escalador ajustado con todo X y la selección de features con todos los datos; corrección: dividir primero y encapsular todo en un Pipeline dentro de la CV (§5).*

3. **¿Por qué DBSCAN y no GMM para incidentes GPS que siguen avenidas, y de dónde salen eps y MinPts?** — *Las formas siguen calles (ni esferas ni elipses), hay ruido que debe quedar fuera (etiqueta −1) y k es desconocido; el GMM impone elipses y explica forzosamente cada outlier. Eps y MinPts salen del codo de la gráfica de distancias al k-ésimo vecino (16.4); con densidades heterogéneas, HDBSCAN (Albon, cap. 19).*

4. **Reproduce el paso de gradiente del Ejercicio 4 con η = 0.25 y di qué observas.** — *ŷ = 3, error −4, gradientes (−8, −16); θ₀ = 1 + 2 = 3, θ₁ = 1 + 4 = 5; nueva ŷ = 13, error +6: se pasó de largo — el error cambió de signo y creció en magnitud respecto a η = 0.1; con η ≥ 0.2 este problema oscila o diverge.*

5. **Con TP=30, FP=20, FN=10, TN=940: ¿qué accuracy logra la regla cero y qué dice eso del 0.97 del modelo?** — *"Nunca positivo" da 960/1000 = 0.96: el modelo solo añade un punto de accuracy sobre no hacer nada — pero su F1 de 0.667 contra el F1 ≈ 0 de la regla cero demuestra que sí captura señal; la pareja precision/recall es la que cuenta la historia, no la accuracy (Huyen, cap. 6).*

6. **¿Por qué la regresión logística regularizada es sensible al escalado si la no regularizada apenas lo es?** — *La penalización castiga la norma de los coeficientes, y el tamaño "justo" de cada coeficiente depende de las unidades de su feature: sin escalar, la regularización reparte el castigo por unidades en vez de por relevancia. Sin regularización solo cambia el camino del optimizador, no el óptimo (Ejercicio 6).*

7. **En `GridSearchCV` con `Pipeline(escala, pca, clf)`, ¿por qué el `n_components` de PCA puede ir en la malla, y cuántos modelos entrena una malla de 4 × 5 valores con cv=5?** — *Porque los parámetros del preprocesado son hiperparámetros más de la malla; 4 × 5 × 5 = 100 modelos, más el reentrenamiento final del ganador (§19.3).*

8. **Tu búsqueda reporta `best_score_` = 0.99 y el test apartado da 0.95. ¿Qué pasó y cuál número reportas?** — *Sesgo del ganador: el best_score_ es un máximo seleccionado; se reporta el del test, que no participó en ninguna decisión (§19.3).*

9. **¿Por qué el framing "multiclase sobre las N apps" es frágil y cuál es la alternativa?** — *La salida depende de N: cada app nueva obliga a reentrenar, y el modelo no usa las features del candidato. Alternativa: puntuación por candidato — entrada usuario + contexto + features de la app, salida un valor en [0,1] — que generaliza a ítems nuevos sin reentrenar (Huyen, cap. 2).*

10. **Nombra las seis fugas/defectos del proyecto de churn del Ejercicio D en una línea cada uno.** — *(1) accuracy sin baseline; (2) split aleatorio temporal; (3) escalado antes del split; (4) imputación global; (5) fuga por grupo; (6) sin métrica de negocio ni A/B test — las fugas, catalogadas en §5.*
