---
title: "16 · GMM, EM y DBSCAN (Clase 12)"
kicker: "Parte C · Los algoritmos del curso"
chapterMeta: "Clase 12 del curso · 5 figuras · 2 ejercicios"
---


Esta clase cierra el bloque de aprendizaje no supervisado atacando de frente las dos debilidades estructurales de k-medias. Recordemos cuáles son: k-medias asume que los clústeres tienen **forma convexa** (círculos, esferas), que todas las features están **igualmente escaladas** y que los grupos están **balanceados** en tamaño — si alguno de estos supuestos no se cumple, conviene buscar otro algoritmo (Albon, cap. 19). Aquí veremos las dos respuestas clásicas: la **vía probabilística** (GMM: cada clúster es una gaussiana con su propia forma, y la pertenencia es una probabilidad) y la **vía por densidad** (DBSCAN: un clúster es cualquier región densa, tenga la forma que tenga, y lo que no es denso es ruido). Entre ambas aparece el algoritmo **EM**, una de las ideas más reutilizadas de toda la estadística computacional.

:::note[CONCEPTO CLAVE]
Tres filosofías de clustering conviven en este curso: por **centroides** (k-medias: un clúster es lo que rodea a un centro), por **modelo probabilístico** (GMM: un clúster es una distribución que genera datos) y por **densidad** (DBSCAN: un clúster es una región donde los puntos se apiñan). Cada filosofía define implícitamente qué *es* un clúster — y por eso ningún algoritmo de clustering es "el correcto" en abstracto: depende de qué noción de grupo tiene sentido en tu problema.
:::

## 16.1 · Mixturas gaussianas: clustering probabilístico

:::note[DE LAS DIAPOSITIVAS]
GMM es un modelo de agrupamiento **no exclusivo**: «no estimamos un agrupamiento único para cada punto». Se supone que los datos vienen de k distribuciones gaussianas y cada punto tiene una **probabilidad** de pertenecer a cada una. Es la versión no supervisada del modelo generativo gaussiano de la Clase 5: misma gaussiana multivariada, pero ahora **sin conocer y**.
:::

Conviene escribir el modelo formalmente, porque la notación aclara mucho. Un *Gaussian Mixture Model* (GMM) postula que cada punto se genera en dos pasos: primero se elige un componente $k$ con probabilidad $p_k$ (los **priors** o pesos de mezcla, con $\sum_k p_k = 1$), y después se muestrea $x$ de la gaussiana de ese componente. La densidad resultante es una **suma ponderada de gaussianas**:

$$p(x \mid \theta) = \sum_{k=1}^{K} p_k \, \mathcal{N}(x \mid \mu_k, \Sigma_k)$$

Querríamos los parámetros $\theta = \{\mu_1 \dots \mu_K,\ \Sigma_1 \dots \Sigma_K,\ p_1 \dots p_K\}$ por máxima verosimilitud, pero sin las $y$ solo podemos maximizar la **verosimilitud marginal**:

$$\ell(\theta) = \sum_{i=1}^{n} \log \left( \sum_{k=1}^{K} p_k \, \mathcal{N}(x_i \mid \mu_k, \Sigma_k) \right)$$

— y esa **suma dentro del logaritmo** hace las derivadas intratables (la diapositiva: «derivadas muy complejas por la multiplicatoria»). Compáralo con la Clase 5: allí conocíamos la etiqueta $y_i$ de cada punto, el logaritmo se repartía limpiamente entre los componentes y las soluciones eran promedios en forma cerrada. Aquí el logaritmo no puede "entrar" en la suma, todos los parámetros quedan acoplados en cada término, y no existe solución cerrada. La salida es el algoritmo EM:

:::note[DE LAS DIAPOSITIVAS]
**Esperanza–Maximización** para GMM, iterando dos pasos simples. **E-step** — con los parámetros actuales, calcule para cada punto la probabilidad (**responsabilidad**) de cada componente: $P(y{=}k \mid x_i, \theta) \propto p_k \cdot P(x_i \mid \mu_k, \Sigma_k)$. **M-step** — reestime los parámetros como **promedios ponderados** por esas responsabilidades: $\mu_k$ es la media ponderada de los puntos, $\Sigma_k$ su covarianza ponderada y $p_k$ la responsabilidad total sobre $n$. Cada iteración **no disminuye la verosimilitud** → converge (a un **óptimo local**: también aquí conviene reiniciar varias veces).
:::

Las fórmulas exactas merecen quedar escritas, porque caen en examen y porque revelan la lógica del algoritmo. El **E-step** calcula la responsabilidad $r_{ik}$ del componente $k$ sobre el punto $i$ — que no es más que la regla de Bayes, la misma que usa Naive Bayes para predecir:

$$r_{ik} = \frac{p_k \, \mathcal{N}(x_i \mid \mu_k, \Sigma_k)}{\sum_{j=1}^{K} p_j \, \mathcal{N}(x_i \mid \mu_j, \Sigma_j)}$$

El **M-step** reestima los parámetros con esas responsabilidades como pesos. Definiendo $N_k = \sum_i r_{ik}$ (el "número efectivo" de puntos del componente $k$):

$$\mu_k = \frac{1}{N_k} \sum_{i=1}^{n} r_{ik}\, x_i \qquad \Sigma_k = \frac{1}{N_k} \sum_{i=1}^{n} r_{ik}\, (x_i - \mu_k)(x_i - \mu_k)^\top \qquad p_k = \frac{N_k}{n}$$

Son exactamente las fórmulas de la Clase 5 (media, covarianza y frecuencia de cada clase), pero con membresías **fraccionarias** en lugar de etiquetas duras. Esa es la intuición profunda de EM: *si supiera las etiquetas, estimar los parámetros sería trivial; si supiera los parámetros, estimar las etiquetas sería trivial. Como no sé ninguna de las dos cosas, alterno: adivino etiquetas blandas con los parámetros actuales (E) y reestimo parámetros con esas etiquetas (M)*.

:::note[CONCEPTO CLAVE]
EM es la **versión blanda del algoritmo de Lloyd** que usa k-medias. El E-step generaliza "asigna cada punto a su centroide más cercano" (asignación dura → responsabilidades probabilísticas) y el M-step generaliza "recalcula cada centroide como la media de sus puntos" (media simple → media ponderada, más covarianza y prior). Por eso GMM se describe como la **generalización probabilística de k-medias**: añade dos cosas que k-medias no tiene — **forma** (cada componente aprende su $\Sigma_k$, es decir, elipses orientadas en vez de esferas implícitas) y **incertidumbre** (un punto fronterizo puede ser 0.55/0.45 en vez de verse forzado a un solo clúster).
:::

¿Por qué converge? La garantía formal viene de que cada iteración de EM maximiza una **cota inferior** de la log-verosimilitud (construida con la desigualdad de Jensen) que toca a la función objetivo en los parámetros actuales: subir la cota nunca puede bajar $\ell(\theta)$. La sucesión de verosimilitudes es monótona no decreciente y acotada, luego converge — pero solo a un **óptimo local o punto de silla**. En la práctica esto significa lo mismo que en k-medias: el resultado depende de la inicialización, y por eso `sklearn` ofrece `n_init` (reinicios múltiples, se queda con la mejor verosimilitud) e inicializa por defecto con k-medias (`init_params="kmeans"`), que suele dejar a EM muy cerca de una buena solución.

```python
from sklearn.mixture import GaussianMixture
from matplotlib.patches import Ellipse

# Datos elípticos y solapados: el talón de Aquiles de k-medias
rng = np.random.RandomState(SEMILLA)
A = rng.multivariate_normal([0, 0],  [[2.4, 1.7], [1.7, 1.6]], 200)
B = rng.multivariate_normal([4.2, .6], [[1.4, -0.9], [-0.9, 1.1]], 160)
C = rng.multivariate_normal([1.5, 4.5], [[0.5, 0], [0, 0.5]], 120)
Xg = np.vstack([A, B, C])

km = KMeans(3, n_init=10, random_state=SEMILLA).fit(Xg)
gm = GaussianMixture(3, covariance_type="full", n_init=5,
                     random_state=SEMILLA).fit(Xg)

fig, axes = plt.subplots(1, 2, figsize=(9.6, 3.6), sharex=True, sharey=True)
axes[0].scatter(Xg[:, 0], Xg[:, 1], c=km.labels_, cmap="viridis", s=14)
axes[0].set_title("k-medias: fronteras 'redondas' parten las elipses")
lab = gm.predict(Xg)
axes[1].scatter(Xg[:, 0], Xg[:, 1], c=lab, cmap="viridis", s=14)
for mu, cov in zip(gm.means_, gm.covariances_):
    vals, vecs = np.linalg.eigh(cov)
    ang = np.degrees(np.arctan2(vecs[1, -1], vecs[0, -1]))
    for f in (1, 2):
        axes[1].add_patch(Ellipse(mu, 2*f*np.sqrt(vals[-1]), 2*f*np.sqrt(vals[0]),
                                  angle=ang, fill=False, color=ROJO, lw=1.2, alpha=.7))
axes[1].set_title("GMM (EM): cada componente con su propia Σ")
plt.tight_layout(); plt.show()

resp = gm.predict_proba(Xg[:2]).round(3)
print("responsabilidades de los 2 primeros puntos (suman 1 por fila):\n", resp)

bics = [GaussianMixture(k, n_init=3, random_state=SEMILLA).fit(Xg).bic(Xg)
        for k in range(1, 7)]
print("BIC por k:", [int(b) for b in bics], "→ mejor k =", int(np.argmin(bics)) + 1)
```

**Salida**

```text
responsabilidades de los 2 primeros puntos (suman 1 por fila):
 [[0. 0. 1.]
 [0. 0. 1.]]
BIC por k: [4267, 3659, 3501, 3532, 3564, 3595] → mejor k = 3
```

![Comparativa k-medias vs GMM sobre datos elípticos](../../../assets/figuras/fig_p086.png)

*Figura 16.1 — Los mismos datos elípticos agrupados por k-medias (izquierda) y por GMM (derecha). K-medias parte las dos elipses inclinadas con fronteras "redondas", mientras que el GMM ajusta a cada componente su propia covarianza: las elipses rojas (a 1 y 2 desviaciones estándar) siguen la orientación y forma real de cada grupo.*

Dos observaciones sobre la salida. Primera: las responsabilidades de los dos primeros puntos son prácticamente `[0, 0, 1]` porque ambos caen en el corazón del componente A — la asignación blanda solo se "ablanda" de verdad en las zonas de solapamiento entre elipses; `gm.predict()` simplemente endurece la asignación tomando el componente de máxima responsabilidad. Segunda: la curva de BIC **baja** de k=1 a k=3 (cada componente extra explica estructura real) y luego **sube** suavemente (los componentes extra ya solo capturan ruido y pagan penalización): el mínimo en k=3 recupera el número verdadero de generadores. Apunte técnico sobre el código: las elipses se dibujan diagonalizando cada $\Sigma_k$ con `np.linalg.eigh` — la descomposición en autovalores/autovectores de `numpy.linalg`, implementada sobre las librerías estándar LAPACK/BLAS (McKinney, cap. 4); los autovalores son las varianzas a lo largo de los ejes principales de la elipse y los autovectores dan su orientación. Y `np.random.RandomState(SEMILLA)` crea un generador pseudoaleatorio **local** con semilla fija, que garantiza reproducibilidad sin tocar el estado global de NumPy.

:::tip[NIVEL EXPERTO]
`covariance_type` controla la flexibilidad de cada $\Sigma$: `'full'` (elipses libres) > `'tied'` (misma $\Sigma$ para todas) > `'diag'` (ejes alineados) > `'spherical'` (círculos). Con `'spherical'`, varianzas iguales y responsabilidades endurecidas a 0/1, GMM **degenera exactamente en k-medias**: k-medias es el caso límite 'duro' de GMM. Para elegir K en GMM no hay codo: se usan criterios penalizados como **BIC/AIC** (mejor = menor), como arriba.
:::

Merece la pena conocer las fórmulas de esos criterios, porque explican *qué* se está penalizando. Con $\hat{L}$ la verosimilitud maximizada, $k$ el número de **parámetros libres** del modelo y $n$ el número de datos — este $k$ cuenta parámetros, no features: el número de features sigue siendo $m$ en todo el manual:

$$\mathrm{AIC} = 2k - 2\ln\hat{L} \qquad \qquad \mathrm{BIC} = k \ln n - 2\ln\hat{L}$$

Ambos premian el ajuste ($-2\ln\hat{L}$ baja cuando el modelo explica mejor los datos) y castigan la complejidad ($k$ crece con $K$ y con la libertad de las covarianzas). La diferencia está en la dureza del castigo: en cuanto $n \geq 8$, $\ln n > 2$ y **BIC penaliza más que AIC**, así que BIC tiende a elegir menos componentes (es *consistente*: con datos suficientes recupera la K verdadera si el modelo es correcto), mientras que AIC tiende a sobrar componentes pero aproxima mejor la densidad. Punto crucial para examen: estos criterios **solo existen para modelos probabilísticos** — exigen una verosimilitud. K-medias no la tiene (no define $p(x)$), y por eso allí se recurre al codo de la inercia o al **coeficiente de silueta** $s_i = (b_i - a_i)/\max(a_i, b_i)$, que mide cohesión y separación geométricas y vale para cualquier algoritmo de clustering, GMM incluido (Albon, cap. 11). Albon advierte, de hecho, que evaluar un clustering "probablemente no puedas, al menos no de la forma que querrías": sin etiquetas verdaderas solo puedes medir la *forma* de los clústeres, no su *verdad*.

:::tip[NIVEL EXPERTO]
La verosimilitud de un GMM con covarianzas libres tiene una patología famosa: las **singularidades**. Si un componente colapsa sobre un único punto ($\mu_k \to x_i$, $\Sigma_k \to 0$), su densidad sobre ese punto tiende a infinito y la verosimilitud diverge — el "óptimo" global es degenerado y no aprende nada. `sklearn` lo evita con `reg_covar` (suma una constante pequeña a la diagonal de cada $\Sigma_k$ en cada M-step, equivalente a un prior que prohíbe covarianzas singulares). Si ves componentes con elipses microscópicas pegadas a un punto, estás viendo este fenómeno: sube `reg_covar` o reduce K.
:::

### El 'generativo' es literal: muestrear datos nuevos del GMM

```python
X_fake, y_fake = gm.sample(360)        # datos SINTÉTICOS desde p(x) aprendida
fig, axes = plt.subplots(1, 2, figsize=(9.4, 3.0), sharex=True, sharey=True)
axes[0].scatter(Xg[:, 0], Xg[:, 1], s=10, color=GRIS)
axes[0].set_title("Datos reales")
axes[1].scatter(X_fake[:, 0], X_fake[:, 1], s=10, c=y_fake, cmap="viridis")
axes[1].set_title("360 puntos inventados por el GMM")
plt.tight_layout(); plt.show()
print("El GMM aprendió p(x) completa: sirve para detectar anomalías")
print("(puntos con densidad bajísima), imputar y hasta aumentar datos.")
print("Un k-means no puede hacer nada de esto: solo guarda 3 centroides.")
```

**Salida**

```text
El GMM aprendió p(x) completa: sirve para detectar anomalías
(puntos con densidad bajísima), imputar y hasta aumentar datos.
Un k-means no puede hacer nada de esto: solo guarda 3 centroides.
```

![Datos reales vs datos sintéticos muestreados del GMM](../../../assets/figuras/fig_p087.png)

*Figura 16.2 — A la izquierda, los datos reales en gris; a la derecha, 360 puntos sintéticos generados con `gm.sample()`, coloreados por el componente que los produjo. La nube inventada reproduce la forma, orientación y proporciones de las tres elipses originales: el GMM aprendió de verdad la distribución $p(x)$.*

Esto retoma la distinción generativo/discriminativo de la Clase 5 (sección 10): un modelo **generativo** aprende la distribución completa de los datos, y eso le da superpoderes que ningún modelo discriminativo (ni ningún clustering "geométrico" como k-medias) tiene. El más útil en la práctica es la **detección de anomalías**: `gm.score_samples(X)` devuelve $\log p(x)$ para cada punto, y basta umbralizar las densidades más bajas para obtener un detector. Este es exactamente el patrón del problema clásico de *abnormality detection* — detectar transacciones fraudulentas, por ejemplo — para el que el clustering figura entre los algoritmos habituales junto a k-NN, isolation forest y redes neuronales (Huyen, cap. 6). Código adicional (no proviene de las notas) que muestra el patrón:

```python
# ADICIONAL · densidad como detector de anomalías
log_dens = gm.score_samples(Xg)              # log p(x) de cada punto
umbral = np.percentile(log_dens, 2)          # el 2% menos denso = sospechoso
anomalas = log_dens < umbral
print(f"puntos marcados como anómalos: {anomalas.sum()} de {len(Xg)}")
```

Los puntos marcados serán los de las colas extremas de las tres elipses — exactamente donde $p(x)$ es minúscula. Nótese la elegancia del enfoque: no hizo falta ni una sola etiqueta de "anomalía" para construir el detector.

## 16.2 · DBSCAN: agrupar por densidad

:::note[DE LAS DIAPOSITIVAS]
Definiciones de la clase — **densidad en p**: número de puntos a radio Eps; **región densa**: esfera de radio Eps con MinPts puntos. Tipos de punto: **núcleo** (≥ MinPts vecinos a distancia Eps), **borde** (menos de MinPts, pero a ≤ Eps de un núcleo) y **ruido** (ninguna de las dos). El algoritmo: para cada núcleo sin asignar, cree un clúster con todos los puntos **conectados por densidad** a él (caminos de arcos entre núcleos a ≤ Eps); asigne los bordes al clúster más cercano; el ruido queda fuera.
:::

DBSCAN (*Density-Based Spatial Clustering of Applications with Noise*, 1996) parte de una idea opuesta a la de k-medias: no hay centros ni formas predefinidas — un clúster es simplemente **una zona donde muchas observaciones se apiñan**, separada de otras zonas densas por regiones vacías, sin ningún supuesto sobre su forma (Albon, cap. 19). La descripción procedimental de Albon complementa bien las definiciones de la diapositiva: se elige una observación cualquiera; si tiene el mínimo de vecinos cercanos se considera parte de un clúster, y el paso se repite **recursivamente** sobre sus vecinos, los vecinos de sus vecinos, etc. — esa expansión en cadena construye los puntos núcleo del clúster; cuando ya no quedan vecinos por absorber, se arranca de nuevo con otro punto. Al final, lo que quedó cerca de un clúster sin ser núcleo es borde, y lo que no quedó cerca de nada es outlier. En `sklearn`, los tres parámetros principales son `eps` (distancia máxima para considerar a otro punto vecino), `min_samples` (mínimo de vecinos dentro de `eps` para ser núcleo) y `metric` (la métrica de distancia, p. ej. euclídea o Minkowski con su parámetro `p`). El ruido sale en `labels_` con la etiqueta especial **−1**, como usa el código de abajo.

:::note[CONCEPTO CLAVE]
DBSCAN cambia la pregunta. K-medias y GMM preguntan «¿cuántos grupos hay?» (hay que fijar k). DBSCAN pregunta «¿qué cuenta como denso?» (hay que fijar Eps y MinPts) — y el número de clústeres **emerge** de la respuesta. No es que DBSCAN "no tenga hiperparámetros": es que sus hiperparámetros describen la *física local* de los datos en lugar de la *cantidad global* de grupos. Por eso encuentra clústeres de cualquier forma (lunas, anillos, espirales): la conectividad por densidad sigue la forma del dato, no una plantilla geométrica.
:::

```python
from sklearn.cluster import DBSCAN

Xm2, _ = make_moons(n_samples=420, noise=0.07, random_state=SEMILLA)
km2 = KMeans(2, n_init=10, random_state=SEMILLA).fit(Xm2)
db  = DBSCAN(eps=0.18, min_samples=5).fit(Xm2)

fig, axes = plt.subplots(1, 2, figsize=(9.6, 3.2), sharex=True, sharey=True)
axes[0].scatter(Xm2[:, 0], Xm2[:, 1], c=km2.labels_, cmap="coolwarm", s=14)
axes[0].set_title("k-medias: corta las lunas por la mitad")
ruido = db.labels_ == -1
axes[1].scatter(Xm2[~ruido, 0], Xm2[~ruido, 1], c=db.labels_[~ruido],
                cmap="coolwarm", s=14)
axes[1].scatter(Xm2[ruido, 0], Xm2[ruido, 1], color=GRIS, marker="x", s=26,
                label="ruido (-1)")
axes[1].set_title("DBSCAN: sigue la densidad y aísla el ruido"); axes[1].legend(fontsize=8)
plt.tight_layout(); plt.show()
print(f"clústers DBSCAN: {db.labels_.max() + 1} | puntos de ruido: {ruido.sum()}")
```

**Salida**

```text
clústers DBSCAN: 2 | puntos de ruido: 0
```

![Lunas entrelazadas: k-medias vs DBSCAN](../../../assets/figuras/fig_p087_1.png)

*Figura 16.3 — Las dos lunas entrelazadas de `make_moons`. K-medias (izquierda) las corta por la mitad con una frontera lineal porque solo sabe de centroides; DBSCAN (derecha) sigue la conectividad por densidad y recupera cada luna completa como un clúster, sin marcar ningún punto como ruido en este caso.*

Con `noise=0.07` las lunas son lo bastante limpias como para que ningún punto quede aislado: 0 puntos de ruido. Es un buen experimento mental (y práctico) subir el ruido a 0.15 o bajar `eps` a 0.10 y observar cómo empiezan a aparecer cruces grises: el ruido de DBSCAN no es una propiedad de los datos en abstracto, sino de los datos *vistos a través de* Eps y MinPts.

:::caution[ERROR TÍPICO]
Usar DBSCAN (o cualquier clustering basado en distancias) **sin escalar las features**. `eps` es un único radio global en el espacio de features: si una variable se mide en miles (ingresos) y otra en unidades (edad), la distancia euclídea queda dominada por la primera y el radio pierde todo significado para la segunda. No es casualidad que todas las recetas de clustering del cookbook de Albon estandaricen con `StandardScaler` antes de ajustar. Aquí no hizo falta solo porque `make_moons` genera ambas coordenadas en la misma escala.
:::

:::note[DE LAS DIAPOSITIVAS]
Ajustar Eps y MinPts (receta de la diapositiva): para cada punto calcule la distancia a su **k-ésimo vecino más cercano** y ordénelas — los puntos de ruido tienen ese vecino mucho más lejos. «Encuentre la distancia d a partir de la cual la distancia comienza a incrementar (**el codo**): Eps = d, MinPts = k». Fortalezas vistas en clase: **resistente a outliers**, clústeres de **cualquier forma y tamaño**, **no exige fijar k**. Cuándo no funciona bien: **múltiples densidades** (un solo Eps no sirve para todas) y **muchas dimensiones** (las distancias se vuelven poco informativas). **HDBSCAN**, su heredero jerárquico, maneja densidades variables y casi se autoajusta.
:::

Las dos debilidades merecen una explicación, porque son las preguntas trampa habituales. **Densidades variables**: imagina un clúster compacto (puntos a distancia ~0.1) junto a otro difuso pero real (puntos a distancia ~0.5). Cualquier Eps único falla: con Eps=0.15 el clúster difuso entero se etiqueta como ruido; con Eps=0.6 el compacto se fusiona con todo lo que tenga cerca. HDBSCAN resuelve esto construyendo una jerarquía sobre *todos* los valores de Eps a la vez y extrayendo los clústeres más estables, de modo que cada grupo encuentra "su" escala. **Alta dimensionalidad**: es la maldición de la dimensionalidad aplicada a las distancias — en muchas dimensiones, las distancias entre pares de puntos se concentran (el vecino más cercano y el más lejano quedan casi a la misma distancia), así que el contraste denso/no-denso del que vive DBSCAN se desvanece. La salida práctica es reducir dimensión antes (PCA, embeddings) y agrupar después.

:::tip[NIVEL EXPERTO]
DBSCAN no es el único algoritmo que descubre k por sí mismo. **Meanshift** comparte esa virtud con una mecánica distinta: la analogía clásica, de Albon, es un campo de fútbol con niebla lleno de personas, donde cada una solo ve a corta distancia y a cada paso camina hacia donde ve más gente; con el tiempo, todos acaban congregados en "muchedumbres" que son los clústeres. Su hiperparámetro `bandwidth` (el radio del kernel: cuánto se ve a través de la niebla) juega un papel análogo al de Eps, y `sklearn` puede estimarlo automáticamente a costa de bastante cómputo; las observaciones "huérfanas" sin vecinos en su kernel se asignan al kernel más cercano, salvo que se pida `cluster_all=False`, que las etiqueta −1 como hace DBSCAN. Conceptualmente, meanshift busca las **modas** de la densidad (los picos), mientras que DBSCAN delimita las **regiones** densas: dos formas de aterrizar la misma intuición.
:::

La tabla comparativa de la clase, reconstruida:

| | k-medias | Jerárquico | GMM | DBSCAN |
|---|---|---|---|---|
| **¿Fijar k?** | Sí | No (cortas el árbol) | Sí (BIC/AIC ayudan) | No (emerge de Eps/MinPts) |
| **Forma de clúster** | Esférica, tamaño similar | Depende del enlace | Elíptica (según Σ) | Arbitraria (por densidad) |
| **Asignación** | Dura | Dura | Blanda (probabilidades) | Dura + etiqueta de ruido |
| **Maneja outliers** | No (los traga) | No | Parcial | Sí (los aísla) |
| **Escala a n grande** | Excelente | Mala (distancias O(n²)) | Buena | Buena (con índice espacial) |

Dos apuntes que completan la tabla. Sobre el **jerárquico**: "depende del enlace" se refiere al parámetro `linkage` de `AgglomerativeClustering` (la tabla de enlaces, en §15.2). Sobre la **escalabilidad de k-medias**: MiniBatchKMeans acelera el paso costoso con muestras aleatorias (ver §15.4).

## 16.3 · Los cuatro tipos de covarianza, lado a lado

Antes de ver el código, conviene cuantificar qué se juega uno al elegir `covariance_type`: el número de **parámetros de covarianza** que hay que estimar, con $m$ features (dimensiones) y $K$ componentes. Esa cuenta es la que BIC mete en su término de penalización $k \ln n$:

| `covariance_type` | Forma geométrica | Parámetros de covarianza | En el ejemplo (m=2, K=3) |
|---|---|---|---|
| `'spherical'` | círculos (una varianza por componente) | $K$ | 3 |
| `'diag'` | elipses alineadas a los ejes | $K \cdot m$ | 6 |
| `'tied'` | una misma elipse libre compartida | $m(m+1)/2$ | 3 |
| `'full'` | elipses libres e independientes | $K \cdot m(m+1)/2$ | 9 |

En 2-D las diferencias son anecdóticas, pero fíjate en que `'full'` crece **cuadráticamente con m**: con m=50 features y K=10 componentes son 12 750 parámetros de covarianza — terreno fértil para overfitting y matrices mal condicionadas. De ahí la heurística profesional: en alta dimensión, empieza por `'diag'` (o reduce dimensión con PCA antes) y solo sube a `'full'` si BIC lo justifica.

```python
def dibujar_elipses(ax, gm_, color=ROJO):
    for mu, cov in zip(gm_.means_, gm_.covariances_):
        if cov.ndim == 0 or np.isscalar(cov): cov = np.eye(2) * cov
        elif cov.ndim == 1:                   cov = np.diag(cov)
        vals, vecs = np.linalg.eigh(cov)
        ang = np.degrees(np.arctan2(vecs[1, -1], vecs[0, -1]))
        ax.add_patch(Ellipse(mu, 4*np.sqrt(vals[-1]), 4*np.sqrt(vals[0]),
                             angle=ang, fill=False, color=color, lw=1.3))

tipos = ["spherical", "diag", "tied", "full"]
fig, axes = plt.subplots(1, 4, figsize=(9.9, 2.7), sharex=True, sharey=True)
for ax, t in zip(axes, tipos):
    g = GaussianMixture(3, covariance_type=t, n_init=3,
                        random_state=SEMILLA).fit(Xg)
    cov = g.covariances_ if t != "tied" else np.array([g.covariances_]*3)
    ax.scatter(Xg[:, 0], Xg[:, 1], c=g.predict(Xg), cmap="viridis", s=7)
    g2 = g
    if t == "tied":
        class _G: pass
        g2 = _G(); g2.means_ = g.means_; g2.covariances_ = cov
    dibujar_elipses(ax, g2)
    ax.set_title(f"'{t}'\nBIC={g.bic(Xg):.0f}", fontsize=9)
plt.suptitle("Más libre la Σ = mejor ajuste pero más parámetros: BIC arbitra",
             y=1.06, weight="bold", fontsize=10)
plt.tight_layout(); plt.show()
```

![Los cuatro covariance_type de GMM lado a lado con su BIC](../../../assets/figuras/fig_p089.png)

*Figura 16.4 — Los cuatro `covariance_type` ajustados a los mismos datos, cada panel con su BIC: `'spherical'` (3817) impone círculos, `'diag'` (3777) elipses alineadas a los ejes, `'tied'` (3874) una misma elipse compartida y `'full'` (3501) elipses libres que abrazan cada grupo inclinado. El menor BIC de `'full'` confirma que la correlación intra-clúster es real y justifica los parámetros extra.*

:::tip[NIVEL EXPERTO]
La función `dibujar_elipses` condensa la geometría de la gaussiana multivariada. La descomposición espectral `np.linalg.eigh(cov)` (rutina de `numpy.linalg` para matrices simétricas; McKinney, cap. 4) factoriza $\Sigma = V \Lambda V^\top$: las columnas de $V$ (autovectores) son las direcciones de los **ejes principales** de la elipse y los autovalores $\lambda$ son las **varianzas** a lo largo de ellos, así que $\sqrt{\lambda}$ es la desviación estándar por eje. El factor `4*np.sqrt(vals)` dibuja la elipse a 2 desviaciones estándar (diámetro = 2·2σ), que en 2-D encierra ≈ 86% de la masa del componente. La gimnasia con la clase `_G` existe porque con `'tied'` sklearn guarda **una sola** matriz en `covariances_` (compartida), mientras que con los demás tipos guarda una por componente — el envoltorio replica la matriz tres veces para reutilizar la misma función de dibujo. Es la misma matemática de los ejes principales que reaparecerá en PCA.
:::

La moraleja del experimento está en el `suptitle`: más libertad en $\Sigma$ siempre mejora (o iguala) la verosimilitud — el modelo más flexible *contiene* a los demás — pero paga más parámetros, y **BIC arbitra** el equilibrio. Es el mismo trade-off sesgo-varianza de todo el curso, ahora en versión no supervisada: `'spherical'` underfittea las elipses inclinadas (sus círculos no pueden representar correlación entre features) y `'full'` con K alto puede memorizar ruido. Compara los cuatro BIC del gráfico: la diferencia entre `'diag'` y `'full'` te dice cuánta "correlación intra-clúster" real hay en los datos.

## 16.4 · La receta de la diapositiva para Eps, ejecutada: k-distancias

¿Por qué funciona la receta? Para un punto interior a una región densa, la distancia a su k-ésimo vecino es pequeña y parecida a la de los demás puntos densos: refleja la **escala local** del clúster. Para un punto de ruido, ese k-ésimo vecino está mucho más lejos. Al ordenar todas las k-distancias de menor a mayor, los puntos densos forman una meseta suave y el ruido dispara la cola: el **codo** marca la frontera entre ambas poblaciones, y ése es exactamente el radio que separa "denso" de "no denso". De ahí la asignación de la diapositiva: `Eps = d` (la altura del codo) y `MinPts = k` (el número de vecinos que usaste para medir). Una regla práctica complementaria para elegir el propio k: MinPts ≥ m + 1 (con $m$ el número de features), y a menudo MinPts ≈ 2·m; valores mayores hacen al algoritmo más conservador frente al ruido.

```python
from sklearn.neighbors import NearestNeighbors
k = 5
dist_k = np.sort(NearestNeighbors(n_neighbors=k).fit(Xm2)
                 .kneighbors(Xm2)[0][:, -1])
fig, ax = plt.subplots(figsize=(6.8, 2.8))
ax.plot(dist_k, color=AZUL, lw=1.8)
ax.axhline(0.18, color=ROJO, ls="--", lw=1.3)
ax.annotate("codo ≈ 0.18 -> Eps = 0.18, MinPts = k = 5", xy=(355, 0.19),
            fontsize=9, color=ROJO)
ax.set(title=f"Distancia ordenada al {k}º vecino más cercano",
       xlabel="instancias ordenadas", ylabel=f"distancia al vecino {k}")
plt.tight_layout(); plt.show()
print("Los puntos de ruido disparan la cola: la distancia 'comienza a")
print("incrementar' justo donde la diapositiva manda poner Eps.")
```

**Salida**

```text
Los puntos de ruido disparan la cola: la distancia 'comienza a
incrementar' justo donde la diapositiva manda poner Eps.
```

![Gráfico de k-distancias ordenadas para elegir Eps](../../../assets/figuras/fig_p089_1.png)

*Figura 16.5 — Distancia de cada punto a su 5º vecino más cercano, ordenada de menor a mayor. La curva forma una meseta suave en las regiones densas y dispara la cola al final, donde están los puntos menos densos; la línea roja discontinua en 0.18 marca el codo, que la receta convierte en Eps = 0.18 con MinPts = k = 5.*

Detalle de implementación que conviene entender: `kneighbors(Xm2)[0]` devuelve la matriz de distancias a los k vecinos más cercanos (la posición `[1]` serían los índices), y como cada punto es su propio vecino a distancia 0, la columna `[:, -1]` — la distancia al vecino más lejano de los k — es la k-distancia que pide la receta. Nótese que la heurística no es infalible: si los datos tienen densidades muy distintas, el gráfico muestra *varios* codos y vuelve la debilidad de 16.2 — ningún Eps único servirá, y es la señal para considerar HDBSCAN.

:::note[PRACTÍCALO]
**Ejercicio.** En un GMM con 2 componentes, un punto queda exactamente a la misma 'distancia gaussiana' de ambas (misma $P(x \mid \mu, \Sigma)$), pero $p_1 = 0.7$ y $p_2 = 0.3$. ¿Sus responsabilidades?

<details>
<summary>Ver solución</summary>

**Solución:** La responsabilidad es $\propto p_k \cdot P(x \mid \mu_k, \Sigma_k)$; como las verosimilitudes empatan, deciden los priors: **0.7 y 0.3**. El prior es el 'voto de frecuencia' del componente — exactamente el papel de $P(y)$ en Naive Bayes (sección 10).

</details>
:::

:::note[PRACTÍCALO]
**Ejercicio adicional.** En el DBSCAN de las lunas (`eps=0.18, min_samples=5`), razona sin ejecutar: (a) ¿qué pasa si subes `eps` a 0.5? (b) ¿Y si subes `min_samples` a 40 dejando `eps=0.18`?

<details>
<summary>Ver solución</summary>

**Solución:** (a) Con un radio tan grande, los extremos de una luna alcanzan a la otra: los dos clústeres se **fusionan en uno** (la conectividad por densidad atraviesa el hueco). (b) Casi ningún punto reúne 40 vecinos en un radio de 0.18: la mayoría deja de ser núcleo y el resultado es **casi todo ruido (−1)**. Moraleja: Eps controla el alcance de la conexión; MinPts, la exigencia para ser denso — y se mueven en direcciones opuestas.

</details>
:::

## Aplicaciones reales

- **Detección de fraude y anomalías.** Como vimos en la clase anterior, el clustering es herramienta estándar de detección de anomalías (Huyen, cap. 6); lo nuevo aquí: el GMM da $\log p(x)$ por punto vía `score_samples` (densidad bajísima = anomalía) y DBSCAN etiqueta el ruido con −1 directamente.
- **Análisis de logs y observabilidad de sistemas.** Analizar manualmente miles de millones de eventos de log es inviable, así que muchas empresas usan ML sobre logs precisamente para detección de anomalías — encontrar eventos anormales en el sistema, o incluso clasificarlos por prioridad (usual, anormal, excepción, error, fatal) (Huyen, cap. 8). El clustering por densidad encaja: los eventos rutinarios forman regiones densas y los incidentes raros quedan como ruido.
- **Semi-supervisión: propagar etiquetas escasas.** El mecanismo de propagar etiquetas escasas vía clustering lo vimos en la clase anterior (clase 11); lo que añade el GMM es que la responsabilidad cuantifica la *confianza* de cada propagación.
- **Clustering como extractor de features.** Como vimos en la clase anterior, un clustering puede usarse para extraer features que alimentan un modelo supervisado; el plus del GMM es aportar las *responsabilidades por componente* como features.
- **Segmentación con incertidumbre.** En segmentación de clientes, la asignación blanda del GMM es información de negocio: un cliente 0.5/0.5 entre dos segmentos es un perfil "frontera" que quizá merece su propia campaña, algo que la asignación dura de k-medias oculta por construcción.
- **Datos sintéticos e imputación.** Como el GMM aprende $p(x)$ completa, `sample()` genera datos sintéticos plausibles (útil para balancear clases minoritarias o compartir datos sin exponer registros reales) y la densidad condicional permite imputar valores faltantes — capacidades que las notas mismas destacan y que ningún método de centroides ofrece.
- **Clustering geoespacial.** DBSCAN es el estándar de facto para datos GPS: detectar paradas en trayectorias, zonas calientes de incidentes, agrupaciones de locales — clústeres de forma arbitraria, con ruido abundante y sin un k conocido a priori: exactamente sus tres fortalezas.

## Errores comunes y malinterpretaciones

- **No escalar las features antes de agrupar.** Tanto las distancias de DBSCAN como las gaussianas del GMM (y k-medias) son sensibles a la escala; las recetas de referencia estandarizan siempre antes de ajustar (Albon, cap. 19). Con features en escalas dispares, `eps` pierde sentido y las covarianzas quedan dominadas por la variable de mayor rango.
- **Buscar "el codo" para elegir K en GMM.** El codo es una heurística de la inercia de k-medias. En GMM hay verosimilitud, y lo correcto son criterios penalizados: BIC/AIC, mejor = menor. A la inversa, pedir el BIC de un k-means es un sinsentido: no define $p(x)$.
- **Tratar el −1 de DBSCAN como un clúster más.** Es una etiqueta de *no-pertenencia*. Incluirlo al calcular siluetas, tamaños de clúster o perfiles de segmento contamina todo el análisis; filtra `labels_ == -1` primero, como hace el código de la clase.
- **Creer que EM encuentra el óptimo global.** Solo garantiza no empeorar la verosimilitud en cada iteración: converge al óptimo local que dicte la inicialización. Sin `n_init` > 1, dos ejecuciones pueden dar particiones distintas y nadie te avisará.
- **Leer las responsabilidades como probabilidades "verdaderas".** $r_{ik}$ es una probabilidad *condicional al modelo*: presupone que los datos vienen de K gaussianas. Si los clústeres reales no son gaussianos (lunas, anillos), las responsabilidades serán seguras y estarán equivocadas a la vez.
- **Usar un solo Eps con densidades heterogéneas.** Es la debilidad estructural de DBSCAN: o el clúster difuso se vuelve ruido o el compacto se fusiona con sus vecinos. El gráfico de k-distancias con varios codos es el síntoma; HDBSCAN, el tratamiento.
- **Aplicar DBSCAN en alta dimensión sin reducir antes.** Las distancias se concentran y el contraste denso/no-denso desaparece. Reduce dimensión (PCA, embeddings) y agrupa después.
- **Esperar una "accuracy" del clustering.** Sin etiquetas verdaderas, la evaluación es intrínsecamente limitada: las métricas internas como la silueta miden cohesión y separación geométricas, no corrección semántica. Y si tienes etiquetas de verdad, probablemente no deberías estar haciendo clustering.

## Conexiones con otros temas

- **Clase 5 (modelo generativo gaussiano).** GMM es literalmente ese modelo sin las etiquetas: el M-step calcula las mismas medias, covarianzas y frecuencias, pero ponderadas por responsabilidades en lugar de separadas por clase. Si mañana te dieran las $y$, EM se reduciría a una sola pasada de la Clase 5.
- **Sección 10 (Naive Bayes).** El E-step *es* la regla de Bayes de predicción: prior × verosimilitud, normalizado. El ejercicio del PRACTÍCALO lo explota: cuando las verosimilitudes empatan, mandan los priors, igual que $P(y)$ en Naive Bayes.
- **K-medias (clase anterior).** Caso límite duro de GMM (`'spherical'`, varianzas iguales, responsabilidades 0/1) y a la vez su inicializador por defecto en `sklearn`. La pareja Lloyd/EM es el mismo patrón alternante asignar–reestimar en versiones dura y blanda.
- **Trade-off sesgo-varianza y selección de modelos.** `covariance_type` y K son diales de capacidad; BIC/AIC son la versión "penaliza la complejidad" de lo que en supervisado hacía la validación cruzada. El principio es idéntico: más parámetros ajustan mejor el train, no necesariamente la realidad.
- **PCA y la maldición de la dimensionalidad.** La geometría de autovalores/autovectores de las elipses (`np.linalg.eigh`; McKinney, cap. 4) es exactamente la matemática de PCA, y la degradación de las distancias en alta dimensión que rompe a DBSCAN es la misma que motivará reducir dimensión antes de cualquier método basado en vecindad.
- **Monitoreo de modelos en producción.** Detectar anomalías y cambios de distribución en los datos que llegan a un modelo desplegado (Huyen, cap. 8) es, en el fondo, el mismo problema que resuelve un modelo de densidad: caracterizar lo "normal" para señalar lo que se sale.
- **EM más allá del GMM.** El mismo esquema E/M reaparece donde haya variables latentes: imputación de datos faltantes por máxima verosimilitud, modelos ocultos de Markov (HMM), mezclas de expertos. Aprendido aquí, lo reconocerás en todas partes.

## Ideas clave para recordar

- GMM modela $p(x) = \sum_k p_k \, \mathcal{N}(x \mid \mu_k, \Sigma_k)$: clustering **probabilístico y generativo**, con asignación blanda (responsabilidades) y forma elíptica por componente.
- La suma dentro del logaritmo hace intratable la verosimilitud marginal → **EM**: E-step (responsabilidades por Bayes) y M-step (promedios ponderados). Nunca disminuye la verosimilitud; converge a un **óptimo local** → usar `n_init`.
- **K-medias es el caso límite duro de GMM**: covarianzas esféricas e iguales + responsabilidades endurecidas a 0/1.
- Para elegir K en GMM no hay codo: **BIC/AIC, mejor = menor**. BIC ($k \ln n - 2\ln\hat L$, con $k$ = parámetros libres) penaliza más que AIC y tiende a modelos más pequeños.
- `covariance_type` ordena la flexibilidad: `spherical` < `diag` / `tied` < `full`; los parámetros de `'full'` crecen como $K \cdot m(m+1)/2$ — BIC arbitra el trade-off.
- Un GMM ajustado sabe hacer cosas que k-medias no: **generar datos** (`sample`), **puntuar densidad** (`score_samples` → anomalías), imputar y aumentar datos.
- DBSCAN define clústeres por **densidad**: núcleo (≥ MinPts vecinos a ≤ Eps), borde y ruido (−1). Encuentra formas arbitrarias, aísla outliers y no exige k.
- Receta para sus hiperparámetros: gráfico de **k-distancias** ordenadas → Eps = altura del codo, MinPts = k.
- Debilidades de DBSCAN: **densidades variables** (un solo Eps no sirve → HDBSCAN) y **alta dimensión** (las distancias dejan de informar).
- Escala siempre las features antes de cualquier clustering basado en distancias o gaussianas (Albon, cap. 19).

## Preguntas de estudio

1. **¿Por qué no se puede maximizar la verosimilitud del GMM en forma cerrada, si la del modelo gaussiano de la Clase 5 sí?** — *Sin etiquetas, la log-verosimilitud tiene una suma sobre componentes dentro del logaritmo: $\sum_i \log \sum_k p_k \mathcal{N}(x_i|\mu_k,\Sigma_k)$. El log no entra en la suma, los parámetros quedan acoplados y las derivadas no dan solución cerrada. Con etiquetas conocidas, cada punto pertenece a un solo componente y el problema se separa en estimaciones independientes por clase.*

2. **Describe los dos pasos de EM para GMM y qué garantiza el algoritmo.** — *E-step: con los parámetros actuales, calcular la responsabilidad $r_{ik} \propto p_k \mathcal{N}(x_i|\mu_k,\Sigma_k)$ (Bayes). M-step: reestimar $\mu_k, \Sigma_k, p_k$ como promedios ponderados por las responsabilidades. Garantiza que la verosimilitud nunca disminuye, luego converge — pero solo a un óptimo local; conviene reiniciar varias veces.*

3. **¿En qué sentido exacto es k-medias un caso particular de GMM?** — *Con `covariance_type='spherical'`, varianzas iguales en todos los componentes y responsabilidades endurecidas a 0/1 (asignación dura al componente más probable), EM se reduce exactamente al algoritmo de Lloyd: GMM degenera en k-medias.*

4. **¿Qué es el BIC, por qué "mejor = menor" y por qué no puedes usarlo con k-medias?** — *$\mathrm{BIC} = k\ln n - 2\ln\hat L$, con $k$ el número de parámetros libres: premia el ajuste (verosimilitud alta) y castiga los parámetros libres. Menor BIC = mejor equilibrio ajuste/complejidad. Exige una verosimilitud, y k-medias no define ninguna densidad $p(x)$ — para k-medias se usan el codo de la inercia o la silueta (Albon, cap. 11).*

5. **Define punto núcleo, borde y ruido en DBSCAN.** — *Núcleo: tiene ≥ MinPts vecinos a distancia ≤ Eps. Borde: tiene menos de MinPts vecinos, pero está a ≤ Eps de algún núcleo (se asigna al clúster de ese núcleo). Ruido: ni lo uno ni lo otro; recibe la etiqueta −1 y queda fuera de todo clúster.*

6. **Explica la receta de las k-distancias para fijar Eps y MinPts.** — *Para cada punto se calcula la distancia a su k-ésimo vecino más cercano y se ordenan todas de menor a mayor. Los puntos de regiones densas forman una meseta; el ruido dispara la cola. El codo — donde la distancia "comienza a incrementar" — marca la escala que separa denso de no denso: Eps = esa distancia, MinPts = k.*

7. **¿En qué dos escenarios falla DBSCAN y qué alternativas hay?** — *(1) Clústeres con densidades muy distintas: ningún Eps único sirve para todos → HDBSCAN, que explora todas las escalas y extrae los clústeres más estables. (2) Alta dimensionalidad: las distancias se concentran y el contraste de densidad desaparece → reducir dimensión antes de agrupar.*

8. **Nombra tres cosas que un GMM ajustado puede hacer y un k-means no, y por qué.** — *Generar datos sintéticos (`sample`), puntuar la densidad de cada punto para detectar anomalías (`score_samples`) y dar pertenencias probabilísticas (`predict_proba`). Puede hacerlas porque aprende la distribución completa $p(x)$; k-medias solo guarda K centroides.*

9. **Un punto equidista "gaussianamente" de dos componentes con priors 0.6 y 0.4. ¿Responsabilidades? ¿Qué concepto de otra clase reaparece?** — *0.6 y 0.4: con verosimilitudes empatadas deciden los priors, que actúan como el 'voto de frecuencia' del componente — el mismo papel de $P(y)$ en Naive Bayes (sección 10).*

10. **¿Cuántos parámetros de covarianza estima un GMM con K=4 componentes en m=10 dimensiones para cada `covariance_type`, y qué implica?** — *`spherical`: 4; `diag`: 40; `tied`: 55; `full`: 220. La explosión cuadrática de `'full'` con m implica más riesgo de overfitting y matrices mal condicionadas: en alta dimensión, empezar por `'diag'` o reducir dimensión, y dejar que BIC justifique cualquier aumento de flexibilidad.*

**PARTE D — COMPLEMENTOS Y CIERRE**
