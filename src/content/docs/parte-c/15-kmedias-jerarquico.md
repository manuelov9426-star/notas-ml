---
title: "15 · Agrupamiento: k-medias y aglomeración jerárquica (Clase 11)"
kicker: "Parte C · Los algoritmos del curso"
chapterMeta: "Clase 11 del curso · 5 figuras · 1 ejercicio"
---


Cambio de mundo: ya no hay $y$. El objetivo es descubrir estructura en $X$. La clase distingue **clustering particional** (cada instancia en exactamente un clúster: k-medias) y **jerárquico** (los clústeres forman un árbol).

:::note[CONCEPTO CLAVE]
Al pasar de aprendizaje supervisado a no supervisado cambia algo más profundo que el algoritmo: cambia la noción de "acierto". Sin un vector objetivo no se puede comparar predicción contra verdad; solo se puede evaluar la *naturaleza de los clústeres en sí mismos* — qué tan densos son por dentro y qué tan separados están entre sí (Albon, cap. 11). Por eso las métricas de esta clase (inercia, silueta) son **métricas internas**: hablan de geometría, no de "verdad". Y de ahí una advertencia práctica de Albon: si dispones de etiquetas, usar clustering en lugar de un clasificador supervisado es, casi siempre, atarte una mano a la espalda innecesariamente.
:::

La motivación clásica del clustering es descubrir **grupos latentes**: por ejemplo, en los registros de ventas de un supermercado, si los socios del club de descuento y los no socios se comportan de forma realmente distinta, la diferencia media de comportamiento entre dos socios será menor que entre un socio y un no socio — habrá dos clústeres de observaciones, aunque nadie nos haya dado la etiqueta "socio" (Albon, cap. 19).

## 15.1 · k-medias: algoritmo y función objetivo

:::note[DE LAS DIAPOSITIVAS]
k-Means es un algoritmo particional y exclusivo: instancias $x \in \mathbb{R}^m$, $k$ agrupamientos identificados por un centroide $\in \mathbb{R}^m$; cada instancia se asigna al centroide más cercano. El objetivo: encontrar los centroides que minimizan la suma de distancias de cada instancia a su centroide. El algoritmo iterativo de la diapositiva: (1) asigne cada instancia al punto $k$ más cercano; (2) actualice cada centroide; (3) reasigne; repita hasta convergencia (las instancias dejan de cambiar de clúster y los centroides se estabilizan).
:::

Demos forma matemática a lo que la diapositiva dice en palabras. Dadas $n$ instancias $x_1, \dots, x_n \in \mathbb{R}^m$, k-medias busca una partición en clústeres $C_1, \dots, C_k$ con centroides $\mu_1, \dots, \mu_k$ que minimice la **suma de cuadrados intra-clúster** (WCSS, *within-cluster sum of squares*), que scikit-learn llama **inercia**:

$$J\big(C_1,\dots,C_k;\ \mu_1,\dots,\mu_k\big) \;=\; \sum_{j=1}^{k} \sum_{x_i \in C_j} \lVert x_i - \mu_j \rVert_2^{\,2}$$

Minimizar $J$ exactamente sobre todas las particiones posibles es un problema **NP-duro** (incluso para $k=2$ en dimensión general): el número de particiones crece de forma combinatoria y no existe algoritmo eficiente conocido que garantice el óptimo global. Lo que ejecutamos en la práctica es la **heurística de Lloyd**, que es exactamente el bucle de la diapositiva, y que funciona porque alterna dos pasos que *nunca aumentan* $J$:

1. **Asignación** (centroides fijos): mover cada $x_i$ al centroide más cercano solo puede reducir su término en $J$.
2. **Actualización** (asignaciones fijas): el punto que minimiza $\sum_{x_i \in C_j} \lVert x_i - \mu \rVert^2$ es exactamente la **media** del clúster — derivando e igualando a cero: $\frac{\partial}{\partial \mu}\sum_i \lVert x_i - \mu\rVert^2 = -2\sum_i (x_i - \mu) = 0 \Rightarrow \mu = \frac{1}{|C_j|}\sum_{x_i \in C_j} x_i$. De ahí el nombre *k-means*: el centroide óptimo es la media.

Como $J$ decrece (o se mantiene) en cada paso y el número de particiones es finito, el algoritmo **converge siempre en un número finito de iteraciones**… pero a un **mínimo local** que depende del punto de partida — esta es la grieta que exploramos en la sección 15.3. El coste por iteración es $O(n \cdot k \cdot m)$ (distancia de cada punto a cada centroide), lo que lo hace muy escalable comparado con el jerárquico de la sección 15.2.

Albon (cap. 19) resume el mismo ciclo en cuatro pasos — crear $k$ centros en posiciones aleatorias; asignar cada observación al centro más cercano; mover cada centro a la media de su clúster; repetir hasta que ninguna observación cambie de pertenencia — y subraya que $k$ es un **hiperparámetro fijado por el usuario**: a veces lo dicta el dominio (un clúster por curso escolar en datos de alumnos), pero normalmente no se conoce y hay que elegirlo con algún criterio. Ese es justo el papel del codo y la silueta del código siguiente.

```python
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
Xk, _ = make_blobs(n_samples=420, centers=4, cluster_std=1.05,
                   random_state=SEMILLA)
ks = range(2, 9)
inercias, siluetas = [], []
for k in ks:
    km = KMeans(n_clusters=k, n_init=10, random_state=SEMILLA).fit(Xk)
    inercias.append(km.inertia_)
    siluetas.append(silhouette_score(Xk, km.labels_))
km4 = KMeans(n_clusters=4, n_init=10, random_state=SEMILLA).fit(Xk)
fig, axes = plt.subplots(1, 3, figsize=(9.8, 3.0))
axes[0].scatter(Xk[:, 0], Xk[:, 1], c=km4.labels_, cmap="viridis", s=16)
axes[0].scatter(*km4.cluster_centers_.T, marker="X", s=130, color=ROJO,
                edgecolor="k", label="centroides")
axes[0].set_title("k-medias con k=4"); axes[0].legend(fontsize=8)
axes[1].plot(list(ks), inercias, "o-", color=AZUL)
axes[1].axvline(4, ls="--", color=VERDE, lw=1.3)
axes[1].set(title="Método del codo", xlabel="k", ylabel="inercia")
axes[2].plot(list(ks), siluetas, "s-", color=MORADO)
axes[2].axvline(4, ls="--", color=VERDE, lw=1.3)
axes[2].set(title="Silueta promedio", xlabel="k", ylabel="silueta")
plt.tight_layout(); plt.show()
print(f"mejor k por silueta: {list(ks)[int(np.argmax(siluetas))]}")
```

**Salida**

```text
mejor k por silueta: 4
```

![k-medias con k=4, método del codo y silueta promedio](../../../assets/figuras/fig_p081.png)

*Figura 15.1 — Tres paneles: a la izquierda, los cuatro blobs coloreados por clúster con sus centroides marcados con una X roja; en el centro, la curva del codo donde la inercia cae bruscamente hasta k=4 y luego se aplana; a la derecha, la silueta promedio alcanzando su máximo (~0.78) exactamente en k=4 (línea verde discontinua en ambos paneles).*

:::note[DE LAS DIAPOSITIVAS]
Eligiendo k — **método del codo**: «cambie k; a medida que k crece, la distancia promedio al centroide disminuye; escoja el k donde la mejora deja de ser significativa» (el codo de la curva). **Silueta**: para cada instancia compara su cohesión (distancia media a su propio clúster) contra su separación (al clúster vecino más cercano); va de −1 a 1 y se promedia — «para muchos datos puede ser computacionalmente pesado: se hace un muestreo».
:::

Conviene entender *por qué* el codo funciona como funciona. La inercia es **monótonamente decreciente en $k$**: con más centroides, cada punto siempre tiene uno igual o más cercano; en el extremo $k = n$ cada punto es su propio centroide y la inercia es exactamente 0. Por eso "minimizar la inercia sobre $k$" no tiene sentido — el criterio no es el mínimo sino el **punto de rendimientos decrecientes**: donde añadir un clúster más deja de comprar una reducción sustancial. Su debilidad es la subjetividad: en datos reales la curva suele ser suave y el codo, ambiguo.

La **silueta** resuelve esa ambigüedad con un número objetivo. Para la observación $i$ (Albon, cap. 11):

$$s_i = \frac{b_i - a_i}{\max(a_i,\, b_i)}$$

donde $a_i$ es la distancia media de $i$ a las observaciones de **su propio** clúster (cohesión) y $b_i$ la distancia media de $i$ a las observaciones del **clúster ajeno más cercano** (separación). `silhouette_score` devuelve la media de todos los $s_i$; valores cercanos a 1 indican clústeres densos y bien separados, valores cercanos a 0 indican puntos en la frontera entre clústeres, y valores negativos indican puntos probablemente mal asignados — están en promedio más cerca del clúster vecino que del suyo. A diferencia de la inercia, la silueta **sí se puede maximizar sobre $k$** directamente, como hace la última línea del código. Su precio es el coste: calcular todos los pares de distancias es $O(n^2)$ — de ahí el muestreo que mencionan las diapositivas (`silhouette_score` acepta `sample_size` precisamente para eso).

**Codo vs. silueta en la práctica**: el codo es barato ($O(n)$ por cada $k$, reutilizando la inercia que el ajuste ya calcula) pero subjetivo; la silueta es objetiva y más informativa (mide separación, que la inercia ignora) pero cara. El flujo profesional habitual es usar el codo como filtro grueso del rango de $k$ y la silueta —global y por clúster, sección 15.4— para la decisión fina. Cuando ambos coinciden, como aquí en $k=4$, la elección es sólida.

:::caution[ERROR TÍPICO]
k-medias depende de la inicialización (puede caer en mínimos locales: por eso `n_init=10` y la inicialización inteligente **k-means++**, que siembra centroides lejos unos de otros). Además **asume clústeres convexos, esféricos y de tamaño similar**: las diapositivas muestran cómo falla con densidades diferentes y formas no globulares — exactamente los casos que motivan GMM y DBSCAN de la Clase 12. Y como usa distancias: **escala las features antes**. Albon formula estas tres suposiciones casi idénticamente — (1) clústeres de forma convexa (círculo, esfera), (2) todas las features en la misma escala, (3) grupos balanceados con tamaños parecidos — y recomienda explícitamente estandarizar antes de ajustar y cambiar de algoritmo si las suposiciones no se sostienen.
:::

:::tip[NIVEL EXPERTO]
¿Qué hace exactamente **k-means++** (Arthur y Vassilvitskii, 2007, el `init` por defecto de scikit-learn)? Elige el primer centroide uniformemente al azar entre los datos; cada centroide siguiente se elige entre los puntos con probabilidad proporcional a $D(x)^2$, el cuadrado de la distancia del punto al centroide ya elegido más cercano. Resultado: los centroides iniciales tienden a caer en regiones distintas y densas. No es solo intuición — la siembra k-means++ garantiza en expectativa una solución $O(\log k)$-competitiva con el óptimo global, una garantía que el arranque puramente aleatorio no ofrece. Combinada con `n_init` (varios arranques completos, scikit-learn se queda con el de menor inercia), convierte un algoritmo frágil en uno fiable en la práctica.
:::

Dos detalles operativos útiles de la API que las notas no muestran, apunta Albon: el modelo ajustado expone `labels_` (clúster de cada observación de entrenamiento) y `cluster_centers_` (coordenadas de los centroides), y —aunque no haya $y$— `KMeans` tiene **`predict`**: una observación nueva se asigna al centroide más cercano sin re-entrenar, lo que permite usar el modelo en producción como cualquier otro estimador:

```python
# Código adicional — k-medias como estimador desplegable (Albon, cap. 19)
nueva_obs = [[0.8, 0.8]]
print("clúster asignado a la nueva observación:", km4.predict(nueva_obs)[0])
print("su centroide:", km4.cluster_centers_[km4.predict(nueva_obs)[0]].round(2))
```

:::caution[ERROR TÍPICO]
El escalado es una transformación **stateful** (McKinney): `fit_transform` una vez sobre el train, `transform` después — la versión no supervisada de la regla de §5.
:::

## 15.2 · Aglomeración jerárquica y dendrograma

:::note[DE LAS DIAPOSITIVAS]
Algoritmo aglomerativo de la clase: al inicio **cada elemento es su propio clúster**; calcule la distancia entre todos los clústeres, **junte los 2 más cercanos** (reduce en 1 el total), guarde la unión en el **dendrograma**; repita hasta que quede un solo clúster. No exige fijar k de antemano: se **corta el árbol** a la altura deseada.
:::

Este enfoque es *bottom-up* (aglomerativo): empieza con $n$ clústeres y fusiona; su espejo *top-down* (divisivo) empieza con uno y parte, pero casi nunca se usa por su coste. Albon (cap. 19) describe la misma mecánica: todas las observaciones empiezan como su propio clúster y se fusionan repetidamente los que cumplen el criterio de cercanía, hasta alcanzar la condición de parada. Dos propiedades lo diferencian radicalmente de k-medias:

- **Es determinista**: no hay inicialización aleatoria; con los mismos datos y el mismo enlace, el dendrograma es siempre el mismo. El problema de la sección 15.3 simplemente no existe aquí.
- **Es caro**: la implementación estándar requiere la matriz de distancias completa — $O(n^2)$ en memoria y $O(n^2 \log n)$ a $O(n^3)$ en tiempo según el enlace. Por eso el código siguiente trabaja con una **muestra de 36 puntos**: no es solo por legibilidad del gráfico; el jerárquico no escala a los tamaños donde k-medias (y más aún MiniBatchKMeans, sección 15.4) sigue siendo trivial.

```python
from scipy.cluster.hierarchy import dendrogram, linkage
idx = np.random.choice(len(Xk), 36, replace=False)        # muestra legible
Z = linkage(Xk[idx], method="ward")
fig, ax = plt.subplots(figsize=(8.6, 3.0))
dendrogram(Z, ax=ax, color_threshold=14, no_labels=True)
ax.axhline(14, ls="--", color=ROJO, lw=1.3)
ax.set(title="Dendrograma (enlace de Ward): cortar la línea roja deja 4 clústers",
       ylabel="distancia de fusión")
ax.grid(False); plt.tight_layout(); plt.show()
```

![Dendrograma con enlace de Ward sobre la muestra de 36 puntos](../../../assets/figuras/fig_p082.png)

*Figura 15.2 — Dendrograma de Ward de la muestra de 36 puntos: cuatro ramas de colores (fusiones bajas, grupos compactos) se unen mediante fusiones azules a distancias mucho mayores; la línea roja discontinua a altura 14 atraviesa exactamente cuatro ramas, es decir, cortar ahí deja 4 clústeres.*

**Cómo leer un dendrograma**: cada hoja es una observación; cada unión en "U" es una fusión, y la **altura** de la unión es la distancia entre los dos clústeres fusionados. Fusiones bajas = grupos naturalmente compactos; fusiones altas = el algoritmo está uniendo cosas lejanas porque ya no le queda otra. Cortar el árbol con una línea horizontal a una altura $t$ produce tantos clústeres como ramas atraviesa la línea — la riqueza del método es que **un solo ajuste contiene todas las granularidades posibles**: el mismo dendrograma responde "¿y si fueran 3 clústeres? ¿y 5?" sin recomputar nada. La heurística visual clásica para elegir el corte: buscar el tramo vertical más largo sin fusiones (el "salto" grande de distancia) y cortar ahí.

El criterio de distancia entre clústeres se llama **enlace** (*linkage*): **single** (mínima distancia entre miembros: encadena, encuentra formas alargadas), **complete** (máxima: clústeres compactos), **average** (promedio) y **Ward** (minimiza el aumento de varianza interna; el más usado y el de espíritu más cercano a k-medias).

En forma de tabla, con las definiciones formales:

| Enlace | Distancia entre clústeres $A$ y $B$ | Carácter | Riesgo típico |
|---|---|---|---|
| **single** | $\min_{a \in A,\, b \in B} d(a,b)$ | Encadena; detecta formas alargadas y no convexas | *Chaining*: el ruido puede unir clústeres por un "puente" de puntos |
| **complete** | $\max_{a \in A,\, b \in B} d(a,b)$ | Clústeres compactos de diámetro pequeño | Rompe clústeres grandes; sensible a outliers extremos |
| **average** | $\frac{1}{\vert A\vert\,\vert B\vert}\sum_{a,b} d(a,b)$ | Compromiso entre los dos anteriores | Menos interpretable geométricamente |
| **ward** | Fusión que minimiza el incremento de WCSS: $\Delta = \frac{\vert A\vert\,\vert B\vert}{\vert A\vert+\vert B\vert}\lVert \mu_A - \mu_B \rVert^2$ | Compacidad tipo k-medias; tiende a clústeres de tamaño similar | Hereda el sesgo "esférico" de k-medias; requiere distancia euclídea |

Albon describe los mismos tres criterios disponibles vía el parámetro `linkage` de scikit-learn — `ward` minimiza la varianza de los clústeres fusionados, `average` la distancia promedio entre pares y `complete` la distancia máxima — y añade dos parámetros que conviene conocer: `affinity` fija la métrica de distancia subyacente (euclídea, Minkowski…) y `n_clusters` detiene las fusiones cuando quedan exactamente ese número de clústeres, que es la forma programática de "cortar el árbol". Nota: en scikit-learn ≥ 1.2 el parámetro `affinity` pasó a llamarse `metric` (`affinity` quedó obsoleto y se eliminó en versiones posteriores), aunque su función es idéntica:

```python
# Código adicional — la versión sklearn del jerárquico (Albon, cap. 19)
from sklearn.cluster import AgglomerativeClustering

agg = AgglomerativeClustering(n_clusters=4, linkage="ward").fit(Xk)
print("tamaños de clúster:", np.bincount(agg.labels_))
# Equivale a cortar el dendrograma de Ward donde quedan 4 ramas,
# pero devuelve directamente labels_ al estilo de KMeans.
```

Nótese la diferencia de flujo: `scipy` (`linkage` + `dendrogram` + `fcluster`) es la herramienta exploratoria — construye el árbol completo y lo visualiza; `sklearn` (`AgglomerativeClustering`) es la herramienta de pipeline — pides $k$ clústeres y devuelve etiquetas, integrable con el resto del ecosistema. En un análisis real se usan en ese orden.

## 15.3 · Ver el problema de la inicialización (y cómo k-means++ lo evita)

Esta sección hace visible lo que la teoría de 15.1 predijo: Lloyd converge siempre, pero a un mínimo **local**. El experimento fuerza el fallo desactivando las dos defensas (`init="random"` anula k-means++, `n_init=1` anula los reinicios) y barre 40 semillas buscando el peor y el mejor arranque:

```python
peor, mejor = None, None
for seed in range(40):                       # buscar un arranque desafortunado
    km_ = KMeans(4, init="random", n_init=1, max_iter=50,
                 random_state=seed).fit(Xk)
    if peor is None or km_.inertia_ > peor.inertia_:  peor = km_
    if mejor is None or km_.inertia_ < mejor.inertia_: mejor = km_
fig, axes = plt.subplots(1, 2, figsize=(9.4, 3.1), sharex=True, sharey=True)
for ax, m, t in zip(axes, [peor, mejor],
                    [f"peor arranque aleatorio (inercia {peor.inertia_:.0f})",
                     f"mejor arranque (inercia {mejor.inertia_:.0f})"]):
    ax.scatter(Xk[:, 0], Xk[:, 1], c=m.labels_, cmap="viridis", s=12)
    ax.scatter(*m.cluster_centers_.T, marker="X", s=120, color=ROJO,
               edgecolor="k")
    ax.set_title(t)
plt.tight_layout(); plt.show()
print("Mismo algoritmo, mismos datos: solo cambió la semilla inicial.")
print("Defensas: k-means++ (siembra centroides lejos entre sí) + n_init=10.")
```

**Salida**

```text
Mismo algoritmo, mismos datos: solo cambió la semilla inicial.
Defensas: k-means++ (siembra centroides lejos entre sí) + n_init=10.
```

![Peor y mejor arranque aleatorio de k-medias sobre los mismos datos](../../../assets/figuras/fig_p082_1.png)

*Figura 15.3 — Mismos datos, distinta semilla: en el peor arranque (inercia 13426, izquierda) tres centroides se reparten un solo blob inferior y un único centroide absorbe los tres blobs superiores; en el mejor arranque (inercia 883, derecha) cada blob recibe exactamente un centroide. La diferencia de inercia, de un orden de magnitud, muestra el coste de un mínimo local.*

La anatomía del fallo es siempre la misma: si dos centroides iniciales caen **dentro del mismo blob**, se reparten ese blob entre los dos, y otro blob distinto queda huérfano — dos clústeres verdaderos acaban fusionados bajo un único centroide. Una vez ahí, Lloyd no puede escapar: mover cualquier centroide aumentaría la inercia localmente, aunque la configuración global sea claramente peor. Es la imagen perfecta de un mínimo local en un problema NP-duro: la heurística es codiciosa y no puede "deshacer" una mala partida.

Las dos defensas atacan el problema por flancos distintos y son **complementarias**:

- **k-means++** reduce la *probabilidad* del mal arranque: al sembrar con probabilidad proporcional a $D(x)^2$, es muy improbable que dos semillas caigan en el mismo blob (sección 15.1).
- **`n_init=10`** reduce las *consecuencias*: se ejecutan 10 arranques completos e independientes y scikit-learn devuelve silenciosamente el de **menor inercia final**. Aquí la inercia, que era mala para elegir $k$, es perfecta como árbitro: con $k$ fijo, menos inercia = mejor solución del mismo problema.

Obsérvese el contraste con la sección 15.2: el jerárquico aglomerativo no tiene este problema porque no tiene inicialización — es determinista. Es uno de los trade-offs centrales de la clase: k-medias escala pero apuesta; el jerárquico no apuesta pero no escala.

## 15.4 · La silueta, clúster por clúster

El promedio de silueta de 15.1 puede esconder patología: un promedio decente es compatible con un clúster excelente y otro desastroso. El **gráfico de cuchillas** (*silhouette plot*) despliega los $s_i$ individuales de `silhouette_samples`, ordenados dentro de cada clúster, y deja ver la distribución completa:

```python
from sklearn.metrics import silhouette_samples
svals = silhouette_samples(Xk, km4.labels_)
fig, ax = plt.subplots(figsize=(6.8, 3.0))
y0 = 8
for k in range(4):
    sk = np.sort(svals[km4.labels_ == k])
    ax.barh(np.arange(y0, y0 + len(sk)), sk, height=1,
            color=plt.cm.viridis(k / 3))
    ax.text(-0.04, y0 + len(sk)/2, str(k), fontsize=9, weight="bold")
    y0 += len(sk) + 8
ax.axvline(svals.mean(), color=ROJO, ls="--", lw=1.4,
           label=f"media = {svals.mean():.2f}")
ax.set(title="Silueta por clúster: anchos parejos y sin valores negativos = sano",
       xlabel="coeficiente de silueta"); ax.set_yticks([]); ax.legend(fontsize=8)
plt.tight_layout(); plt.show()
print(f"instancias con silueta negativa (mal asignadas): {(svals < 0).sum()}")
```

**Salida**

```text
instancias con silueta negativa (mal asignadas): 0
```

![Gráfico de cuchillas: silueta por clúster](../../../assets/figuras/fig_p083_1.png)

*Figura 15.4 — Gráfico de cuchillas de los cuatro clústeres: las cuatro cuchillas tienen anchos parejos, ninguna instancia cae en valores negativos y todas alcanzan o rozan la media de 0.78 (línea roja discontinua) — el patrón de un clustering sano.*

Lista de chequeo para leer las cuchillas: (1) **todas las cuchillas superan la media** (línea roja) o se quedan cerca — ninguna debería quedar íntegramente por debajo; (2) **anchos** (número de puntos) comparables — recuerda que k-medias asume tamaños similares; (3) **sin colas negativas** — cada $s_i < 0$ es un punto que en promedio está más cerca del clúster vecino que del propio, es decir, una asignación dudosa por definición de la fórmula de Albon (cap. 11). Un patrón típico de $k$ demasiado grande: dos cuchillas estrechas y bajas una junto a otra (un clúster natural partido en dos). De $k$ demasiado pequeño: una cuchilla muy ancha con cola negativa larga (dos clústeres naturales fusionados).

:::tip[NIVEL EXPERTO]
El gráfico de cuchillas dice más que el promedio: un clúster con muchas siluetas negativas está absorbiendo puntos ajenos; cuchillas de anchos muy desiguales sugieren un k incorrecto. Y para n en millones: **MiniBatchKMeans** actualiza centroides con lotes — la misma idea del SGD de la sección 8.4 aplicada a clustering. En detalle (Albon, cap. 19): mini-batch k-means ejecuta el paso computacionalmente costoso (asignación y actualización) sobre una **muestra aleatoria** de observaciones en cada iteración en lugar de sobre todas, lo que reduce drásticamente el tiempo de convergencia con solo una pequeña pérdida de calidad. El parámetro clave es `batch_size` (tamaño del lote): lotes más grandes = más coste por iteración pero actualizaciones más estables — exactamente el mismo trade-off que el tamaño de lote en SGD.
:::

```python
# Código adicional — MiniBatchKMeans para n grande (Albon, cap. 19)
from sklearn.cluster import MiniBatchKMeans

mbk = MiniBatchKMeans(n_clusters=4, batch_size=100,
                      random_state=SEMILLA).fit(Xk)
print(f"inercia KMeans:          {km4.inertia_:.1f}")
print(f"inercia MiniBatchKMeans: {mbk.inertia_:.1f}  (ligeramente peor, mucho más rápido)")
```

:::note[PRACTÍCALO]
**Ejercicio.** Puntos 1D: $\{1, 2, 3, 10, 11, 12\}$, $k = 2$, centroides iniciales 3 y 10. Ejecuta k-medias a mano.

<details>
<summary>Ver solución</summary>

**Solución:** Asignación: $\{1,2,3\} \to 3$ y $\{10,11,12\} \to 10$. Nuevos centroides: medias $2$ y $11$. Reasignación: nadie cambia → convergió en una iteración con inercia $(1+0+1)+(1+0+1) = 4$. Los tres pasos de la diapositiva, en miniatura. — *Extensión para examen*: repite con centroides iniciales 1 y 2. Asignación: $\{1\} \to 1$ y $\{2,3,10,11,12\} \to 2$; nuevos centroides $1$ y $7.6$; reasignación: $\{1,2,3\} \to 1$... el algoritmo se recupera aquí, pero en configuraciones menos amables no lo hace — acabas de simular la sección 15.3 a mano.

</details>
:::

### Single vs Ward: el enlace cambia el resultado

```python
from scipy.cluster.hierarchy import fcluster
Xm2, _ = make_moons(n_samples=420, noise=0.07, random_state=SEMILLA)  # las dos lunas, sin etiquetas
sub2 = np.random.RandomState(SEMILLA).choice(len(Xm2), 120, replace=False)
Xh = Xm2[sub2]
fig, axes = plt.subplots(1, 2, figsize=(9.4, 2.9), sharex=True, sharey=True)
for ax, met in zip(axes, ["single", "ward"]):
    lab = fcluster(linkage(Xh, method=met), t=2, criterion="maxclust")
    ax.scatter(Xh[:, 0], Xh[:, 1], c=lab, cmap="coolwarm", s=16)
    ax.set_title(f"enlace '{met}'")
plt.suptitle("Las lunas: single las sigue encadenando puntos; Ward las corta en bloques",
             y=1.05, weight="bold", fontsize=10)
plt.tight_layout(); plt.show()
print("single = distancia mínima entre clústers (encadena formas alargadas, pero")
print("es frágil al ruido); ward = compacidad tipo k-medias. No hay enlace 'mejor':")
print("hay enlace adecuado a la forma que buscas.")
```

**Salida**

```text
single = distancia mínima entre clústers (encadena formas alargadas, pero
es frágil al ruido); ward = compacidad tipo k-medias. No hay enlace 'mejor':
hay enlace adecuado a la forma que buscas.
```

![Enlace single vs Ward sobre las dos lunas](../../../assets/figuras/fig_p084.png)

*Figura 15.5 — Las dos lunas con dos enlaces: single (izquierda) sigue cada luna como una cadena de puntos cercanos y separa correctamente azul y rojo; Ward (derecha) corta en bloques compactos y parte la luna superior, asignando su extremo derecho al clúster rojo — la geometría del enlace decide el resultado.*

Este experimento cierra el círculo conceptual de la clase: las dos lunas entrelazadas son no convexas, así que **Ward fracasa por la misma razón que k-medias fracasaría** — ambos optimizan compacidad/varianza y eso presupone formas globulares. **Single las resuelve** porque solo necesita que cada luna sea una cadena de puntos consecutivamente cercanos: sigue la forma, no la compacidad. Pero su talón de Aquiles es exactamente esa virtud: unos pocos puntos de ruido entre las lunas crean un puente y single las fusiona (el efecto *chaining*). La moraleja del profesor es la correcta y generaliza: **no hay enlace "mejor"; hay enlace adecuado a la geometría que buscas** — y si ninguna geometría de enlace encaja, el siguiente movimiento son los métodos por densidad y por mezcla de la Clase 12 (DBSCAN, GMM), que Albon presenta justamente como los algoritmos que no asumen ni el número ni la forma de los clústeres.

:::note[CONCEPTO CLAVE]
Mapa de decisión rápido de la clase: ¿clústeres globulares, $n$ grande, quieres velocidad y un estimador con `predict`? → **k-medias** (o MiniBatchKMeans si $n$ es enorme). ¿$n$ moderado, no sabes $k$, quieres explorar todas las granularidades o tu distancia no es euclídea? → **jerárquico** + dendrograma, eligiendo el enlace según la forma esperada. ¿Formas arbitrarias, ruido, densidades distintas? → espera a la Clase 12.
:::

## Aplicaciones reales

*Casos de producción documentados por Huyen (caps. 4 y 6) y Albon (cap. 19).*

- **Segmentación de clientes**: el ejemplo canónico (y el del supermercado de Albon): agrupar compradores por comportamiento para descubrir segmentos — socios vs. no socios, cazadores de ofertas vs. compradores premium — sin etiquetas previas. Es la aplicación estrella en marketing y producto.
- **Clustering como ingeniería de features para otro modelo**: en producción, los algoritmos clásicos no compiten con las redes neuronales, conviven con ellas: un modelo de k-medias puede usarse para **extraer features que alimentan una red neuronal** — por ejemplo, la distancia de cada cliente a cada centroide como columnas nuevas. El clustering deja de ser el producto final y pasa a ser una pieza del pipeline.
- **Detección de fraude y anomalías**: el fraude es el problema clásico de detección de anomalías, y el clustering figura entre los algoritmos habituales para abordarlo junto a k-NN e isolation forest: las transacciones que quedan lejos de todos los centroides (o en clústeres minúsculos) son candidatas a anómalas.
- **Etiquetado semi-supervisado**: cuando las etiquetas son escasas, una técnica de semi-supervisión consiste en asumir que las muestras con características similares comparten etiqueta, y usar clustering o k-NN para **descubrir qué muestras pertenecen al mismo grupo** y propagar las pocas etiquetas disponibles. El clustering como multiplicador de datos de entrenamiento.
- **Descubrimiento de slices para evaluar modelos**: en la evaluación slice-based de un sistema de ML (¿mi modelo funciona igual de bien en móvil que en escritorio?), los *slice finders* automáticos generan candidatos de subgrupos críticos usando, entre otros, algoritmos de clustering, y luego los podan y priorizan. Aquí el clustering audita a otro modelo.
- **Compresión y cuantización**: k-medias sobre los colores de una imagen con $k=16$ reduce la paleta a 16 centroides — cuantización vectorial; la misma idea comprime embeddings en sistemas de búsqueda a gran escala.

## Errores comunes y malinterpretaciones

*Síntesis con Albon (caps. 11 y 19) y McKinney (cap. 13).*

1. **No escalar las features.** k-medias y Ward operan sobre distancias euclídeas: una feature en miles (salario) aplasta a una en unidades (edad) y el clustering queda dictado por una sola columna. Albon estandariza en *todas* sus recetas de clustering sin excepción.
2. **Recalcular el escalado sobre datos nuevos.** Desplaza los puntos respecto a los centroides y corrompe `predict` silenciosamente (ver §5).
3. **Elegir el k que minimiza la inercia.** La inercia siempre baja con $k$ (llega a 0 en $k=n$); se busca el codo, no el mínimo. Para maximizar directamente, usa la silueta.
4. **Tratar los números de clúster como clases con significado.** Las etiquetas 0, 1, 2… son arbitrarias y cambian entre ejecuciones: en el propio ejemplo de Albon sobre Iris, k-means recupera bien los grupos pero con los números de clase permutados respecto a las especies reales. Nunca compares `labels_` contra una verdad externa con accuracy directa.
5. **Olvidar que los clústeres encontrados no son "la verdad".** k-medias *siempre* devuelve $k$ clústeres, haya o no estructura real en los datos. Particionar ≠ descubrir. La silueta baja en todos los $k$ es la señal de que quizá no hay clústeres que encontrar.
6. **Fiarse del promedio de silueta sin mirar las cuchillas.** Un promedio aceptable puede esconder un clúster entero mal asignado (sección 15.4).
7. **Usar `n_init=1` "porque ya uso k-means++".** Las dos defensas son complementarias: k-means++ reduce la probabilidad del mal arranque, los reinicios reducen sus consecuencias. En producción se quieren ambas.
8. **Aplicar Ward o k-medias a formas no convexas.** Las lunas de 15.4 lo demuestran: ambos cortan en bloques compactos lo que es una cadena. El diagnóstico (siluetas mediocres en todos los $k$, dendrograma sin saltos claros) debe llevarte a single linkage o a la Clase 12, no a forzar el $k$.
9. **Usar clustering teniendo etiquetas disponibles.** Si existe un target, un clasificador supervisado casi siempre será mejor opción; el clustering es para cuando *no* lo hay.

## Conexiones con otros temas

- **Con SGD y los mini-lotes (sección 8.4)**: MiniBatchKMeans traduce la misma idea al clustering (ver §15.4).
- **Con la Clase 12 (GMM y DBSCAN)**: los fallos documentados aquí (formas no convexas, densidades distintas, tamaños desiguales) son la motivación directa de los métodos por mezcla y por densidad. GMM relaja "esférico y duro" a "elíptico y probabilístico"; DBSCAN elimina la necesidad de $k$ y captura cualquier forma densa — Albon presenta DBSCAN y MeanShift exactamente como respuesta a esas limitaciones.
- **Con k-NN**: la asignación de k-medias ("vete con el centroide más cercano") es una regla de vecindad; clustering y k-NN comparten la dependencia crítica de la métrica de distancia y del escalado, y se intercambian en tareas como semi-supervisión y detección de anomalías (Huyen, caps. 4 y 6).
- **Con PCA (reducción de dimensionalidad)**: en alta dimensión las distancias euclídeas se degradan (todas las distancias se parecen); reducir con PCA antes de agrupar mejora tanto la calidad como el coste — y de paso permite visualizar los clústeres.
- **Con el data leakage**: la cadena `StandardScaler → KMeans` dentro de un `Pipeline` es la misma disciplina de siempre (ver §5).
- **Con la evaluación de modelos en producción**: el clustering reaparece como herramienta auxiliar del ciclo de vida ML — generación de features, descubrimiento de slices de evaluación, detección de anomalías — un recordatorio de que "no supervisado" no significa "aislado del sistema".

## Ideas clave para recordar

*Síntesis de la clase con Albon (caps. 11 y 19), McKinney (cap. 13) y Huyen (caps. 4 y 6).*

- k-medias minimiza la **inercia** $J = \sum_j \sum_{x \in C_j} \lVert x - \mu_j \rVert^2$; el óptimo exacto es **NP-duro** y Lloyd es una heurística que converge siempre, pero a un **mínimo local**.
- El paso de actualización usa la **media** porque la media es el punto que minimiza la suma de distancias al cuadrado — de ahí el nombre del algoritmo.
- La inercia decrece monótonamente con $k$: por eso el **codo** busca rendimientos decrecientes y no un mínimo. La **silueta** $s_i = (b_i - a_i)/\max(a_i, b_i)$ sí se maximiza, pero cuesta $O(n^2)$.
- Defensas contra mínimos locales: **k-means++** (siembra proporcional a $D(x)^2$, garantía $O(\log k)$ en expectativa) + **n_init** (mejor inercia de varios arranques).
- Supuestos de k-medias: clústeres **convexos/esféricos**, features **en la misma escala**, grupos de **tamaño similar**. Si fallan: jerárquico con el enlace adecuado, o Clase 12.
- El jerárquico aglomerativo es **determinista** y no exige $k$ (se corta el dendrograma), pero cuesta $O(n^2)$–$O(n^3)$: no escala.
- El **enlace** define la geometría: single encadena formas alargadas (frágil al ruido), complete y Ward producen bloques compactos, Ward es el pariente jerárquico de k-medias.
- El **escalado es stateful**: fit una vez con el train, reutilízalo después (ver §5).
- Para $n$ masivo: **MiniBatchKMeans** (ver §15.4).
- En producción el clustering rara vez es el final del pipeline: alimenta features a otros modelos, propaga etiquetas y descubre slices de evaluación.

## Preguntas de estudio

1. **¿Qué minimiza exactamente k-medias y por qué el centroide óptimo es la media del clúster?** — *Minimiza la inercia (WCSS), $\sum_j \sum_{x \in C_j}\lVert x - \mu_j\rVert^2$. Con asignaciones fijas, derivar respecto a $\mu$ e igualar a cero da $\mu = $ media del clúster: la media es el minimizador de la suma de distancias al cuadrado.*

2. **Si Lloyd converge siempre, ¿por qué decimos que k-medias "puede fallar"?** — *Converge porque cada paso reduce (o mantiene) la inercia y las particiones son finitas, pero converge a un mínimo local que depende de la inicialización; el óptimo global es NP-duro. De ahí k-means++ y n_init.*

3. **¿Por qué no se elige el $k$ que minimiza la inercia?** — *Porque la inercia decrece monótonamente con $k$ y vale 0 en $k=n$. El codo busca el punto de rendimientos decrecientes; la silueta, que sí tiene máximo interior, permite optimizar directamente.*

4. **Escribe la fórmula de la silueta e interpreta $s_i = -0.3$, $s_i = 0$ y $s_i = 0.9$.** — *$s_i = (b_i - a_i)/\max(a_i, b_i)$ con $a_i$ = distancia media intra-clúster y $b_i$ = distancia media al clúster vecino más cercano (Albon, cap. 11). $-0.3$: probablemente mal asignada (más cerca del vecino); $0$: en la frontera; $0.9$: densa y bien separada.*

5. **¿Qué hace k-means++ y qué garantía aporta frente al arranque aleatorio?** — *Elige el primer centroide al azar y los siguientes con probabilidad proporcional a $D(x)^2$ (distancia al centroide ya elegido más cercano), dispersando las semillas; en expectativa la solución es $O(\log k)$-competitiva con el óptimo, garantía que el arranque uniforme no tiene.*

6. **Enumera los tres supuestos de k-medias y qué algoritmo usarías cuando falla cada uno.** — *Clústeres convexos/esféricos (si falla: single linkage, DBSCAN), features en igual escala (si falla: estandarizar antes), tamaños similares (si falla: GMM o métodos por densidad) (Albon, cap. 19).*

7. **¿Por qué el jerárquico aglomerativo no necesita fijar $k$ y por qué aun así no sustituye siempre a k-medias?** — *Construye el árbol completo de fusiones y $k$ se decide a posteriori cortando el dendrograma a una altura; pero cuesta $O(n^2)$ en memoria y hasta $O(n^3)$ en tiempo, así que no escala a los $n$ donde k-medias es trivial.*

8. **En el experimento de las lunas, ¿por qué single acierta donde Ward falla, y cuál es la debilidad de single?** — *Single solo exige cadenas de puntos consecutivamente cercanos, así que sigue formas alargadas no convexas; Ward optimiza varianza/compacidad como k-medias y corta en bloques. La debilidad de single es el chaining: unos pocos puntos de ruido forman un puente y fusionan clústeres distintos.*

9. **¿Qué es una transformación stateful y qué error provoca ignorarla en clustering desplegado?** — *Sus parámetros (media, desviación) se aprenden del train y se reutilizan después; recalcularlos sobre datos nuevos corrompe `predict` silenciosamente (ver §5).*

10. **Cita tres usos del clustering dentro de un sistema de ML en producción que no sean "segmentar y reportar".** — *Extraer features para alimentar otro modelo (p. ej. red neuronal), detectar anomalías/fraude, propagar etiquetas en semi-supervisión y descubrir slices críticos para evaluar un modelo (Huyen, caps. 4 y 6).*
