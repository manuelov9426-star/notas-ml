---
title: "17 · PCA y SVM: los extras del manual"
kicker: "Parte D · Complementos y cierre"
chapterMeta: "4 figuras · 1 ejercicio"
---


Esta sección recoge los "extras" del manual del curso: dos técnicas clásicas que no protagonizaron una clase propia pero que todo ML Engineer debe dominar — **PCA** (reducción de dimensionalidad no supervisada) y **SVM** (clasificación supervisada de margen máximo) — más un bonus, **k-NN**, el clasificador basado en instancias. Lejos de ser piezas de museo, estos algoritmos clásicos siguen siendo caballos de batalla en producción: son baratos, bien entendidos, fáciles de depurar, y suelen ser el punto de partida recomendado antes de saltar a modelos complejos (Huyen, cap. 6).

:::note[CONCEPTO CLAVE]
Lo que une a los tres protagonistas de esta sección es la **geometría**: PCA busca *direcciones* de máxima varianza, la SVM busca el *hiperplano* más alejado de los datos, y k-NN mide *distancias* entre puntos. Y de esa raíz geométrica común sale su requisito común: los tres son sensibles a la escala de las features, así que los tres exigen `StandardScaler` antes (y dentro de un `Pipeline` para que el escalado se ajuste solo con train).
:::

## 17.1 · PCA: comprimir conservando varianza

PCA encuentra las direcciones ortogonales de máxima varianza (los componentes principales: los autovectores de la matriz de covarianza) y proyecta los datos sobre las primeras. Sirve para visualizar en 2D, quitar redundancia entre features correlacionadas y acelerar modelos. Es no supervisado: **ignora $y$**.

**¿Por qué querríamos menos features?** Por la maldición de la dimensionalidad: con cientos o miles de features, el espacio de configuraciones posibles explota y rara vez tenemos observaciones suficientes para cubrir siquiera una fracción de él — los algoritmos se quedan sin densidad de datos para aprender. El objetivo del *feature extraction* es transformar el conjunto original de $m_{\text{original}}$ features en uno nuevo con $m_{\text{nuevo}} < m_{\text{original}}$ que conserve casi toda la capacidad de generar buenas predicciones (Albon, cap. 9). El precio a pagar es la **interpretabilidad**: las features extraídas son combinaciones lineales que al ojo humano parecen números aleatorios; si necesitas explicar el modelo feature a feature, la *selección* de features (quedarte con un subconjunto de las originales) es mejor opción que la *extracción*.

**La matemática, sin miedo.** Con los datos estandarizados (media 0) en una matriz $X$ de $n \times m$ — $n$ instancias y $m$ features —, la matriz de covarianza es

$$\Sigma = \frac{1}{n-1}\, X^\top X$$

PCA resuelve el problema de autovalores $\Sigma\, w_j = \lambda_j\, w_j$: cada autovector $w_j$ es una dirección (un componente principal) y su autovalor $\lambda_j$ es exactamente la **varianza de los datos proyectados sobre esa dirección**. Ordenando los autovalores de mayor a menor, PC1 es la dirección de máxima varianza, PC2 la siguiente dirección ortogonal a PC1 con máxima varianza restante, y así sucesivamente. La fracción de varianza explicada por el componente $j$ — lo que sklearn llama `explained_variance_ratio_` — es

$$\frac{\lambda_j}{\sum_{k=1}^{m} \lambda_k}$$

La intuición clásica de Albon: imagina datos 2D dispersos como un **cigarro** — mucho largo, poca altura. La varianza a lo largo del cigarro es mucho mayor que a lo ancho; si proyectas todo sobre el eje largo (PC1), pierdes solo la poca información del eje corto. Eso, generalizado a $m$ dimensiones, es PCA.

En la práctica, sklearn no diagonaliza la covarianza: usa la **descomposición en valores singulares** (SVD), $X = U S V^\top$, donde las columnas de $V$ son los componentes principales y $\lambda_j = s_j^2/(n-1)$. Es numéricamente más estable y permite trucos como `svd_solver="randomized"`, un algoritmo estocástico que encuentra los primeros componentes en mucho menos tiempo cuando $m$ es grande.

```python
from sklearn.decomposition import PCA
Xc_std = StandardScaler().fit_transform(Xc)          # cáncer de mama: 30 features
pca = PCA().fit(Xc_std)
X2 = PCA(n_components=2).fit_transform(Xc_std)
fig, axes = plt.subplots(1, 2, figsize=(9.6, 3.3))
var_acum = np.cumsum(pca.explained_variance_ratio_)
axes[0].plot(range(1, 31), var_acum, "o-", color=AZUL, ms=3)
axes[0].axhline(0.95, ls="--", color=ROJO, lw=1.2)
k95 = int(np.argmax(var_acum >= .95)) + 1
axes[0].axvline(k95, ls="--", color=VERDE, lw=1.2)
axes[0].set(title="Varianza explicada acumulada", xlabel="número de componentes",
            ylabel="fracción de varianza")
axes[1].scatter(X2[:, 0], X2[:, 1], c=yc, cmap="coolwarm", s=12)
axes[1].set(title="30 features proyectadas a 2 componentes",
            xlabel="PC1", ylabel="PC2")
plt.tight_layout(); plt.show()
print(f"{k95} componentes bastan para retener el 95% de la varianza (de 30 originales)")
```

**Salida**
```text
10 componentes bastan para retener el 95% de la varianza (de 30 originales)
```

![PCA sobre el dataset de cáncer de mama: varianza acumulada y proyección a 2 componentes](../../../assets/figuras/fig_p090.png)
*Figura 17.1 — Izquierda: la curva de varianza explicada acumulada sube rápido y se aplana; la línea roja marca el umbral del 95% y la verde señala que bastan 10 de los 30 componentes para alcanzarlo. Derecha: la proyección de las 30 features sobre PC1–PC2 separa visiblemente las dos clases (benigno/maligno) aunque PCA nunca vio las etiquetas.*

Fíjate en lo que dice el panel derecho: las dos clases (benigno/maligno) se separan visiblemente en el plano PC1–PC2 **sin que PCA haya visto jamás las etiquetas**. La estructura de varianza del dataset ya contiene buena parte de la señal de clase — pero eso es suerte de este dataset, no una garantía: como PCA ignora $y$, nada impide que la dirección que separa las clases sea justamente una de las que descarta.

**¿Cuántos componentes retener?** Tres estrategias complementarias:

1. **Umbral de varianza** (la del código): retener los $k$ componentes que acumulan el 95% (o 99%) de la varianza. sklearn lo automatiza: si pasas a `n_components` un número entre 0 y 1, PCA devuelve el mínimo de componentes que retiene esa fracción de varianza — `PCA(n_components=0.95)`; los valores 0.95 y 0.99 son los más comunes en la práctica.
2. **El codo** de la curva de varianza acumulada: donde la curva se aplana, añadir componentes ya aporta poco.
3. **Como hiperparámetro**: si PCA es un paso previo a un modelo supervisado, mete `n_components` en la malla de `GridSearchCV` y deja que la métrica final decida.

```python
# ADICIONAL: sklearn elige k por ti si le das una fracción de varianza
pca95 = PCA(n_components=0.95, whiten=True).fit(Xc_std)
print("componentes elegidos automáticamente:", pca95.n_components_)   # → 10
```

El argumento `whiten=True` del ejemplo añade el **blanqueado** (*whitening*): además de proyectar, reescala cada componente para que tenga media cero y varianza unitaria. Es útil cuando el modelo posterior asume features de escala comparable (otra SVM, por ejemplo): sin whitening, PC1 llega con varianza ~38 veces mayor que PC10 y volvemos al problema de escalas que el `StandardScaler` original ya había resuelto.

Para desmitificar del todo a PCA, vale la pena calcularlo una vez "a mano" con las herramientas de álgebra lineal de NumPy — `numpy.linalg` trae `eig`/`eigh` para autovalores y autovectores y `svd` para la descomposición en valores singulares, implementadas sobre las mismas bibliotecas industriales (LAPACK/BLAS) que usan MATLAB o R (McKinney, cap. 4):

```python
# ADICIONAL: PCA "a mano" = autovectores de la covarianza (McKinney, cap. 4)
S = np.cov(Xc_std, rowvar=False)              # matriz de covarianza 30×30
autoval, autovec = np.linalg.eigh(S)          # eigh: para matrices simétricas
orden = np.argsort(autoval)[::-1]             # de mayor a menor varianza
autoval = autoval[orden]
print("varianza explicada a mano:   ", (autoval[:2] / autoval.sum()).round(3))
print("varianza explicada (sklearn):", pca.explained_variance_ratio_[:2].round(3))
# → ambas líneas imprimen [0.443 0.19]: son el mismo cálculo
```

:::caution[ERROR TÍPICO]
PCA es sensible a la escala: una feature en pesos colombianos dominaría la varianza solo por sus unidades. Estandariza siempre antes de PCA — y dentro de un flujo supervisado, PCA también se ajusta solo con train (otra pieza más para el `Pipeline`). Regla: divide primero, ajusta solo con train (ver §5).
:::

**La familia de reductores.** PCA es el patriarca, pero el recetario de Albon ofrece variantes para cuando sus supuestos fallan:

| Técnica | Cuándo usarla | Detalle clave |
|---|---|---|
| `PCA` | Datos densos, estructura lineal | `n_components` entre 0 y 1 elige $k$ por varianza; `whiten=True`; `svd_solver="randomized"` para acelerar |
| `KernelPCA` | Datos **no separables linealmente** (círculos concéntricos, lunas) | Aplica el truco del kernel (¡el mismo de 17.2!) para proyectar de forma no lineal; exige fijar `n_components` a mano y afinar `gamma` por prueba y error |
| `LinearDiscriminantAnalysis` (LDA) | Reducción **supervisada** previa a un clasificador | Maximiza la separación entre clases, no la varianza total; usa $y$; máximo $k-1$ componentes con $k$ clases |
| `NMF` | Matrices **no negativas** (textos, imágenes, conteos) | Factoriza $V \approx WH$ con factores no negativos (partes interpretables); no ofrece varianza explicada — $k$ se afina contra el modelo final |
| `TruncatedSVD` | Matrices **dispersas** (TF-IDF, one-hot masivo) | Como PCA pero opera sobre matrices *sparse* sin densificarlas; los signos pueden cambiar entre ajustes — ajusta una sola vez por pipeline |

La diferencia conceptual más examinable es PCA vs. LDA: PCA busca las direcciones de máxima **varianza** ignorando las clases; LDA busca las direcciones de máxima **separación entre clases** usando las etiquetas. Si las clases se separan justo en una dirección de poca varianza, PCA la tira y LDA la conserva.

:::tip[NIVEL EXPERTO]
PCA en producción tiene un costo oculto: es un método "de matriz completa". Para actualizarlo con datos nuevos hay que recalcular la descomposición sobre todo el dataset — no admite actualizaciones incrementales baratas como una red neuronal, que puede dar un paso de gradiente con una sola muestra. Por eso los modelos basados en factorización de matrices son los menos amigables para el *continual learning* (reentrenos muy frecuentes con datos parciales): si tu sistema necesita refrescarse cada hora, ese paso de reducción puede volverse el cuello de botella (Huyen, cap. 9). sklearn ofrece `IncrementalPCA` como paliativo para datasets que no caben en memoria, pero el problema de fondo persiste.
:::

## 17.2 · SVM: el margen máximo y el truco del kernel

De todas las fronteras lineales que separan dos clases, la SVM elige la del **margen máximo**: la que queda más lejos de los puntos más cercanos de cada clase (los **vectores de soporte**, los únicos que definen la frontera). El hiperparámetro $C$ regula la dureza: $C$ grande tolera pocos errores (margen estrecho, más varianza); $C$ pequeño deja pasar algunos (margen ancho, más sesgo).

Primero, el vocabulario: un **hiperplano** es un subespacio de dimensión $m-1$ dentro de un espacio de dimensión $m$ — una recta en 2D, un plano (una "sábana") en 3D, y la generalización abstracta de eso en dimensiones mayores (Albon, cap. 17). La SVM clasifica buscando el hiperplano que maximiza el margen entre clases; en 2D puedes imaginarlo como la **banda recta más ancha posible** que separa los dos grupos de puntos.

**La formulación, para examen.** La frontera es $w^\top x + b = 0$ y las líneas de margen son $w^\top x + b = \pm 1$ (las dos discontinuas del gráfico de abajo). La distancia entre ambas líneas es $2/\lVert w \rVert$, así que maximizar el margen equivale a minimizar $\lVert w \rVert$. Como los datos reales casi nunca son perfectamente separables, se introducen variables de holgura $\xi_i \geq 0$ que miden cuánto viola cada punto su margen (margen *blando* o *soft margin*):

$$\min_{w,\,b,\,\xi}\; \frac{1}{2}\lVert w \rVert^2 + C \sum_{i=1}^{n} \xi_i \qquad \text{sujeto a} \qquad y_i\,(w^\top x_i + b) \geq 1 - \xi_i,\;\; \xi_i \geq 0$$

Aquí se ve exactamente qué hace $C$: es el **precio de cada violación del margen**. Con $C$ pequeño, el clasificador acepta puntos mal clasificados con tal de mantener $\lVert w \rVert$ pequeño (margen ancho: alto sesgo, baja varianza); con $C$ grande, el clasificador "se desvive" por no fallar ningún punto (margen estrecho: bajo sesgo, alta varianza) (Albon, cap. 17). En sklearn el valor por defecto es `C=1.0` y debe tratarse como un hiperparámetro más, afinado con validación cruzada.

```python
from sklearn.svm import SVC
Xs2, ys2 = make_blobs(n_samples=120, centers=2, cluster_std=1.15,
                      random_state=SEMILLA)
svm_lin = SVC(kernel="linear", C=1.0).fit(Xs2, ys2)
svm_rbf = SVC(kernel="rbf", C=1.0, gamma="scale").fit(Xm, ym)   # las lunas
fig, axes = plt.subplots(1, 2, figsize=(9.6, 3.5))
frontera_decision(svm_lin, Xs2, ys2, ax=axes[0], titulo="SVM lineal: margen máximo")
xx = np.linspace(Xs2[:,0].min()-.7, Xs2[:,0].max()+.7, 60)
yy = np.linspace(Xs2[:,1].min()-.7, Xs2[:,1].max()+.7, 60)
XX, YY = np.meshgrid(xx, yy)
Zd = svm_lin.decision_function(np.c_[XX.ravel(), YY.ravel()]).reshape(XX.shape)
axes[0].contour(XX, YY, Zd, levels=[-1, 0, 1], colors="k",
                linestyles=["--", "-", "--"], linewidths=1.1)
axes[0].scatter(*svm_lin.support_vectors_.T, s=110, facecolors="none",
                edgecolors=VERDE, linewidths=1.6, label="vectores de soporte")
axes[0].legend(fontsize=8)
frontera_decision(svm_rbf, Xm, ym, ax=axes[1],
                  titulo=f"SVM con kernel RBF en las lunas · acc={svm_rbf.score(Xm, ym):.2f}")
plt.tight_layout(); plt.show()
print(f"vectores de soporte: {len(svm_lin.support_vectors_)} de {len(Xs2)} puntos")
```

**Salida**
```text
vectores de soporte: 3 de 120 puntos
```

![SVM lineal de margen máximo y SVM con kernel RBF sobre las lunas](../../../assets/figuras/fig_p091.png)
*Figura 17.2 — Izquierda: SVM lineal sobre dos blobs; la recta sólida es la frontera, las dos discontinuas son las líneas de margen y los tres círculos verdes marcan los vectores de soporte que la sostienen. Derecha: con kernel RBF sobre el dataset de "las lunas", la frontera se curva para separar dos clases no separables linealmente (acc=0.94).*

:::note[CONCEPTO CLAVE]
La salida no es anecdótica: solo **3 de 120 puntos** sostienen la frontera. La SVM debe su nombre a que el hiperplano está "cargado" por un puñado de observaciones — los vectores de soporte. Si eliminas del dataset cualquier punto que **no** sea vector de soporte, el modelo no cambia en absoluto; si eliminas un vector de soporte, el hiperplano deja de ser el de margen máximo (Albon, cap. 17). Esa esparsidad es la elegancia del método: tras entrenar, sklearn expone los puntos (`support_vectors_`), sus índices en el dataset (`support_`) y cuántos hay por clase (`n_support_`).
:::

:::tip[NIVEL EXPERTO]
El truco del kernel: el problema de la SVM solo necesita productos punto entre instancias, así que se puede reemplazar $x \cdot x'$ por una función $k(x, x')$ que equivale a un producto punto en un espacio de dimensión altísima — sin construirlo jamás. El kernel RBF, $k(x,x') = \exp(-\gamma \lVert x - x' \rVert^2)$, induce un espacio de dimensión infinita: por eso una frontera curvísima sale de un modelo "lineal". $\gamma$ controla el alcance de cada punto ($\gamma$ alto = fronteras muy locales = riesgo de sobreajuste). SVM exige escalado y se afina con `GridSearchCV` sobre $C$ y $\gamma$.
:::

Merece la pena desplegar el truco del kernel con calma, porque es una de las ideas más bellas del ML clásico. La función de decisión de una SVM con kernel puede escribirse como

$$f(x) = b + \sum_{i \in S} \lambda_i \, K(x_i, x)$$

donde $S$ es el conjunto de vectores de soporte, los $\lambda_i$ son los parámetros aprendidos (en la literatura SVM se escriben $\alpha_i$; aquí reservamos $\alpha$ para la fuerza de regularización) y $K$ es la función kernel que mide la **similitud** entre dos instancias. Cambiando $K$ cambias la geometría de la frontera sin tocar el algoritmo:

- **Kernel lineal**: $K(x, x') = \sum_{j=1}^{m} x_j x'_j = x^\top x'$ — reproduce la SVM lineal de arriba.
- **Kernel polinómico**: $K(x, x') = (1 + x^\top x')^d$, con el grado $d$ (`degree` en sklearn) — fronteras polinómicas.
- **Kernel RBF (gaussiano)**: $K(x, x') = e^{-\gamma \lVert x - x' \rVert^2}$, con $\gamma > 0$ — el más usado en la práctica.

**Un ejemplo concreto de por qué funciona.** Toma dos puntos en 2D y el mapeo explícito $\phi(x) = (x_1^2, \sqrt{2}\,x_1 x_2, x_2^2)$ hacia 3D. Calcula el producto punto en el espacio grande:

$$\phi(x)^\top \phi(x') = x_1^2 x_1'^2 + 2\,x_1 x_2 x_1' x_2' + x_2^2 x_2'^2 = (x^\top x')^2$$

Es decir: el producto punto en 3D se calcula **sin salir de 2D**, elevando al cuadrado un escalar. Eso es el truco del kernel: el kernel polinómico de grado 2 "visita" un espacio de más dimensiones pagando solo el costo de una operación en el espacio original. El RBF lleva la idea al límite: su expansión de Taylor equivale a un mapeo con infinitos términos polinómicos — un espacio de dimensión infinita que jamás se construye.

El caso de libro para ver el truco en acción es el **problema XOR**: puntos cuya clase es 0 en dos cuadrantes opuestos y 1 en los otros dos. No existe ninguna recta que los separe; una SVM con kernel lineal fracasa estrepitosamente, y la misma SVM cambiando solo `kernel="rbf"` los separa limpiamente. Esa es exactamente la situación de "las lunas" en nuestro código.

**¿Y las probabilidades?** A diferencia de la regresión logística, la SVM no produce probabilidades de forma natural: su salida es una distancia con signo al hiperplano (`decision_function`), no un número entre 0 y 1. sklearn puede calibrarlas con `probability=True`, que tras entrenar la SVM ajusta por validación cruzada una regresión logística sobre sus salidas — el llamado **escalado de Platt**:

$$P(y = 1 \mid x) = \frac{1}{1 + e^{A\, f(x) + B}}$$

con $A$ y $B$ aprendidos. Dos letras pequeñas que debes conocer: (1) entrenar ese segundo modelo con validación cruzada **encarece notablemente el entrenamiento**, y (2) como las probabilidades salen de un modelo distinto al que clasifica, pueden **contradecir la predicción**: una observación puede predecirse como clase 1 con probabilidad estimada de clase 1 menor que 0.5. (La calibración general de probabilidades, en §9.3.)

**Clases desbalanceadas.** Si una clase es minoritaria, la SVM tenderá a sacrificarla (fallar pocos puntos de la mayoritaria pesa más en $\sum \xi_i$). La solución estándar es ponderar $C$ por clase, $C_j = C \cdot w_j$ con pesos inversamente proporcionales a la frecuencia, $w_j = \frac{n}{k\, n_j}$ ($n$ observaciones totales, $k$ clases, $n_j$ observaciones de la clase $j$): así fallar un punto de la clase rara cuesta más y la frontera deja de arrollarla. En sklearn basta `class_weight="balanced"`.

```python
# ADICIONAL: probabilidades calibradas, soporte por clase y desbalance
svm_p = SVC(kernel="rbf", probability=True, random_state=SEMILLA).fit(Xm, ym)
print("probas de las 3 primeras lunas:", svm_p.predict_proba(Xm[:3]).round(2))
print("vectores de soporte por clase: ", svm_lin.n_support_)
svm_bal = SVC(kernel="rbf", class_weight="balanced").fit(Xm, ym)  # pondera C_j
```

### Qué significa cada componente: los loadings

> Este sub-bloque es un complemento de PCA (17.1); las notas originales lo sitúan aquí, junto a la SVM, y respetamos ese orden.

```python
pca2 = PCA(n_components=2).fit(Xc_std)
cargas = pd.DataFrame(pca2.components_.T, index=nombres,
                      columns=["PC1", "PC2"])
print("features que más pesan en PC1:")
print(cargas.PC1.abs().nlargest(5).round(3).to_string())
print(f"\nvarianza explicada: PC1 {pca2.explained_variance_ratio_[0]:.1%}, "
      f"PC2 {pca2.explained_variance_ratio_[1]:.1%}")
```

**Salida**
```text
features que más pesan en PC1:
mean concave points     0.261
mean concavity          0.258
worst concave points    0.251
mean compactness        0.239
worst perimeter         0.237

varianza explicada: PC1 44.3%, PC2 19.0%
```

:::tip[NIVEL EXPERTO]
Los loadings (`components_`) dicen qué combinación de features es cada PC: aquí PC1 carga sobre los tamaños del tumor — es un "eje de tamaño general". Dos advertencias de practicante: PCA solo captura estructura lineal (para variedades curvas: t-SNE/UMAP, solo para visualizar), y los signos de los componentes son arbitrarios (PC1 y $-$PC1 son la misma dirección). El problema del signo no es teórico: en `TruncatedSVD`, por el generador aleatorio que usa, los signos pueden **cambiar entre ajustes sucesivos** — la receta es ajustar (`fit`) una sola vez por pipeline y reutilizar `transform` cuantas veces haga falta (Albon, cap. 9).
:::

Conviene entender qué estás mirando: cada fila de `components_` es un autovector $w_j$ — un vector unitario de 30 coeficientes, uno por feature original. La proyección de una observación sobre PC1 es literalmente $z_1 = w_1^\top x$: una suma ponderada de las 30 features donde los loadings son los pesos. Por eso leer los loadings de mayor valor absoluto te dice "de qué habla" cada componente. Este dataset es un caso afortunado donde PC1 admite una lectura clínica ("tamaño/irregularidad del tumor"); en general las features extraídas por PCA **no** son interpretables para humanos, y si la interpretabilidad es un requisito del proyecto, la alternativa correcta es la selección de features, que conserva las columnas originales con su significado.

### C y gamma: los dos diales de la SVM, en imágenes

```python
fig, axes = plt.subplots(1, 3, figsize=(9.8, 2.9))
for ax, (C_, g_) in zip(axes, [(0.1, .5), (10, .5), (10, 8)]):
    s = SVC(kernel="rbf", C=C_, gamma=g_).fit(Xm, ym)
    frontera_decision(s, Xm, ym, ax=ax,
                      titulo=f"C={C_}, gamma={g_} · sv={len(s.support_vectors_)}")
plt.tight_layout(); plt.show()
print("C chico = margen blando (más sesgo) | gamma alto = islas alrededor de")
print("cada punto (más varianza). Se afinan JUNTOS con la malla de 5.3.")
```

**Salida**
```text
C chico = margen blando (más sesgo) | gamma alto = islas alrededor de
cada punto (más varianza). Se afinan JUNTOS con la malla de 5.3.
```

![Efecto de C y gamma sobre la frontera RBF en las lunas](../../../assets/figuras/fig_p092.png)
*Figura 17.3 — Tres SVM RBF sobre las lunas variando C y gamma. Con C=0.1, gamma=0.5 la frontera es suave (margen blando, 194 vectores de soporte); subir a C=10 la afina y baja a 78 vectores; con gamma=8 la frontera se fragmenta en "islas" alrededor de los puntos (sobreajuste, 145 vectores). Mira cómo el contador sv= crece cuando la frontera se vuelve caprichosa.*

Los dos diales mueven el mismo trade-off sesgo–varianza por caminos distintos:

- **$C$ es el precio del error** (viene de la formulación del margen blando): chico = tolerante = fronteras suaves; grande = intransigente = fronteras retorcidas que persiguen cada punto.
- **$\gamma$ es el alcance de cada punto** en el kernel RBF: como $K(x,x') = e^{-\gamma\lVert x-x'\rVert^2}$, $\gamma$ actúa como el inverso de un radio de influencia. Con $\gamma$ chico cada vector de soporte influye lejos (fronteras anchas y suaves); con $\gamma$ alto su influencia muere a milímetros y la frontera se fragmenta en "islas" alrededor de los puntos — sobreajuste de manual. Fíjate también en el contador `sv=` de los títulos: a más sobreajuste, más vectores de soporte necesita el modelo para sostener una frontera tan caprichosa.

Ninguno de los dos tiene un valor "correcto" a priori: una vez eliges kernel, sus hiperparámetros ($\gamma$, o `degree` $d$ en el polinómico) y $C$ deben tratarse todos como hiperparámetros y buscarse **conjuntamente** con técnicas de selección de modelos, entrenando una vez por combinación y quedándote con la que mejor rinde en validación (Albon, cap. 17) — exactamente la malla de `GridSearchCV` de la sección 5.3, típicamente en escala logarítmica (`C` y `gamma` en `[0.01, 0.1, 1, 10, 100]`).

:::note[PRACTÍCALO]
Monta el `Pipeline(StandardScaler() → SVC(kernel="rbf"))` sobre el dataset del cáncer y lanza un `GridSearchCV` con `svc__C` y `svc__gamma` en escala logarítmica de $10^{-2}$ a $10^{2}$. Pinta el mapa de calor de la accuracy media de CV sobre la malla: verás una "cresta" diagonal donde C y gamma se compensan mutuamente — la prueba visual de por qué se afinan JUNTOS y no uno tras otro. Repite añadiendo `pca__n_components` ∈ {5, 10, 30} con un PCA intermedio y comprueba si comprimir a 10 componentes (el 95% de la varianza de 17.1) cambia el resultado.
:::

## 17.3 · Bonus del manual: k-NN, el modelo que no entrena

k vecinos más cercanos no aprende parámetros: memoriza el dataset y, para predecir, vota entre los $k$ puntos más cercanos. Todo el costo se paga en predicción (buscar vecinos), lo contrario de los demás modelos del curso. Es el ejemplo puro de método basado en instancias — y de cómo $k$ controla el trade-off sesgo–varianza:

```python
fig, axes = plt.subplots(1, 3, figsize=(9.8, 2.9))
for ax, k in zip(axes, [1, 15, 80]):
    knn_ = KNeighborsClassifier(n_neighbors=k).fit(Xm, ym)
    frontera_decision(knn_, Xm, ym, ax=ax,
                      titulo=f"k={k} · acc train={knn_.score(Xm, ym):.2f}")
plt.tight_layout(); plt.show()
print("k=1: memoriza cada punto (varianza pura, acc train 1.0);")
print("k=80: casi vota la clase mayoritaria global (sesgo). k se elige con CV.")
```

**Salida**
```text
k=1: memoriza cada punto (varianza pura, acc train 1.0);
k=80: casi vota la clase mayoritaria global (sesgo). k se elige con CV.
```

![Efecto de k sobre la frontera de decisión de k-NN en las lunas](../../../assets/figuras/fig_p093.png)
*Figura 17.4 — Tres clasificadores k-NN sobre las lunas variando k. Con k=1 la frontera es dentada y memoriza cada punto (acc train=1.00, varianza pura); con k=15 se suaviza (0.95); con k=80 casi tiende a la clase mayoritaria global (0.92, sesgo). El barrido visualiza el trade-off sesgo–varianza que controla k.*

**La formalización del voto** es directa: dada una observación $x_u$ de clase desconocida, el algoritmo identifica sus $k$ observaciones más cercanas (su *vecindario* $\nu$) según una métrica de distancia, y estima la probabilidad de cada clase $j$ como la fracción de vecinos de esa clase (Albon, cap. 15):

$$\hat{P}(y = j \mid x_u) = \frac{1}{k} \sum_{i \in \nu} I(y_i = j)$$

donde $I$ es la función indicadora (1 si es cierto, 0 si no). La clase con mayor probabilidad gana — y `predict_proba` te muestra esas fracciones de voto directamente. Es la versión más honesta posible de una "probabilidad": literalmente contar votos.

**¿Cercanos según qué?** La métrica por defecto es Minkowski,

$$d(x, y) = \left( \sum_{j=1}^{m} |x_j - y_j|^p \right)^{1/p}$$

que con $p=2$ es la distancia euclidiana (el valor por defecto en sklearn) y con $p=1$ la distancia Manhattan — aquí $p$ es el orden de Minkowski, no un conteo de features. El parámetro `metric` permite cambiarla. Dos refinamientos prácticos del clasificador:

- `weights="distance"`: en vez de un voto por vecino, pondera los votos por el inverso de la distancia — los vecinos más parecidos opinan más fuerte, lo que suele tener sentido.
- `n_jobs=-1`: como cada predicción exige calcular la distancia del punto nuevo a **todos** los puntos del dataset, usar todos los núcleos del procesador es muy recomendable.

Este último punto es la otra cara del "modelo que no entrena": en producción, lo que importa es la **latencia de inferencia**, y k-NN paga ahí justo donde más duele. Para datasets grandes existen estructuras (KD-trees, ball trees — el parámetro `algorithm`, que sklearn autoselecciona) y métodos aproximados, pero la asimetría fundamental no desaparece: entrenar gratis, predecir caro.

**¿Y cómo se elige $k$?** Con la maquinaria de siempre: `GridSearchCV` sobre un pipeline que incluya el escalado. La disyuntiva sesgo–varianza es aquí más explícita que en ningún otro modelo: con $k = n$ (todo el dataset vota) tienes sesgo máximo y varianza mínima — siempre predice la clase mayoritaria; con $k = 1$, sesgo mínimo y varianza máxima — la frontera persigue cada punto individual. El mejor modelo está en el equilibrio, y se encuentra probando:

```python
# ADICIONAL: elegir k con validación cruzada, escalado DENTRO del pipeline
from sklearn.pipeline import Pipeline
from sklearn.model_selection import GridSearchCV
pipe = Pipeline([("escala", StandardScaler()),
                 ("knn", KNeighborsClassifier())])
malla = {"knn__n_neighbors": [1, 3, 5, 7, 11, 15, 25, 41, 61, 81]}
busqueda = GridSearchCV(pipe, malla, cv=5).fit(Xm, ym)
print("mejor k:", busqueda.best_params_["knn__n_neighbors"])
```

Una variante menos conocida: `RadiusNeighborsClassifier` vota entre **todos los puntos dentro de un radio fijo** $r$ en vez de entre los $k$ más cercanos. El radio se afina como cualquier hiperparámetro, y su parámetro `outlier_label` (la etiqueta que asigna a observaciones sin ningún vecino dentro del radio) lo convierte de regalo en un detector de outliers.

:::caution[ERROR TÍPICO]
k-NN es el modelo MÁS sensible al escalado: una feature en miles aplasta a una en unidades dentro de la distancia euclidiana — siempre con `StandardScaler` en el pipeline, ajustado solo con train (ver §5). Y sufre la maldición de la dimensionalidad: con muchas features todos los puntos quedan casi equidistantes y "el vecino más cercano" deja de significar algo (mismo mal que DBSCAN en 16.2; PCA antes ayuda).
:::

:::tip[NIVEL EXPERTO]
Dos apuntes de sistema sobre k-NN que no salen en los manuales de algoritmos. Primero: es uno de los modelos recomendados para la **fase inicial** de un proyecto de ML real — junto a la regresión logística y los árboles con boosting — porque su transparencia permite validar el planteamiento del problema y los datos, y porque es fácil de implementar y desplegar para montar rápido el esqueleto completo del sistema antes de invertir en modelos complejos (Huyen, cap. 6). Segundo, una curiosidad de ensambles: el *bagging* (entrenar muchos modelos sobre remuestreos bootstrap y promediar) mejora a los métodos **inestables** como árboles o redes, pero puede degradar ligeramente a los **estables** como k-NN — remuestrear apenas cambia quiénes son tus vecinos, así que el ensamble añade ruido sin añadir diversidad.
:::

## Aplicaciones reales

*(Fuentes de esta lista: Albon, caps. 9 y 15; Huyen, caps. 6 y 9.)*

- **Acelerar y desinflar pipelines.** El caso canónico de PCA: el dataset de dígitos manuscritos de sklearn pasa de 64 features a 54 reteniendo el 99% de la varianza — y a ~10 si aceptas menos — con el consiguiente ahorro en entrenamiento de cualquier modelo posterior. En tablas anchas con cientos de features correlacionadas (sensores, genómica, telemetría), PCA es el descongestionador estándar.
- **Sistemas de recomendación.** La factorización de matrices (prima hermana de PCA/SVD, como NMF y TruncatedSVD) es la base del *collaborative filtering*: descomponer la matriz usuario-ítem en factores latentes. Su talón de Aquiles en producción es la actualización: hay que reconstruir la matriz completa con todo el dataset antes de re-factorizar, lo que la hace cara de refrescar frecuentemente frente a una red neuronal que aprende con cada muestra nueva.
- **Clasificación con pocas muestras y muchas dimensiones.** Las SVM brillan históricamente en texto (bolsas de palabras de decenas de miles de dimensiones), bioinformática y reconocimiento de imágenes pre-deep-learning: el margen máximo regulariza bien cuando $m \gg n$. Antes de invertir en recolectar más datos, las **curvas de aprendizaje** te dicen si ese modelo aún mejoraría con más datos o ya se saturó (ver §4).
- **Baselines y prototipos.** k-NN, regresión logística y boosting de árboles son la recomendación explícita para la fase 2 de un proyecto ("los modelos de ML más simples"): validan el planteamiento, son desplegables en días y dejan montada la infraestructura de extremo a extremo sobre la que luego se prueban modelos complejos.
- **Detección de outliers gratis.** `RadiusNeighborsClassifier` con `outlier_label` marca las observaciones que no tienen ningún vecino en su radio — un detector de anomalías de una línea.

## Errores comunes y malinterpretaciones

- **Aplicar PCA sin estandarizar.** La feature de mayor escala secuestra PC1 por puras unidades. Estandarizar primero, siempre.
- **Ajustar el escalador o el PCA con todo el dataset antes de dividir.** Regla: divide primero, ajusta solo con train (ver §5).
- **Confundir extracción con selección de features.** PCA crea features nuevas (combinaciones ininterpretables); la selección conserva un subconjunto de las originales con su significado. Si te piden explicar el modelo ante negocio o un regulador, PCA juega en contra (Albon, cap. 9).
- **Creer que PCA "ve" las clases.** Es no supervisado: maximiza varianza, no separación. Si necesitas separación entre clases con etiquetas disponibles, eso es LDA.
- **Interpretar el signo de un loading como dirección absoluta.** PC1 y $-$PC1 son la misma recta; compara loadings entre sí, no contra cero "positivo".
- **Pensar que la SVM da probabilidades nativas.** `predict_proba` exige `probability=True` (Platt) y puede contradecir a `predict` (ver §17.2).
- **Afinar C sin gamma (o al revés).** Se compensan mutuamente: hay valles diagonales de buen rendimiento en el plano (C, γ). Siempre malla conjunta.
- **Olvidar `class_weight` con clases desbalanceadas.** La SVM sacrificará alegremente a la clase minoritaria si todos los errores cuestan lo mismo; `class_weight="balanced"` repondera $C_j$ por frecuencia inversa.
- **Tratar a k-NN como "barato" porque no entrena.** El costo se difiere a la predicción, que es donde la latencia importa en producción. Con datasets grandes, cada predicción escanea (o indexa) todo el histórico.
- **Usar k par en problemas binarios.** Posibilita empates en el voto; con k impar te los ahorras.

## Conexiones con otros temas

- **Pipeline y GridSearchCV (5.x)**: las tres técnicas de esta sección son los clientes perfectos del `Pipeline` — escalado y reducción se ajustan solo con train, y `n_components`, `C`, `gamma` y `k` entran todos en la malla de 5.3.
- **Data leakage**: regla — divide primero, ajusta solo con train (ver §5).
- **Sesgo–varianza**: esta sección lo materializa tres veces — C en la SVM, γ en el RBF, k en k-NN. Mismo trade-off, tres diales distintos.
- **Regresión logística (9.x)**: la calibración de Platt de la SVM ES una regresión logística sobre las salidas de la SVM — los temas se abrazan.
- **Clustering y DBSCAN (16.2)**: la maldición de la dimensionalidad que rompe a k-NN es la misma que rompe a DBSCAN; PCA es el tratamiento preventivo en ambos casos.
- **El truco del kernel reaparece**: KernelPCA aplica a la reducción de dimensionalidad exactamente el mismo truco que la SVM aplica a la clasificación — entender uno es entender el otro.
- **Redes neuronales (11.x)**: el perceptrón encontraba *un* hiperplano separador cualquiera; la SVM encuentra *el* de margen máximo. Y donde el perceptrón fallaba (XOR, datos no separables), el kernel RBF resuelve sin capas ocultas.
- **t-SNE/UMAP**: los sucesores no lineales de PCA para visualización — solo para visualizar, no como features de un modelo.

## Ideas clave para recordar

- PCA = autovectores de la matriz de covarianza, ordenados por autovalor (= varianza explicada); en la práctica se calcula vía SVD. Es **no supervisado**: ignora $y$.
- `PCA(n_components=0.95)` elige solo el número de componentes que retiene el 95% de la varianza; 0.95 y 0.99 son los umbrales típicos. En el cáncer de mama: 10 de 30 componentes.
- Los loadings (`components_`) dicen qué combinación de features es cada PC; sus signos son arbitrarios y las features extraídas, en general, no son interpretables.
- La SVM maximiza el margen $2/\lVert w \rVert$; solo los vectores de soporte definen la frontera (3 de 120 en nuestro ejemplo). C es el precio de cada violación del margen: chico = sesgo, grande = varianza.
- El truco del kernel sustituye $x^\top x'$ por $K(x, x')$ y obtiene fronteras no lineales sin construir el espacio de alta dimensión; el RBF $e^{-\gamma\lVert x-x'\rVert^2}$ induce dimensión infinita y γ es el inverso del radio de influencia de cada punto.
- C y γ se afinan **juntos** con GridSearchCV en escala logarítmica; las probabilidades de la SVM requieren `probability=True` (Platt) y las clases desbalanceadas, `class_weight="balanced"`.
- k-NN no aprende parámetros: vota entre los $k$ vecinos según una distancia (Minkowski; $p=2$ euclidiana). $k=1$ varianza pura, $k=n$ sesgo puro; k se elige con CV.
- Los tres métodos exigen `StandardScaler` — ajustado solo con train, dentro del `Pipeline` (ver §5).
- k-NN invierte la economía del ML: entrenar gratis, predecir caro. Y la maldición de la dimensionalidad lo deja ciego: con muchas features, PCA antes.

## Preguntas de estudio

1. **¿Qué son exactamente los componentes principales y qué relación tienen con la matriz de covarianza?** — *Son los autovectores de la matriz de covarianza de los datos (estandarizados), ordenados por autovalor decreciente; cada autovalor es la varianza de los datos proyectados sobre su autovector, y la fracción de varianza explicada es $\lambda_j / \sum_k \lambda_k$.*

2. **¿Por qué hay que estandarizar antes de PCA y qué error adicional comete quien estandariza con todo el dataset?** — *Sin estandarizar, la feature de mayor escala domina la varianza por puras unidades; y ajustar el escalado o PCA con todo el dataset es data leakage — se ajusta solo con train (ver §5).*

3. **Te piden retener "suficiente" información con PCA. ¿Cómo eliges cuántos componentes?** — *Con un umbral de varianza acumulada (95% o 99%): o leyendo la curva acumulada, o directamente con `PCA(n_components=0.95)`, que devuelve el mínimo k que alcanza esa fracción (Albon, cap. 9). Alternativa: tratar k como hiperparámetro del pipeline supervisado.*

4. **¿Qué diferencia conceptual hay entre PCA y LDA como reductores de dimensionalidad?** — *PCA es no supervisado y maximiza la varianza total; LDA es supervisado y maximiza la separación entre clases usando las etiquetas (con k clases produce como máximo k−1 componentes).*

5. **Define vector de soporte y explica qué pasa si eliminas del dataset (a) un punto normal, (b) un vector de soporte.** — *Son los puntos más cercanos a la frontera, los únicos que la determinan (los únicos con $\lambda_i \neq 0$). (a) Nada: el modelo no cambia. (b) El hiperplano resultante deja de ser el de margen máximo.*

6. **Explica el truco del kernel y por qué el RBF puede producir fronteras curvas desde un modelo "lineal".** — *La SVM solo necesita productos punto entre instancias; se reemplaza $x^\top x'$ por $K(x,x')$, que equivale a un producto punto en un espacio de dimensión mayor sin construirlo (p. ej. $(x^\top x')^2$ equivale al mapeo $(x_1^2, \sqrt{2}x_1x_2, x_2^2)$). El RBF induce un espacio de dimensión infinita: la frontera es lineal allí, pero curvísima vista en el espacio original.*

7. **¿Qué efectos tienen C y γ sobre el trade-off sesgo–varianza, y por qué se afinan juntos?** — *C chico = margen blando, fronteras suaves (sesgo); C grande = penaliza errores, fronteras retorcidas (varianza). γ chico = influencia de largo alcance (sesgo); γ alto = islas locales (varianza). Se compensan entre sí, así que solo una búsqueda conjunta en malla encuentra el equilibrio real.*

8. **¿Por qué `predict_proba` de una SVM puede contradecir a `predict`?** — *Porque las probabilidades salen del escalado de Platt, un segundo modelo entrenado sobre las salidas de la SVM (ver §17.2).*

9. **k-NN "no entrena". ¿Dónde paga su costo y qué implicación tiene en producción?** — *Memoriza el dataset y paga todo en predicción: cada inferencia calcula distancias contra todos los puntos (de ahí `n_jobs=-1` y los índices KD-tree/ball-tree). En producción eso es latencia de inferencia, justo la métrica crítica.*

10. **¿Qué le hace la maldición de la dimensionalidad a k-NN y qué mitigación ofrece esta misma sección?** — *Con muchas features todas las distancias se vuelven casi iguales y "el vecino más cercano" pierde significado (igual que DBSCAN en 16.2). Mitigación: reducir dimensionalidad con PCA antes de medir distancias.*
