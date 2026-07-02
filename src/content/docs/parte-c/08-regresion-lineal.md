---
title: "8 · Regresión lineal: ecuación normal y descenso de gradiente (Clase 2)"
kicker: "Parte C · Los algoritmos del curso"
chapterMeta: "Clase 2 del curso · 3 figuras · 2 ejercicios"
---


El modelo más simple y el laboratorio donde el curso introduce las dos formas de aprender parámetros: la solución cerrada y la solución iterativa. La hipótesis es una combinación lineal de las features (con $x_0 = 1$ para el intercepto $\theta_0$):

$$\hat{y} = h_\theta(x) = \theta_0 x_0 + \theta_1 x_1 + \cdots + \theta_m x_m = \theta^{\mathsf{T}} x$$

y se aprende minimizando el error cuadrático medio entre predicción y realidad:

$$J(\theta) = \frac{1}{n} \sum_{i=1}^{n} \left( h_\theta(x^{[i]}) - y^{[i]} \right)^2$$

Antes de entrar en los dos caminos, vale la pena subrayar por qué este modelo "humilde" abre la parte de algoritmos del curso. Primero, porque es el vehículo perfecto para entender *cómo se aprende*: la función de costo $J(\theta)$ es un paraboloide convexo con un único mínimo global, así que cualquier método razonable lo encuentra y podemos comparar métodos sin que el paisaje de optimización nos confunda. Segundo, porque su gran ventaja práctica es la **interpretabilidad**: cada coeficiente $\theta_j$ es, literalmente, el efecto sobre el target de aumentar la feature $x_j$ en una unidad manteniendo el resto constante (Albon, cap. 13). Albon lo ilustra con el dataset de viviendas de Boston: si el coeficiente de "crímenes per cápita" es $-0.35$ y el target está en miles de dólares, cada crimen adicional per cápita reduce el precio estimado de la casa en unos \$350 — una frase que puedes decirle a un gerente sin mencionar la palabra "modelo". Y tercero, porque en la industria el modelo lineal es el *baseline* por excelencia — el principio «empieza por el modelo más simple», que desarrollamos en 8.2.

:::note[CONCEPTO CLAVE]
La regresión lineal es "lineal **en los parámetros** $\theta$", no necesariamente en las features: por eso admite $x^2$, $\log(x)$ o productos $x_1 x_2$ sin dejar de ser el mismo algoritmo. Y su moneda de cambio es la interpretabilidad: un coeficiente = el cambio esperado del target por unidad de feature. Esa transparencia es la razón de que siga siendo el modelo de referencia en banca, salud y econometría, donde hay que *explicar* cada predicción.
:::

## 8.1 · Camino 1: la ecuación normal (solución cerrada)

Derivando $J(\theta)$ respecto a $\theta$ e igualando a cero se obtiene la fórmula normal — un solo cálculo, sin iterar y sin tasa de aprendizaje:

$$\theta^{*} = (X^{\mathsf{T}} X)^{-1} X^{\mathsf{T}} y$$

```python
n = 80
x = np.random.uniform(0, 10, n)
y = 3.0 + 1.8 * x + np.random.randn(n) * 2.2        # verdad: θ0=3, θ1=1.8
Xb = np.c_[np.ones(n), x]                            # añadir columna de 1s
theta = np.linalg.inv(Xb.T @ Xb) @ Xb.T @ y          # ecuación normal
print("θ por ecuación normal :", theta.round(3))

from sklearn.linear_model import LinearRegression
sk = LinearRegression().fit(x[:, None], y)
print("θ según sklearn       :", [round(sk.intercept_, 3), round(sk.coef_[0], 3)])
```

**Salida**

```text
θ por ecuación normal : [2.871 1.739]
θ según sklearn       : [np.float64(2.871), np.float64(1.739)]
```

Observa tres cosas en el experimento. Primera: el estimador no recupera la verdad exacta ($\theta_0 = 3$, $\theta_1 = 1.8$) sino una aproximación ($2.871$, $1.739$) — con $n = 80$ puntos y ruido de desviación $2.2$, esa discrepancia es puro azar muestral, y se encogería al crecer $n$. Segunda: `LinearRegression` de sklearn produce *exactamente* los mismos números, porque por debajo resuelve el mismo problema de mínimos cuadrados (lo hace vía la descomposición SVD de `scipy.linalg.lstsq`, no invirtiendo la matriz — enseguida veremos por qué eso importa). En sklearn los parámetros aprendidos quedan en `model.intercept_` ($\theta_0$) y `model.coef_` (el resto de los $\theta_j$), la convención de nombres que usa toda la librería (Albon, cap. 13). Tercera: la línea `np.c_[np.ones(n), x]` — la columna de unos — es la que convierte el intercepto en "un peso más"; el ejercicio de la sección 8.5 explora qué pasaría sin ella.

:::note[DE LAS DIAPOSITIVAS]
¿Por qué no usar siempre la fórmula normal? La diapositiva lo dice directo: «cuando n es grande o m es grande, es inviable usar la fórmula normal» — invertir $X^{\mathsf{T}}X$ cuesta del orden de $m^3$ y exige la matriz completa en memoria; además falla si $X^{\mathsf{T}}X$ no es invertible (features colineales). La idea alternativa: «crear una solución iterativa, mejorando incrementalmente: comience con parámetros aleatorios, identifique mediante el gradiente en qué dirección disminuiría el error, y dé un paso en esa dirección».
:::

### Apunte numérico: nunca inviertas la matriz (en serio)

La línea `np.linalg.inv(Xb.T @ Xb) @ Xb.T @ y` es pedagógicamente perfecta y numéricamente cuestionable. Calcular la inversa explícita es más caro y menos estable que resolver el sistema lineal $X^{\mathsf{T}}X\,\theta = X^{\mathsf{T}}y$ directamente:

```python
# Código adicional: tres formas de resolver mínimos cuadrados, de peor a mejor
theta_inv   = np.linalg.inv(Xb.T @ Xb) @ Xb.T @ y    # didáctica, inestable si hay colinealidad
theta_solve = np.linalg.solve(Xb.T @ Xb, Xb.T @ y)   # mejor: resuelve el sistema sin invertir
theta_lstsq = np.linalg.lstsq(Xb, y, rcond=None)[0]  # la buena: SVD sobre X, lo que usa sklearn
print(np.allclose(theta_inv, theta_lstsq))            # -> True (aquí; con colinealidad, ya no)
```

La razón profunda es el **número de condición** $\kappa$: mide cuánto se amplifican los errores de redondeo al resolver un sistema. Al formar $X^{\mathsf{T}}X$ el número de condición se *eleva al cuadrado* — $\kappa(X^{\mathsf{T}}X) = \kappa(X)^2$ —, de modo que features casi colineales o con escalas muy dispares (edad 20–40 junto a salario 10 000–150 000) pueden convertir un problema manejable en uno donde se pierde la mitad de los dígitos de precisión. Resolver por SVD o QR sobre la $X$ original evita ese cuadrado. Este mismo diagnóstico aparece como `Cond. No.` al final del resumen de regresión de statsmodels (lo veremos en 8.5): un número de condición grande es la alarma de colinealidad o de escalado deficiente (McKinney, cap. 13). Moral: para entender, escribe la ecuación normal; para producción, usa `lstsq` o deja que sklearn lo haga por ti.

## 8.2 · Camino 2: descenso de gradiente

La receta iterativa: empezar con $\theta$ arbitrario y repetir pasos en la dirección de máximo descenso del costo,

$$\theta \leftarrow \theta - \eta \,\nabla_\theta J(\theta), \qquad \nabla_\theta J(\theta) = \frac{2}{n}\, X^{\mathsf{T}} (X\theta - y)$$

$\eta$ (la tasa de aprendizaje; en el código de abajo, el argumento `gamma`) es un real positivo pequeño: demasiado chico y tardas una eternidad; demasiado grande y saltas por encima del mínimo y diverges.

```python
def gradiente_descendente(X, y, gamma=0.02, epocas=120):
    th = np.zeros(X.shape[1]); historia = []
    for _ in range(epocas):
        grad = 2 / len(y) * X.T @ (X @ th - y)
        th -= gamma * grad
        historia.append(th.copy())
    return th, np.array(historia)

x_std = (x - x.mean()) / x.std()                  # ¡normalizar ayuda al gradiente!
Xs = np.c_[np.ones(n), x_std]
th_gd, hist = gradiente_descendente(Xs, y)
print("θ por gradiente (x estandarizada):", th_gd.round(3))

# Superficie de costo y trayectoria del gradiente
t0 = np.linspace(th_gd[0]-9, th_gd[0]+9, 80)
t1 = np.linspace(th_gd[1]-9, th_gd[1]+9, 80)
T0, T1 = np.meshgrid(t0, t1)
Jgrid = ((Xs @ np.stack([T0.ravel(), T1.ravel()])).T - y)
Jgrid = (Jgrid**2).mean(axis=1).reshape(T0.shape)
fig, axes = plt.subplots(1, 2, figsize=(9.6, 3.4))
axes[0].scatter(x, y, s=20, color=AZUL, alpha=.75)
axes[0].plot(np.sort(x), theta[0] + theta[1]*np.sort(x), color=ROJO, lw=2,
             label="recta ajustada")
axes[0].set(title="Datos y recta de mínimos cuadrados", xlabel="x", ylabel="y")
axes[0].legend(fontsize=8)
cs = axes[1].contour(T0, T1, Jgrid, levels=22, cmap="Blues")
axes[1].plot(hist[:, 0], hist[:, 1], ".-", color=ROJO, ms=3, lw=1.2)
axes[1].scatter([th_gd[0]], [th_gd[1]], color=VERDE, zorder=3, s=45, label="mínimo")
axes[1].set(title="Descenso de gradiente sobre J(θ0, θ1)",
            xlabel="θ0", ylabel="θ1"); axes[1].legend(fontsize=8)
plt.tight_layout(); plt.show()
```

**Salida**

```text
θ por gradiente (x estandarizada): [11.777  5.352]
```

![Datos con recta ajustada y trayectoria del descenso de gradiente sobre las curvas de nivel de J](../../../assets/figuras/fig_p045.png)

*Figura 8.1 — A la izquierda, la nube de puntos sintética con la recta de mínimos cuadrados ajustada; a la derecha, las curvas de nivel (casi circulares, gracias a la estandarización) del costo J(θ0, θ1) con la trayectoria roja del descenso de gradiente avanzando en línea recta desde el punto inicial hasta el mínimo, marcado en verde.*

:::note[DE LAS DIAPOSITIVAS]
La diapositiva de normalización de variables explica por qué estandarizamos antes del gradiente: «ayudar a centrar el gradiente, de tal forma que una dimensión no tome más importancia que las demás en la función de costo» (ejemplo: edad vs salario). Sin escalar, las curvas de nivel de $J$ son elipses alargadas y el gradiente zigzaguea; escalado, son casi círculos y baja directo.
:::

### ¿Por qué el gradiente dio [11.777, 5.352] y la ecuación normal [2.871, 1.739]?

No es un error ni una mala convergencia: son **los mismos ajustes expresados en unidades distintas**. El gradiente se entrenó sobre $x_{\text{std}} = (x - \bar{x})/\sigma_x$, así que sus coeficientes viven en "unidades de desviación estándar". Despejando la transformación se recuperan los parámetros en la escala original:

$$\hat{y} = \theta_0^{s} + \theta_1^{s}\,\frac{x - \bar{x}}{\sigma_x} = \underbrace{\left(\theta_0^{s} - \theta_1^{s}\frac{\bar{x}}{\sigma_x}\right)}_{\theta_0\ \text{original}} + \underbrace{\frac{\theta_1^{s}}{\sigma_x}}_{\theta_1\ \text{original}}\, x$$

```python
# Código adicional: des-estandarizar los θ del gradiente
theta1_orig = th_gd[1] / x.std()
theta0_orig = th_gd[0] - th_gd[1] * x.mean() / x.std()
print("θ del gradiente en unidades originales:",
      round(theta0_orig, 3), round(theta1_orig, 3))
# -> recupera (salvo el residuo de convergencia) los [2.871, 1.739] de la ecuación normal
```

Fíjate también en que $\theta_0^{s} = 11.777 \approx \bar{y}$: con la feature centrada, el intercepto es simplemente la media del target. Esta gimnasia de ida y vuelta entre escalas es rutina profesional: se entrena en el espacio escalado (donde el gradiente converge rápido) y se reportan los coeficientes en el espacio original (donde el negocio los entiende).

### Escalar features: el truco barato con una trampa cara

Huyen eleva este punto de "truco del gradiente" a regla general de ingeniería de features: escalar las variables a rangos comparables es de las cosas más simples que casi siempre mejoran el desempeño, y omitirlo puede producir predicciones absurdas en algoritmos clásicos — el modelo no sabe que 150 000 (salario) y 40 (edad) "significan" cosas distintas; solo ve que un número es mayor y puede darle importancia indebida (Huyen, cap. 5). Las tres recetas habituales:

- **Min-max a $[0,1]$** (o a $[a,b]$; empíricamente $[-1,1]$ suele funcionar mejor): $x' = \dfrac{x - \min(x)}{\max(x) - \min(x)}$. No asume nada sobre la distribución.
- **Estandarización** (la que usamos arriba): $x' = \dfrac{x - \bar{x}}{\sigma}$. Preferible si sospechas que la variable es aproximadamente normal.
- **Transformación logarítmica** para variables con distribución sesgada (ingresos, precios): comprime la cola y suele ayudar — aunque no siempre, y hay que tener cuidado al interpretar análisis hechos sobre la variable transformada.

:::caution[ERROR TÍPICO]
Regla: primero particiona, luego escala con las estadísticas del train (ver §5).
:::

| Criterio | Ecuación normal | Descenso de gradiente |
|---|---|---|
| Costo | $O(m^3)$ por la inversa | $O(n \cdot m)$ por iteración |
| Hiperparámetros | Ninguno | $\eta$ y número de épocas |
| $n$ o $m$ grandes | Inviable | Escala bien (y existe la variante estocástica/mini-batch) |
| Requisito | $X^{\mathsf{T}}X$ invertible | Función de costo diferenciable (sirve para logística, redes…) |

:::tip[NIVEL EXPERTO]
Transformación de variables (inicio de la Clase 3): la 'linealidad' es en los parámetros, no en las features — puedes meter $x^2$, $\log(x)$ o interacciones y sigue siendo regresión lineal (eso hicimos con `PolynomialFeatures` en la sección 4). El principio de **parsimonia** de la misma clase: entre dos modelos con desempeño similar en validación, elige el más simple — menos varianza, más interpretable. Huyen convierte este principio en metodología de proyecto: el modelo simple se despliega antes (validando que el pipeline de predicción es consistente con el de entrenamiento), se depura mejor, y sirve de *baseline* contra el cual todo modelo posterior debe justificar su complejidad añadida. Ojo con el matiz: "simple" no siempre es "el de menor esfuerzo" — un BERT preentrenado es complejo pero de bajo esfuerzo inicial; aun así conviene probar las alternativas simples, porque el modelo simple deja mucho margen de mejora y el complejo poco (Huyen, cap. 6).
:::

:::note[PRACTÍCALO]
Ejercicio adicional. Vuelve a ejecutar `gradiente_descendente` con `gamma=0.001`, `gamma=0.5` y `gamma=1.1` (sin tocar nada más) y grafica la primera columna de `historia` en cada caso. Verás los tres regímenes de la tasa de aprendizaje: convergencia lentísima, convergencia sana y divergencia oscilante (cada paso salta al otro lado del valle, cada vez más lejos). Repite luego con la `x` *sin* estandarizar y observa cuánto más pequeño tiene que ser $\eta$ para no diverger — esa es la conexión práctica entre escalado y tasa de aprendizaje.
:::

## 8.3 · De dónde sale la ecuación normal (la derivación, paso a paso)

En forma matricial, $J(\theta) = \frac{1}{n}(X\theta - y)^{\mathsf{T}}(X\theta - y)$. Expandiendo y usando que $\partial(\theta^{\mathsf{T}} A\, \theta)/\partial\theta = 2A\theta$ (para $A$ simétrica) y $\partial(b^{\mathsf{T}}\theta)/\partial\theta = b$:

$$J(\theta) = \frac{1}{n}\left( \theta^{\mathsf{T}} X^{\mathsf{T}} X\, \theta \;-\; 2\, y^{\mathsf{T}} X\, \theta \;+\; y^{\mathsf{T}} y \right)$$

$$\nabla_\theta J(\theta) = \frac{2}{n}\left( X^{\mathsf{T}} X\, \theta - X^{\mathsf{T}} y \right) = \frac{2}{n}\, X^{\mathsf{T}} ( X \theta - y ) \;\overset{!}{=}\; 0 \quad\Longrightarrow\quad X^{\mathsf{T}} X\, \theta = X^{\mathsf{T}} y$$

La condición $X^{\mathsf{T}}X\theta = X^{\mathsf{T}}y$ son las **ecuaciones normales**: geométricamente exigen que el residuo $(X\theta - y)$ sea ortogonal a las columnas de $X$ — la predicción es la **proyección** de $y$ sobre el espacio generado por las features. Y nótese que el gradiente de la última línea es exactamente el que programamos en 8.2.

Vale la pena masticar la imagen geométrica, porque es la más esclarecedora de toda la sección. El vector $y$ vive en $\mathbb{R}^n$ (una coordenada por instancia). Las columnas de $X$ generan un subespacio de dimensión a lo sumo $m+1$ — todos los $\hat{y}$ que el modelo lineal *puede* producir. Como $y$ generalmente no está en ese subespacio (hay ruido), lo mejor que podemos hacer es elegir el punto del subespacio más cercano a $y$: su proyección ortogonal. "Más cercano" en distancia euclídea es exactamente "mínima suma de cuadrados", y la ortogonalidad del residuo respecto a cada columna de $X$ es lo que dice, columna a columna, la ecuación $X^{\mathsf{T}}(X\theta - y) = 0$. De aquí se desprende un hecho útil para depurar: si el modelo incluye intercepto (columna de unos), el residuo es ortogonal a ese vector de unos, es decir, **los residuos siempre suman cero en el train** — si no te suman cero, olvidaste la columna de unos o tienes un bug.

¿Y por qué el punto crítico es un mínimo y no otra cosa? Porque la matriz Hessiana de $J$ es $\frac{2}{n}X^{\mathsf{T}}X$, que es semidefinida positiva siempre ($v^{\mathsf{T}}X^{\mathsf{T}}Xv = \lVert Xv\rVert^2 \ge 0$): $J$ es un paraboloide convexo. Si además $X^{\mathsf{T}}X$ es definida positiva (columnas linealmente independientes), el mínimo es único.

### Cuando $X^{\mathsf{T}}X$ no es invertible (y qué hacer al respecto)

La inversa de $X^{\mathsf{T}}X$ deja de existir exactamente cuando las columnas de $X$ son linealmente dependientes. Los tres casos típicos:

1. **Features duplicadas o derivadas**: ingreso anual e ingreso mensual ($x_2 = 12\, x_1$); temperatura en °C y en °F. El modelo no puede decidir cómo repartir el peso entre ellas — hay infinitas soluciones con el mismo costo.
2. **La trampa de las variables dummy**: si una variable categórica de $K$ niveles se codifica con $K$ columnas indicadoras *y además* se incluye el intercepto, las $K$ dummies suman exactamente la columna de unos → colinealidad perfecta. Por eso las herramientas de diseño de matrices descartan un nivel por defecto cuando hay intercepto: Patsy, por ejemplo, codifica una categórica de dos niveles como una sola columna `key1[T.b]` precisamente «para evitar colinealidad» (McKinney, cap. 13), y `pd.get_dummies` ofrece `drop_first=True` con el mismo fin.
3. **Más features que instancias** ($m > n$): el rango de $X$ no alcanza, y el sistema queda indeterminado. Frecuente en genómica o en texto.

Las salidas prácticas: eliminar las features redundantes; usar la **pseudoinversa de Moore-Penrose** ($\theta = X^{+}y$, que es lo que hace `np.linalg.lstsq` vía SVD y devuelve la solución de norma mínima entre las infinitas posibles); o **regularizar** — la ecuación normal de Ridge es $\theta = (X^{\mathsf{T}}X + \lambda I)^{-1}X^{\mathsf{T}}y$, y sumar $\lambda I$ con $\lambda > 0$ hace la matriz *siempre* invertible. Que la regularización arregle simultáneamente el overfitting (sección 7) y la singularidad numérica no es casualidad: ambas patologías son síntomas de un problema mal determinado por los datos.

:::note[CONCEPTO CLAVE]
La cadena completa, para el examen: derivar $J$ → igualar a cero → ecuaciones normales $X^{\mathsf{T}}X\theta = X^{\mathsf{T}}y$ → interpretación geométrica (proyección ortogonal de $y$) → condición de unicidad (columnas de $X$ independientes) → remedios cuando falla (quitar redundancia, pseudoinversa, Ridge). El gradiente $\frac{2}{n}X^{\mathsf{T}}(X\theta - y)$ que aparece a mitad de camino es el mismo objeto que itera el descenso de gradiente: los dos caminos de esta sección son la misma ecuación, resuelta de golpe o por pasos.
:::

## 8.4 · Batch, estocástico y mini-batch

| Variante | Usa por paso | Carácter | Cuándo |
|---|---|---|---|
| Batch (el de 8.2) | Las $n$ instancias | Trayectoria suave; costoso por paso | Datasets pequeños/medianos |
| Estocástico (SGD) | 1 instancia | Ruidoso (zigzag) pero baratísimo; el ruido ayuda a escapar de mínimos locales | $n$ enorme; aprendizaje en línea |
| Mini-batch | Un lote (32–256) | El punto medio: vectorizable en GPU + algo de ruido útil | El estándar en redes (Clase 7-8) |

```python
def sgd(X, y, gamma=0.05, epocas=15, batch=8, seed=SEMILLA):
    rng = np.random.default_rng(seed)
    th = np.zeros(X.shape[1]); curva = []
    for _ in range(epocas):
        idx = rng.permutation(len(y))                 # barajar cada época
        for ini in range(0, len(y), batch):
            sel = idx[ini:ini + batch]
            grad = 2/len(sel) * X[sel].T @ (X[sel] @ th - y[sel])
            th -= gamma * grad
        curva.append(((X @ th - y)**2).mean())
    return th, curva

th_sgd, curva_sgd = sgd(Xs, y)
print("θ mini-batch:", th_sgd.round(3), " (vs batch:", th_gd.round(3), ")")
print("MSE final:", round(curva_sgd[-1], 3))
```

**Salida**

```text
θ mini-batch: [11.841  5.415]  (vs batch: [11.777  5.352] )
MSE final: 4.997
```

Tres detalles del código que conviene no pasar por alto:

- **`rng.permutation` cada época**: barajar el orden de las instancias en cada pasada evita que el modelo aprenda artefactos del orden de los datos (por ejemplo, si el CSV venía ordenado por fecha o por categoría) y descorrelaciona los lotes entre épocas. Es estándar en todo entrenamiento estocástico.
- **Una "época" = una pasada completa** por las $n$ instancias. Con `batch=8` y $n=80$, cada época son 10 actualizaciones de $\theta$; en 15 épocas el modelo hizo 150 pasos — compáralo con las 120 actualizaciones del batch de 8.2, donde cada paso costaba ver las 80 instancias.
- **El gradiente del lote es un estimador insesgado** del gradiente verdadero: en promedio apunta a la misma dirección que el batch completo, solo que con varianza. Por eso mini-batch converge a la misma zona, solo que "vibrando" alrededor del mínimo en vez de posarse en él. En la práctica esa vibración se controla *decreciendo* $\eta$ con el tiempo (los llamados *learning rate schedules*: reducir $\eta$ por etapas, o $\eta_t = \eta_0 / (1 + ct)$), de modo que al principio explora a zancadas y al final afina con pasitos.

:::tip[NIVEL EXPERTO]
Mira el `MSE final: 4.997` con ojos de la sección 4: los datos se generaron con ruido gaussiano de desviación $2.2$, así que la varianza del ruido es $2.2^2 = 4.84$. El MSE de entrenamiento quedó *pegado al piso teórico*: ese 4.84 es el **error irreducible** de la descomposición sesgo–varianza, y ningún modelo — lineal o no — puede legítimamente bajar de ahí *en el error esperado de test*. (El MSE de *entrenamiento* sí puede quedar algo por debajo, porque el ajuste absorbe parte del ruido: en OLS vale en expectativa $\frac{n-k}{n}\sigma^2$, con $k$ el número de parámetros ajustados.) Si en un problema sintético tu MSE cae muy por debajo de la varianza del ruido conocida, no celebres: estás memorizando ruido (overfitting). Saber dónde está el piso convierte al MSE de un número suelto en un diagnóstico.
:::

Para usar esto en serio sin programarlo a mano, sklearn ofrece `SGDRegressor`, que implementa exactamente esta receta con schedules de $\eta$, regularización opcional y `partial_fit` para **aprendizaje en línea** — el escenario de la tabla donde los datos llegan en flujo continuo (clics, sensores, transacciones) y el modelo se actualiza con cada lote nuevo sin reentrenar desde cero:

```python
# Código adicional: la versión industrial del sgd() de arriba
from sklearn.linear_model import SGDRegressor
sgd_sk = SGDRegressor(learning_rate="invscaling", eta0=0.05,
                      max_iter=15, random_state=SEMILLA)
sgd_sk.fit(Xs[:, 1:], y)        # sklearn añade su propio intercepto
print("θ según SGDRegressor:", round(sgd_sk.intercept_[0], 2), sgd_sk.coef_.round(2))
```

## 8.5 · Supuestos del modelo lineal y el chequeo de residuos

La inferencia clásica (intervalos, p-values) asume: relación lineal, residuos independientes, de varianza constante (homocedasticidad) y ~normales. El diagnóstico visual de cabecera es residuos vs predicción: debe verse una nube sin forma.

```python
lin_d = LinearRegression().fit(Xd, yd)                  # diabetes (estandarizado)
res = yd - lin_d.predict(Xd)
fig, axes = plt.subplots(1, 2, figsize=(9.4, 2.9))
axes[0].scatter(lin_d.predict(Xd), res, s=10, color=AZUL, alpha=.6)
axes[0].axhline(0, color=ROJO, lw=1.4)
axes[0].set(title="Residuos vs predicción (busca: nube sin patrón)",
            xlabel="ŷ", ylabel="residuo")
axes[1].hist(res, bins=28, color=MORADO, alpha=.85)
axes[1].set(title="Distribución de los residuos", xlabel="residuo")
plt.tight_layout(); plt.show()
print(f"R² del lineal en diabetes: {lin_d.score(Xd, yd):.3f}",
      "(curvas o embudos en el panel izquierdo pedirían transformar variables)")
```

**Salida**

```text
R² del lineal en diabetes: 0.518 (curvas o embudos en el panel izquierdo pedirían transformar variables)
```

![Diagnóstico de residuos: residuos vs predicción e histograma de residuos](../../../assets/figuras/fig_p047.png)

*Figura 8.2 — Diagnóstico de residuos del modelo lineal en diabetes: a la izquierda, residuos vs predicción formando una nube sin patrón evidente alrededor de la línea roja en cero (sin curvas ni embudos); a la derecha, el histograma de los residuos, aproximadamente simétrico y acampanado, compatible con el supuesto de normalidad.*

Pongamos nombre y apellido a los cuatro supuestos, con su síntoma en el gráfico de residuos y su remedio típico:

| Supuesto | Qué exige | Síntoma si falla | Remedio típico |
|---|---|---|---|
| **L**inealidad | $E[y\,\vert\,x]$ es lineal en las features | Curva en residuos vs $\hat{y}$ | Términos polinómicos, $\log(x)$, interacciones |
| **I**ndependencia | Residuos no correlacionados entre sí | Rachas/ondas (típico en series de tiempo) | Modelos de series de tiempo, errores robustos |
| **N**ormalidad | Residuos ~gaussianos | Histograma sesgado o de colas pesadas | Transformar $y$, regresión robusta |
| **E**(qual variance) | Varianza constante (homocedasticidad) | Embudo: residuos crecen con $\hat{y}$ | $\log(y)$, mínimos cuadrados ponderados |

Importa distinguir **para qué** se necesita cada cosa: para que la ecuación normal produzca buenas *predicciones puntuales* basta la linealidad aproximada; la independencia, homocedasticidad y normalidad son las que sostienen la *inferencia* — errores estándar, intervalos de confianza y p-values. Un modelo puede predecir decentemente con supuestos rotos, pero sus p-values serán ficción.

Y sobre la métrica del print: el $R^2$ se define como la fracción de la varianza del target que el modelo explica,

$$R^2 = 1 - \frac{\sum_i (y^{[i]} - \hat{y}^{[i]})^2}{\sum_i (y^{[i]} - \bar{y})^2},$$

es decir, compara el modelo contra el baseline más tonto posible (predecir siempre la media). El 0.518 de diabetes se lee: "el lineal explica la mitad de la varianza". Como agregar cualquier feature — útil o no — solo puede bajar el numerador en el train, el $R^2$ de entrenamiento *nunca* baja al añadir variables; de ahí la corrección por grados de libertad:

$$R^2_{\text{ajustado}} = 1 - (1 - R^2)\,\frac{n - 1}{n - m - 1},$$

que penaliza cada feature adicional y puede *bajar* si la variable nueva no aporta. Es el "Adj. R-squared" que reporta statsmodels junto al $R^2$ crudo.

:::caution[ERROR TÍPICO]
Un patrón en los residuos (curva → falta un término no lineal; embudo → varianza creciente, prueba $\log(y)$) significa que el modelo está mal especificado aunque el $R^2$ parezca decente. Y recuerda: $R^2$ siempre sube al agregar features, aporte o no — para comparar modelos con distinto número de variables usa el $R^2$ ajustado o, mejor, error en validación (sección 5).
:::

:::note[PRACTÍCALO]
Ejercicio. ¿Por qué se agrega la columna de unos ($x_0 = 1$) a $X$ antes de la ecuación normal? ¿Qué pasaría sin ella?

<details>
<summary>Ver solución</summary>

Solución: Convierte el intercepto $\theta_0$ en un peso más: $\hat{y} = X\theta$ con una sola multiplicación. Sin ella, la recta queda obligada a pasar por el origen — si tus datos no pasan por $(0,0)$, el ajuste se sesga sistemáticamente.

</details>
:::

### La regresión lineal "de estadístico": statsmodels y las fórmulas de Patsy

sklearn entrena el modelo y da el $R^2$, pero no responde la pregunta que un analista hace a continuación: *¿qué coeficientes son estadísticamente distinguibles de cero, y con cuánta incertidumbre?* Esa es la división del trabajo en el ecosistema Python: **scikit-learn está orientado a predicción; statsmodels, a inferencia estadística clásica** — estimaciones con incertidumbre, tests y diagnósticos, al estilo de R (McKinney, caps. 1 y 13). El mismo ajuste, con su radiografía completa:

```python
# Código adicional: el mismo OLS con inferencia clásica
import statsmodels.api as sm
X_sm = sm.add_constant(Xd)          # statsmodels también pide la columna de unos explícita
ols_d = sm.OLS(yd, X_sm).fit()
print(ols_d.summary())
```

El `summary()` imprime una tabla densa que conviene saber leer:

- **`coef`, `std err`, `t`, `P>|t|`, `[0.025 0.975]`**: cada coeficiente con su error estándar, su estadístico t, su p-value y su intervalo de confianza al 95%. Aquí es donde los supuestos de 8.5 cobran factura: estos números solo son válidos si los residuos se portan bien.
- **`R-squared` y `Adj. R-squared`**: las dos versiones que acabamos de definir, lado a lado.
- **`Durbin-Watson`**: test de autocorrelación de los residuos (supuesto I); cerca de 2 es bueno.
- **`Omnibus` / `Jarque-Bera`**: tests de normalidad de los residuos (supuesto N) — la versión formal del histograma del panel derecho.
- **`Cond. No.`**: el número de condición de 8.1; si es grande, sospecha colinealidad o mal escalado.

McKinney dedica el resto de su capítulo de modelado a **Patsy**, la mini-lengua de fórmulas estilo R que statsmodels acepta para describir el modelo como un string — `'y ~ x0 + x1'` — y construir las matrices de diseño automáticamente (McKinney, cap. 13). Tres detalles de Patsy que conectan directamente con esta sección:

```python
# Código adicional: fórmulas Patsy sobre un DataFrame
import statsmodels.formula.api as smf
df = pd.DataFrame({'y': y, 'x0': x, 'x1': x_std})   # df de ejemplo con las variables de 8.1-8.2
res = smf.ols('y ~ x0 + np.log(np.abs(x1) + 1)', data=df).fit()   # transformaciones inline
print(res.params)                           # Series de pandas con nombres de columnas
```

1. **El intercepto es automático**: la fórmula `y ~ x0 + x1` genera una matriz de diseño con la columna `Intercept` de unos incluida por convención — exactamente la columna del ejercicio anterior. Se suprime añadiendo `+ 0` a la fórmula.
2. **Transformaciones con estado**: `standardize(x)` y `center(x)` guardan las estadísticas *del dataset de ajuste* y `patsy.build_design_matrices` las reaplica a datos nuevos — la regla anti-leakage de §5, en versión Patsy.
3. **Categóricas sin trampa**: las variables no numéricas se convierten en dummies automáticamente, descartando un nivel cuando hay intercepto para evitar la colinealidad de 8.3, y `key1:key2` añade términos de interacción.

### Cuando la nube *sí* tiene forma: interacciones y polinomios como remedio

Si el panel de residuos muestra curva, el menú de remedios sigue siendo regresión lineal — solo cambia la matriz de features. Dos recetas de Albon (cap. 13):

- **Efectos interactivos**: a veces el efecto de una feature *depende* de otra. Su ejemplo memorable: con `azucar` y `revuelto` binarios, ni el azúcar sin revolver ni revolver sin azúcar endulzan el café; solo la *combinación* lo hace. El modelo $y = \theta_0 + \theta_1 x_1 + \theta_2 x_2$ no puede expresar eso; añadir el producto $x_1 x_2$ como feature nueva sí: $y = \theta_0 + \theta_1 x_1 + \theta_2 x_2 + \theta_3 x_1 x_2$. En sklearn, `PolynomialFeatures(interaction_only=True, include_bias=False)` genera todos los productos cruzados; luego la selección de modelos (sección 5) decide cuáles conservar.
- **Regresión polinómica**: añadir $x^2, x^3, \dots$ como columnas. El punto fino que Albon subraya: la regresión **no "sabe"** que $x^2$ es el cuadrado de $x$ — la trata como una variable más. No cambiamos el algoritmo de ajuste, solo la flexibilidad de la "recta". Su ejemplo de intuición: horas de estudio vs nota — la primera hora de estudio cambia mucho la nota; la hora número 100, casi nada. Esa saturación es una curva, y un término cuadrático la captura.

Huyen llama a esto *feature crossing* y advierte el precio: cruzar dos features de 100 valores posibles crea una de 10 000 — el espacio de features explota, hace falta más data para cubrirlo, y el riesgo de overfitting crece. Por eso las interacciones son esenciales justamente en los modelos que no aprenden no-linealidades solos (regresión lineal y logística) y menos críticas en redes neuronales, que las descubren por su cuenta (Huyen, cap. 5). El árbitro, como siempre, es el error de validación de la sección 5 — y el principio de parsimonia de 8.2 cuando el resultado empata.

## 8.6 · Por qué mínimos cuadrados: la visión probabilística (y de dónde sale Ridge)

En 8.1 dimos la ecuación normal como un hecho, y minimizar el error cuadrático pareció una elección natural. Pero ¿por qué al cuadrado y no el valor absoluto, o a la cuarta? Bishop da la respuesta: minimizar el error cuadrático no es arbitrario, es la **máxima verosimilitud** bajo un supuesto concreto. Si modelamos cada observación como la recta verdadera más un ruido gaussiano,

$$y^{[i]} = \theta^{\mathsf{T}} x^{[i]} + \epsilon^{[i]}, \qquad \epsilon^{[i]} \sim \mathcal{N}(0, \sigma^2),$$

entonces la log-verosimilitud de todos los datos, al desarrollarla, es exactamente la suma de errores cuadráticos con signo negativo:

$$\ln p(y \mid X, \theta) \;=\; \sum_{i=1}^{n} \ln \mathcal{N}\!\left(y^{[i]} \mid \theta^{\mathsf{T}}x^{[i]},\, \sigma^2\right) \;=\; -\frac{1}{2\sigma^2} \sum_{i=1}^{n} \left( y^{[i]} - \theta^{\mathsf{T}} x^{[i]} \right)^2 \;-\; \frac{n}{2}\ln(2\pi\sigma^2)$$

Maximizar esa log-verosimilitud (encontrar el $\theta$ bajo el cual los datos observados son más probables) es lo mismo que minimizar la suma de cuadrados: el término constante y el factor $1/\sigma^2$ no dependen de $\theta$. Nótese que esto *no* es "el $\theta$ más probable dado los datos" — eso sería el MAP, que veremos enseguida al añadir el prior. Es decir, **mínimos cuadrados = máxima verosimilitud cuando el ruido es gaussiano**. Esto también explica cuándo *no* conviene: si el ruido tiene valores atípicos fuertes (colas pesadas), la suposición gaussiana falla y el error absoluto (regresión robusta) se porta mejor.

Merece la pena detenerse en *por qué* el cuadrado es tan frágil ante outliers: un punto a distancia 10 del modelo contribuye 100 al costo cuadrático — pesa lo mismo que veinticinco puntos a distancia 2. La recta se "tuerce" hacia el atípico para amortiguar ese castigo desproporcionado. Con error absoluto, el mismo punto contribuye 10, y la recta apenas se inmuta. En el ecosistema Python, esta familia robusta vive en statsmodels (que incluye modelos lineales robustos junto a los OLS clásicos; McKinney, cap. 13) y en sklearn (`HuberRegressor`, que usa una pérdida cuadrática cerca de cero y absoluta lejos — lo mejor de ambos mundos).

### De la verosimilitud al prior: Ridge y LASSO son MAP bayesiano

La conexión se vuelve más profunda. Si además de la verosimilitud ponemos una creencia *a priori* sobre los coeficientes — que tienden a ser pequeños — y buscamos el $\theta$ que maximiza la probabilidad posterior (estimación MAP), aparece la regularización sola:

$$\theta_{\text{MAP}} = \arg\max_\theta \Big[ \underbrace{\ln p(y \mid X, \theta)}_{\text{ajuste a los datos}} + \underbrace{\ln p(\theta)}_{\text{creencia previa}} \Big] \;=\; \arg\min_\theta \Big[ \sum_{i=1}^{n} \left( y^{[i]} - \theta^{\mathsf{T}} x^{[i]} \right)^2 + \lambda \cdot \text{pen}(\theta) \Big]$$

La forma del prior decide el tipo de penalización. Un prior gaussiano sobre cada coeficiente produce el término $\sum \theta_j^2$ → **Ridge**. Un prior de Laplace (doble exponencial) produce el término $\sum |\theta_j|$ → **LASSO**. La fuerza de la regularización $\lambda$ resulta ser la razón $\sigma^2/\tau^2$ (varianza del ruido sobre varianza del prior): más ruido, o un prior más estrecho, regularizan más. Veamos por qué el prior de Laplace genera ceros:

```python
from scipy.stats import norm, laplace
xs = np.linspace(-4, 4, 400)
fig, ax = plt.subplots(figsize=(6.8, 2.8))
ax.plot(xs, norm.pdf(xs, 0, 1), color=VERDE, lw=2,
        label="Prior gaussiano  ->  Ridge (L2)")
ax.plot(xs, laplace.pdf(xs, 0, 0.7), color=AZUL, lw=2,
        label="Prior de Laplace  ->  LASSO (L1)")
ax.axvline(0, color=GRIS, ls="--", lw=1)
ax.set(title="La forma del prior decide la regularizacion",
       xlabel="valor de un coeficiente", ylabel="densidad a priori")
ax.legend(fontsize=8); plt.tight_layout(); plt.show()
print("El pico afilado de Laplace en 0 hace 'barato' que un coeficiente valga 0 exacto")
print("-> sparsity. La campana suave del gaussiano solo lo empuja hacia 0 sin anularlo.")
```

**Salida**

```text
El pico afilado de Laplace en 0 hace 'barato' que un coeficiente valga 0 exacto
-> sparsity. La campana suave del gaussiano solo lo empuja hacia 0 sin anularlo.
```

![Densidades del prior gaussiano (Ridge) y del prior de Laplace (LASSO)](../../../assets/figuras/fig_p048_1.png)

*Figura 8.3 — Comparación de las dos densidades a priori sobre el valor de un coeficiente: la campana suave del prior gaussiano (Ridge, L2) frente al pico afilado en cero del prior de Laplace (LASSO, L1). Ese pico es lo que hace "barato" que un coeficiente valga exactamente cero y produce la sparsity de LASSO.*

:::tip[NIVEL EXPERTO]
Esto cierra un círculo entre tres secciones. La regularización (sección 7) deja de ser un truco para 'frenar' el modelo y pasa a ser una creencia previa hecha matemática: 'sin evidencia fuerte en contra, prefiero coeficientes pequeños'. Es el mismo puente frecuentista↔bayesiano que reaparecerá con la verosimilitud de la logística (sección 9.1) y con el prior de Naive Bayes (sección 10.1). Entender que Ridge y LASSO son MAP con priors distintos te da una forma principiada de elegir entre ellos en vez de probar al azar.
:::

### Del MAP a la práctica: Ridge y LASSO en scikit-learn

La teoría de arriba aterriza en tres clases de sklearn, y Albon dedica dos recetas a usarlas bien (Albon, cap. 13). El objetivo declarado es **reducir la varianza** del modelo lineal mediante una *shrinkage penalty* que encoge los coeficientes:

$$\text{Ridge: } \; \text{RSS} + \alpha \sum_{j=1}^{m} \theta_j^2 \qquad\qquad \text{LASSO: } \; \frac{1}{2n}\,\text{RSS} + \alpha \sum_{j=1}^{m} |\theta_j|$$

donde RSS es la suma de residuos al cuadrado y $\alpha$ (el $\lambda$ de la teoría) controla cuánto se penaliza: valores mayores → modelos más simples. $\alpha$ es un hiperparámetro y se afina como cualquier otro — sklearn incluso trae `RidgeCV`, que lo selecciona por validación cruzada automáticamente:

```python
# Código adicional: MAP hecho práctica
from sklearn.linear_model import Ridge, RidgeCV, Lasso

ridge_cv = RidgeCV(alphas=[0.1, 1.0, 10.0]).fit(Xd, yd)   # Xd ya está estandarizado
print("alpha elegido por CV:", ridge_cv.alpha_)

lasso = Lasso(alpha=0.5).fit(Xd, yd)
print("coeficientes LASSO :", lasso.coef_.round(2))   # los 0.0 son features eliminadas
```

Los criterios prácticos que destila Albon:

- **Ridge vs LASSO**: como regla general, Ridge predice ligeramente mejor; LASSO produce modelos más interpretables porque su penalización puede llevar coeficientes a **cero exacto**, eliminando features del modelo. Con $\alpha$ suficientemente alto, LASSO anula literalmente todos los coeficientes. El uso estrella: meter 100 features candidatas y dejar que $\alpha$ seleccione las ~10 que importan — menos varianza *y* un modelo que cabe en una frase. Si quieres un punto intermedio, **elastic net** combina ambas penalizaciones.
- **Estandarizar es obligatorio antes de regularizar**: la magnitud de cada coeficiente depende de la escala de su feature, y la penalización las suma todas juntas — sin escalar, la regularización castigaría más a las features medidas en unidades pequeñas, un sinsentido. Es la tercera vez que el escalado aparece en esta sección (gradiente en 8.2, condición numérica en 8.1, regularización aquí); a estas alturas debería ser reflejo.

:::caution[ERROR TÍPICO]
Aplicar `Ridge` o `Lasso` sobre features sin estandarizar: la penalización recae según la escala de cada feature, no según su importancia, y la selección de variables de LASSO pierde sentido — y el escalado, como siempre, se ajusta solo con el train dentro de un `Pipeline` (ver §5).
:::

## Aplicaciones reales

*Síntesis de Albon (cap. 13), Huyen (cap. 6) y McKinney (cap. 13).*

- **Pricing e interpretación de efectos**: el ejemplo de Albon con viviendas (coeficiente de criminalidad $\approx -\$350$ por crimen per cápita) es el patrón general en tasación inmobiliaria, seguros y crédito: no solo importa predecir el precio o el riesgo, sino *cuantificar* cuánto aporta cada factor — y la regresión lineal entrega eso de serie. En sectores regulados (banca, salud) esa explicabilidad no es un lujo: es requisito legal.
- **Baseline en proyectos de ML industriales**: el lineal es la primera versión que se despliega — el «empieza simple» de 8.2 en acción.
- **Econometría y ciencias sociales**: el flujo pandas → Patsy → statsmodels OLS con `summary()` es la columna vertebral del análisis empírico en economía: el interés está en los p-values e intervalos de los coeficientes (¿el programa social *tuvo* efecto?), no en predecir.
- **Aprendizaje en línea a gran escala**: la predicción de CTR de anuncios y los sistemas de recomendación entrenan modelos lineales (y logísticos) con SGD sobre flujos de miles de millones de eventos — exactamente la variante estocástica de 8.4, donde la ecuación normal es impensable y cada instancia actualiza el modelo una vez.
- **Calibración y sensores**: convertir la lectura cruda de un sensor en la magnitud física (temperatura, concentración) suele ser una regresión lineal con términos polinómicos — el caso de uso donde los supuestos de 8.5 sí se verifican con cuidado, porque el fabricante certifica intervalos de error.

## Errores comunes y malinterpretaciones

- **Invertir $X^{\mathsf{T}}X$ con `np.linalg.inv` en código real.** Funciona en el ejemplo de juguete y explota (o pierde precisión en silencio) con features colineales. Usa `solve`, `lstsq` o sklearn.
- **Olvidar la columna de unos** al implementar a mano: la recta pasa forzada por el origen y el ajuste queda sistemáticamente sesgado. (En sklearn y en las fórmulas de Patsy el intercepto es automático; en `sm.OLS` y NumPy, no.)
- **Comparar los $\theta$ de modelos entrenados en escalas distintas** y concluir que "no convergió" (el caso [11.777, 5.352] vs [2.871, 1.739] de 8.2): primero des-estandariza, luego compara.
- **Escalar antes de particionar**: divide primero, ajusta solo con train (ver §5).
- **Elegir modelos por $R^2$ de entrenamiento**: sube siempre al añadir features. Usa $R^2$ ajustado o, mejor, error de validación.
- **Leer los coeficientes como causalidad**: $\theta_j$ mide asociación condicional en los datos observados, no el efecto de *intervenir* sobre $x_j$. Con features correlacionadas, además, los coeficientes individuales se vuelven inestables (signos que "no tienen sentido" son el síntoma clásico de colinealidad).
- **Confiar en p-values con residuos patológicos**: la inferencia del `summary()` presupone los supuestos de 8.5; con heterocedasticidad o autocorrelación, los errores estándar mienten.
- **Regularizar sin estandarizar**: la penalización castiga features según su escala, no según su importancia.
- **Una tasa de aprendizaje única para siempre**: $\eta$ grande diverge, $\eta$ chico se eterniza, y el mini-batch nunca "se posa" si $\eta$ no decrece. Los schedules existen por algo.

## Conexiones con otros temas

- **Sección 4 (trade-off sesgo–varianza)**: el MSE-piso de 8.4 es el error irreducible; los polinomios e interacciones de 8.5 son la palanca de complejidad; la parsimonia de 8.2 es la respuesta práctica al trade-off.
- **Sección 5 (validación y métricas)**: el árbitro final de todas las decisiones de esta sección (¿interacción sí o no?, ¿qué $\alpha$?, ¿Ridge o LASSO?) es el error en validación, nunca el $R^2$ de train.
- **Sección 7 (regularización)**: aquí ganó su fundamento teórico — Ridge y LASSO son estimación MAP con priors gaussiano y de Laplace; $\lambda = \sigma^2/\tau^2$.
- **Sección 9 (regresión logística)**: misma maquinaria — hipótesis lineal + función de costo diferenciable + descenso de gradiente — cambiando MSE por entropía cruzada. La fila "función de costo diferenciable" de la tabla de 8.2 anunciaba exactamente esto.
- **Perceptrón/Adaline y redes (Clases 6-7, secciones 11-12)**: Adaline *es* una neurona lineal entrenada por gradiente; las redes apilan capas de esa pieza y se entrenan con el mini-batch de 8.4. El descenso de gradiente que aquí se ve en un paraboloide convexo es el mismo que allá navegará paisajes no convexos.
- **statsmodels/Patsy (McKinney, cap. 13)**: el puente entre el mundo "data analyst" (DataFrames, fórmulas, inferencia) y el mundo "ML engineer" (matrices, pipelines, predicción) — literalmente el tránsito que da nombre al curso.

## Ideas clave para recordar

1. La hipótesis es $\hat{y} = \theta^{\mathsf{T}}x$ con $x_0 = 1$; se aprende minimizando el MSE, cuya superficie es un paraboloide convexo con mínimo único (si no hay colinealidad).
2. Dos caminos al mismo mínimo: **ecuación normal** $\theta = (X^{\mathsf{T}}X)^{-1}X^{\mathsf{T}}y$ (exacta, $O(m^3)$, exige invertibilidad) y **descenso de gradiente** (iterativo, $O(nm)$ por paso, exige solo diferenciabilidad — y por eso generaliza a logística y redes).
3. Las ecuaciones normales dicen geometría: el residuo es ortogonal a las columnas de $X$; la predicción es la proyección de $y$ sobre el espacio de las features.
4. **Escala tus features**: acelera el gradiente (curvas de nivel circulares), mejora el número de condición y es prerrequisito de la regularización — siempre con las estadísticas del train (ver §5).
5. Batch, SGD y mini-batch intercambian costo por paso contra ruido; el mini-batch (32–256) es el estándar en deep learning y el ruido del SGD es un estimador insesgado del gradiente verdadero.
6. El MSE de train tiene un piso: la varianza del ruido (error irreducible). Bajar de él es memorizar.
7. Los residuos son el estetoscopio del modelo: curva → falta no-linealidad (polinomios, interacciones); embudo → heterocedasticidad ($\log y$); para comparar modelos usa $R^2$ ajustado o validación.
8. sklearn predice, statsmodels infiere: `summary()` añade errores estándar, p-values, Durbin-Watson y número de condición.
9. Mínimos cuadrados = máxima verosimilitud con ruido gaussiano; Ridge y LASSO = MAP con prior gaussiano y de Laplace. El pico de Laplace en cero es lo que produce coeficientes exactamente nulos (sparsity).
10. Parsimonia: ante desempeño similar en validación, el modelo más simple — y en proyectos reales, el lineal primero, como baseline desplegable (§8.2).

## Preguntas de estudio

1. **¿Por qué no se usa siempre la ecuación normal si da la solución exacta sin hiperparámetros?** — *Porque invertir $X^{\mathsf{T}}X$ cuesta $O(m^3)$ y exige toda la matriz en memoria: inviable con $n$ o $m$ grandes. Además falla si $X^{\mathsf{T}}X$ es singular (features colineales). El gradiente escala mejor y solo pide un costo diferenciable.*
2. **Deriva la ecuación normal desde $J(\theta)$.** — *Expandir $J = \frac{1}{n}(X\theta - y)^{\mathsf{T}}(X\theta - y)$, derivar con $\partial(\theta^{\mathsf{T}}A\theta)/\partial\theta = 2A\theta$ y $\partial(b^{\mathsf{T}}\theta)/\partial\theta = b$, e igualar a cero: $X^{\mathsf{T}}X\theta = X^{\mathsf{T}}y \Rightarrow \theta = (X^{\mathsf{T}}X)^{-1}X^{\mathsf{T}}y$.*
3. **¿Qué significa geométricamente la condición $X^{\mathsf{T}}(X\theta - y) = 0$?** — *Que el residuo es ortogonal a cada columna de $X$: $\hat{y} = X\theta$ es la proyección ortogonal de $y$ sobre el subespacio generado por las features (y con intercepto, los residuos de train suman cero).*
4. **¿Por qué estandarizar las features ayuda al descenso de gradiente?** — *Sin escalar, las curvas de nivel de $J$ son elipses alargadas (una dimensión domina el costo) y el gradiente zigzaguea; escalado, son casi círculos y la trayectoria baja directo al mínimo, permitiendo además un $\eta$ mayor.*
5. **¿Qué es data leakage en el contexto del escalado y cómo se evita?** — *Divide primero, ajusta solo con train: las estadísticas de escalado se calculan en el train y se reutilizan para todo lo demás (ver §5).*
6. **Compara batch, SGD y mini-batch en costo por paso, ruido y uso típico.** — *Batch: las $n$ instancias por paso, trayectoria suave, datasets chicos/medianos. SGD: 1 instancia, muy ruidoso pero baratísimo, ideal para $n$ enorme y aprendizaje en línea. Mini-batch (32–256): equilibrio vectorizable en GPU con algo de ruido útil; el estándar en redes.*
7. **¿Por qué $R^2$ no sirve para comparar modelos con distinto número de features y qué se usa en su lugar?** — *Porque nunca baja al añadir variables, aporten o no. Se usa el $R^2$ ajustado, que penaliza por grados de libertad, o mejor aún el error en un set de validación.*
8. **¿Qué patrón de residuos delata heterocedasticidad y qué remedio se prueba primero?** — *El "embudo": residuos cuya dispersión crece con $\hat{y}$. Primer remedio: transformar el target con $\log(y)$ (o usar mínimos cuadrados ponderados).*
9. **¿En qué sentido mínimos cuadrados "no es arbitrario"?** — *Es la estimación de máxima verosimilitud cuando el ruido es gaussiano: la log-verosimilitud es, salvo constantes, menos la suma de cuadrados. Con ruido de colas pesadas (outliers) el supuesto falla y conviene el error absoluto/regresión robusta.*
10. **¿Por qué LASSO produce coeficientes exactamente cero y Ridge no?** — *LASSO equivale a MAP con prior de Laplace, cuyo pico afilado en 0 hace "barato" anular un coeficiente (penalización L1 con derivada no nula en el origen); el prior gaussiano de Ridge (L2) solo encoge suavemente hacia 0 sin llegar a anular. Por eso LASSO sirve como selector de features, previa estandarización obligatoria.*
