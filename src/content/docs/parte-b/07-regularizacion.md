---
title: "7 · Regularización: el freno contra el sobreajuste"
kicker: "Parte B · Conceptos transversales"
chapterMeta: "4 figuras · 1 ejercicio"
---


Regularizar = añadir a la función de costo una penalización al tamaño de los coeficientes, restringiendo cuánto puede retorcerse el modelo.

**El fundamento matemático.** Una regresión lineal estándar entrena minimizando la suma de errores al cuadrado entre el valor real $y_i$ y la predicción $\hat{y}_i$ — el *residual sum of squares* (RSS). Los modelos regularizados minimizan ese mismo RSS **más una penalización por el tamaño total de los coeficientes**, llamada *shrinkage penalty* porque intenta "encoger" el modelo (Albon, cap. 13). La única diferencia formal entre Ridge y Lasso es cómo se mide ese tamaño:

$$J_{\text{Ridge}}(\theta) = \underbrace{\sum_{i=1}^{n} (y_i - \hat{y}_i)^2}_{\text{RSS}} \;+\; \alpha \sum_{j=1}^{m} \theta_j^2 \qquad \text{(norma L2: suma de cuadrados)}$$

$$J_{\text{Lasso}}(\theta) = \frac{1}{2n}\sum_{i=1}^{n} (y_i - \hat{y}_i)^2 \;+\; \alpha \sum_{j=1}^{m} |\theta_j| \qquad \text{(norma L1: suma de valores absolutos)}$$

donde $\theta_j$ es el coeficiente de la *j*-ésima de las $m$ features (la notación de la sección 4) y $\alpha \geq 0$ es el hiperparámetro que controla cuánto penalizamos: valores más altos de $\alpha$ producen modelos más simples, y $\alpha = 0$ recupera la regresión sin regularizar. Fíjate en el factor $\tfrac{1}{2n}$ que scikit-learn incluye en la fórmula del Lasso pero no en la de Ridge: por eso los valores de `alpha` **no son comparables entre ambos modelos** (un `alpha=1` en Lasso frena muchísimo más que en Ridge), y por eso el código de abajo explora rangos distintos para cada uno.

Conceptualmente, la regularización es **sesgo añadido a propósito para reducir varianza**: aceptas que el modelo ya no pueda clavar el conjunto de entrenamiento (más sesgo) a cambio de que sus coeficientes no se disparen persiguiendo el ruido (menos varianza). De hecho, la receta de Albon para Ridge/Lasso se titula literalmente "Reducing Variance with Regularization".

| Tipo | Qué hace | Cuándo usarlo |
|---|---|---|
| **Ridge (L2)** | Encoge todos los pesos suavemente; ninguno llega exactamente a 0 | Crees que casi todas las features aportan algo; features correlacionadas |
| **Lasso (L1)** | Lleva pesos exactamente a 0 → selección automática de variables | Sospechas que muchas features sobran y quieres un modelo interpretable |
| **Elastic Net** | Mezcla L1 + L2 (parámetro `l1_ratio`) | No estás seguro, o hay grupos de features correlacionadas |

**Elastic Net en detalle.** Si quieres un equilibrio entre las penalizaciones de Ridge y Lasso, Elastic Net es simplemente una regresión que incluye ambas. En scikit-learn su costo es

$$J_{\text{ENet}}(\theta) = \frac{1}{2n}\,\text{RSS} + \alpha\,\rho \sum_j |\theta_j| + \frac{\alpha\,(1-\rho)}{2} \sum_j \theta_j^2$$

donde $\rho$ es `l1_ratio`: con $\rho = 1$ recuperas el Lasso puro y con $\rho = 0$ un Ridge. Su gran ventaja práctica aparece con **grupos de features correlacionadas**: el Lasso puro tiende a quedarse arbitrariamente con una del grupo y anular las demás (la elección depende del ruido de la muestra), mientras que la componente L2 de Elastic Net reparte el peso entre ellas de forma más estable.

```python
from sklearn.linear_model import Ridge, Lasso
from sklearn.datasets import load_diabetes

Xd, yd = load_diabetes(return_X_y=True)
Xd = StandardScaler().fit_transform(Xd)
alphas = np.logspace(-2, 2.3, 60)
coef_r = np.array([Ridge(alpha=a).fit(Xd, yd).coef_ for a in alphas])
coef_l = np.array([Lasso(alpha=a, max_iter=20000).fit(Xd, yd).coef_ for a in alphas])

fig, axes = plt.subplots(1, 2, figsize=(9.4, 3.2), sharey=True)
for ax, C, nombre in zip(axes, [coef_r, coef_l], ["Ridge (L2)", "Lasso (L1)"]):
    ax.plot(alphas, C, lw=1.5)
    ax.set(xscale="log", xlabel="alpha (fuerza del freno)", title=nombre)
axes[0].set_ylabel("valor del coeficiente")
plt.suptitle("Caminos de los coeficientes: L2 encoge, L1 apaga", y=1.03,
             weight="bold", fontsize=10)
plt.tight_layout(); plt.show()

n_cero = (np.abs(coef_l) < 1e-8).sum(axis=1)
print(f"Lasso con alpha={alphas[40]:.1f}: {n_cero[40]} de {Xd.shape[1]} coeficientes en 0 exacto")
```

**Salida**

```text
Lasso con alpha=8.2: 6 de 10 coeficientes en 0 exacto
```

![Caminos de los coeficientes en Ridge y Lasso](../../../assets/figuras/fig_p039_1.png)

*Figura 7.1 — Caminos de los coeficientes al aumentar alpha (eje x logarítmico) para Ridge (L2, izquierda) y Lasso (L1, derecha) sobre las 10 variables de diabetes. En Ridge todas las líneas se encogen suavemente hacia cero sin tocarlo; en Lasso las líneas se "apagan" una a una hasta quedar clavadas en cero exacto.*

Cómo leer estos *coefficient paths*: cada línea es un coeficiente y el eje x (logarítmico) es la fuerza del freno. En Ridge, todas las líneas convergen suavemente hacia cero sin tocarlo jamás; en Lasso, las líneas se van **apagando una a una** — el orden en que mueren es, de hecho, un ranking implícito de importancia de las variables. Este es exactamente el efecto que Albon describe con el dataset de Boston: con `Lasso(alpha=0.5)` muchos coeficientes ya son 0, y con `alpha=10` *ninguna* feature sobrevive — el modelo degenera a predecir la media.

:::tip[NIVEL EXPERTO]
α se elige con validación cruzada (`RidgeCV`, `LassoCV`). Regularizar exige estandarizar primero: la penalización compara tamaños de coeficientes, y estos dependen de la escala de cada feature. Ojo con sklearn: en `LogisticRegression` el parámetro es C = 1/α (¡C grande = menos regularización!) y viene activada por defecto con L2. Conexión con la sección 4: subir α aumenta el sesgo y reduce la varianza — la regularización es un dial directo sobre el trade-off. Albon lo formula igual: como el valor de un coeficiente depende en parte de la escala de su feature, y en los modelos regularizados todos los coeficientes se suman juntos en la penalización, **hay que estandarizar antes de entrenar** — si no, la feature expresada en millones (valores pequeños, coeficiente grande) recibiría un freno injustamente mayor que la misma variable en euros (valores grandes, coeficiente minúsculo que la penalización apenas toca).
:::

**Ampliación — elegir α sin adivinar.** scikit-learn incluye versiones con validación cruzada integrada de estos modelos, mucho más eficientes que un grid search genérico porque explotan la estructura del algoritmo. El atributo `alpha_` expone el valor ganador:

```python
from sklearn.linear_model import RidgeCV, LassoCV, ElasticNetCV

ridge_cv = RidgeCV(alphas=np.logspace(-2, 3, 50)).fit(Xd, yd)
lasso_cv = LassoCV(alphas=np.logspace(-3, 1, 50), cv=5, max_iter=20000).fit(Xd, yd)
print(f"alpha óptimo Ridge (LOOCV interna): {ridge_cv.alpha_:.3f}")
print(f"alpha óptimo Lasso (5-fold CV):     {lasso_cv.alpha_:.3f}")
print(f"features que sobreviven al Lasso:   {(np.abs(lasso_cv.coef_) > 1e-8).sum()} de {Xd.shape[1]}")

enet_cv = ElasticNetCV(l1_ratio=[.1, .5, .7, .9, .95, 1.0], cv=5,
                       max_iter=20000).fit(Xd, yd)
print(f"ElasticNet: alpha={enet_cv.alpha_:.3f}, l1_ratio={enet_cv.l1_ratio_}")
```

**Salida**

```text
alpha óptimo Ridge (LOOCV interna): 1.758
alpha óptimo Lasso (5-fold CV):     0.075
features que sobreviven al Lasso:   9 de 10
ElasticNet: alpha=0.079, l1_ratio=1.0
```

Dos lecturas interesantes: con el α *óptimo* (no uno arbitrario) el Lasso solo descarta 1 de las 10 features de diabetes — la esparsidad agresiva del ejemplo anterior (`alpha=8.2`, 6 ceros) era un freno excesivo para estos datos. Y `ElasticNetCV` elige `l1_ratio=1.0`, es decir, decide por sí solo que aquí el Lasso puro es lo mejor: dejar que la validación cruzada escoja también la mezcla L1/L2 es la forma honesta de resolver el "no estoy seguro" de la tabla.

:::caution[ERROR TÍPICO]
Ajustar α probando valores "a mano" contra el conjunto de **test**. Eso convierte al test en un segundo conjunto de entrenamiento: el α elegido estará sobreajustado a esas observaciones concretas y la métrica final será optimista. Huyen lo advierte para cualquier hiperparámetro: ajustarlos contra el split de test es una forma de overfitting al test (Huyen, cap. 6). El protocolo correcto: α se elige con validación cruzada *dentro* del conjunto de entrenamiento (`RidgeCV`/`LassoCV`), y el test se toca una sola vez, al final.
:::

## 7.1 · Verla actuar: el polinomio grado 15, domado

Retomamos el polinomio de grado 15 de la sección de overfitting: 16 parámetros para ajustar ~20 puntos de entrenamiento, una receta segura para la catástrofe de varianza. La pregunta de esta clase: ¿podemos quedarnos con toda esa capacidad expresiva pero impedir que la use para memorizar ruido?

```python
rng4 = np.random.RandomState(SEMILLA)
f4 = lambda t: np.sin(1.5 * np.pi * t)
x4 = np.sort(rng4.rand(34)); y4 = f4(x4) + rng4.randn(34) * .25
x4t, x4v, y4t, y4v = train_test_split(x4, y4, test_size=.4, random_state=SEMILLA)
mallax = np.linspace(0, 1, 300)

m_sin = make_pipeline(PolynomialFeatures(15), LinearRegression()).fit(x4t[:, None], y4t)
m_con = make_pipeline(PolynomialFeatures(15), StandardScaler(),
                      Ridge(alpha=0.05)).fit(x4t[:, None], y4t)

fig, axes = plt.subplots(1, 2, figsize=(9.4, 3.0), sharey=True)
for ax, m, t in zip(axes, [m_sin, m_con],
                    ["grado 15 SIN regularizar", "grado 15 + Ridge(α=0.05)"]):
    ax.scatter(x4t, y4t, s=20, color=AZUL)
    ax.scatter(x4v, y4v, s=20, color=ROJO, marker="^")
    ax.plot(mallax, m.predict(mallax[:, None]), color=MORADO, lw=2)
    ax.plot(mallax, f4(mallax), color=GRIS, ls=":")
    ax.set_title(t); ax.set_ylim(-2, 2)
plt.tight_layout(); plt.show()

print("MSE validación sin reg:",
      round(mean_squared_error(y4v, m_sin.predict(x4v[:, None])), 3),
      "| con Ridge:",
      round(mean_squared_error(y4v, m_con.predict(x4v[:, None])), 3))
```

**Salida**

```text
MSE validación sin reg: 38.098 | con Ridge: 0.069
```

![Polinomio de grado 15 sin regularizar y con Ridge](../../../assets/figuras/fig_p040.png)

*Figura 7.2 — El mismo polinomio de grado 15 sin regularizar (izquierda) y con Ridge(α=0.05) (derecha): sin freno, la curva morada oscila violentamente para perseguir cada punto de entrenamiento (azul); con Ridge, la curva se pega a la función real (gris punteada) y generaliza bien sobre los puntos de validación (triángulos rojos).*

Un Ridge con un α minúsculo (0.05) reduce el MSE de validación **en un factor de ~550**. Merece la pena detenerse en dos detalles del pipeline:

- **El orden importa**: `PolynomialFeatures(15) → StandardScaler() → Ridge`. Las potencias $x, x^2, \dots, x^{15}$ viven en escalas brutalmente distintas (si $x \approx 0.5$, $x^{15} \approx 0.00003$), así que se estandariza *después* de generarlas y *antes* de regularizar — exactamente la condición que vimos en la caja anterior: la penalización solo es justa si todos los coeficientes compiten en la misma escala (Albon, cap. 13).
- **El escalador va dentro del pipeline**: divide primero, ajusta solo con train (ver §5).

:::tip[NIVEL EXPERTO]
Misma capacidad (grado 15), comportamiento opuesto: la penalización no recorta términos, recorta libertad. Otras dos regularizaciones que ya conoces sin ese nombre: el *early stopping* (parar cuando la validación deja de mejorar — regulariza redes y boosting limitando cuánto se ajusta) y el propio `max_depth` de un árbol. Regularizar es cualquier mecanismo que restrinja la complejidad efectiva. En deep learning la familia se amplía: el *weight decay* de las redes neuronales es esencialmente la penalización L2 aplicada en cada paso del descenso de gradiente, y por eso una de las cosas que se monitorizan durante el entrenamiento es la **norma de los pesos** — si haces weight decay y la norma no baja, algo va mal (Huyen, cap. 6). El *dropout* y la propia aleatoriedad del *bagging* (que "reduce varianza y ayuda a evitar el overfitting") pertenecen a la misma familia conceptual: restringir o promediar para no memorizar.
:::

:::note[CONCEPTO CLAVE]
Regularizar es la *cura*; antes necesitas el *diagnóstico*. En la práctica profesional el overfitting se detecta monitorizando las **curvas de pérdida del split de entrenamiento y de cada split de evaluación** durante el entrenamiento — si la de entrenamiento baja y la de validación sube, tienes varianza alta y la regularización es candidata, señala Huyen. Dos hábitos que la acompañan: antes de regularizar nada, comprueba que el modelo puede sobreajustar un lote pequeño (ver §12.5); y añade regularización y componentes gradualmente, empezando por el modelo más simple (ver §8.2).
:::

## 7.2 · La geometría de L1 vs L2: por qué el LASSO crea ceros

En 7.1 usamos Ridge para domar un polinomio. Pero hay dos formas de regularizar y la diferencia entre ellas es geométrica, no de grado. Ambas minimizan el error más una penalización al tamaño de los coeficientes; lo único que cambia es cómo se mide ese tamaño:

Ridge penaliza el cuadrado de cada coeficiente (norma L2); el LASSO penaliza su valor absoluto (norma L1). Esa diferencia minúscula tiene una consecuencia enorme: el LASSO lleva coeficientes a exactamente cero, el Ridge solo los encoge. La razón se ve mirando la forma de la región de restricción. Penalizar equivale a buscar la mejor solución dentro de una región: para L2 esa región es un círculo (suave, sin esquinas); para L1 es un rombo con vértices justo sobre los ejes.

**Por qué "penalizar" equivale a "restringir a una región".** La formulación penalizada $\min_\theta \, \text{RSS} + \alpha \|\theta\|$ es matemáticamente equivalente (vía multiplicadores de Lagrange) a la formulación con restricción:

$$\min_\theta \; \text{RSS} \quad \text{sujeto a} \quad \|\theta\|_1 \le s \;\; \text{(L1)} \qquad \text{o} \qquad \|\theta\|_2^2 \le s \;\; \text{(L2)}$$

Cada α corresponde a un presupuesto $s$: subir α es encoger la región permitida. La "bola" L1 ($|\theta_1| + |\theta_2| \le s$) es un rombo; la bola L2 ($\theta_1^2 + \theta_2^2 \le s$) es un círculo. El siguiente gráfico construye exactamente esa imagen — y de paso usa `np.meshgrid`, la herramienta NumPy para evaluar una función sobre una malla 2D completa sin bucles explícitos, una o dos órdenes de magnitud más rápido que el equivalente en Python puro (McKinney, cap. 4):

```python
ols = np.array([1.5, 1.2])   # solución sin regularizar, fuera del origen
fig, (axA, axB) = plt.subplots(1, 2, figsize=(7.2, 3.3))
t = np.linspace(-1.6, 2.4, 250); T1, T2 = np.meshgrid(t, t)
# contornos elípticos de la pérdida (mínimo en OLS)
Z = 3*(T1-ols[0])**2 + 1*(T2-ols[1])**2 + 1.5*(T1-ols[0])*(T2-ols[1])
for ax, tipo in [(axA, "L1"), (axB, "L2")]:
    ax.contour(T1, T2, Z, levels=8, colors=GRIS, linewidths=.6, alpha=.7)
    if tipo == "L1":
        ax.add_patch(plt.Polygon([(1,0),(0,1),(-1,0),(0,-1)], closed=True,
                                  fill=True, fc=AZUL, alpha=.25, ec=AZUL, lw=2))
        ax.scatter([0],[1], color=ROJO, s=90, zorder=5)
        ax.annotate(r"toca en un vértice: $\theta_1=0$", (0,1), (-1.5,1.7),
                    fontsize=7.5, color=ROJO,
                    arrowprops=dict(arrowstyle="->", color=ROJO))
        ax.set_title("L1 (LASSO): región en rombo", fontsize=9)
    else:
        ax.add_patch(plt.Circle((0,0), 1, fill=True, fc=VERDE, alpha=.2, ec=VERDE, lw=2))
        ax.scatter([0.78],[0.63], color=ROJO, s=90, zorder=5)
        ax.annotate("toca fuera de los ejes:\nningún coeficiente es 0", (0.78,0.63),
                    (1.0,1.7), fontsize=7.5, color=ROJO,
                    arrowprops=dict(arrowstyle="->", color=ROJO))
        ax.set_title("L2 (Ridge): región en círculo", fontsize=9)
    ax.scatter(*ols, color="k", s=40, zorder=5)
    ax.annotate("OLS", ols, (ols[0]+0.1, ols[1]+0.1), fontsize=8)
    ax.axhline(0, color="k", lw=.5); ax.axvline(0, color="k", lw=.5)
    ax.set(xlim=(-1.7,2.5), ylim=(-1.7,2.3), aspect="equal",
           xlabel=r"$\theta_1$", ylabel=r"$\theta_2$")
plt.tight_layout(); plt.show()
```

![Geometría de las regiones de restricción L1 y L2](../../../assets/figuras/fig_p042.png)

*Figura 7.3 — Geometría de la restricción: el rombo del LASSO (izquierda, azul) y el círculo del Ridge (derecha, verde) frente a los contornos elípticos del error con mínimo en la solución OLS (punto negro). El contorno toca el rombo en un vértice sobre el eje (θ₁ = 0, punto rojo), mientras que toca el círculo fuera de los ejes: ningún coeficiente se anula.*

Los contornos grises son curvas de error igual; la solución regularizada es el primer punto donde un contorno toca la región. El rombo del LASSO tiene esquinas sobre los ejes, y los contornos tienden a tocarlas primero — y en una esquina, una de las coordenadas vale cero. El círculo del Ridge no tiene esquinas, así que el contacto ocurre casi siempre fuera de los ejes y ningún coeficiente se anula.

**La misma idea en una dimensión (intuición de derivadas).** Mira las dos penalizaciones cerca de $\theta = 0$. La penalización L2, $\alpha\theta^2$, tiene derivada $2\alpha\theta$: cuando $\theta$ ya es pequeño, el empujón hacia cero es proporcionalmente pequeño — el coeficiente se acerca a cero asintóticamente pero nunca llega (decae geométricamente). La penalización L1, $\alpha|\theta|$, tiene pendiente constante $\pm\alpha$ *sin importar lo pequeño que sea* $\theta$: el empujón no se debilita, así que si la evidencia de los datos a favor de esa variable es menor que α, el coeficiente cruza hasta cero exacto y se queda clavado ahí (la función $|\theta|$ tiene una "esquina" en 0 que actúa como trampa). Esquinas en la bola y esquina en la función de penalización son dos caras de la misma propiedad. Y en dimensión alta el efecto se *amplifica*: la bola L1 en $m$ dimensiones tiene vértices sobre cada eje y aristas sobre cada subespacio de coordenadas, así que hay muchísimos "puntos con ceros" donde los contornos pueden tocar primero.

:::tip[NIVEL EXPERTO]
**Interpretación bayesiana**: regularizar equivale a poner una distribución *a priori* sobre los coeficientes y maximizar la probabilidad a posteriori (estimación MAP). Ridge corresponde a un prior **gaussiano** $\theta_j \sim \mathcal{N}(0, \tau^2)$: tomar $-\log$ de la densidad gaussiana produce exactamente el término $\sum\theta_j^2$, y α resulta ser el cociente entre la varianza del ruido y la del prior — "creo de antemano que los coeficientes son pequeños y ninguno especial". Lasso corresponde a un prior de **Laplace** $p(\theta_j) \propto e^{-|\theta_j|/b}$, cuya densidad tiene un pico afilado en 0: "creo de antemano que la mayoría de coeficientes son *exactamente* cero". La esparsidad del LASSO no es un truco numérico, es una creencia previa codificada en la penalización.
:::

Verifiquémoslo con datos donde sabemos que solo 3 de 10 variables importan:

```python
from sklearn.linear_model import Lasso, Ridge

rng = np.random.default_rng(SEMILLA)
Xr = rng.standard_normal((100, 10))
theta_real = np.array([3.0, -2.0, 1.5, 0,0,0,0,0,0,0])   # 7 ceros
yr = Xr @ theta_real + rng.normal(0, 0.5, 100)

al_lasso = np.logspace(-3, 0, 40); al_ridge = np.logspace(-1, 3, 40)
cl = np.array([Lasso(alpha=a, max_iter=5000).fit(Xr, yr).coef_ for a in al_lasso])
cr = np.array([Ridge(alpha=a).fit(Xr, yr).coef_ for a in al_ridge])

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.2, 2.9))
for j in range(10):
    color = VERDE if theta_real[j] != 0 else GRIS
    ax1.plot(al_lasso, cl[:, j], color=color, lw=1.4)
    ax2.plot(al_ridge, cr[:, j], color=color, lw=1.4)
ax1.set(xscale="log", title="LASSO (L1): anula las irrelevantes",
        xlabel="alpha", ylabel="coeficiente")
ax2.set(xscale="log", title="Ridge (L2): encoge todas sin anular", xlabel="alpha")
ax1.axhline(0, color="k", lw=.6); ax2.axhline(0, color="k", lw=.6)
plt.tight_layout(); plt.show()

nz_l = np.sum(np.abs(Lasso(alpha=0.1, max_iter=5000).fit(Xr, yr).coef_) < 1e-8)
nz_r = np.sum(np.abs(Ridge(alpha=10).fit(Xr, yr).coef_) < 1e-8)
print(f"LASSO (alpha=0.1): {nz_l} de 10 coeficientes son EXACTAMENTE 0")
print(f"Ridge  (alpha=10): {nz_r} de 10 coeficientes son exactamente 0")
```

**Salida**

```text
LASSO (alpha=0.1): 6 de 10 coeficientes son EXACTAMENTE 0
Ridge  (alpha=10): 0 de 10 coeficientes son exactamente 0
```

![Caminos de coeficientes con 3 variables reales y 7 de ruido](../../../assets/figuras/fig_p043.png)

*Figura 7.4 — Caminos de los coeficientes con datos donde solo 3 de 10 variables importan (verdes) y 7 son ruido (grises): el LASSO (izquierda) mantiene las verdes y anula las irrelevantes al subir alpha; el Ridge (derecha) encoge todas las curvas hacia cero suavemente pero sin anular ninguna.*

:::note[CONCEPTO CLAVE]
Las líneas verdes son las 3 variables reales; las grises, las 7 de ruido. El LASSO empuja las grises a cero exacto una por una al subir alpha — hace selección automática de variables. El Ridge las encoge a todas suavemente pero ninguna llega a cero. Regla práctica de ISL: usa LASSO cuando sospechas que muchas variables sobran (quieres un modelo escueto e interpretable); usa Ridge cuando crees que todas aportan un poco, sobre todo con colinealidad (sección 8.5). ElasticNet combina ambas penalizaciones cuando no estás seguro. Albon coincide y añade un matiz de rendimiento: como regla muy general, **Ridge suele predecir ligeramente mejor que Lasso, pero Lasso produce modelos más interpretables** — con 100 features en la matriz, ajustando α puedes acabar usando solo las 10 más importantes, reduciendo varianza *y* ganando explicabilidad a la vez (Albon, cap. 13).
:::

**Ampliación — la regularización en clasificación: el parámetro C.** Todo lo anterior aplica igual a la regresión logística, pero con una trampa de notación que conviene grabarse de una vez para todo el manual: en la pérdida logística regularizada el término de penalización es el mismo ($\alpha\sum|\theta_j|$ para L1, $\alpha\sum\theta_j^2$ para L2), pero **sklearn lo parametriza al revés: C = 1/α, el inverso de la fuerza de regularización — C pequeño = mucha regularización** (Albon, cap. 16). Para reducir la varianza de una regresión logística se trata C como un hiperparámetro a ajustar; la clase `LogisticRegressionCV` lo hace eficientemente — su parámetro `Cs` acepta una lista de candidatos o un entero, en cuyo caso genera esa cantidad de valores en escala logarítmica. Su limitación: **no puede buscar sobre distintos tipos de penalización**; para explorar a la vez C y `penalty` (`'l1'` vs `'l2'`) hay que volver a `GridSearchCV`:

```python
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV
from sklearn.datasets import load_breast_cancer

Xc, yc = load_breast_cancer(return_X_y=True)
Xc = StandardScaler().fit_transform(Xc)   # también en clasificación: estandarizar antes

# Nota: en scikit-learn >= 1.8 'penalty' emite FutureWarning (deprecado);
# la API nueva usa l1_ratio (0.0 = L2, 1.0 = L1).
malla = {"C": np.logspace(-2, 2, 10), "penalty": ["l1", "l2"]}
busqueda = GridSearchCV(LogisticRegression(solver="liblinear"), malla, cv=5)
busqueda.fit(Xc, yc)
print(f"mejor combinación: C={busqueda.best_params_['C']:.2f}, "
      f"penalty={busqueda.best_params_['penalty']}",
      f"| accuracy media (5-fold): {busqueda.best_score_:.3f}")

# El mismo C con penalización L1: la esparsidad aparece también en clasificación
logit_l1 = LogisticRegression(penalty="l1", C=0.22, solver="liblinear").fit(Xc, yc)
n_cero = (np.abs(logit_l1.coef_.ravel()) < 1e-8).sum()
print(f"L1 con C=0.22: {n_cero} de {Xc.shape[1]} coeficientes en 0 exacto")
```

**Salida**

```text
mejor combinación: C=0.22, penalty=l2 | accuracy media (5-fold): 0.984
L1 con C=0.22: 19 de 30 coeficientes en 0 exacto
```

La búsqueda evalúa 10 valores de C × 2 penalizaciones × 5 folds = 100 modelos candidatos y se queda con el mejor. Nota cómo C = 0.22 < 1 significa *más* regularización que el `C=1.0` por defecto, y cómo con L1 la esparsidad reaparece intacta en clasificación: 19 de los 30 biomarcadores quedan fuera del modelo.

:::caution[ERROR TÍPICO]
Confundir las dos convenciones. En `Ridge`/`Lasso` el dial es α y **subirlo frena más**; en `LogisticRegression`/`SVC` el dial es C = 1/α y **subirlo frena menos**. Un clásico de examen (y de producción): alguien "aumenta la regularización" subiendo C y obtiene exactamente lo contrario. Recuerda además que `LogisticRegression` viene regularizada por defecto (L2, C=1.0): si quieres los coeficientes "de libro de texto" sin penalización, tienes que desactivarla explícitamente — y si reportas coeficientes sin haber estandarizado, su magnitud no es comparable entre features.
:::

:::note[PRACTÍCALO]
Repite el experimento de las 10 variables (3 reales, 7 de ruido) con dos cambios: (1) duplica una de las columnas reales (`Xr[:, 0]` copiada como columna 11) y observa a quién anula el Lasso — descubrirás que con features casi perfectamente correlacionadas la elección es arbitraria; (2) prueba `ElasticNet(l1_ratio=0.5)` sobre esos mismos datos y compara cómo reparte el peso entre las columnas gemelas. Después, ejecuta el pipeline de 7.1 quitando el `StandardScaler` y mira cuánto empeora el MSE: es la demostración más rápida de por qué se estandariza antes de regularizar.
:::

## Aplicaciones reales

*(Los casos son de Huyen, caps. 5-6, y Albon, cap. 13.)*

- **Datos anchos (m ≫ n)**: en genómica (miles de genes, decenas de pacientes), texto vectorizado (*bag-of-words* con decenas de miles de columnas) o *scoring* con cientos de variables de buró, la regresión sin regularizar ni siquiera tiene solución única. L1/Elastic Net son el estándar porque ajustan y seleccionan a la vez.
- **Sistemas de ML en producción**: tener demasiadas features no solo causa overfitting — multiplica las oportunidades de *data leakage*, aumenta la memoria y la latencia de inferencia y genera deuda técnica, porque cada feature inútil hay que mantenerla cuando cambia el pipeline de datos. En teoría la regularización L1 debería reducir a 0 el peso de las features que no ayudan; en la práctica, Huyen recomienda **eliminar explícitamente** las features que ya no son útiles en lugar de confiar solo en L1 — los modelos aprenden más rápido priorizando features buenas, y las definiciones de las eliminadas pueden almacenarse para reutilizarlas.
- **Modelos interpretables regulados**: en crédito, seguros o medicina, un Lasso que deja 8 variables de 200 produce un modelo que un auditor puede leer línea a línea — la esparsidad es un requisito de negocio, no solo estadístico (la lógica de "menos features es más fácil de explicar" de Albon).
- **Deep learning**: weight decay (L2) y early stopping son regularización de serie en casi todo entrenamiento moderno; por eso los tableros de *experiment tracking* monitorizan curvas de pérdida por split y normas de pesos durante el entrenamiento.
- **Colinealidad**: cuando dos features están muy correlacionadas, los coeficientes OLS pueden dispararse en direcciones opuestas (+1000 y −998). Ridge estabiliza esa solución repartiendo el peso — anticipo directo de la sección 8.5.

## Errores comunes y malinterpretaciones

*(Síntesis de Albon, caps. 13 y 16, y Huyen, caps. 5-6.)*

- **No estandarizar antes de regularizar.** La penalización suma todos los coeficientes juntos y el valor de cada uno depende de la escala de su feature; sin estandarizar, el freno castiga features por sus unidades, no por su utilidad.
- **Confundir α con C.** C = 1/α: C grande = poca regularización. Subir C "para regularizar más" es el error inverso exacto.
- **Comparar valores de `alpha` entre Ridge y Lasso.** scikit-learn normaliza el RSS con 1/(2n) en Lasso pero no en Ridge: el mismo número significa fuerzas de freno muy distintas.
- **Elegir α contra el conjunto de test.** Es overfitting del hiperparámetro al test; α se elige por validación cruzada dentro del entrenamiento.
- **Creer que el Lasso "encuentra las variables verdaderas".** Con features correlacionadas elige una del grupo de forma esencialmente arbitraria; la lista de supervivientes puede cambiar con otra muestra. Elastic Net mitiga esto.
- **Pensar que regularizar recorta términos del modelo.** Ridge sobre un polinomio de grado 15 mantiene los 16 términos; lo que recorta es la *libertad* de sus coeficientes (notas, 7.1).
- **Olvidar que `LogisticRegression` ya viene regularizada** (L2, C=1.0 por defecto): los coeficientes que reportas nunca son los de una logística "pura" salvo que lo desactives.
- **Tratar la regularización como exclusiva de modelos lineales.** Early stopping, `max_depth`, dropout, weight decay y bagging restringen la complejidad efectiva con la misma lógica (notas 7.1).

## Conexiones con otros temas

- **Sección 4 (trade-off sesgo-varianza)**: α es un dial directo sobre el trade-off — subirlo añade sesgo y quita varianza. La regularización es la materialización algorítmica de esa teoría.
- **Sección 5-6 (validación y selección de modelos)**: α y C son hiperparámetros y se eligen con CV (`RidgeCV`, `LassoCV`, `LogisticRegressionCV`, `GridSearchCV`); las versiones específicas de algoritmo son más rápidas que la búsqueda exhaustiva pero menos flexibles.
- **Sección 8.5 (colinealidad)**: Ridge es el tratamiento estándar para coeficientes inestables por features correlacionadas.
- **Pipelines y data leakage**: el `StandardScaler` debe vivir dentro del pipeline — divide primero, ajusta solo con train (ver §5).
- **Feature engineering / feature selection**: L1 es selección de variables *embedded* (dentro del entrenamiento); en producción se complementa con eliminación explícita de features inútiles y medición de importancia (XGBoost feature importance, SHAP).
- **Redes neuronales y boosting**: weight decay = L2; early stopping regulariza limitando iteraciones; el monitoreo de curvas de pérdida por split es la herramienta de diagnóstico.
- **Estadística bayesiana**: Ridge = prior gaussiano, Lasso = prior de Laplace; regularizar es declarar creencias previas sobre los coeficientes.

## Ideas clave para recordar

*(Síntesis de Albon, caps. 13 y 16, y Huyen, caps. 5-6.)*

- Regularizar = minimizar **error + α·(tamaño de los coeficientes)**: sesgo añadido a propósito para comprar reducción de varianza.
- **L2 (Ridge) encoge, L1 (Lasso) apaga**: el rombo L1 tiene vértices sobre los ejes (coeficientes exactamente 0); el círculo L2 no tiene esquinas (nadie llega a 0).
- La esparsidad de L1 tiene tres lecturas equivalentes: geométrica (vértices), analítica (pendiente constante de $|\theta|$ en 0) y bayesiana (prior de Laplace con pico en 0).
- **Estandarizar antes de regularizar**, siempre, y dentro del pipeline.
- α se elige con validación cruzada: `RidgeCV`, `LassoCV`, `ElasticNetCV`, `LogisticRegressionCV` — nunca contra el test.
- En clasificación el dial es **C = 1/α**: C pequeño = mucha regularización; `LogisticRegression` viene con L2 activada por defecto.
- Regla práctica: Ridge cuando todas las variables aportan algo (suele predecir un pelo mejor); Lasso cuando sobran muchas y quieres interpretabilidad; Elastic Net ante la duda o con grupos correlacionados.
- Misma capacidad, menos libertad: regularizar no recorta términos; early stopping, `max_depth`, dropout y weight decay son la misma idea con otros nombres.

## Preguntas de estudio

1. **Escribe las funciones de costo de Ridge y Lasso. ¿Cuál es la única diferencia formal entre ambas?**
   *Ambas minimizan RSS + penalización: Ridge añade $\alpha\sum\theta_j^2$ (L2) y Lasso añade $\alpha\sum|\theta_j|$ (L1). La única diferencia es cómo se mide el tamaño de los coeficientes: cuadrado vs valor absoluto (Albon, cap. 13).*

2. **¿Por qué el Lasso produce coeficientes exactamente cero y Ridge no?**
   *Geométricamente, la región de restricción L1 es un rombo con vértices sobre los ejes y los contornos de error tienden a tocar primero un vértice, donde alguna coordenada vale 0; el círculo L2 no tiene esquinas, así que el contacto cae fuera de los ejes. Analíticamente, $|\theta|$ mantiene pendiente constante α cerca de 0 (empuja hasta cruzar), mientras que la derivada de $\theta^2$ se desvanece cerca de 0.*

3. **¿Por qué es obligatorio estandarizar las features antes de regularizar?**
   *Porque la penalización suma y compara los tamaños de todos los coeficientes, y estos dependen de la escala de cada feature: sin estandarizar, el freno castigaría a las variables por sus unidades de medida y no por su aporte real.*

4. **En scikit-learn entrenas `LogisticRegression(C=100)` y `LogisticRegression(C=0.01)`. ¿Cuál está más regularizada y por qué?**
   *La de C=0.01: C es el inverso de la fuerza de regularización (C = 1/α), así que C pequeño = α grande = más freno.*

5. **¿Qué relación hay entre la regularización y el trade-off sesgo-varianza?**
   *α es un dial directo: subirlo añade sesgo (el modelo ya no puede ajustar tanto el entrenamiento) y reduce varianza (los coeficientes no persiguen el ruido). El objetivo es el α que minimiza el error de validación, no el de entrenamiento.*

6. **¿Cuándo preferirías Elastic Net sobre Lasso puro?**
   *Cuando hay grupos de features correlacionadas (el Lasso elige una arbitrariamente y anula el resto; la parte L2 reparte el peso de forma estable) o cuando no sabes si conviene L1 o L2 y prefieres que la CV elija la mezcla vía `l1_ratio`.*

7. **¿Cuál es la interpretación bayesiana de Ridge y Lasso?**
   *Son estimaciones MAP con distintos priors sobre los coeficientes: Ridge equivale a un prior gaussiano centrado en 0 ("todos los coeficientes son pequeños") y Lasso a un prior de Laplace con pico en 0 ("la mayoría de coeficientes son exactamente cero").*

8. **El polinomio de grado 15 con Ridge(α=0.05) pasó de MSE 38.1 a 0.069. ¿"Recortó" Ridge el grado del polinomio?**
   *No: mantiene los 16 términos y la misma capacidad nominal; lo que recorta es la libertad de los coeficientes (su tamaño), reduciendo la complejidad efectiva sin tocar la arquitectura.*

9. **Nombra tres mecanismos de regularización que no usan penalizaciones L1/L2.**
   *Early stopping (parar cuando la validación deja de mejorar), `max_depth` de un árbol y dropout/bagging — cualquier mecanismo que restrinja la complejidad efectiva regulariza (notas 7.1).*

10. **En un sistema en producción, ¿basta con L1 para deshacerse de las features inútiles?**
    *En teoría L1 reduce su peso a 0, pero en la práctica conviene eliminarlas explícitamente: los modelos aprenden más rápido sin ellas, y las features muertas siguen costando memoria, latencia y mantenimiento del pipeline (Huyen, cap. 5).*
