---
title: "14 · Árboles de decisión y métodos de ensamble (Clase 10)"
kicker: "Parte C · Los algoritmos del curso"
chapterMeta: "Clase 10 del curso · 8 figuras · 1 ejercicio"
---


## 14.1 · El bloque base: árboles de decisión

Un árbol parte el espacio con preguntas binarias (¿$x_j \le$ umbral?) eligiendo en cada nodo la partición que más purifica los hijos según un criterio: la impureza de Gini ($1 - \sum_k p_k^2$) o la entropía ($-\sum_k p_k \log p_k$). Es no lineal, no necesita escalado y es interpretable… pero un árbol profundo memoriza: bajo sesgo, altísima varianza. Esa debilidad es exactamente lo que los ensambles explotan.

Antes de entrar en materia, fijemos el vocabulario que usaremos toda la clase. Los algoritmos basados en árboles son una familia amplia de métodos supervisados **no paramétricos** que sirven tanto para clasificación como para regresión: cada regla de decisión ("¿ancho de pétalo ≤ 0.8?") vive en un **nodo de decisión**, de cada regla salen **ramas** hacia nuevos nodos, y una rama que termina sin más preguntas es una **hoja** (Albon, cap. 14). El resultado se parece a un árbol invertido: la primera pregunta arriba, las hojas abajo. Una de las razones de su popularidad es justamente que el modelo entero se puede dibujar y leer — es de lo más interpretable que existe en machine learning.

:::note[CONCEPTO CLAVE]
Plan de la clase: votación por mayoría (la moda de varios modelos), bagging (paralelo: reducir varianza), boosting (secuencial: reducir sesgo) y bosques aleatorios. La idea madre: errores de modelos diversos y más-o-menos independientes se cancelan al agregarlos. Huyen lo cuantifica con un ejemplo memorable: tres clasificadores de spam, cada uno con 70% de accuracy e **incorrelados** entre sí. El voto por mayoría acierta si al menos dos aciertan: $P(\text{los tres aciertan}) = 0.7^3 = 0.343$, $P(\text{exactamente dos aciertan}) = 3 \times (0.7^2 \times 0.3) = 0.441$. Total: $0.343 + 0.441 = 0.784$ — el ensamble sube de 70% a **78.4%** sin entrenar nada nuevo. La letra pequeña: el cálculo solo vale si los clasificadores no están correlacionados; si los tres se equivocan siempre en los mismos correos, votar no aporta nada. De ahí la regla práctica: **cuanto menos correlación entre los modelos base, mejor el ensamble**, y por eso conviene combinar modelos de naturalezas distintas (Huyen, cap. 6).
:::

### Gini vs entropía, con números

Las dos medidas de impureza más usadas para clasificación tienen forma cerrada. Para un nodo $t$ con $C$ clases y proporciones $p_k$:

$$G(t) = 1 - \sum_{k=1}^{C} p_k^2 \qquad\qquad H(t) = -\sum_{k=1}^{C} p_k \log_2 p_k$$

La impureza de Gini es el criterio por defecto de `DecisionTreeClassifier` en scikit-learn: mide la probabilidad de clasificar mal un ejemplo si lo etiquetáramos al azar según las proporciones del nodo. La entropía mide la "sorpresa" promedio en bits. Ambas valen 0 en un nodo puro (todas las observaciones de una clase) y alcanzan su máximo cuando las clases están al 50/50 — Gini llega a 0.5 y la entropía a 1.0 en el caso binario. El proceso de buscar la regla que más reduce la impureza se repite recursivamente hasta que todas las hojas son puras o se alcanza algún criterio de parada.

```python
def gini(p):    return 1 - p**2 - (1-p)**2
def entropia(p):
    p = np.clip(p, 1e-12, 1-1e-12)
    return -(p*np.log2(p) + (1-p)*np.log2(1-p))
p = np.linspace(0, 1, 200)
fig, axes = plt.subplots(1, 2, figsize=(9.4, 2.9))
axes[0].plot(p, gini(p), color=AZUL, lw=2, label="Gini")
axes[0].plot(p, entropia(p), color=MORADO, lw=2, label="entropía")
axes[0].set(title="Impureza de un nodo según p(clase 1)",
            xlabel="proporción de la clase 1", ylabel="impureza")
axes[0].legend(fontsize=8)
# Ejemplo numérico: nodo con 10 ejemplos (6 vs 4) partido en dos hijos
padre = gini(0.6)
hijo_izq, hijo_der = gini(5/6), gini(1/4)              # 6 ejemplos | 4 ejemplos
ganancia = padre - (6/10)*hijo_izq - (4/10)*hijo_der
axes[1].bar(["padre\n(6,4)", "hijo izq\n(5,1)", "hijo der\n(1,3)"],
            [padre, hijo_izq, hijo_der], color=[GRIS, VERDE, NARANJA])
axes[1].set_title(f"Ganancia de la partición = {ganancia:.3f}")
plt.tight_layout(); plt.show()
print(f"Gini padre {padre:.3f} -> hijos ponderados "
      f"{(6/10)*hijo_izq + (4/10)*hijo_der:.3f}: el árbol elige el corte que "
      f"maximiza esta caída")
```

**Salida**

```text
Gini padre 0.480 -> hijos ponderados 0.317: el árbol elige el corte que maximiza esta caída
```

![Curvas de impureza Gini y entropía, y barras de la ganancia de una partición](../../../assets/figuras/fig_p071.png)

*Figura 14.1 — Izquierda: impureza de Gini (azul) y entropía (morado) en función de la proporción de la clase 1; ambas valen 0 en nodos puros y alcanzan su máximo en el 50/50 (0.5 y 1.0 respectivamente). Derecha: el nodo padre (6,4) con Gini 0.48 frente a sus hijos (5,1) y (1,3), más puros — la ganancia de la partición es 0.163.*

Sigamos el cálculo a mano, porque es el tipo de cuenta que cae en examen. El nodo padre tiene 10 ejemplos (6 de la clase 0, 4 de la clase 1):

$$G(\text{padre}) = 1 - 0.6^2 - 0.4^2 = 1 - 0.36 - 0.16 = 0.480$$

Tras el corte, el hijo izquierdo recibe 6 ejemplos (5, 1) y el derecho 4 ejemplos (1, 3):

$$G(\text{izq}) = 1 - \left(\tfrac{5}{6}\right)^2 - \left(\tfrac{1}{6}\right)^2 \approx 0.278 \qquad G(\text{der}) = 1 - \left(\tfrac{1}{4}\right)^2 - \left(\tfrac{3}{4}\right)^2 = 0.375$$

La impureza ponderada de los hijos es $\frac{6}{10}(0.278) + \frac{4}{10}(0.375) \approx 0.317$, así que la ganancia de la partición es $0.480 - 0.317 = 0.163$. Si repites la cuenta con entropía obtienes $H(\text{padre}) \approx 0.971$, hijos ponderados $\approx 0.715$ y ganancia $\approx 0.256$: números distintos, **misma decisión** — en la práctica Gini y entropía eligen cortes casi idénticos, y Gini se prefiere por defecto porque evita calcular logaritmos (es más barata). Si quieres usar entropía, basta el parámetro `criterion`:

```python
# Adicional: cambiar el criterio de impureza (Albon, cap. 14)
arbol_entropia = DecisionTreeClassifier(criterion="entropy",
                                        random_state=SEMILLA).fit(Xm, ym)
# El árbol también da probabilidades por clase, no solo la etiqueta:
print(arbol_entropia.predict_proba(Xm[:1]))   # proporciones de la hoja donde cae
```

Dos extensiones que conviene conocer aunque la clase se centre en clasificación. Primera: los árboles también hacen **regresión** (`DecisionTreeRegressor`); la mecánica es idéntica pero, en lugar de reducir Gini o entropía, cada corte se evalúa por cuánto reduce el error cuadrático medio $\mathrm{MSE} = \frac{1}{n}\sum_i (y_i - \hat{y}_i)^2$ dentro de los nodos hijos, y la predicción de una hoja es la media de sus ejemplos. Segunda: `predict_proba` en un árbol devuelve las proporciones de clase de la hoja donde cae el ejemplo — útil para las curvas ROC de la sección de evaluación, pero ten en cuenta que un árbol profundo da probabilidades extremas (0 o 1) porque sus hojas son puras.

### Ver el árbol por dentro y el efecto de la profundidad

```python
from sklearn.tree import plot_tree
arbol_iris = DecisionTreeClassifier(max_depth=2,
                                    random_state=SEMILLA).fit(X2_ir, y_ir)
fig, ax = plt.subplots(figsize=(8.6, 3.4))
plot_tree(arbol_iris, feature_names=["largo pétalo", "ancho pétalo"],
          class_names=["setosa", "versicolor", "virginica"], filled=True,
          impurity=True, fontsize=8, ax=ax)
ax.set_title("El árbol es 100% legible: cada nodo es una pregunta")
plt.tight_layout(); plt.show()
fig, axes = plt.subplots(1, 3, figsize=(9.8, 2.9))
for ax, d in zip(axes, [2, 5, None]):
    a = DecisionTreeClassifier(max_depth=d, random_state=SEMILLA).fit(Xm, ym)
    frontera_decision(a, Xm, ym, ax=ax,
                      titulo=f"max_depth={d} · acc={a.score(Xm, ym):.2f}")
plt.tight_layout(); plt.show()
```

![Árbol de decisión de profundidad 2 sobre iris dibujado con plot_tree](../../../assets/figuras/fig_p072.png)

*Figura 14.2 — El árbol de profundidad 2 sobre iris, 100% legible: la raíz pregunta si largo pétalo ≤ 2.45 y su rama True aísla perfectamente las 50 setosas (gini = 0.0); la segunda regla, ancho pétalo ≤ 1.75, separa versicolor (49 de 54) de virginica (45 de 46).*

![Fronteras de decisión del árbol con max_depth 2, 5 y None](../../../assets/figuras/fig_p072_1.png)

*Figura 14.3 — Efecto de la profundidad en la frontera de decisión sobre las dos lunas: con max_depth=2 la frontera es tosca (acc 0.91), con 5 se ajusta bien (0.96) y con None aparecen islitas rectangulares que memorizan puntos sueltos hasta acc 1.00 en entrenamiento — la firma visual de la varianza alta.*

Aprende a **leer un nodo**, porque es lo que hace único al árbol frente a casi cualquier otro modelo. Cada caja muestra: la regla de decisión, la impureza de Gini del nodo, cuántas observaciones llegan a él, cómo se reparten por clase y qué clase se predeciría si nos detuviéramos ahí. Albon ilustra esta lectura con el iris completo: la raíz pregunta si el ancho de pétalo es ≤ 0.8 — esa **única regla aísla perfectamente las 50 setosas** — y una segunda regla sobre la misma feature (ancho de pétalo ≤ 1.75) basta para clasificar correctamente 144 de las 150 flores. Esa lectura directa ya te dice, antes de calcular nada, que el ancho de pétalo es una feature importantísima — intuición que formalizaremos en 14.7. Si necesitas exportar el árbol para un informe, scikit-learn permite volcarlo a formato DOT con `export_graphviz` y de ahí a PDF o PNG; `plot_tree`, que usamos aquí, es la vía moderna sin dependencias externas.

:::caution[ERROR TÍPICO]
El panel `max_depth=None` tiene accuracy 1.00 en entrenamiento: cada islita de la frontera es una hoja memorizando puntos de ruido. Esa accuracy es la trampa de evaluar donde entrenaste (sección 5) y la firma visual de la varianza alta. Frenos del árbol: `max_depth`, `min_samples_leaf`, `min_samples_split`, o la poda `ccp_alpha` — o, mejor, dejar el árbol salvaje y promediar muchos: el bosque de la siguiente subsección.
:::

El catálogo completo de frenos merece una tabla, porque en la práctica son la primera línea de defensa contra el overfitting de un árbol solitario:

| Parámetro | Qué controla | Efecto al restringirlo |
|---|---|---|
| `max_depth` | Profundidad máxima; con `None` crece hasta hojas puras | Poda "vertical": menos cortes anidados, menos varianza |
| `min_samples_split` | Mínimo de observaciones en un nodo para poder partirlo (entero o fracción) | Evita partir nodos ya pequeños |
| `min_samples_leaf` | Mínimo de observaciones que debe retener cada hoja | Prohíbe hojas-isla de 1–2 puntos (las que memorizan ruido) |
| `max_leaf_nodes` | Número máximo de hojas | Limita la complejidad total del árbol |
| `min_impurity_decrease` | Ganancia mínima exigida para aceptar un corte | Descarta cortes que purifican "de chiripa" |
| `ccp_alpha` | Poda de coste-complejidad a posteriori | Penaliza árboles grandes, como una regularización |

La intuición que une todos: **árboles más superficiales son modelos más simples y por tanto de menor varianza**. En la práctica, `max_depth` y `min_samples_leaf` resuelven la mayoría de los casos; el resto son afinados finos.

### La ganancia de información, con su fórmula (Quinlan)

En 14.1 dijimos que el árbol elige el corte que 'más purifica'. La medida exacta — la que Quinlan introdujo en ID3 y que ESL formaliza — es la **ganancia de información**: la impureza del nodo padre menos la impureza promedio de los hijos, ponderada por cuántos ejemplos cae en cada uno:

$$\mathrm{IG}(D_{padre}, \text{corte}) \;=\; I(D_{padre}) \;-\; \frac{n_{izq}}{n}\, I(D_{izq}) \;-\; \frac{n_{der}}{n}\, I(D_{der})$$

donde $I$ es Gini o entropía. El árbol prueba todos los cortes posibles de todas las features y se queda con el de mayor IG; luego repite en cada hijo. Es un algoritmo codicioso (greedy): optimiza el mejor corte local sin mirar si una combinación de cortes peores daría un árbol globalmente mejor — por eso no garantiza el árbol óptimo, que es un problema NP-difícil. Verifiquémoslo eligiendo el mejor corte de una feature a mano:

```python
def info_gain(y_padre, mascara, criterio="gini"):
    def imp(y):
        if len(y) == 0: return 0.0
        p = np.bincount(y, minlength=2) / len(y)
        if criterio == "gini": return 1 - (p**2).sum()
        p = p[p > 0]; return -(p * np.log2(p)).sum()      # entropía
    n = len(y_padre)
    izq, der = y_padre[mascara], y_padre[~mascara]
    return imp(y_padre) - (len(izq)/n)*imp(izq) - (len(der)/n)*imp(der)
# Feature continua: probar cada umbral candidato y elegir el de mayor IG
rng = np.random.default_rng(SEMILLA)
x_f = np.concatenate([rng.normal(2, 1, 40), rng.normal(6, 1, 40)])
y_f = np.array([0]*40 + [1]*40)
umbrales = np.linspace(x_f.min(), x_f.max(), 100)
ganancias = [info_gain(y_f, x_f <= u) for u in umbrales]
mejor_u = umbrales[int(np.argmax(ganancias))]
fig, ax = plt.subplots(figsize=(7.0, 2.8))
ax.plot(umbrales, ganancias, color=MORADO, lw=2)
ax.axvline(mejor_u, color=VERDE, ls="--", lw=1.4)
ax.set(title=f"Ganancia de información vs umbral · mejor corte en x ≤ {mejor_u:.2f}",
       xlabel="umbral candidato", ylabel="information gain")
plt.tight_layout(); plt.show()
print(f"el árbol partiría en x ≤ {mejor_u:.2f} (IG máximo = {max(ganancias):.3f})")
```

**Salida**

```text
el árbol partiría en x ≤ 4.19 (IG máximo = 0.500)
```

![Curva de ganancia de información frente al umbral candidato](../../../assets/figuras/fig_p073_1.png)

*Figura 14.4 — Ganancia de información para cada umbral candidato de la feature continua: la curva sube desde casi 0 en los extremos hasta una meseta cerca de 0.5 entre las dos nubes gaussianas, y la línea discontinua verde marca el mejor corte en x ≤ 4.19 (IG = 0.500, el máximo teórico para un padre 50/50).*

Fíjate en el detalle computacional: para una feature continua, los únicos umbrales que merece la pena probar son los puntos medios entre valores consecutivos ordenados — por eso el coste de entrenar un árbol es manejable ($O(m \cdot n \log n)$ aproximadamente, con $m$ features y $n$ ejemplos) aunque "pruebe todos los cortes". Y nota que el IG máximo del ejemplo es 0.500, que es exactamente la impureza Gini del padre (clases 50/50): el corte en $x \le 4.19$ deja los dos hijos casi puros, así que la ganancia se acerca al máximo teórico posible.

:::note[CONCEPTO CLAVE]
El que la búsqueda sea codiciosa explica dos cosas que ya viste: por qué árboles distintos salen de datos casi iguales (un cambio pequeño altera el primer corte y todo lo de abajo cambia → varianza alta, sección 14.1) y por qué los ensambles ayudan tanto justamente con árboles: promediar muchas búsquedas codiciosas distintas se acerca a la solución que ninguna encuentra sola.
:::

## 14.2 · Bagging y Random Forest

Bagging (Bootstrap AGGregatING): entrena cada modelo sobre una muestra bootstrap (muestreo con reemplazo del mismo tamaño $n$) y agrega por voto (clasificación) o promedio (regresión). El muestreo con reemplazo garantiza que cada bootstrap se construye con independencia de los demás — esa independencia es la materia prima de la diversidad que el ensamble necesita (Huyen, cap. 6). Random Forest = bagging de árboles + un segundo nivel de azar:

:::note[DE LAS DIAPOSITIVAS]
«Bagging de árboles de decisión, pero además se hace muestreo de los features en cada nodo del árbol»: en cada partición solo se consideran log₂(m)+1 características elegidas al azar. Eso **descorrelaciona** los árboles (si una feature dominante apareciera siempre, todos los árboles serían parecidos y votar no aportaría). La predicción es el voto de cada árbol ajustado (puede ser ponderado). Variante de la clase: **ExtraTrees** — todos los árboles ven el dataset completo (sin bootstrap) pero los puntos de corte se generan al azar y se elige el mejor, aún más aleatorio y rápido.
:::

¿Por qué promediar reduce varianza, exactamente? Si tienes $B$ estimadores con varianza individual $\sigma^2$ y correlación promedio $\rho$ entre pares, la varianza del promedio es

$$\mathrm{Var}\!\left(\frac{1}{B}\sum_{b=1}^{B} \hat{f}_b\right) \;=\; \rho\,\sigma^2 + \frac{1-\rho}{B}\,\sigma^2$$

El segundo término muere al crecer $B$ (más árboles, gratis), pero el primero **no**: queda un suelo de varianza $\rho\sigma^2$ que solo baja si reduces la correlación entre árboles. Esa es la justificación matemática del muestreo de features en cada nodo: el bootstrap solo no descorrelaciona lo suficiente (los árboles seguirían eligiendo la misma feature dominante en la raíz); restringir las features candidatas ataca directamente a $\rho$. ExtraTrees lleva la idea un paso más allá aleatorizando también los umbrales.

Una consecuencia práctica documentada desde el trabajo original de Breiman: el bagging mejora sobre todo a los métodos **inestables** — árboles de decisión, redes neuronales, selección de variables en regresión lineal — precisamente porque su alta varianza deja mucho que cancelar; en cambio puede degradar ligeramente a métodos **estables** como k-NN, donde no hay varianza que recortar y el remuestreo solo añade ruido, recuerda Huyen. Moraleja: bagging no es magia universal, es un tratamiento específico contra la varianza.

En scikit-learn, los parámetros de `RandomForestClassifier` que de verdad importan (Albon, cap. 14):

- `n_estimators`: cuántos árboles. Más árboles nunca sobreajustan por sí mismos (solo estabilizan el promedio); el límite es el tiempo de cómputo.
- `max_features`: cuántas features candidatas por nodo. Admite entero (número), float (fracción) o `"sqrt"` ($\sqrt{m}$, el valor por defecto para clasificación, en el mismo espíritu que el log₂(m)+1 de la diapositiva). Es **el** mando de la descorrelación.
- `bootstrap`: si las muestras se toman con reemplazo (por defecto `True`) o sin él.
- `n_jobs=-1`: como entrenamos cientos de árboles independientes, conviene usar todos los núcleos disponibles — el bagging es vergonzosamente paralelo.

Y un truco de mundo real que el bosque hereda de los árboles: si tus clases están muy desbalanceadas, `class_weight="balanced"` repondera automáticamente cada clase de forma inversamente proporcional a su frecuencia, con pesos $w_j = \frac{n}{k\, n_j}$ donde $n$ es el total de observaciones, $k$ el número de clases y $n_j$ las observaciones de la clase $j$. Con 110 observaciones repartidas 10/100, la clase minoritaria pesa $110/(2 \times 10) = 5.5$ y la mayoritaria $110/(2 \times 100) = 0.55$: diez veces más atención a la clase rara sin tocar los datos.

```python
# Adicional: bosque con clases desbalanceadas (Albon, cap. 14)
rf_bal = RandomForestClassifier(n_estimators=200, class_weight="balanced",
                                n_jobs=-1, random_state=SEMILLA)
# cada ejemplo de la clase minoritaria cuenta n/(k·n_j) veces en la impureza
```

:::tip[NIVEL EXPERTO]
La pregunta de la diapositiva — ¿cuántas instancias únicas quedan en cada bootstrap? — tiene respuesta elegante: la probabilidad de que una instancia NO salga en $n$ extracciones es $(1-1/n)^n \to e^{-1} \approx 36.8\%$, así que cada árbol ve ≈ 63.2% de instancias únicas. El 36.8% restante (**out-of-bag**) sirve como validación gratuita: `oob_score=True` en sklearn. El mecanismo exacto: para cada observación, el bosque compara su valor real con la predicción agregada de **solo los árboles que no la vieron** al entrenar; el score global resultante es una alternativa legítima a la validación cruzada — sin particionar nada y sin coste extra de entrenamiento. Es especialmente valioso cuando los datos son pocos y no quieres sacrificar un 20% para validación.
:::

## 14.3 · Boosting: AdaBoost y Gradient Boosting

Boosting es secuencial: «entrenar muchos clasificadores débiles (alto sesgo) y esforzarse más en las instancias que han sido difíciles» (adaptación a residuos).

**AdaBoost** (Freund y Schapire, 1997), tal como lo resume la diapositiva: inicialice un vector de pesos uniforme sobre las $n$ instancias; en cada ronda, aprenda un clasificador débil con la pérdida de cada ejemplo multiplicada por su peso, incremente el peso de las instancias mal clasificadas y al final prediga con votación ponderada de todos los débiles. Desglosado en pasos (Albon, cap. 14; Huyen, cap. 6):

1. Asigna a cada observación $x_i$ un peso inicial $w_i = \frac{1}{n}$.
2. Entrena un modelo débil (casi siempre un árbol de profundidad 1, un *stump*) sobre los datos ponderados.
3. **Aumenta** el peso de las observaciones mal clasificadas y reduce el de las bien clasificadas, de modo que la siguiente ronda se concentre en lo difícil.
4. Entrena el siguiente débil sobre los datos reponderados — ahora los pesos reflejan cómo clasifica el **ensamble acumulado**, no solo el último modelo.
5. Repite hasta agotar las rondas o clasificar perfectamente.
6. La predicción final es la combinación ponderada de todos los débiles: **los que tuvieron menor error de entrenamiento reciben más peso en el voto** — eso es exactamente lo que veremos en `estimator_weights_` en 14.4.

*Nota de contraste entre fuentes*: la edición impresa de Albon (receta 14.10) enuncia los pasos 3a/3b al revés — dice que los pesos de las observaciones bien clasificadas aumentan. Es una errata conocida del libro: la formulación canónica de Freund y Schapire, la de las diapositivas y la de Huyen coinciden en que son las **mal clasificadas** las que ganan peso; de lo contrario el algoritmo se concentraría en lo que ya domina y nunca corregiría sus errores. Quédate con la versión de las notas.

**Gradient Boosting** (Friedman, 2001) generaliza: ya no hay pesos sobre instancias; cada nuevo modelo $h_j$ se ajusta contra el **pseudo-residuo** — el gradiente negativo de una pérdida diferenciable $L(y, \hat{y})$ evaluado en el modelo acumulado:

$$r_i^{(j)} \;=\; -\left[\frac{\partial\, L\big(y_i, F(x_i)\big)}{\partial\, F(x_i)}\right]_{F = F_{j-1}} \qquad\qquad F_j(x) \;=\; F_{j-1}(x) + \eta\, h_j(x)$$

Con pérdida cuadrática el pseudo-residuo es literalmente el error $y - \hat{y}$: cada árbol nuevo aprende a corregir lo que el ensamble aún no explica. Es descenso de gradiente, pero en el espacio de funciones — y por eso la generalización es tan poderosa: cambiando $L$ obtienes regresión robusta (pérdida absoluta o Huber), clasificación (pérdida logística) o ranking, todo con la misma maquinaria de "ajustar árboles a gradientes" — Huyen lo describe como construir el modelo por etapas permitiendo optimizar cualquier pérdida diferenciable. El factor $\eta$ (`learning_rate`) encoge cada paso: es la regularización característica del boosting, y enseguida veremos cómo se compensa con el número de rondas.

```python
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
arbol = DecisionTreeClassifier(random_state=SEMILLA).fit(Xm, ym)
rf    = RandomForestClassifier(n_estimators=200, oob_score=True,
                               random_state=SEMILLA).fit(Xm, ym)
gb    = GradientBoostingClassifier(n_estimators=150, learning_rate=0.1,
                                   random_state=SEMILLA).fit(Xm, ym)
fig, axes = plt.subplots(1, 3, figsize=(9.8, 3.0))
for ax, m, t in zip(axes, [arbol, rf, gb],
                    ["Árbol solo (memoriza)", "Random Forest (suaviza)",
                     "Gradient Boosting"]):
    frontera_decision(m, Xm, ym, ax=ax, titulo=t)
plt.tight_layout(); plt.show()
print(f"OOB score del bosque (validación 'gratis'): {rf.oob_score_:.3f}")
```

**Salida**

```text
OOB score del bosque (validación 'gratis'): 0.919
```

![Fronteras de decisión de árbol solo, Random Forest y Gradient Boosting](../../../assets/figuras/fig_p075.png)

*Figura 14.5 — Las tres filosofías sobre las dos lunas: el árbol solo dibuja islas que memorizan puntos de ruido, el Random Forest promedia 200 fronteras dentadas en una superficie suave, y el Gradient Boosting llega a una frontera igual de competente sumando 150 correcciones pequeñas.*

```python
Xc, yc = load_breast_cancer(return_X_y=True)
nombres = load_breast_cancer().feature_names
rf2 = RandomForestClassifier(n_estimators=300, random_state=SEMILLA).fit(Xc, yc)
imp = pd.Series(rf2.feature_importances_, index=nombres).nlargest(8)
fig, ax = plt.subplots(figsize=(6.8, 2.9))
imp.iloc[::-1].plot(kind="barh", color=VERDE, ax=ax)
ax.set(title="Random Forest: importancia de features (top 8)", xlabel="importancia")
plt.tight_layout(); plt.show()
```

![Top 8 de importancias de features de un Random Forest sobre breast cancer](../../../assets/figuras/fig_p075_1.png)

*Figura 14.6 — Importancia por impureza de las 8 features principales del bosque entrenado en breast cancer: worst perimeter (~0.15), worst area (~0.14) y worst concave points (~0.12) dominan claramente, mientras que las cinco restantes quedan por debajo de 0.10.*

La comparación de fronteras lo dice todo: el árbol solo dibuja islas que memorizan ruido; el bosque promedia 200 fronteras dentadas y obtiene una superficie suave; el gradient boosting llega a una frontera igualmente competente por el camino opuesto — sumando 150 correcciones pequeñas. El cuadro completo de las dos filosofías:

| | Bagging / Random Forest | Boosting (Ada/Gradient/XGBoost) |
|---|---|---|
| **Entrenamiento** | Paralelo e independiente | Secuencial: cada modelo corrige al anterior |
| **Ataca sobre todo…** | La varianza (modelos profundos y diversos) | El sesgo (modelos débiles que se suman) |
| **Riesgo principal** | Poco: difícil de sobreajustar | Sobreajuste si hay demasiadas rondas o η alto |
| **Hiperparámetros clave** | `n_estimators`, `max_features`, profundidad | `n_estimators` + `learning_rate` (se compensan), profundidad pequeña |

A la tabla se le puede añadir una fila operativa que importa en producción: el bagging se **paraleliza** trivialmente (cada árbol en un núcleo), mientras que el boosting es inherentemente secuencial — cada ronda necesita el resultado de la anterior — y sus implementaciones modernas paralelizan *dentro* de cada ronda (la búsqueda de cortes), no entre rondas.

### XGBoost: el gradient boosting industrializado

**XGBoost** (Chen y Guestrin, 2016) es la industrialización de la mecánica que acabamos de ver: los mismos pseudo-residuos y árboles pequeños, pero re-ingenierizados para datasets grandes y para exprimir la métrica. Qué añade exactamente sobre el `GradientBoostingClassifier` de scikit-learn:

- **Regularización explícita dentro del objetivo.** El GB clásico regulariza sobre todo vía shrinkage ($\eta$) y profundidad; XGBoost además escribe la penalización en la propia función objetivo: cada árbol paga una penalización L2 por los pesos de sus hojas y un coste fijo por cada hoja adicional (los parámetros `reg_lambda` y `gamma` de su API). El resultado son árboles que solo crecen donde la ganancia supera el coste — la poda deja de ser un postproceso y pasa a vivir dentro de la optimización.
- **Aproximación de segundo orden.** En vez de ajustar cada árbol solo al gradiente de la pérdida, XGBoost usa gradiente **y** hessiano (expansión de Taylor de orden 2). Eso da pasos mejor calibrados — el peso óptimo de cada hoja tiene forma cerrada en función de ambos — y admite cualquier pérdida dos veces diferenciable.
- **Manejo nativo de faltantes.** Cada corte aprende una **dirección por defecto** hacia la que enviar los NaN (la que más reduce la pérdida): no hace falta imputar antes de entrenar.
- **Submuestreo de columnas.** `colsample_bytree` y `colsample_bylevel` importan al boosting el truco descorrelacionador de Random Forest (14.2): cada árbol — o cada nivel — ve solo una fracción de las features.
- **Velocidad de serie.** Búsqueda de cortes por histogramas, paralelismo dentro de cada ronda y early stopping integrado: en datasets grandes la diferencia con el GB clásico no es de porcentajes, es de órdenes de magnitud.

¿Cuándo usarlo? En tabulares medianos y grandes donde el `GradientBoosting` de sklearn se queda corto de tiempo, o donde hace falta exprimir la métrica hasta el último decimal. ¿Cuándo no? Como primer baseline (empieza simple, ver §8.2), cuando prima la interpretabilidad de un modelo pequeño, o en datasets chicos donde toda esta maquinaria no paga su complejidad.

```python
# Adicional: XGBoost con la receta profesional (lr bajo + techo alto + early stopping)
from xgboost import XGBClassifier
Xtr_x, Xval_x, ytr_x, yval_x = train_test_split(Xm, ym, test_size=0.2,
                                                random_state=SEMILLA)
xgb = XGBClassifier(n_estimators=1000, learning_rate=0.05, max_depth=4,
                    early_stopping_rounds=20, eval_metric="logloss",
                    random_state=SEMILLA)
xgb.fit(Xtr_x, ytr_x, eval_set=[(Xval_x, yval_x)], verbose=False)
# las rondas las decide la validación interna; el patrón general, en 14.5
```

Si no puedes (o no quieres) añadir dependencias, `HistGradientBoostingClassifier` — que veremos en 14.5 — implementa las ideas centrales (histogramas, early stopping) dentro del propio scikit-learn. Nota de notación: el shrinkage que aquí llamamos $\eta$ es literalmente el parámetro `eta` (alias de `learning_rate`) de XGBoost — la coincidencia no es casual. La referencia canónica es Chen y Guestrin (2016), *XGBoost: A Scalable Tree Boosting System*.

:::tip[NIVEL EXPERTO]
Stacking, el cuarto ensamble: en vez de votar, las predicciones de varios modelos base (out-of-fold, para no filtrar información) se vuelven features de un meta-modelo que aprende a combinarlas (`StackingClassifier`). Y la regla práctica del mundo real: para datos tabulares, un gradient boosting bien afinado sigue siendo lo más difícil de vencer — pruébalo antes que una red. El dato que lo respalda, documentado por Huyen: 20 de las 22 soluciones ganadoras de competiciones de Kaggle en 2021 usaban ensambles, y a inicios de 2022 las 20 mejores soluciones del benchmark SQuAD 2.0 eran todas ensambles. La otra cara: en producción los ensambles complejos son menos populares porque son más difíciles de desplegar y mantener — se reservan para tareas donde una mejora pequeña vale mucho dinero, como la predicción de click-through rate en publicidad. Random Forest y gradient boosting son la excepción feliz: empaquetan el ensamble dentro de un solo objeto entrenable y desplegable.
:::

## 14.4 · Votación y AdaBoost, ejecutados

```python
from sklearn.ensemble import VotingClassifier, AdaBoostClassifier
from sklearn.neighbors import KNeighborsClassifier
base = [("logística", LogisticRegression()),
        ("árbol", DecisionTreeClassifier(max_depth=4, random_state=SEMILLA)),
        ("knn", KNeighborsClassifier(7))]
Xtr_m, Xte_m, ytr_m, yte_m = train_test_split(Xm, ym, test_size=.3,
                                              random_state=SEMILLA)
for nombre, m in base:
    print(f"{nombre:10s}: acc test = {m.fit(Xtr_m, ytr_m).score(Xte_m, yte_m):.3f}")
voto = VotingClassifier(base, voting="soft").fit(Xtr_m, ytr_m)
print(f"{'VOTACIÓN':10s}: acc test = {voto.score(Xte_m, yte_m):.3f}  <- la moda gana")
ada = AdaBoostClassifier(
    estimator=DecisionTreeClassifier(max_depth=1),   # stumps: MUY débiles
    n_estimators=80, learning_rate=0.6,
    random_state=SEMILLA).fit(Xtr_m, ytr_m)
fig, ax = plt.subplots(figsize=(6.0, 3.4))
frontera_decision(ada, Xm, ym, ax=ax,
                  titulo=f"AdaBoost: 80 'tocones' de 1 corte · acc test "
                         f"{ada.score(Xte_m, yte_m):.2f}")
plt.tight_layout(); plt.show()
print("pesos de los primeros 6 débiles:", ada.estimator_weights_[:6].round(2),
      "(los que aciertan donde otros fallan pesan más en el voto)")
```

**Salida**

```text
logística : acc test = 0.881
árbol     : acc test = 0.921
knn       : acc test = 0.952
VOTACIÓN  : acc test = 0.952  <- la moda gana
pesos de los primeros 6 débiles: [0.95 0.46 0.62 0.47 0.55 0.34] (los que aciertan donde otros 
fallan pesan más en el voto)
```

![Frontera de decisión de AdaBoost con 80 stumps](../../../assets/figuras/fig_p076.png)

*Figura 14.7 — Frontera de AdaBoost construida con 80 "tocones" de un solo corte (acc test 0.94): la suma de cortes ortogonales débiles produce una frontera escalonada que sigue la forma de las dos lunas — ningún stump por separado podría dibujarla.*

Tres comentarios para leer bien esta salida. Primero, la elección de los modelos base no es casual: logística (lineal), árbol (cortes ortogonales) y k-NN (local) cometen errores de naturalezas distintas — son la encarnación del principio de combinar modelos de tipos diferentes para minimizar la correlación (Huyen, cap. 6). Segundo, `voting="soft"` promedia las **probabilidades** de cada base en vez de contar votos duros (`voting="hard"`); el voto blando suele rendir igual o mejor porque aprovecha la confianza de cada modelo, pero exige que todos los bases implementen `predict_proba`. Aquí la votación empata con el mejor base (0.952) en vez de superarlo — pasa cuando un base domina claramente o cuando los errores no son tan independientes como asume el cálculo teórico del 78.4% (el cálculo, en §14.1); el valor de la votación es que **no necesitabas saber de antemano** que k-NN era el mejor. Tercero, los `estimator_weights_` de AdaBoost materializan el paso final del algoritmo: cada débil entra al voto con un peso proporcional a su acierto en la distribución ponderada que le tocó — los clasificadores con menor error de entrenamiento pesan más en la combinación final. Sobre los parámetros: `n_estimators` fija las rondas y `learning_rate` (por defecto 1 en sklearn) modula cuánto cambian los pesos en cada ronda; bajarlo hace el aprendizaje más lento pero a menudo mejora el resultado final (Albon, cap. 14) — la misma compensación rondas/paso que veremos como regla universal en 14.5. Para regresión existe `AdaBoostRegressor`, con un parámetro extra `loss` (lineal por defecto, cuadrática o exponencial) que define cómo se traduce el error en peso.

## 14.5 · El zoológico del gradient boosting moderno

| Librería | Su as bajo la manga | Cuándo brilla |
|---|---|---|
| **XGBoost** (2016) | Regularización en el objetivo, segundo orden, NaN nativos (ver la subsección de 14.3) | El estándar de competencias; tabular general |
| **LightGBM** | Crecimiento por hojas + histogramas: el más rápido | Datasets grandes (millones de filas) |
| **CatBoost** | Codificación de categóricas incorporada y robusta (target encoding ordenado) | Muchas columnas categóricas sin preprocesar |
| **sklearn HistGradientBoosting** | La idea de LightGBM dentro de sklearn, sin instalar nada | Prototipos rápidos en el mismo ecosistema |

El orden de la tabla refleja también una evolución histórica (Huyen, cap. 6): XGBoost fue durante años el algoritmo de cabecera de los equipos ganadores de competiciones — se ha usado en de todo, desde clasificación y ranking hasta el descubrimiento del bosón de Higgs — pero muchos equipos han ido migrando a LightGBM, cuyo entrenamiento distribuido y paralelo suele ser bastante más rápido en datasets grandes. La lección no es "usa siempre la última librería", sino que las cuatro implementaciones son intercambiables en lo conceptual: elige por restricciones de ingeniería (tamaño de datos, columnas categóricas, dependencias permitidas), no por superstición de leaderboard.

:::note[CONCEPTO CLAVE]
Las cuatro comparten la mecánica de 14.3 (pseudo-residuos + árboles pequeños + `learning_rate`); cambian la ingeniería. Regla de afinado universal: `n_estimators` y `learning_rate` **se compensan** (más árboles ↔ pasos más chicos; baja el lr y sube los árboles con early stopping), y la profundidad se queda pequeña (3–8): en boosting los débiles deben seguir siendo débiles.
:::

```python
# Adicional: la regla "baja el lr, sube los árboles" con early stopping automático
from sklearn.ensemble import HistGradientBoostingClassifier
hgb = HistGradientBoostingClassifier(
    learning_rate=0.05, max_iter=1000,        # techo alto de rondas...
    early_stopping=True, validation_fraction=0.15,
    n_iter_no_change=20, random_state=SEMILLA  # ...que el early stopping recorta solo
).fit(Xtr_m, ytr_m)
print(f"rondas usadas: {hgb.n_iter_} de 1000 · acc test = "
      f"{hgb.score(Xte_m, yte_m):.3f}")
```

El patrón profesional es exactamente este: fija un `learning_rate` pequeño, pon un techo generoso de iteraciones y deja que el early stopping — que vigila una fracción de validación interna — decida cuándo parar. Así conviertes el hiperparámetro más peligroso del boosting (el número de rondas, su principal vía de overfitting según la tabla de 14.3) en algo que se autorregula.

:::note[PRACTÍCALO]
Ejercicio. ¿Por qué AdaBoost usa árboles de profundidad 1 (stumps) y Random Forest usa árboles profundos?

<details>
<summary>Ver solución</summary>

Solución: Boosting reduce sesgo: necesita débiles que dejen error sistemático por corregir secuencialmente; un árbol fuerte sobreajustaría cada ronda. Bagging reduce varianza: necesita modelos fuertes y diversos cuyos errores aleatorios se cancelen al promediar. Invertirlos rompe el mecanismo de cada uno.

</details>
:::

## 14.6 · Stacking, ejecutado

```python
from sklearn.ensemble import StackingClassifier
stack = StackingClassifier(
    estimators=base,                              # logística + árbol + knn (14.4)
    final_estimator=LogisticRegression(),         # el meta-modelo que combina
    cv=5).fit(Xtr_m, ytr_m)                       # predicciones out-of-fold
print(f"stacking: acc test = {stack.score(Xte_m, yte_m):.3f} "
      f"(vs votación {voto.score(Xte_m, yte_m):.3f})")
print("coeficientes del meta-modelo (cuánto confía en cada base):")
print(dict(zip([n for n, _ in base],
               stack.final_estimator_.coef_[0].round(2))))
```

**Salida**

```text
stacking: acc test = 0.944 (vs votación 0.952)
coeficientes del meta-modelo (cuánto confía en cada base):
{'logística': np.float64(0.6), 'árbol': np.float64(1.86), 'knn': np.float64(3.99)}
```

El stacking generaliza la votación: en vez de combinar con una regla fija (la moda, el promedio), **aprende** la combinación. Huyen lo sitúa en un espectro: el meta-learner puede ser tan simple como una heurística — voto por mayoría en clasificación, promedio en regresión, que es exactamente la votación de 14.4 — o un modelo completo, típicamente una regresión logística o lineal sobre las salidas de los bases (Huyen, cap. 6). Los coeficientes de la salida son interpretables en ese sentido: el meta-modelo aprendió a confiar unas 6-7 veces más en k-NN (3.99) que en la logística (0.6), coherente con los accuracies individuales de 14.4. Y fíjate en que aquí el stacking (0.944) quedó **por debajo** de la votación simple (0.952): con pocos datos y bases ya muy correlacionados, el meta-modelo añade varianza sin información nueva que explotar. Es un resultado pedagógicamente valioso — más complejidad no garantiza más accuracy; la ganancia del stacking aparece con bases numerosos, diversos y datasets grandes, el territorio de las competiciones (la guía de ensambles de MLWave que recomienda Huyen es la referencia de ese mundo).

:::tip[NIVEL EXPERTO]
La clave anti-fuga del stacking: las features del meta-modelo son predicciones **out-of-fold** (cada base predice datos que no vio al entrenar dentro de la CV interna). Si entrenaras el meta-modelo sobre predicciones in-sample, aprendería a confiar en el base que más memoriza. Mismo principio de la sección 5, una capa más arriba. El parámetro `cv=5` de `StackingClassifier` automatiza esta disciplina: parte el train en 5 folds, cada base predice el fold que no vio, y esas predicciones limpias son las features del meta-modelo; después, los bases se reentrenan con todo el train para predecir datos nuevos.
:::

## 14.7 · Dos formas de medir importancia (y por qué una engaña)

En 14.3 mostramos `feature_importances_` de un bosque, pero ESL y Raschka advierten que esa importancia 'por impureza' tiene un sesgo conocido: favorece a las features con muchos valores distintos (numéricas continuas, categóricas de alta cardinalidad), porque ofrecen más cortes posibles donde reducir impureza — aunque sean ruido. La alternativa robusta es la **importancia por permutación**: entrena el modelo, mide su desempeño, y luego baraja una columna para romper su relación con el target; cuanto más cae el desempeño, más importaba esa feature.

Antes del experimento, precisemos qué mide cada una. La importancia por impureza de una feature es la **reducción media de impureza** (Gini o entropía en clasificación, varianza en regresión) acumulada en todos los cortes que usan esa feature, en todos los árboles del bosque; las importancias se normalizan para sumar 1, así que son proporciones relativas, no magnitudes absolutas (Albon, cap. 14). Es gratis — se calcula durante el entrenamiento — pero mide cuánto *usó* el modelo cada feature en el train, no cuánto la *necesita* para generalizar. La de permutación mide esto último directamente, y por eso lo honesto es calcularla sobre datos que el modelo no vio.

```python
from sklearn.inspection import permutation_importance
# Dos columnas de PURO RUIDO que solo se diferencian en su cardinalidad:
rng = np.random.default_rng(0)
ruido_continuo = rng.random(len(Xc)) * 1000        # alta cardinalidad: ~569 valores distintos
ruido_binario  = rng.integers(0, 2, size=len(Xc))  # baja cardinalidad: 2 valores
Xc_t = np.column_stack([Xc, ruido_continuo, ruido_binario])
nombres_t = list(nombres) + ["RUIDO_continuo", "RUIDO_binario"]
rf_t = RandomForestClassifier(n_estimators=200,
                              random_state=SEMILLA).fit(Xc_t, yc)
imp_impureza = pd.Series(rf_t.feature_importances_, index=nombres_t)
perm = permutation_importance(rf_t, Xc_t, yc, n_repeats=15,
                              random_state=SEMILLA, scoring="accuracy")
imp_perm = pd.Series(perm.importances_mean, index=nombres_t)
r_imp, r_perm = imp_impureza.rank(ascending=False), imp_perm.rank(ascending=False)
print("Dos columnas de PURO RUIDO (32 features; 1 = más importante):")
print(f"  RUIDO_continuo (569 valores): impureza puesto {r_imp['RUIDO_continuo']:.0f}, "
      f"permutación puesto {r_perm['RUIDO_continuo']:.0f}")
print(f"  RUIDO_binario  (2 valores)  : impureza puesto {r_imp['RUIDO_binario']:.0f}, "
      f"permutación puesto {r_perm['RUIDO_binario']:.0f}")
print(f"  impureza asignada    : {imp_impureza['RUIDO_continuo']:.4f} vs "
      f"{imp_impureza['RUIDO_binario']:.4f}  "
      f"({imp_impureza['RUIDO_continuo'] / imp_impureza['RUIDO_binario']:.1f}x por cardinalidad)")
print(f"  permutación asignada : {imp_perm['RUIDO_continuo']:.5f} vs "
      f"{imp_perm['RUIDO_binario']:.5f}  (ambas nulas)")
fig, ax = plt.subplots(figsize=(6.8, 3.0))
orden = imp_perm.nlargest(8).index[::-1]
y_pos = np.arange(len(orden))
ax.barh(y_pos - 0.2, imp_impureza[orden], height=0.4, color=AZUL, label="impureza")
ax.barh(y_pos + 0.2, imp_perm[orden], height=0.4, color=VERDE, label="permutación")
ax.set_yticks(y_pos, [o[:18] for o in orden], fontsize=7)
ax.set(title="Impureza vs permutación (top 8 por permutación)", xlabel="importancia")
ax.legend(fontsize=8); plt.tight_layout(); plt.show()
```

**Salida**

```text
Dos columnas de PURO RUIDO (32 features; 1 = más importante):
  RUIDO_continuo (569 valores): impureza puesto 30, permutación puesto 20
  RUIDO_binario  (2 valores)  : impureza puesto 32, permutación puesto 20
  impureza asignada    : 0.0031 vs 0.0005  (6.5x por cardinalidad)
  permutación asignada : 0.00000 vs 0.00000  (ambas nulas)
```

Las dos columnas son basura idéntica en lo único que de verdad importa: su poder predictivo es nulo, y la permutación lo confirma dejándolas a las dos en cero, empatadas en el puesto 20. Y sin embargo la impureza le da al ruido continuo **6.5 veces más importancia** que al binario —y lo encarama incluso por encima de una feature médica real (*concave points error*)—. La única diferencia entre ambas columnas es la cardinalidad: 569 valores distintos ofrecen cientos de umbrales donde el árbol puede, por puro azar, recortar una miga de impureza en el train; dos valores ofrecen un único corte posible. Eso es el sesgo de cardinalidad aislado en estado puro: mismo ruido, distinta cantidad de cortes candidatos, importancias que se separan 6.5 veces.

![Comparación de importancia por impureza y por permutación](../../../assets/figuras/fig_p078.png)

*Figura 14.8 — Importancia por impureza (azul) frente a importancia por permutación (verde) para las 8 features mejor rankeadas por permutación: las barras azules son un orden de magnitud mayores que las verdes y los dos rankings no coinciden — la impureza mide cuánto usó el modelo cada feature en el train, no cuánto la necesita para generalizar.*

:::caution[ERROR TÍPICO]
La importancia por impureza puede inflar una columna de ruido puro solo porque tiene muchos valores distintos: en el experimento le da al ruido continuo 6.5× más peso que a un ruido binario igual de inútil, y lo coloca por encima de una feature real. La de permutación lo detecta: barajar ruido no cambia nada, así que su importancia queda en cero. Ojo con la magnitud del sesgo: en breast cancer, con todas las features continuas y de cardinalidad parecida, el ruido no llega a lo más alto del ranking; donde de verdad se dispara es con **categóricas de alta cardinalidad** (IDs, códigos postales) y en presencia de **NAs**, capaces de encaramar el ruido al top. Regla práctica de ESL: para interpretar qué impulsa al modelo, usa permutación (idealmente sobre el conjunto de validación, no el de train); la de impureza sírvete de ella solo como señal rápida y barata.
:::

Albon añade dos salvedades que afectan a **ambas** medidas y que conviene memorizar porque aparecen constantemente en proyectos reales. Primera: como scikit-learn exige descomponer las categóricas nominales en columnas binarias (one-hot), la importancia de la variable original queda **diluida** entre todas sus columnas dummy — una categórica muy predictiva puede parecer irrelevante porque su importancia se repartió entre 20 columnas. Si quieres juzgarla, suma las importancias de sus dummies. Segunda: con dos features muy correlacionadas, una **acapara** la importancia y la otra parece prescindible, cuando en realidad son casi intercambiables — eliminar "la poco importante" y reentrenar puede darte una sorpresa, porque la superviviente ya no tiene gemela que la respalde.

La importancia tiene un uso operativo además del interpretativo: la **selección de features**. El flujo de dos etapas de Albon: entrena un bosque con todas las features, usa sus importancias para quedarte solo con las que superan un umbral, y reentrena sobre la matriz reducida — `SelectFromModel` lo empaqueta. Se usa para reducir varianza del modelo final o para ganar interpretabilidad con menos columnas:

```python
# Adicional: selección de features por importancia (Albon, cap. 14)
from sklearn.feature_selection import SelectFromModel
selector = SelectFromModel(RandomForestClassifier(n_estimators=200,
                                                  random_state=SEMILLA),
                           threshold="median")        # umbral: la mediana de importancias
Xc_sel = selector.fit_transform(Xc, yc)
print(f"de {Xc.shape[1]} features quedan {Xc_sel.shape[1]} "
      f"(las que superan la importancia mediana)")
# ...y el modelo final se reentrena solo con esas columnas
```

Cuidado con la coherencia metodológica: si la importancia por impureza está sesgada hacia features de alta cardinalidad, ese sesgo se hereda en la selección — las mismas salvedades de las categóricas one-hot y las features correlacionadas aplican aquí. Para selecciones críticas, repite el proceso con importancia por permutación sobre validación, o dentro de una validación cruzada para comprobar que las features elegidas son estables entre folds.

:::tip[NIVEL EXPERTO]
Un matiz que ni siquiera la permutación resuelve: con features correlacionadas, barajar una sola subestima su importancia (el modelo se apoya en su gemela para compensar). Las herramientas modernas para esto son los valores de Shapley (SHAP), que reparten la contribución de forma justa entre features relacionadas — el siguiente paso natural cuando la interpretabilidad es crítica.
:::

## Aplicaciones reales

*Casos y datos de Huyen (cap. 6) y Albon (cap. 14).*

- **Publicidad online (CTR)**: la predicción de click-through rate es el ejemplo canónico de Huyen de dónde sí compensan los ensambles complejos en producción — el volumen es tan grande que una mejora de décimas de punto porcentual se traduce en ganancias enormes, lo que justifica el coste de desplegar y mantener varios modelos.
- **Competiciones y benchmarks**: 20 de 22 soluciones ganadoras de Kaggle en 2021 y el top-20 completo de SQuAD 2.0 a inicios de 2022 eran ensambles. Si tu objetivo es exprimir el último punto de accuracy en tabular, gradient boosting + stacking es el camino trillado.
- **Ciencia**: XGBoost se ha usado en tareas que van de la clasificación y el ranking hasta el descubrimiento del bosón de Higgs — el famoso Higgs Boson Machine Learning Challenge se ganó con boosting sobre features físicas tabulares.
- **Riesgo crediticio y fraude**: datos tabulares con mezcla de numéricas y categóricas, clases desbalanceadas (`class_weight="balanced"`) y necesidad de explicar decisiones — el hábitat natural de Random Forest con importancia por permutación, y de gradient boosting cuando prima la precisión.
- **Diagnóstico y cribado de variables**: el flujo importancia → `SelectFromModel` → modelo reducido se usa en genómica y medicina para pasar de miles de variables candidatas a un panel manejable, con las cautelas de correlación que vimos en 14.7.
- **Churn y propensión en marketing**: el OOB score permite iterar rápido sobre bosques sin montar pipelines de validación, valioso cuando el dataset cambia cada mes y hay que reentrenar con frecuencia.

## Errores comunes y malinterpretaciones

*Síntesis con Huyen (cap. 6) y Albon (cap. 14).*

- **Evaluar el árbol donde entrenó**: el `acc=1.00` de `max_depth=None` no es un éxito, es la firma del overfitting (sección 5). Cualquier comparación seria de árboles/ensambles se hace en test, con CV o con OOB.
- **Invertir los débiles y los fuertes**: usar árboles profundos en AdaBoost (sobreajusta cada ronda) o stumps en Random Forest (no hay varianza que promediar). El PRACTÍCALO de 14.5 es la pregunta de examen clásica.
- **Tratar `n_estimators` igual en bagging y boosting**: en un bosque, más árboles solo estabilizan (no sobreajustan); en boosting, más rondas son más capacidad y sí sobreajustan. El early stopping existe para el segundo caso, no para el primero.
- **Creer la importancia por impureza a pies juntillas**: favorece la alta cardinalidad (el experimento del RUIDO de 14.7), se diluye con one-hot y se la acapara una de cada par de features correlacionadas. Para interpretar, permutación sobre validación; para repartir con justicia entre correlacionadas, SHAP.
- **Stacking con predicciones in-sample**: entrenar el meta-modelo sobre predicciones que los bases hicieron de sus propios datos de entrenamiento es data leakage de manual — el meta aprende a confiar en quien más memoriza. Siempre out-of-fold (`cv=` en `StackingClassifier`).
- **Esperar que el ensamble siempre gane**: si los bases están muy correlacionados, el voto no aporta (el cálculo del 78.4% exige independencia — ver §14.1) — lo vimos en 14.4 (votación = mejor base) y 14.6 (stacking < votación). Y bagging puede incluso degradar métodos estables como k-NN.
- **Llevar un mega-ensamble a producción sin medir el coste**: más modelos = más latencia, más memoria y más mantenimiento. Huyen es explícita: los ensambles de varios modelos heterogéneos son poco favorecidos en producción salvo que la mejora pague la complejidad. RF y GBM empaquetados en una sola librería son el compromiso habitual.
- **Pensar que el OOB usa "datos nuevos"**: el OOB evalúa cada observación con los árboles que no la vieron — es una validación interna legítima y casi gratis, pero sigue calculándose sobre el mismo dataset: no sustituye a un test final intocado ni detecta data leakage previo al entrenamiento.

## Conexiones con otros temas

- **Evaluación y validación (sección 5)**: el OOB es la tercera vía junto a train/test y CV; el principio anti-fuga del stacking (out-of-fold) es el mismo que motiva separar validación de entrenamiento. El `acc=1.00` del árbol libre es el ejemplo más visual del peligro de evaluar en train.
- **Sesgo y varianza**: esta clase es la aplicación estrella de la descomposición — bagging como tratamiento de la varianza, boosting como tratamiento del sesgo. La fórmula $\rho\sigma^2 + \frac{1-\rho}{B}\sigma^2$ de 14.2 cuantifica lo que el trade-off describe cualitativamente.
- **Regularización (modelos lineales)**: `learning_rate` en boosting y `ccp_alpha` en árboles juegan el papel que λ jugaba en ridge/lasso: encoger pasos o penalizar complejidad para generalizar mejor. Y `SelectFromModel` con un bosque es el análogo no lineal de la selección de features que lasso hace anulando coeficientes.
- **Descenso de gradiente (optimización)**: gradient boosting es literalmente descenso de gradiente en el espacio de funciones — el pseudo-residuo es el gradiente negativo de la pérdida. La misma idea de "moverse contra el gradiente" que en regresión logística, pero donde cada paso es un árbol.
- **Data leakage**: el stacking in-sample y la selección de features con importancias calculadas sobre todo el dataset (antes del split) son dos formas sutiles de fuga que esta clase deja identificadas.
- **Interpretabilidad y deployment (MLOps)**: la tensión competición-vs-producción de Huyen (cap. 6) anticipa la mirada de sistemas: el mejor modelo del leaderboard no es necesariamente el mejor modelo desplegable. SHAP, mencionado en 14.7, es el puente hacia la interpretabilidad post-hoc que exigen dominios regulados.
- **Redes neuronales**: la regla práctica de 14.3 — en tabular, prueba gradient boosting antes que una red — delimita el territorio: las redes dominan en datos no estructurados (imágenes, texto, audio), los árboles potenciados siguen reinando en tablas.

## Ideas clave para recordar

*Síntesis de la clase con Huyen (cap. 6) y Albon (cap. 14).*

- Un árbol elige en cada nodo el corte que maximiza la ganancia de información $\mathrm{IG} = I(\text{padre}) - \sum_h \frac{n_h}{n} I(h)$, con $I$ = Gini ($1-\sum p_k^2$) o entropía ($-\sum p_k \log_2 p_k$); la búsqueda es greedy y no garantiza el árbol globalmente óptimo (problema NP-difícil).
- Árbol sin frenos = bajo sesgo + varianza altísima. Frenos: `max_depth`, `min_samples_leaf`, `min_samples_split`, `max_leaf_nodes`, `min_impurity_decrease`, `ccp_alpha` — o promediar muchos árboles salvajes.
- Los ensambles funcionan porque errores de modelos diversos y poco correlacionados se cancelan: de 70% a 78.4% con tres clasificadores votando (el cálculo, en §14.1). La correlación entre bases es el enemigo.
- Bagging = bootstrap + agregación, en paralelo, ataca la varianza. Random Forest añade muestreo de features por nodo para descorrelacionar; cada árbol ve ≈ 63.2% de instancias únicas y el 36.8% out-of-bag da validación gratuita (`oob_score=True`).
- Boosting es secuencial y ataca el sesgo: AdaBoost repondera instancias difíciles y vota ponderando por acierto; gradient boosting ajusta cada árbol al gradiente negativo de la pérdida (con pérdida cuadrática, al residuo). Sus débiles deben seguir siendo débiles (profundidad 1–8).
- `n_estimators` y `learning_rate` se compensan en boosting: baja el lr, sube las rondas y deja que el early stopping corte. En bagging, más árboles nunca sobreajustan.
- Stacking aprende la combinación con un meta-modelo sobre predicciones out-of-fold; entrenarlo in-sample es data leakage.
- Importancia por impureza: rápida pero sesgada hacia alta cardinalidad, diluida por one-hot y acaparada entre correlacionadas. Para interpretar: permutación sobre validación; para repartir entre correlacionadas: SHAP.
- En tabular, un gradient boosting bien afinado (XGBoost/LightGBM/CatBoost/HistGB) sigue siendo lo más difícil de vencer; en producción, pondera la ganancia contra la complejidad de despliegue.

## Preguntas de estudio

1. **Un nodo con 10 ejemplos (6 de la clase A, 4 de la B) se parte en hijos (5,1) y (1,3). Calcula la ganancia con impureza de Gini.** — *G(padre) = 1 − 0.6² − 0.4² = 0.48; G(izq) ≈ 0.278, G(der) = 0.375; ponderado = 0.6·0.278 + 0.4·0.375 ≈ 0.317; ganancia ≈ 0.163.*

2. **¿Por qué la búsqueda del árbol es "codiciosa" y qué dos consecuencias tiene?** — *Optimiza el mejor corte local sin considerar combinaciones futuras (el árbol óptimo es NP-difícil). Consecuencias: alta varianza (un cambio pequeño en los datos altera el primer corte y todo lo de abajo) y gran beneficio de los ensambles (promediar muchas búsquedas codiciosas distintas se acerca a la solución que ninguna encuentra sola).*

3. **¿Qué porcentaje de instancias únicas ve cada árbol de un Random Forest y de dónde sale el número?** — *≈ 63.2%. La probabilidad de que una instancia no salga en n extracciones con reemplazo es (1−1/n)ⁿ → e⁻¹ ≈ 36.8%; el complemento es 63.2%. El 36.8% restante (out-of-bag) sirve como validación gratuita.*

4. **¿Por qué Random Forest muestrea features en cada nodo si ya hace bootstrap?** — *Porque la varianza del promedio de B árboles es ρσ² + (1−ρ)σ²/B: más árboles eliminan el segundo término pero no el primero. El muestreo de features ataca directamente ρ (descorrelaciona los árboles), que el bootstrap solo no reduce lo suficiente cuando hay una feature dominante.*

5. **¿En qué se diferencian AdaBoost y gradient boosting en su forma de "esforzarse en lo difícil"?** — *AdaBoost repondera instancias: las mal clasificadas ganan peso y el siguiente débil entrena sobre esa distribución. Gradient boosting elimina los pesos: cada nuevo árbol se ajusta al pseudo-residuo, el gradiente negativo de la pérdida evaluado en el modelo acumulado — con pérdida cuadrática, literalmente el error y − ŷ.*

6. **¿Por qué AdaBoost usa stumps y Random Forest árboles profundos?** — *Boosting reduce sesgo: necesita débiles que dejen error sistemático por corregir; un árbol fuerte sobreajustaría cada ronda. Bagging reduce varianza: necesita modelos fuertes y diversos cuyos errores aleatorios se cancelen al promediar. Invertirlos rompe ambos mecanismos.*

7. **Tres clasificadores independientes con 70% de accuracy votan por mayoría. ¿Qué accuracy alcanza el ensamble y qué condición es imprescindible?** — *78.4% (el desarrollo del cálculo, en §14.1). Imprescindible que los errores no estén correlacionados: con clasificadores perfectamente correlacionados, el ensamble rinde igual que uno solo.*

8. **¿Qué hace exactamente `cv=5` en `StackingClassifier` y qué error evita?** — *Genera las features del meta-modelo con predicciones out-of-fold: cada base predice los folds que no vio durante la CV interna. Evita el data leakage de entrenar el meta-modelo sobre predicciones in-sample, que le enseñaría a confiar en el base que más memoriza.*

9. **Nombra los tres sesgos/limitaciones conocidos de `feature_importances_` y la alternativa para cada uno.** — *(1) Favorece features de alta cardinalidad (incluso ruido) → usar importancia por permutación sobre validación. (2) El one-hot diluye la importancia de una categórica entre sus dummies → sumar las importancias de las dummies (Albon, cap. 14). (3) Entre features correlacionadas, una acapara la importancia (y la permutación también la subestima al barajar una sola) → valores de Shapley (SHAP).*

10. **Si los ensambles ganan casi todas las competiciones, ¿por qué no dominan igual en producción?** — *Porque son más complejos de desplegar y mantener (varios modelos = más latencia, memoria y puntos de fallo). Se reservan para casos donde una mejora pequeña vale mucho dinero, como el CTR publicitario; RF y gradient boosting son la excepción práctica al empaquetar el ensamble en un solo objeto (Huyen, cap. 6).*
