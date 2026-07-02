---
title: "2 · NumPy: el motor numérico"
kicker: "Parte A · Fundamentos del manual"
chapterMeta: "1 ejercicio"
---


pandas, scikit-learn y los frameworks de redes guardan sus números como arrays de NumPy (o sus primos, los tensores). Un array es una colección de números del mismo tipo en un bloque compacto de memoria operado en C: por eso es decenas o cientos de veces más rápido que un bucle de Python puro.

Conviene entender *por qué* ese diseño es tan rápido. McKinney lo desglosa en dos causas (McKinney, cap. 4): (1) NumPy almacena los datos en un **bloque contiguo de memoria**, independiente de los objetos de Python, sobre el que sus algoritmos escritos en C operan **sin comprobación de tipos ni overhead del intérprete**; y (2) las operaciones se aplican a arrays completos sin bucles `for` de Python. Una lista de Python, en cambio, es un array de punteros a objetos dispersos por la memoria: cada `x**2` dentro de un bucle obliga al intérprete a resolver el tipo del objeto, despachar el método y crear un objeto nuevo. El resultado práctico: los algoritmos basados en NumPy suelen ser **de 10 a 100 veces más rápidos** que sus equivalentes en Python puro, y además consumen bastante menos memoria.

Internamente, un `ndarray` no es solo "un trozo de memoria": consta de **cuatro piezas** (McKinney, ap. A):

| Componente | Qué es |
|---|---|
| Puntero a datos | La dirección del bloque de memoria (RAM o archivo mapeado) |
| `dtype` | Cómo interpretar cada celda de tamaño fijo (float64, int32...) |
| `shape` | Tupla con el tamaño de cada dimensión |
| `strides` | Tupla de *bytes a saltar* para avanzar un elemento en cada dimensión |

Los *strides* son la pieza menos conocida y la más poderosa: un array 3×4×5 de `float64` (8 bytes) tiene strides `(160, 40, 8)` — para pasar a la siguiente "capa" hay que saltar 160 bytes, a la siguiente fila 40, al siguiente elemento 8. Gracias a ellos, operaciones como `arr[::2, ::-1]` o la traspuesta `X.T` **no copian ni un solo byte**: solo crean una nueva "vista" con otros strides (incluso negativos, para recorrer la memoria hacia atrás). Esta idea de *vistas sin copia* reaparece varias veces en esta sección.

:::note[CONCEPTO CLAVE]
shape vs ndim vs dtype. `ndim` = cuántas dimensiones tiene la caja (vector, matriz, cubo). `shape` = cuántos elementos por dimensión. `dtype` = el tipo común de todos los elementos. Una hoja de 2 filas × 3 columnas es `ndim=2`, `shape=(2, 3)`. En el curso, la matriz de diseño X siempre es `shape=(n, m)`: n instancias, m features. A estos tres atributos conviene sumar `size` (número total de elementos, `n·m`): comprobar `shape` y `size` tras cada operación es el *gut check* más barato y rentable que existe (Albon, cap. 1).
:::

```python
X = np.array([[1., 2., 3.],
              [4., 5., 6.]])
print("ndim:", X.ndim, "| shape:", X.shape, "| dtype:", X.dtype)
print("col 1:", X[:, 1], "| fila 0:", X[0], "| traspuesta:", X.T.shape)
```

**Salida**

```text
ndim: 2 | shape: (2, 3) | dtype: float64
col 1: [2. 5.] | fila 0: [1. 2. 3.] | traspuesta: (3, 2)
```

Sobre el `dtype`, dos apuntes prácticos que evitan sustos:

- El nombre codifica el tipo y los **bits por elemento**: `float64` = flotante de doble precisión de 8 bytes (el `float` nativo de Python), `int32` = entero de 4 bytes, `bool`, `object`... Para ML casi siempre vivirás en `float64` (o `float32` en deep learning, donde la mitad de memoria y el doble de velocidad compensan la pérdida de precisión).
- Para convertir tipos existe `astype`: `arr.astype(np.float64)`. Dos trampas: convertir de float a int **trunca el decimal** (no redondea: `3.7 → 3`, `-1.2 → -1`), y `astype` **siempre crea una copia**, incluso si el dtype no cambia.

:::tip[NIVEL EXPERTO]
Matrices dispersas. En ML real es frecuente que la matriz de diseño esté llena de ceros: piensa en una matriz usuarios × películas de Netflix con millones de filas donde cada usuario solo ha visto unas decenas de títulos, o en la salida de un *one-hot encoding* con miles de categorías. Guardar todos esos ceros en un array denso es un desperdicio brutal. La solución son las matrices dispersas de SciPy — `from scipy import sparse; sparse.csr_matrix(matriz)` — que **solo almacenan los elementos distintos de cero** con sus índices: añadir un millón de ceros más no aumenta su tamaño (Albon, cap. 1). Muchos estimadores de sklearn (y `CountVectorizer`/`TfidfVectorizer` para texto) aceptan y devuelven matrices CSR de forma nativa. Apunte relacionado: NumPy tiene un tipo `np.matrix`, pero está **desaconsejado** — el estándar de facto es `ndarray` y casi todas las operaciones devuelven arrays, no matrices.
:::

## 2.1 · Vectorización: por qué nunca usamos bucles

```python
import timeit
v = np.random.rand(2_000_000)
t_py = min(timeit.repeat(lambda: sum(x**2 for x in v),   # Python puro
                         number=1, repeat=5))
t_np = min(timeit.repeat(lambda: np.sum(v**2),           # vectorizado (corre en C)
                         number=1, repeat=5))
print(f"bucle Python: {t_py:.3f}s | NumPy: {t_np*1000:.2f} ms | "
      f"aceleración ≈ x{t_py/t_np:.0f}")
```

**Salida**

```text
bucle Python: 0.118s | NumPy: 0.46 ms | aceleración ≈ x254
```

*Vectorizar* significa expresar la operación sobre el array completo (`v**2`) en lugar de sobre cada elemento (`for x in v: x**2`). La expresión `v**2` se ejecuta como **un único bucle compilado en C** sobre memoria contigua; el bucle de Python ejecuta dos millones de iteraciones interpretadas. McKinney reporta el mismo experimento con un array de un millón de enteros multiplicado por 2: 72 ms en NumPy frente a 1.05 s con una list comprehension — un orden de magnitud, y "generalmente de 10 a 100 veces más rápido (o más)" según la operación (McKinney, cap. 4).

¿De dónde sale una brecha de **dos órdenes de magnitud**? Del *boxing* de escalares: iterar `for x in v` obliga a extraer cada valor del bloque C y envolverlo en un objeto `np.float64` de Python, y cada `x**2` vuelve a pagar el despacho dinámico del intérprete — dos millones de veces. Nótese también *cómo* medimos: `timeit.repeat` ejecuta cada versión cinco veces y nos quedamos con el mejor tiempo, porque la primera llamada en frío paga costes únicos (cachés del CPU vacías, reservar memoria para el temporal) y una única pasada cronometrada con `time.perf_counter` está a merced de cualquier ruido del sistema — así se obtienen aceleraciones absurdamente bajas y conclusiones falsas. Queda una optimización fina, ya sin relación con la brecha: `np.sum(v**2)` materializa un array temporal intermedio (`v**2`) de 16 MB antes de sumarlo; `np.dot(v, v)` — o `np.einsum('i,i->', v, v)` — calcula lo mismo sin ese temporal, y en esta máquina baja de ~0.46 ms a ~0.07 ms. La lección no cambia: **el bucle de Python nunca gana**, y la diferencia crece con el tamaño de los datos.

El mecanismo que hace posible la vectorización son las **ufuncs** (*universal functions*): funciones que operan elemento a elemento sobre ndarrays, como envoltorios vectorizados rápidos de funciones escalares. Las hay *unarias* (`np.sqrt`, `np.exp`, `np.log`, `np.abs`, `np.sign`, `np.isnan`...) y *binarias* (`np.add`, `np.maximum`, `np.power`...). Los operadores aritméticos de Python (`+`, `-`, `*`, `/`, `**`) sobre arrays son azúcar sintáctico de estas ufuncs:

```python
z = np.array([1., 4., 9.])
print(np.sqrt(z))                  # ufunc unaria
print(np.maximum(z, [2., 2., 20.]))  # ufunc binaria: máximo elemento a elemento
print(np.log1p(z))                 # log(1+x): estable cerca de 0, útil para features sesgadas
```

**Salida**

```text
[1. 2. 3.]
[ 2.  4. 20.]
[0.69314718 1.60943791 2.30258509]
```

:::caution[ERROR TÍPICO]
`np.vectorize` NO vectoriza. A pesar del nombre, `np.vectorize(mi_funcion)` solo adapta la *interfaz* de una función escalar para que acepte arrays: por debajo sigue siendo esencialmente un bucle `for` de Python y **no mejora el rendimiento** (Albon, cap. 1). Si tu operación se puede escribir con ufuncs y aritmética de arrays (`matriz + 100` en vez de `np.vectorize(lambda i: i + 100)(matriz)`), hazlo siempre así. `np.vectorize` es un último recurso de comodidad, no de velocidad.
:::

:::tip[NIVEL EXPERTO]
La jerarquía de caché importa. Parte de la velocidad de NumPy viene de que recorrer memoria contigua permite al subsistema de memoria precargar bloques en las cachés L1/L2 del CPU, ultrarrápidas. Por defecto los arrays son *C-contiguos* (orden por filas: los elementos de una fila están juntos en memoria); la traspuesta de un array C-contiguo es *Fortran-contigua* (orden por columnas). Sumar filas de un array C-contiguo es medible y consistentemente más rápido que sumarlas en uno F-contiguo, porque en el primero cada fila es un bloque contiguo (McKinney, ap. A). Puedes inspeccionarlo con `arr.flags` y forzar un orden con `arr.copy('C')`. Para este curso basta la moraleja: opera sobre arrays "tal cual vienen" y, si un cálculo crítico va lento, comprueba el layout antes de culpar al algoritmo.
:::

## 2.2 · Indexación con máscaras booleanas

El patrón filtrar + transformar, ahora vectorizado. Una condición sobre el array produce un array de `True`/`False` que selecciona elementos. Es la base de los filtros de pandas.

```python
edades = np.array([22, 35, 58, 41, 19, 67])
mask = (edades >= 30) & (edades < 60)          # & y | con paréntesis, no 'and'
print("máscara:", mask)
print("seleccionados:", edades[mask])
edades_cap = np.where(edades > 60, 60, edades) # if vectorizado
print("capadas a 60:", edades_cap)
```

**Salida**

```text
máscara: [False  True  True  True False False]
seleccionados: [35 58 41]
capadas a 60: [22 35 58 41 19 60]
```

Varias extensiones del patrón que usarás constantemente (McKinney, cap. 4):

- **Negación con `~`**: `edades[~mask]` selecciona el complemento. Útil cuando la condición ya está guardada en una variable: `cond = nombres == "Bob"; data[~cond]`.
- **Asignación con máscara**: la máscara también sirve para *escribir*. `data[data < 0] = 0` pone a cero todos los negativos en una línea — el patrón estándar para capar outliers o imputar valores imposibles.
- **Contar y resumir con booleanos**: como `True` se coerciona a 1 y `False` a 0, `(edades >= 30).sum()` cuenta cuántos cumplen la condición y `(edades >= 30).mean()` da la *proporción*. `mask.any()` pregunta "¿alguno?", `mask.all()` pregunta "¿todos?". Este truco es la base de métricas como accuracy: `(y_pred == y_test).mean()`.
- **Máscara sobre filas de una matriz**: una máscara 1D de longitud n selecciona filas de una matriz (n, m): `X[y == 1]` extrae las instancias de la clase positiva. Es exactamente lo que pandas hace por debajo en `df[df["edad"] > 30]`.

Sobre `np.where(cond, a, b)`: es la versión vectorizada del ternario `a if cond else b`, y sus argumentos pueden ser arrays, escalares o mezcla. Un uso típico es transformar solo una parte: `np.where(arr > 0, 2, arr)` reemplaza los positivos por 2 y deja el resto intacto. Hacer esto con una list comprehension sería lento (corre en Python interpretado) y no funcionaría con arrays multidimensionales.

Existe una segunda forma de selección avanzada: el ***fancy indexing***, indexar con **arrays de enteros** en lugar de booleanos. `arr[[4, 3, 0]]` devuelve las filas 4, 3 y 0 *en ese orden* — perfecto para reordenar o muestrear. Con dos arrays de índices, `arr[[1, 5], [0, 3]]` selecciona los elementos (1,0) y (5,3), no la submatriz rectangular. Lo verás en acción en la sección 2.6 con `argsort`.

:::note[CONCEPTO CLAVE]
¿Vista o copia? Los *slices* (`arr[5:8]`) son **vistas**: no copian datos, y modificar el slice modifica el array original — NumPy está diseñado para arrays enormes y copiar por defecto sería carísimo. En cambio, la indexación booleana y el fancy indexing **siempre devuelven una copia**. Si quieres una copia de un slice, pídela explícitamente: `arr[5:8].copy()`. Confundir vista con copia produce el clásico bug de "modifiqué un subconjunto y me cambió el dataset entero" — o su inverso, "modifiqué la selección y el original ni se enteró".
:::

:::caution[ERROR TÍPICO]
`and`/`or` de Python **no funcionan** con arrays booleanos: lanzan `ValueError: The truth value of an array... is ambiguous`. Usa siempre `&` (y), `|` (o) y `~` (no), con **paréntesis obligatorios** alrededor de cada condición, porque estos operadores tienen mayor precedencia que las comparaciones: `(a > 2) & (a < 8)`, nunca `a > 2 & a < 8`. Y un aviso adicional de McKinney: la selección booleana *no falla* si la máscara no tiene la longitud correcta en versiones antiguas — verifica longitudes.
:::

## 2.3 · Broadcasting: operar formas distintas

NumPy 'estira' virtualmente las dimensiones de tamaño 1 para que dos arrays de formas compatibles operen sin copiar datos. Es lo que permite estandarizar una matriz completa en una línea — exactamente la normalización de variables de las diapositivas de la Clase 2.

```python
X = np.array([[25, 50_000.], [35, 80_000.], [45, 60_000.]])  # edad, salario
mu, sigma = X.mean(axis=0), X.std(axis=0)     # shape (2,) cada uno
X_std = (X - mu) / sigma                       # broadcasting (3,2)-(2,)->(3,2)
print("medias por columna:", mu)
print("X estandarizada:\n", X_std.round(2))
print("nueva media ~0:", X_std.mean(axis=0).round(10))
```

**Salida**

```text
medias por columna: [3.50000000e+01 6.33333333e+04]
X estandarizada:
 [[-1.22 -1.07]
 [ 0.    1.34]
 [ 1.22 -0.27]]
nueva media ~0: [ 0. -0.]
```

El caso más simple de broadcasting es array-escalar: en `arr * 4`, el 4 se "difunde" a todos los elementos. El caso general está gobernado por una regla formal que merece memorizarse (McKinney, ap. A):

:::note[CONCEPTO CLAVE]
La regla del broadcasting. Dos arrays son compatibles si, comparando sus shapes **desde la última dimensión hacia atrás** (las *trailing dimensions*), en cada posición las longitudes **coinciden o una de ellas es 1**. El broadcasting se realiza entonces sobre las dimensiones faltantes o de longitud 1, sin copiar datos. En nuestro ejemplo: `(3, 2)` contra `(2,)` → se alinean por la derecha → la última dimensión coincide (2 = 2) y la dimensión que falta se rellena → resultado `(3, 2)`. El propio McKinney confiesa que, incluso con experiencia, a menudo se detiene a dibujar el diagrama de shapes: hazlo tú también ante la duda.
:::

La regla explica el error más común. Estandarizar **columnas** (como arriba) funciona directo porque `mu` tiene shape `(2,)` y coincide con la última dimensión de `(3, 2)`. Pero si quisieras centrar las **filas** (restar a cada fila su media), `X.mean(axis=1)` tiene shape `(3,)`, que contra `(3, 2)` NO es compatible — alineando por la derecha, 3 ≠ 2:

```python
medias_fila = X.mean(axis=1)                 # shape (3,)
try:
    X - medias_fila                          # ValueError
except ValueError as e:
    print("ERROR:", e)
print((X - medias_fila.reshape(3, 1)).round(2))   # shape (3,1): ahora sí
print((X - medias_fila[:, np.newaxis]).shape)     # np.newaxis: misma idea
```

**Salida**

```text
ERROR: operands could not be broadcast together with shapes (3,2) (3,) 
[[-24987.5  24987.5]
 [-39982.5  39982.5]
 [-29977.5  29977.5]]
(3, 2)
```

La solución es darle al array pequeño una dimensión explícita de tamaño 1 — `reshape(3, 1)` o, más idiomático, indexar con `np.newaxis` (`medias_fila[:, np.newaxis]`), que inserta un eje nuevo justo donde lo pides. Regla nemotécnica: **para hacer broadcasting sobre un eje, la dimensión "difundida" del array pequeño debe ser 1 en ese eje**. La misma regla gobierna también la *asignación*: `arr[:] = 5` o asignar una columna `(4, 1)` a una matriz `(4, 3)` difunde los valores.

Dos virtudes del broadcasting que conviene apreciar: es **gratis en memoria** (no se materializa ninguna matriz intermedia de medias repetidas: los strides hacen el truco) y es **explícito en intención** — `(X - mu) / sigma` se lee como la fórmula matemática $X_{std} = (X - \mu) / \sigma$.

:::note[DE LAS DIAPOSITIVAS]
La diapositiva de normalización (Clase 2) advierte: «guardar promedios y desviaciones estándar del dataset de entrenamiento, aplicar sobre validación y test». ¿Por qué? Porque si recalculas μ y σ con los datos de prueba, el modelo 'vio' información del test, y en producción no tendrás un conjunto para recalcular: debes transformar cada dato nuevo con los μ y σ del entrenamiento. En sklearn esto es exactamente `scaler.fit(X_train)` y luego `scaler.transform(X_test)`. Regla: divide primero, ajusta solo con train (ver §5).
:::

:::tip[NIVEL EXPERTO]
La estandarización $x' = (x - \bar{x})/\sigma$ es solo una de las opciones de escalado. Huyen recomienda también el escalado min-max al rango $[0, 1]$, $x' = \frac{x - \min(x)}{\max(x) - \min(x)}$, o a un rango arbitrario $[a, b]$ (empíricamente, dice, $[-1, 1]$ funciona mejor); y para features con distribuciones muy sesgadas, la transformación logarítmica antes de escalar (Huyen, cap. 5). La estandarización es preferible cuando sospechas que la variable es aproximadamente normal; min-max cuando no quieres asumir nada sobre la distribución. Todas comparten la misma servidumbre: requieren estadísticas globales que deben calcularse SOLO sobre el train.
:::

## 2.4 · Agregaciones por eje y álgebra lineal

```python
M = np.arange(12).reshape(3, 4)
print("suma total:", M.sum(), "| por columna (axis=0):", M.sum(axis=0),
      "| por fila (axis=1):", M.sum(axis=1))
A = np.array([[1., 2.], [3., 4.]])
b = np.array([1., 1.])
print("A @ b =", A @ b)                      # producto matricial
print("inversa:\n", np.linalg.inv(A).round(2))
```

**Salida**

```text
suma total: 66 | por columna (axis=0): [12 15 18 21] | por fila (axis=1): [ 6 22 38]
A @ b = [3. 7.]
inversa:
 [[-2.   1. ]
 [ 1.5 -0.5]]
```

Las agregaciones (`sum`, `mean`, `std`, `var`, `min`, `max`) se llaman también **reducciones**: reducen el array a un escalar, o, con el argumento `axis`, a un array con **una dimensión menos** (McKinney, cap. 4). El catálogo completo merece tenerse a mano:

| Método | Qué calcula |
|---|---|
| `sum`, `mean` | Suma y media (total o por eje) |
| `std`, `var` | Desviación estándar y varianza (denominador n por defecto; `ddof=1` para muestral) |
| `min`, `max` | Mínimo y máximo |
| `argmin`, `argmax` | **Índices** del mínimo y máximo — clave en ML: `np.argmax(probas, axis=1)` convierte probabilidades por clase en la clase predicha |
| `cumsum`, `cumprod` | Suma/producto acumulado: no reducen, devuelven los resultados intermedios |
| `any`, `all` | Sobre booleanos: ¿alguno? / ¿todos? |

Sobre el álgebra lineal, conviene fijar las definiciones que el código usa sin nombrar:

- **Producto punto de dos vectores**: $a \cdot b = \sum_{i=1}^{n} a_i b_i$. En NumPy, `np.dot(a, b)` o el operador infijo `a @ b` (Python ≥ 3.5) (Albon, cap. 1). Geométricamente mide cuánto "se alinean" dos vectores; es la operación elemental de toda regresión lineal ($\hat{y} = X\theta$ son n productos punto) y de cada neurona de una red.
- **Producto matricial** `A @ B`: cada celda (i, j) es el producto punto de la fila i de A con la columna j de B. Requiere que las dimensiones internas coincidan: `(n, k) @ (k, m) → (n, m)`. Una matriz `(n, m)` por un vector `(m,)` da un vector `(n,)`.
- **Inversa** $A^{-1}$: la matriz tal que $A A^{-1} = I$ (la identidad). Solo existe para matrices cuadradas no singulares.
- **Traza y diagonal**: `matrix.trace()` (suma de la diagonal) y `matrix.diagonal()` aparecen "bajo el capó" de muchos métodos de ML.

A diferencia de MATLAB, en NumPy `*` entre matrices es producto **elemento a elemento**, no matricial — de ahí la advertencia de la caja siguiente. Por debajo, `numpy.linalg` delega en las mismas bibliotecas estándar de la industria que usan MATLAB y R: BLAS, LAPACK o la MKL de Intel según la build — es decir, décadas de Fortran optimizado, no código Python.

:::tip[NIVEL EXPERTO]
`axis=0` colapsa las filas (resultado por columna); `axis=1` colapsa las columnas (resultado por fila). Memoriza: el eje que pones es el que desaparece. Y `@` es producto matricial; `*` es elemento a elemento — confundirlos es el bug silencioso más común al implementar la ecuación normal. *Silencioso* porque con matrices cuadradas del mismo tamaño ambas operaciones devuelven un resultado de la misma shape y nada falla: solo los números son incorrectos. Albon dedica una receta exactamente a este contraste: `matrix_a @ matrix_b` (matricial) vs `matrix_a * matrix_b` (Hadamard, elemento a elemento). Comprobación rápida ante la duda: verifica una celda a mano.
:::

## 2.5 · Crear arrays y generar datos aleatorios

```python
print(np.zeros((2, 3)))
print(np.arange(0, 10, 2.5))            # como range, pero con flotantes
print(np.linspace(0, 1, 5))             # n puntos equiespaciados (incluye extremos)
rng = np.random.default_rng(SEMILLA)    # generador moderno con semilla
print("normal μ=170 σ=8 :", rng.normal(170, 8, 4).round(1))
print("uniforme [0,1)  :", rng.random(4).round(3))
print("enteros 1-6     :", rng.integers(1, 7, 6))
print("muestreo        :", rng.choice(["a", "b", "c"], 5, replace=True))
```

**Salida**

```text
[[0. 0. 0.]
 [0. 0. 0.]]
[0.  2.5 5.  7.5]
[0.   0.25 0.5  0.75 1.  ]
normal μ=170 σ=8 : [172.4 161.7 176.  177.5]
uniforme [0,1)  : [0.094 0.976 0.761 0.786]
enteros 1-6     : [4 1 6 3 4 3]
muestreo        : ['a' 'c' 'c' 'b' 'b']
```

Al catálogo de constructores conviene añadir `np.ones(shape)`, `np.full(shape, valor)`, `np.eye(n)` (la identidad, que reaparecerá en Ridge) y `np.empty(shape)` — ojo: `empty` NO devuelve ceros, sino memoria sin inicializar con "basura" (McKinney, cap. 4). También puedes fijar el dtype al crear: `np.zeros((2, 3), dtype=np.float32)`. Diferencia práctica entre los dos generadores de secuencias: con `arange` controlas el **paso** (y el extremo final queda excluido); con `linspace` controlas el **número de puntos** (y ambos extremos se incluyen) — para mallas de hiperparámetros o ejes de gráficas, `linspace` suele ser lo que quieres.

Sobre los números aleatorios: son **pseudoaleatorios**, como vimos en la sección 0. Además de uniforme, normal y enteros, el generador ofrece muchas distribuciones (`binomial`, `beta`, `gamma`, `chisquare`, `logistic`...) y utilidades de remuestreo (`permutation`, `shuffle`).

Nota sobre las **dos API** que verás en libros y código ajeno: la vía clásica es global — `np.random.seed(0)` y luego `np.random.normal(...)` — y es la que usan Albon (cap. 1) y McKinney (cap. 4). La vía moderna es la que usa esta sección al crear generadores explícitos: `rng = np.random.default_rng(semilla)` crea un objeto generador local con mejores propiedades estadísticas y sin estado global compartido — dos partes del código no pueden pisarse la secuencia; el preámbulo de la sección 0 fija además la semilla global clásica, de la que dependen otros ejemplos del documento (allí están los detalles de ambas API). Si heredas código con `np.random.seed`, funciona; si escribes código nuevo, usa `default_rng`.

:::tip[NIVEL EXPERTO]
Fijar la semilla hace reproducible TODO el flujo: los splits, las inicializaciones de k-medias y de las redes, los bootstrap de los bosques. Por eso casi todos los objetos de sklearn aceptan `random_state` — y por eso este documento fija `SEMILLA = 42` al inicio: mismos números, mismas figuras, siempre (ver sección 0). En sistemas en producción la reproducibilidad deja de ser una comodidad y se vuelve un requisito de ingeniería: sin semillas controladas no puedes distinguir si un cambio de métrica se debe a tu modificación o al azar del muestreo.
:::

## 2.6 · Cambiar de forma, apilar y ordenar

```python
v = np.arange(12)
M = v.reshape(3, 4)                      # mismo bloque de memoria, otra forma
print(M.shape, "| reshape(-1, 2):", v.reshape(-1, 2).shape)  # -1 = 'calcúlalo tú'
col = v.reshape(-1, 1)                   # vector COLUMNA: lo que sklearn espera
print("columna:", col.shape)
a, b = np.array([1, 2, 3]), np.array([4, 5, 6])
print("vstack:\n", np.vstack([a, b]))
print("hstack:", np.hstack([a, b]), "| np.c_:", np.c_[a, b].shape)
f1 = np.array([0.78, 0.91, 0.83])
modelos = np.array(["árbol", "logística", "rf"])
orden = np.argsort(f1)[::-1]             # índices que ordenan, descendente
print("ranking:", list(zip(modelos[orden], f1[orden])))
print("unique:", np.unique([1, 2, 2, 3, 3, 3], return_counts=True))
```

**Salida**

```text
(3, 4) | reshape(-1, 2): (6, 2)
columna: (12, 1)
vstack:
 [[1 2 3]
 [4 5 6]]
hstack: [1 2 3 4 5 6] | np.c_: (3, 2)
ranking: [(np.str_('logística'), np.float64(0.91)), (np.str_('rf'), np.float64(0.83)), 
(np.str_('árbol'), np.float64(0.78))]
unique: (array([1, 2, 3]), array([1, 2, 3]))
```

El comentario «mismo bloque de memoria, otra forma» es literal: `reshape` no mueve datos, solo cambia `shape` y `strides` — devuelve una **vista** siempre que el layout lo permita. El único requisito es que el número de elementos cuadre (`size` original = `size` nuevo); el `-1` le dice a NumPy "calcula tú esta dimensión", de modo que `reshape(-1, 1)` significa "una columna y tantas filas como hagan falta" (Albon, cap. 1). Operaciones hermanas con un matiz de memoria importante: `ravel()` aplana a 1D devolviendo vista cuando puede, mientras que `flatten()` aplana devolviendo **siempre copia** (McKinney, ap. A). La traspuesta `M.T` es otra vista sin copia.

Sobre vectores fila y columna, un matiz conceptual de Albon que aclara muchas confusiones: técnicamente un array 1D `np.array([1, 2, 3])` **no es ni fila ni columna** — no tiene segunda dimensión, y "trasponerlo" no hace nada (`v.T == v`). Solo cuando añades el segundo eje (`v.reshape(-1, 1)`, `v[:, None]` o el doble corchete `np.array([[1, 2, 3]])`) existe la distinción fila `(1, n)` / columna `(n, 1)`. sklearn exige esa segunda dimensión explícita, de ahí la caja siguiente.

Sobre el apilado: `np.vstack` apila por filas (añadir instancias), `np.hstack` concatena por columnas en 1D o añade columnas en 2D (añadir features), y `np.c_[a, b]` es el atajo para "pegar columnas" — exactamente lo que harás para añadir la columna de unos del término independiente en la ecuación normal: `np.c_[np.ones(n), X]`. La forma general de todas ellas es `np.concatenate([...], axis=...)`.

`argsort` merece atención: pertenece a la familia de funciones que devuelven **índices** en lugar de valores (`argsort`, `argmax`, `argmin`). El patrón `indices = np.argsort(criterio)` seguido de `otros_arrays[indices]` (fancy indexing, sección 2.2) ordena *varios arrays en paralelo* manteniendo la correspondencia — aquí, modelos y sus F1. El `[::-1]` invierte para orden descendente. Detalle de memoria: `arr.sort()` ordena *in place* (y si `arr` es una vista, modifica el original — cuidado), mientras que `np.sort(arr)` devuelve una copia ordenada (McKinney, cap. 4).

:::caution[ERROR TÍPICO]
El error de forma más común de sklearn: `Expected 2D array, got 1D array`. Los modelos esperan X como matriz (n, m) incluso con una sola feature → `x.reshape(-1, 1)` o `x[:, None]`. Ya lo venimos haciendo en cada fit del documento. La causa de fondo es la distinción 1D vs 2D de arriba: para sklearn, un array 1D es ambiguo (¿n instancias de 1 feature o 1 instancia de n features?), así que exige la matriz explícita. El error inverso también existe: `y` debe ser 1D `(n,)` en la mayoría de estimadores — si le pasas `(n, 1)` recibirás un `DataConversionWarning` y un `ravel()` te lo arregla.
:::

## 2.7 · Álgebra lineal: solve es mejor que inv

```python
A = np.array([[3., 1.], [1., 2.]])
b = np.array([9., 8.])
x1 = np.linalg.inv(A) @ b               # camino 'de libro'
x2 = np.linalg.solve(A, b)              # camino numéricamente estable
print("inv:", x1, "| solve:", x2)
print("norma de θ:", np.linalg.norm(x2).round(3),
      "| rango de A:", np.linalg.matrix_rank(A))
```

**Salida**

```text
inv: [2. 3.] | solve: [2. 3.]
norma de θ: 3.606 | rango de A: 2
```

Tres conceptos del código merecen definición formal (Albon, cap. 1):

- **Rango** (`np.linalg.matrix_rank`): la dimensión del espacio vectorial generado por las columnas (o filas) de la matriz. Una matriz (3, 3) con rango 2 tiene una columna que es combinación lineal de las otras — en términos de ML, una *feature redundante*. Rango completo (= min(n, m)) es la condición para que $X^TX$ sea invertible — siempre que n ≥ m; si n < m (más features que muestras), $X^TX$ nunca es invertible.
- **Determinante** (`np.linalg.det`): un escalar que resume si la matriz "colapsa" el espacio. $\det(A) = 0$ ⟺ la matriz es **singular** ⟺ no tiene inversa ⟺ sus columnas son linealmente dependientes. El ejemplo de Albon es elocuente: una matriz cuya segunda fila es el doble de la primera tiene determinante exactamente 0.0.
- **Norma** (`np.linalg.norm`): la longitud euclídea del vector, $\|\theta\|_2 = \sqrt{\sum_i \theta_i^2}$. Es la cantidad que Ridge penaliza (al cuadrado) y Lasso en su versión $\|\theta\|_1$.

Y dos más de Albon que aparecerán pronto en el curso:

- **Autovalores y autovectores** (`np.linalg.eig`): los vectores $v$ que una transformación $A$ solo **escala**, sin cambiar su dirección: $Av = \lambda v$, donde $\lambda$ es el autovalor. Son la maquinaria interna de PCA: los autovectores de la matriz de covarianza son las direcciones de máxima varianza, y sus autovalores, cuánta varianza captura cada una.
- **Pseudo-inversa de Moore-Penrose** (`np.linalg.pinv`) y **SVD** (`np.linalg.svd`): la generalización de la inversa a matrices no cuadradas o singulares, y la descomposición que la sustenta. `lstsq` las usa por debajo (McKinney, cap. 4).

:::tip[NIVEL EXPERTO]
`solve(A, b)` resuelve el sistema sin construir la inversa: más rápido y más estable cuando A está mal condicionada. Aplica a la ecuación normal de la sección 8: en producción se escribe `np.linalg.solve(X.T @ X, X.T @ y)` (o mejor, `lstsq`), no `inv(X.T @ X) @ ...`. Si `X.T @ X` no es invertible (features colineales), `inv` explota; Ridge lo arregla sumando αI a la diagonal — regularizar también estabiliza el álgebra. El porqué técnico: `solve` factoriza A (descomposición LU) y resuelve por sustitución, mientras que construir la inversa explícita resuelve n sistemas (uno por columna de I) y luego multiplica — más operaciones, más error de redondeo acumulado. *Mal condicionada* significa que pequeñas perturbaciones en los datos producen grandes cambios en la solución; puedes medirlo con `np.linalg.cond(A)` (cuanto mayor, peor; con colinealidad perfecta, infinito). La conexión con el determinante y el rango: $\det(X^TX) \approx 0$ ⟺ rango deficiente ⟺ condición enorme ⟺ la ecuación normal es numéricamente inestable. Sumar $\alpha I$ (Ridge) desplaza todos los autovalores en $+\alpha$, alejándolos de cero: por eso "regularizar también estabiliza el álgebra".
:::

:::note[PRACTÍCALO]
Ejercicio. Dado `a = np.arange(1, 21)`, obtén en una línea los múltiplos de 3 que estén por encima de la media de `a`.

<details>
<summary>Ver solución</summary>

Solución: `a[(a % 3 == 0) & (a > a.mean())]` → `[12, 15, 18]` (media = 10.5). Dos condiciones, paréntesis y `&`: el patrón de la sección 2.2.

</details>
:::

## Aplicaciones reales

- **Toda matriz de diseño que toques será un ndarray.** `df.values` (o `df.to_numpy()`) en pandas, la entrada y salida de cada `fit`/`predict`/`transform` de sklearn, los pesos de una red antes de convertirse en tensores: NumPy es la *lingua franca* de intercambio de datos del ecosistema científico de Python (McKinney, cap. 4).
- **Estandarización en producción**: el pipeline real es exactamente el de la sección 2.3 — calcular μ y σ sobre el train, serializarlos junto al modelo, y aplicarlos a cada petición nueva. Cuando los datos en producción se alejan de esas estadísticas (drift), toca reentrenar (Huyen, cap. 5).
- **Sistemas de recomendación y NLP**: matrices usuarios × ítems o documentos × vocabulario con >99% de ceros se manejan como matrices dispersas CSR — sin ellas, ni la memoria ni el tiempo de cómputo alcanzan (Albon, cap. 1).
- **Métricas vectorizadas**: accuracy es `(y_pred == y_test).mean()`; la clase predicha desde probabilidades es `np.argmax(probas, axis=1)`; capar predicciones a un rango válido es `np.clip` o `np.where`. Todo el cálculo de métricas de los próximos temas es indexación booleana + agregaciones.
- **PCA y compresión**: la descomposición en autovalores/autovectores de la sección 2.7 es literalmente lo que hace `PCA` de sklearn con la matriz de covarianza (vía SVD, su prima numéricamente estable).
- **Simulación y bootstrap**: `rng.choice(n, n, replace=True)` genera los índices de una muestra bootstrap; los bosques aleatorios de la parte de ensembles repiten esto cientos de veces.

## Errores comunes y malinterpretaciones

*(Trampas documentadas en McKinney, cap. 4 y ap. A, y en Albon, cap. 1.)*

1. **Usar `and`/`or` en condiciones sobre arrays** en lugar de `&`/`|` con paréntesis → `ValueError` o, peor, precedencia incorrecta sin error.
2. **Confundir `*` con `@`**: producto elemento a elemento vs matricial. Con shapes compatibles no hay error, solo resultados silenciosamente incorrectos.
3. **Modificar una vista creyendo que es una copia**: los slices son vistas; `arr[5:8] = 0` modifica el original. Si necesitas independencia: `.copy()`.
4. **Creer que `np.vectorize` acelera**: solo embellece la interfaz; por debajo es un bucle de Python.
5. **Olvidar la regla del broadcasting** y sorprenderse de que `(3, 2) - (3,)` falle mientras `(3, 2) - (2,)` funciona: las shapes se alinean por la derecha.
6. **`astype(int)` para "redondear"**: trunca, no redondea — usa `np.round` antes si quieres redondeo.
7. **Pasar X 1D a sklearn**: `Expected 2D array` → `reshape(-1, 1)`. Y su gemelo: pasar y 2D cuando se espera 1D.
8. **Invertir matrices porque "así está en la fórmula"**: usa `solve` o `lstsq`; la inversa explícita es más lenta y amplifica el error con matrices mal condicionadas.
9. **`np.empty` no son ceros**: es memoria sin inicializar. Para inicializar a cero, `np.zeros`.

## Conexiones con otros temas

- **Sección 1 (Python)**: la indexación booleana es la versión vectorizada del patrón filtrar+transformar de las comprehensions; las ufuncs sustituyen a `map`.
- **Sección 3 (pandas)**: un DataFrame es, en esencia, un diccionario de arrays NumPy con etiquetas; sus filtros (`df[df.col > 0]`) son máscaras booleanas, y sus operaciones columna-escalar son broadcasting (McKinney, cap. 4).
- **Sección de preprocesamiento**: `StandardScaler` y `MinMaxScaler` implementan exactamente las fórmulas de la sección 2.3 con la disciplina fit-en-train/transform-en-todo (ver §5).
- **Sección 8 (regresión lineal)**: la ecuación normal $\theta = (X^TX)^{-1}X^Ty$ se implementa con `solve`/`lstsq` (sección 2.7); la columna de unos se añade con `np.c_` (sección 2.6); Ridge suma `α * np.eye(m)` antes de resolver.
- **PCA y reducción de dimensionalidad**: autovalores y autovectores de la matriz de covarianza (sección 2.7).
- **Deep learning**: los tensores de PyTorch/TensorFlow copian la API de NumPy (shape, dtype, broadcasting, reducción por ejes); dominar NumPy es el 80% de la curva de aprendizaje de los tensores.
- **MLOps (Huyen)**: reproducibilidad por semillas, estadísticas de escalado como artefactos versionados junto al modelo, y reentrenamiento ante drift son prácticas de sistemas, no solo de notebooks (Huyen, cap. 5).

## Ideas clave para recordar

- Un ndarray = puntero a memoria contigua + dtype + shape + strides. Las vistas (slices, reshape, traspuesta) cambian shape/strides sin copiar; la indexación booleana y fancy siempre copian.
- Vectorizar es mover el bucle de Python a C: 10-100x más rápido y menos memoria. Nunca un bucle donde quepa una ufunc.
- Máscara booleana = condición → array True/False → filtra, cuenta (`mask.sum()`) o asigna (`arr[mask] = v`). Operadores: `&`, `|`, `~`, con paréntesis.
- Broadcasting: shapes alineadas por la derecha; cada dimensión debe coincidir o ser 1. Para operar por filas, añade el eje: `medias[:, np.newaxis]`.
- El eje que pones en `axis=` es el que desaparece. `argmax`/`argsort` devuelven índices, no valores.
- `@` matricial, `*` elemento a elemento. `solve`/`lstsq` mejor que `inv`. Rango deficiente ⟺ det≈0 ⟺ colinealidad ⟺ inestabilidad; Ridge (+αI) la cura.
- Semilla fija (`default_rng(42)`, `random_state=42`) = experimentos reproducibles de punta a punta.
- sklearn quiere X como (n, m) — `reshape(-1, 1)` para una sola feature — e y como (n,).

## Preguntas de estudio

1. **¿Por qué NumPy es entre 10 y 100 veces más rápido que un bucle de Python puro?** *Porque almacena los datos del mismo tipo en un bloque contiguo de memoria y opera sobre él con bucles compilados en C, sin la resolución dinámica de tipos ni la creación de objetos del intérprete; además la memoria contigua aprovecha las cachés del CPU (McKinney, cap. 4 y ap. A).*
2. **Enuncia la regla formal del broadcasting y aplícala: ¿es compatible (3, 2) con (3,)? ¿Y con (2,)?** *Dos shapes son compatibles si, alineadas desde la última dimensión, cada par coincide o uno vale 1. (3, 2) vs (3,): 2 ≠ 3 → incompatible. (3, 2) vs (2,): 2 = 2 y la dimensión faltante se difunde → compatible, resultado (3, 2). Para el primer caso se reescribe como (3, 1) con `reshape` o `np.newaxis`.*
3. **¿Qué diferencia hay entre una vista y una copia, y qué operaciones produce cada una?** *Una vista comparte la memoria del array original (modificarla modifica el original); una copia es independiente. Slices, `reshape` (cuando el layout lo permite), `ravel` (cuando puede) y la traspuesta dan vistas; la indexación booleana, el fancy indexing, `flatten` y `astype` dan siempre copias.*
4. **¿Por qué estandarizar con μ y σ calculadas sobre todo el dataset (antes de dividir) es data leakage?** *Porque la media y la varianza del test se filtran al entrenamiento y la métrica de test sobreestima el rendimiento real. Regla: divide primero, ajusta solo con train (ver §5).*
5. **¿Qué hace `axis=0` en `M.sum(axis=0)` y cómo lo recuerdas?** *Colapsa las filas y devuelve un resultado por columna; el eje que se indica es el que desaparece de la shape.*
6. **¿Cuál es la diferencia entre `A * B` y `A @ B`, y por qué el error es "silencioso"?** *`*` multiplica elemento a elemento (Hadamard); `@` es el producto matricial (productos punto fila×columna). Con matrices cuadradas del mismo tamaño ambas devuelven la misma shape sin lanzar error, así que el bug solo se detecta verificando valores.*
7. **¿Por qué `np.linalg.solve(A, b)` es preferible a `np.linalg.inv(A) @ b`?** *`solve` factoriza A y resuelve el sistema directamente: menos operaciones y menos error de redondeo, crucial cuando A está mal condicionada. Construir la inversa explícita es más lento y amplifica la inestabilidad; con features colineales (rango deficiente, det≈0) `inv` directamente falla, y Ridge lo remedia sumando αI.*
8. **Define rango y determinante, y conéctalos con la ecuación normal.** *El rango es la dimensión del espacio generado por las columnas; el determinante mide si la matriz colapsa el espacio (det = 0 ⟺ singular ⟺ columnas linealmente dependientes) (Albon, cap. 1). Si X tiene features colineales, X^TX pierde rango, su determinante es ≈0 y la ecuación normal no puede resolverse de forma estable.*
9. **¿Qué es un autovector y dónde aparece en ML?** *Un vector v que la transformación A solo escala sin rotar: Av = λv, con λ su autovalor. En PCA, los autovectores de la matriz de covarianza son las componentes principales y los autovalores la varianza que captura cada una.*
10. **¿Para qué sirven las matrices dispersas y cuándo las usarías?** *Almacenan solo los elementos no nulos con sus índices, ahorrando memoria y cómputo cuando la inmensa mayoría de valores son cero — matrices usuario×ítem, bolsas de palabras, one-hot encodings de alta cardinalidad. En SciPy: `sparse.csr_matrix`.*
