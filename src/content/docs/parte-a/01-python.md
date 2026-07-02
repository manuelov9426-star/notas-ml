---
title: "1 · Python esencial para datos"
kicker: "Parte A · Fundamentos del manual"
chapterMeta: "2 ejercicios"
---


pandas y scikit-learn están escritos en Python: cuando un pipeline falla, el error habla de una lista, un diccionario o un tipo de dato. Dominar estas piezas es lo que separa programar de copiar y rezar. Esta sección viene del manual y es la base de todo lo demás.

Hay una razón más profunda para empezar aquí: McKinney advierte que entender la semántica de referencias de Python —cuándo, cómo y por qué se copian (o no) los datos— es **especialmente crítico cuando se trabaja con datasets grandes** (McKinney, cap. 2). Un `b = a` mal entendido en una lista de 5 elementos es una anécdota; el mismo malentendido sobre un DataFrame de 10 GB es un bug de producción o un consumo de memoria duplicado. Además, Python es un lenguaje de **tipado dinámico pero fuerte**: las variables no llevan tipo asociado (puedes reasignar `a = 5` y luego `a = 'foo'`), pero cada objeto sí tiene un tipo estricto, y `'5' + 5` lanza `TypeError` en lugar de convertir implícitamente como harían JavaScript o Visual Basic. Esa combinación —flexibilidad en los nombres, rigor en los objetos— explica la mayoría de los errores que verás al limpiar datos reales.

## 1.1 · Tipos y estructuras: cuándo usar cada una

| Estructura | Sintaxis | Mutable | Úsala cuando… |
|---|---|---|---|
| Lista | `[1, 2, 3]` | Sí | orden importa y el contenido cambia (la más común) |
| Tupla | `(1, 2)` | No | datos fijos: coordenadas, retornos múltiples, claves de dict |
| Diccionario | `{'a': 1}` | Sí | buscar por clave en O(1): configuraciones, conteos, mapeos |
| Conjunto (set) | `{1, 2}` | Sí | pertenencia rápida y eliminación de duplicados |

```python
ventas = [120, 85, 200, 45, 300]              # lista
config = {"modelo": "rf", "n_arboles": 100}    # dict
unicos = set([1, 2, 2, 3, 3, 3])               # set elimina duplicados
print(ventas[1:3], "| último:", ventas[-1])    # slicing
print(config.get("alpha", "no definido"))      # .get evita KeyError
print(unicos, "| ¿está el 2?:", 2 in unicos)
```

**Salida**

```text
[85, 200] | último: 300
no definido
{1, 2, 3} | ¿está el 2?: True
```

**Por qué dict y set son O(1) y la lista es O(n).** Comprobar `x in lista` obliga a Python a hacer un **barrido lineal** elemento a elemento; en dicts y sets, que están implementados sobre **tablas hash**, la misma comprobación se resuelve en tiempo constante (McKinney, cap. 3). Formalmente: la búsqueda en lista cuesta $O(n)$ y la búsqueda en dict/set cuesta $O(1)$ amortizado, porque la clave se transforma con una función hash en una posición de memoria casi directa. Con $n = 10^6$ elementos, la diferencia es de seis órdenes de magnitud por consulta. Regla práctica: si tu código hace `if x in coleccion` dentro de un bucle, esa colección debería ser un set o un dict, no una lista.

El mismo razonamiento de costes aplica a otras operaciones de lista:

- `append` al final es barato; `insert` en una posición intermedia es **caro**, porque hay que desplazar internamente las referencias de todos los elementos posteriores. Si necesitas insertar por ambos extremos, usa `collections.deque`.
- Concatenar con `+` crea una lista nueva y copia los objetos; si construyes una lista grande por trozos, `extend` es claramente preferible.
- Para mantener una lista ordenada e insertar sin reordenar todo, el módulo `bisect` implementa búsqueda binaria (`bisect.bisect` encuentra el punto de inserción, `bisect.insort` inserta); cuidado: no verifica que la lista esté ordenada, y sobre una lista desordenada da resultados incorrectos sin avisar.

**Hashabilidad: por qué una lista no puede ser clave de dict.** Las claves de un diccionario (y los elementos de un set) deben ser objetos **inmutables**: escalares (`int`, `float`, `str`) o tuplas cuyos elementos sean a su vez inmutables. El término técnico es *hashability*, y se puede comprobar con la función `hash()`:

```python
print(hash("string"))        # OK: los strings son hashables
print(hash((1, 2, (2, 3))))  # OK: tupla de inmutables
# hash((1, 2, [2, 3]))       # TypeError: unhashable type: 'list'
d = {}
d[tuple([1, 2, 3])] = 5      # truco: convertir la lista a tupla
print(d)
```

**Salida**

```text
5023931463650008331   # <- varía en cada sesión
-9209053662355515447
{(1, 2, 3): 5}
```

El valor exacto de la primera línea (el hash del string) varía entre sesiones, porque CPython aleatoriza el hash de los strings con la semilla `PYTHONHASHSEED`; el hash de la tupla de enteros, en cambio, es determinista.

La intuición: si la clave pudiera mutar después de insertarse, su hash cambiaría y el diccionario ya no podría encontrarla. Por eso la tupla —inmutable— es la clave compuesta natural (por ejemplo, `(cliente_id, fecha)` como clave de un conteo).

:::note[CONCEPTO CLAVE]
Una tupla es inmutable en su **estructura**, no necesariamente en su **contenido**: no puedes reasignar qué objeto vive en cada posición, pero si una posición contiene una lista, esa lista sí puede mutarse in situ (`tup[1].append(3)` funciona). De ahí que una tupla solo sea hashable si *todos* sus elementos lo son.
:::

Tres idiomas de diccionario que usarás a diario:

```python
claves  = ["a", "b", "c"]; valores = [1, 2, 3]
mapeo   = dict(zip(claves, valores))          # dict desde dos secuencias
print(mapeo)

conteo = {}
for letra in "abracadabra":
    conteo[letra] = conteo.get(letra, 0) + 1  # .get con default = contador
print(conteo)

from collections import defaultdict
por_letra = defaultdict(list)                  # default automático por clave
for palabra in ["ana", "luis", "alba"]:
    por_letra[palabra[0]].append(palabra)
print(dict(por_letra))
```

**Salida**

```text
{'a': 1, 'b': 2, 'c': 3}
{'a': 5, 'b': 2, 'r': 2, 'c': 1, 'd': 1}
{'a': ['ana', 'alba'], 'l': ['luis']}
```

Los sets, además de eliminar duplicados, soportan álgebra de conjuntos completa: unión `a | b`, intersección `a & b`, diferencia `a - b`, diferencia simétrica `a ^ b`, y los predicados `issubset` / `issuperset`. En datos esto se traduce en preguntas del tipo "¿qué columnas tiene el CSV de hoy que no tenía el de ayer?" → `set(cols_hoy) - set(cols_ayer)`.

:::caution[ERROR TÍPICO]
Las listas se pasan por referencia: `b = a` no copia, apunta a la misma lista; modificar `b` modifica `a`. Para copiar de verdad: `b = a.copy()` (o `a[:]`). El mismo fenómeno reaparece en pandas con las vistas de un DataFrame — el mecanismo Copy-on-Write de pandas 3 y su aviso `ChainedAssignmentError` (sección 3.1) existen precisamente para domarlo. McKinney lo formula con precisión: asignar es **vincular un nombre a un objeto** (*binding*), nunca copiar datos; y al pasar un objeto a una función se crea una variable local que referencia **el mismo objeto original**, por lo que la función puede mutar el argumento como efecto colateral (McKinney, cap. 2). Para distinguir "mismo objeto" de "objetos iguales": `a is b` comprueba identidad (misma dirección), `a == b` comprueba igualdad de contenido. `list(a)` o `a.copy()` crean una copia **superficial** (*shallow*): la lista nueva es otro objeto, pero sus elementos siguen siendo referencias a los mismos objetos internos; para estructuras anidadas necesitas `copy.deepcopy`.
:::

```python
a = [1, 2, 3]
b = a            # mismo objeto
c = list(a)      # copia (superficial)
a.append(4)
print(b, c)                     # b cambió con a; c no
print(a is b, a is c, a == c)   # identidad vs igualdad
```

**Salida**

```text
[1, 2, 3, 4] [1, 2, 3]
True False False
```

:::tip[NIVEL EXPERTO]
McKinney recomienda comunicar (o mejor, evitar) los **efectos colaterales** (*side effects*): que una función mute sus argumentos debe ser una decisión explícita y documentada, y "si es posible, favorece la inmutabilidad". scikit-learn sigue esta filosofía: `StandardScaler().fit_transform(X)` devuelve un array nuevo y no toca `X`. Cuando escribas tus propios transformadores (sección 1.6), respeta el contrato: no mutes la entrada.
:::

## 1.2 · Strings y f-strings

```python
nombre = "  Ana María Pérez "
print(nombre.strip().lower().replace(" ", "_"))   # encadenar métodos
correo = "ana.perez@empresa.com"
usuario, dominio = correo.split("@")               # desempaquetado
print(f"usuario={usuario!r} | dominio={dominio!r} | métrica={0.87654:.2%}")
```

**Salida**

```text
ana_maría_pérez
usuario='ana.perez' | dominio='empresa.com' | métrica=87.65%
```

**Por qué se pueden encadenar métodos.** Los strings de Python son **inmutables**: `a[10] = 'f'` lanza `TypeError`, y métodos como `.replace()` no modifican el string original sino que **devuelven uno nuevo** (McKinney, cap. 2). Esa es exactamente la propiedad que hace posible el encadenado `nombre.strip().lower().replace(...)`: cada eslabón recibe un string fresco y produce otro. La contrapartida: concatenar miles de strings con `+` en un bucle crea miles de objetos intermedios; para eso existe `"separador".join(lista_de_strings)`.

Detalles del ejemplo que conviene saber leer:

- `!r` dentro de la f-string aplica `repr()` al valor: muestra el string **con sus comillas**, lo que delata espacios invisibles o caracteres raros — oro puro al depurar datos sucios.
- `:.2%` es el **mini-lenguaje de formato** (el mismo de `str.format`, que McKinney documenta en cap. 2): `0.87654` → `87.65%`. Otros habituales: `:.3f` (3 decimales), `:,` (separador de miles), `:>10` (alineado a la derecha en 10 caracteres).
- El desempaquetado `usuario, dominio = correo.split("@")` falla con `ValueError` si el string tiene cero o más de un `@` — un validador gratuito.

Dos extensiones que aparecerán tarde o temprano en cualquier proyecto de datos:

```python
ruta = r"C:\nueva\tabla.csv"        # r-string: la barra invertida es literal
print(ruta)
val = "español"
b = val.encode("utf-8")             # str -> bytes (para archivos/red)
print(b, "->", b.decode("utf-8"))   # bytes -> str
```

**Salida**

```text
C:\nueva\tabla.csv
b'espa\xc3\xb1ol' -> español
```

:::note[CONCEPTO CLAVE]
En Python 3 el string es **Unicode de primera clase** y los bytes son otro tipo distinto (`bytes`). Convertir entre ambos exige declarar la codificación: `encode`/`decode` con `'utf-8'`, `'latin1'`, etc. Cuando `pd.read_csv` escupe `UnicodeDecodeError` con un CSV exportado de Excel en Windows, el problema es exactamente este: el archivo está en `latin1`/`cp1252` y tú lo lees como `utf-8`. Solución: `pd.read_csv(ruta, encoding="latin1")`.
:::

## 1.3 · Control de flujo, enumerate y zip

```python
modelos = ["logística", "árbol", "random forest"]
f1s     = [0.81, 0.78, 0.88]
mejor, mejor_f1 = None, -1
for nombre, f1 in zip(modelos, f1s):          # zip recorre en paralelo
    if f1 > mejor_f1:
        mejor, mejor_f1 = nombre, f1
for i, m in enumerate(modelos, start=1):      # enumerate da el índice
    print(f"{i}. {m}")
print("ganador:", mejor, "con F1 =", mejor_f1)
```

**Salida**

```text
1. logística
2. árbol
3. random forest
ganador: random forest con F1 = 0.88
```

Observa el idioma `mejor, mejor_f1 = nombre, f1`: es **empaquetado y desempaquetado de tuplas** en una sola línea (la parte derecha construye una tupla implícita, la izquierda la desempaqueta). Es el mismo mecanismo que permite el intercambio `a, b = b, a` sin variable temporal y los retornos múltiples de funciones (McKinney, cap. 3).

Dos comportamientos de `zip` que conviene memorizar:

- `zip` se detiene en la secuencia **más corta**, sin avisar. Si `f1s` tuviera dos elementos, el bucle iteraría dos veces y el tercer modelo desaparecería en silencio. Cuando las longitudes deben coincidir, valida antes con `len()` (o usa `zip(..., strict=True)` en Python ≥ 3.10).
- `zip(*pares)` —con asterisco— **deshace** el emparejado: convierte una lista de tuplas en tuplas de columnas. Es la transposición filas↔columnas en miniatura:

```python
pares = [("ana", 0.91), ("luis", 0.83), ("eva", 0.95)]
nombres, scores = zip(*pares)        # "unzip"
print(nombres); print(scores)
```

**Salida**

```text
('ana', 'luis', 'eva')
(0.91, 0.83, 0.95)
```

**La expresión ternaria.** Python permite condensar un `if/else` que produce un valor en una sola expresión: `valor = expr_si if condición else expr_no` (McKinney, cap. 2). Solo se evalúa la rama ganadora —la otra ni se ejecuta, lo cual importa si las ramas son costosas—, pero McKinney advierte que se sacrifica legibilidad si la condición o las ramas son complejas. La verás constantemente en limpieza de datos:

```python
edad = -3
edad_limpia = edad if edad >= 0 else None     # ternario: valor o centinela
print("Etiqueta:", "válida" if edad_limpia is not None else "inválida")
```

**Salida**

```text
Etiqueta: inválida
```

:::tip[NIVEL EXPERTO]
El ternario de Python es el antecesor mental de `np.where(condición, x, y)` —que NumPy documenta literalmente como su "versión vectorizada de la expresión ternaria" (McKinney, cap. 4)— y de `df["col"].where(...)` en pandas. Mismo patrón, tres niveles: escalar (ternario), array (`np.where`), columna (pandas).
:::

## 1.4 · Comprehensions: el patrón filtrar + transformar

Es la construcción más usada del Python para datos, y es exactamente el mismo patrón mental que los filtros booleanos de pandas y las máscaras de NumPy.

```python
ventas = [120, 85, 200, 45, 300]
grandes = [v * 1.19 for v in ventas if v > 100]        # filtrar + transformar
indice  = {i: v for i, v in enumerate(ventas) if v > 100}  # dict comprehension
print(grandes); print(indice)
```

**Salida**

```text
[142.79999999999998, 238.0, 357.0]
{0: 120, 2: 200, 4: 300}
```

La forma general es `[expr for val in colección if condición]`, que equivale exactamente al bucle `for val in colección: if condición: resultado.append(expr)` — el `if` puede omitirse si no hay filtro (McKinney, cap. 3). La familia es completa: con corchetes produce listas, con llaves y `clave: valor` produce dicts, y con llaves a secas produce **sets**:

```python
nombres = ["ana", "Ana", "ANA", "luis"]
unicos  = {n.lower() for n in nombres}        # set comprehension: deduplica
print(unicos)
```

**Salida**

```text
{'ana', 'luis'}
```

¿Y ese `142.79999999999998` de la salida original? No es un bug de Python: es la aritmética **IEEE 754** en la que los floats se almacenan en binario, y `1.19` no tiene representación binaria exacta (igual que $1/3$ no la tiene en decimal). El error es del orden de $10^{-14}$, irrelevante para ML, pero explica por qué **nunca** se comparan floats con `==`: usa `math.isclose(a, b)` o `np.allclose`. Lo reencontrarás al comparar métricas y al testear pipelines.

:::caution[ERROR TÍPICO]
Las comprehensions anidadas existen (`[x for fila in matriz for x in fila]`, con los `for` en el mismo orden que el bucle anidado equivalente), pero McKinney advierte que más allá de dos niveles se vuelven difíciles de leer y conviene volver al bucle explícito. La elegancia de una comprehension es su única justificación: si necesitas pensarla dos veces, escríbela como bucle.
:::

## 1.5 · Funciones: argumentos, *args/**kwargs y lambda

```python
def evaluar(y_real, y_pred, *, redondeo=3, verbose=False, **extras):
    # * obliga a pasar lo siguiente por nombre; **extras absorbe lo demás
    error = sum(abs(a - b) for a, b in zip(y_real, y_pred)) / len(y_real)
    if verbose: print("extras recibidos:", extras)
    return round(error, redondeo)
print("MAE:", evaluar([3, 5, 2], [2.5, 5.4, 2.2], verbose=True, modelo="v1"))
pares = [("ana", 0.91), ("luis", 0.83), ("eva", 0.95)]
print(sorted(pares, key=lambda t: t[1], reverse=True))   # lambda = función anónima
```

**Salida**

```text
extras recibidos: {'modelo': 'v1'}
MAE: 0.367
[('eva', 0.95), ('ana', 0.91), ('luis', 0.83)]
```

La métrica que calcula `evaluar` es el **MAE** (*mean absolute error*):

$$\text{MAE} = \frac{1}{n}\sum_{i=1}^{n} \left| y_i - \hat{y}_i \right|$$

Fíjate en que el `sum(...)` recibe una *generator expression* (sección 1.9): no se materializa ninguna lista intermedia de errores absolutos.

Anatomía de la firma, pieza a pieza:

- **Posicionales vs keyword**: los argumentos con nombre deben ir después de los posicionales, pero liberan de recordar el orden — solo importan los nombres (McKinney, cap. 3). En código de ML esto es higiene básica: `train_test_split(X, y, test_size=0.2, stratify=y)` se lee solo.
- **`*` solitario**: todo lo que sigue es *keyword-only*. scikit-learn adoptó esta convención en sus estimadores precisamente para evitar llamadas posicionales ambiguas como `SVC(1.0, 'rbf', 3)`.
- **`**extras`**: absorbe keywords no declarados en un dict. Es el mecanismo con el que las librerías "pasan hacia abajo" opciones (`pd.read_csv` reenvía decenas de kwargs al parser de C).
- Si una función no encuentra `return`, devuelve `None` automáticamente — origen del clásico `TypeError: 'NoneType' object is not subscriptable` cuando olvidaste el `return`.

**Scope y namespaces.** Las variables asignadas dentro de una función viven en el **namespace local**, que nace al llamar la función y muere al salir; para reasignar una variable global desde dentro hace falta `global`, cuyo uso McKinney desaconseja explícitamente — si necesitas mucho estado global, probablemente necesitas una clase. Esa observación es el puente directo a la sección 1.6: los objetos de sklearn son exactamente eso, estado (`coef_`, `lr`) empaquetado con las funciones que lo usan (`fit`, `predict`).

**Retornos múltiples = una tupla.** Cuando escribes `return a, b, c`, la función devuelve **un solo objeto** (una tupla) que luego se desempaqueta. Por eso `X_train, X_test, y_train, y_test = train_test_split(...)` funciona: es desempaquetado de tupla, no magia. Si los valores son muchos, devolver un dict es una alternativa más legible.

**Las funciones son objetos.** Se pueden guardar en listas, pasar como argumentos y devolver desde otras funciones. McKinney lo ilustra con un patrón de limpieza de datos memorable: una lista de operaciones `clean_ops = [str.strip, remove_punctuation, str.title]` que se aplican en cadena a cada string, haciendo el pipeline de limpieza configurable a alto nivel. Este es, conceptualmente, el germen del `Pipeline` de sklearn: una lista de transformaciones aplicadas en orden.

```python
import re
def quitar_simbolos(s):
    return re.sub(r"[!#?]", "", s)

ops = [str.strip, quitar_simbolos, str.title]   # funciones como datos
def limpiar(strings, ops):
    return [eval_ops(s, ops) for s in strings]
def eval_ops(s, ops):
    for f in ops:
        s = f(s)
    return s
print(limpiar(["  ana!", "LUIS?  ", "eva#"], ops))
```

**Salida**

```text
['Ana', 'Luis', 'Eva']
```

Sobre `lambda`: es una función **anónima** de una sola expresión cuyo resultado es el valor de retorno; "anónima" en sentido literal, porque a diferencia de `def` nunca recibe un atributo `__name__` explícito. Su hábitat natural en datos es el argumento `key=` de `sorted`/`sort` y los `apply` de pandas. Un ejemplo fino de McKinney: ordenar strings por su número de letras **distintas** con `key=lambda x: len(set(x))`.

:::tip[NIVEL EXPERTO]
**Closures y aplicación parcial.** Una función definida dentro de otra "captura" las variables del entorno donde nació — eso es un *closure*: `def multiplicador(k): return lambda x: k * x` devuelve funciones que recuerdan su `k` aunque `multiplicador` ya haya terminado. La versión estándar y explícita de esta idea es el **currying** con `functools.partial`: `add_five = partial(add_numbers, 5)` deriva una función nueva fijando parte de los argumentos de otra. En ML lo usarás para fijar hiperparámetros en callbacks: `partial(pd.read_csv, sep=";", encoding="latin1")` te da "tu" lector de CSV corporativo en una línea.
:::

## 1.6 · POO: la mecánica interna de scikit-learn

Programar orientado a objetos no es opcional en ML: cada modelo de sklearn es un objeto que guarda lo aprendido en `fit` y sabe usarlo en `predict`. Entender clases, herencia y la convención del guion bajo permite leer cualquier estimador de un vistazo.

```python
class ModeloBase:
    version = "1.0"                            # atributo de CLASE (compartido)
    def __init__(self, lr=0.01):
        self.lr = lr                           # hiperparámetro (sin guion bajo)
        self.entrenado = False
    def fit(self, X, y):
        self.coef_ = np.zeros(X.shape[1])      # aprendido (CON guion bajo)
        self.entrenado = True
        return self                            # retornar self permite encadenar
    def __repr__(self):                        # dunder: cómo se imprime el objeto
        return f"ModeloBase(lr={self.lr}, entrenado={self.entrenado})"
class Regresion(ModeloBase):                   # herencia
    def __init__(self, lr=0.01, alpha=1.0):
        super().__init__(lr)                   # reutiliza el constructor del padre
        self.alpha = alpha

m = Regresion(lr=0.05).fit(np.zeros((5, 3)), np.zeros(5))
print(m, "| coef_:", m.coef_, "| versión:", Regresion.version)
```

**Salida**

```text
ModeloBase(lr=0.05, entrenado=True) | coef_: [0. 0. 0.] | versión: 1.0
```

(El código asume `import numpy as np` ya ejecutado, como en el resto del manual.)

Vocabulario que el ejemplo pone en juego, con el respaldo de McKinney (cap. 2): los objetos tienen **atributos** (otros objetos guardados "dentro": `self.lr`, `self.coef_`) y **métodos** (funciones con acceso al estado interno: `fit`), ambos accesibles con la sintaxis `obj.nombre`; también dinámicamente con `getattr(obj, "fit")`, que es como sklearn comprueba internamente si un estimador "sabe" hacer `predict_proba`. Para verificar tipos existe `isinstance(obj, Clase)` —que acepta tuplas de tipos: `isinstance(x, (int, float))`— y, gracias a la herencia, `isinstance(m, ModeloBase)` es `True` aunque `m` sea una `Regresion`.

:::note[CONCEPTO CLAVE]
**Duck typing: la filosofía de tipos de sklearn.** A menudo no importa el tipo de un objeto, sino si tiene los métodos o el comportamiento esperado: "si camina como pato y grazna como pato, es un pato". McKinney lo ejemplifica comprobando si algo es iterable con `iter(obj)` dentro de un `try/except` en vez de mirar su tipo. sklearn funciona exactamente así: un `Pipeline` no exige que tus pasos hereden de ninguna clase concreta — exige que **respondan** a `fit` y `transform`. Heredar de `BaseEstimator` y `TransformerMixin` (abajo) no es para "ser del tipo correcto", sino para recibir gratis utilidades (`get_params`, `set_params`, `fit_transform`) que hacen al objeto compatible con `GridSearchCV` y `clone`.
:::

:::tip[NIVEL EXPERTO]
**La convención del guion bajo.** En sklearn, los atributos aprendidos durante `fit` llevan guion bajo final (`coef_`, `cluster_centers_`, `feature_importances_`): no existen hasta entrenar. Los que no lo llevan (`fit_intercept`, `n_estimators`) son hiperparámetros que defines tú. Esto explica el error `NotFittedError`: pediste un atributo con guion bajo antes de llamar a `fit`. La convención también dicta el diseño limpio de `__init__`: solo asignar hiperparámetros, sin lógica ni validación — todo el trabajo ocurre en `fit`, que es lo que permite a `GridSearchCV` clonar y reconfigurar estimadores libremente.
:::

El puente definitivo entre POO y ML: un transformador propio que, por heredar de `BaseEstimator` y `TransformerMixin`, encaja en cualquier `Pipeline` con validación cruzada — sin fuga de datos.

```python
from sklearn.base import BaseEstimator, TransformerMixin
class CapadorOutliers(BaseEstimator, TransformerMixin):
    # Recorta valores extremos con la regla del rango intercuartílico (IQR)
    def __init__(self, factor=1.5):
        self.factor = factor
    def fit(self, X, y=None):
        Q1, Q3 = np.percentile(X, [25, 75], axis=0)
        IQR = Q3 - Q1
        self.low_, self.high_ = Q1 - self.factor*IQR, Q3 + self.factor*IQR
        return self
    def transform(self, X):
        return np.clip(X, self.low_, self.high_)
datos = np.array([[1.0], [2.0], [2.5], [3.0], [50.0]])   # el 50 es un outlier
print("antes  :", datos.ravel())
print("después:", CapadorOutliers().fit_transform(datos).ravel())
```

**Salida**

```text
antes  : [ 1.   2.   2.5  3.  50. ]
después: [1.  2.  2.5 3.  4.5]
```

**La matemática del capador.** La regla IQR define como outlier todo valor fuera del intervalo

$$\left[\, Q_1 - 1.5 \cdot \mathrm{IQR},\;\; Q_3 + 1.5 \cdot \mathrm{IQR} \,\right], \qquad \mathrm{IQR} = Q_3 - Q_1$$

donde $Q_1$ y $Q_3$ son los percentiles 25 y 75. Albon describe el IQR como "la dispersión del grueso de los datos", con los outliers como observaciones alejadas de esa concentración central, y presenta exactamente esta regla de 1.5·IQR como el método estándar por feature (Albon, cap. 4, receta 4.6). Su advertencia merece subrayarse: **detectar outliers es más un arte que una ciencia** — no existe una técnica universalmente mejor, y la estrategia sensata es probar varias (por ejemplo, IQR por feature y `EllipticEnvelope` multivariante, que asume normalidad y exige estimar a ciegas el parámetro `contamination`, la proporción de outliers esperada) y comparar resultados.

Y una vez detectados, Albon enumera **tres estrategias** (cap. 4, receta 4.7): (1) eliminarlos, (2) marcarlos con una columna indicadora (`np.where(cond, 0, 1)`) y dejarlos como información, o (3) transformarlos para amortiguar su efecto — que es lo que hace nuestro `CapadorOutliers` con `np.clip` (la variante llamada *winsorizing*). Antes de elegir, mira los outliers e intenta entenderlos: en su ejemplo, ¿una "casa" con 100 habitaciones es una casa con un error de tipeo, o un hotel mal clasificado? La respuesta cambia la estrategia.

:::note[CONCEPTO CLAVE]
**Por qué "sin fuga de datos".** El capador aprende `low_` y `high_` en `fit` y solo los **aplica** en `transform`: dentro de un `Pipeline` con validación cruzada, sklearn llama a `fit` únicamente con el fold de entrenamiento, de modo que los percentiles del fold de validación jamás contaminan el modelo. Regla: divide primero, ajusta solo con train (ver §5). Un transformador bien encapsulado hace que cumplirla sea automático en lugar de un acto de disciplina.
:::

:::tip[NIVEL EXPERTO]
Si tu transformación no necesita aprender nada en `fit` (por ejemplo, aplicar `log` a una feature), no hace falta ni escribir la clase: `sklearn.preprocessing.FunctionTransformer(mi_funcion)` envuelve cualquier función y la hace compatible con `Pipeline`, equivalente al `apply` de pandas pero integrable en validación cruzada (Albon, cap. 4, receta 4.5). Escribe clase propia solo cuando hay estado aprendido (como `low_` y `high_`).
:::

:::note[PRACTÍCALO]
Dada `ventas = [120, 85, 200, 45, 300]`, crea en una sola línea un diccionario `{indice: venta}` solo con las ventas mayores a 100.

<details>
<summary>Ver solución</summary>

**Solución:** `{i: v for i, v in enumerate(ventas) if v > 100}` → `{0: 120, 2: 200, 4: 300}`. Es el mismo patrón filtrar + transformar que en pandas será `df[df.ventas > 100]`.

</details>
:::

## 1.7 · Errores y try/except: fallar con elegancia

En un pipeline real los datos vienen sucios: columnas que faltan, strings donde esperabas números, archivos corruptos. El manejo de excepciones convierte un crash en un evento controlado:

```python
def a_numero(valor):
    try:
        return float(valor)
    except (ValueError, TypeError):
        return np.nan                       # dato sucio -> NaN, no crash
crudos = ["3.5", "12", "N/A", None, "8,2", "  7 "]
limpios = [a_numero(v.replace(",", ".") if isinstance(v, str) else v)
           for v in crudos]
print(limpios)
try:
    resultado = 10 / 0
except ZeroDivisionError as e:
    print("capturado:", e)
else:
    print("solo corre si NO hubo error")
finally:
    print("esto corre SIEMPRE (cerrar archivos, conexiones...)")
```

**Salida**

```text
[3.5, 12.0, nan, nan, 8.2, 7.0]
capturado: division by zero
esto corre SIEMPRE (cerrar archivos, conexiones...)
```

La función `a_numero` es, casi línea por línea, el `attempt_float` con el que McKinney enseña excepciones (cap. 3) — y su razonamiento sobre **qué** capturar es la parte valiosa: `float("algo")` lanza `ValueError` (dato sucio legítimo, lo esperamos), pero `float((1, 2))` lanza `TypeError`, que probablemente indica un **bug en tu programa** (le estás pasando algo que nunca debió llegar ahí). Capturar solo `ValueError` deja que el bug explote y te avise; capturar `(ValueError, TypeError)` —como hace la nota, y la sintaxis exige la tupla con paréntesis— es razonable aquí porque `None` es un valor sucio esperado en datos reales. La decisión de qué excepciones silenciar **es una decisión de diseño**, no un detalle.

La cláusula completa tiene cuatro piezas con semántica precisa:

| Cláusula | Cuándo corre |
|---|---|
| `try` | siempre; el código vigilado |
| `except` | solo si hubo excepción (del tipo indicado) |
| `else` | solo si **no** hubo excepción |
| `finally` | **siempre**, haya o no excepción — limpieza de recursos |

El uso canónico de `finally` que da McKinney es exactamente cerrar un archivo pase lo que pase (`f = open(path, 'w'); try: ... finally: f.close()`) — patrón que la sección 1.8 va a reemplazar por algo mejor: `with`.

Fíjate también en el ternario dentro de la comprehension: `v.replace(",", ".") if isinstance(v, str) else v`. Sin el `isinstance`, `None.replace` lanzaría `AttributeError` antes de llegar a `a_numero`. Es defensa en capas: el ternario filtra el tipo, el `try/except` absorbe el contenido.

:::caution[ERROR TÍPICO]
Nunca uses `except:` a secas (el "except desnudo"): atrapa TODO, incluido `KeyboardInterrupt` y errores de programación que querrías ver. Captura siempre la excepción más específica posible, y si necesitas relanzar: `raise` sin argumentos preserva el traceback original. El propio McKinney muestra primero la versión con `except:` desnudo y la corrige inmediatamente a `except ValueError` por esta misma razón. Corolario para notebooks: cuando algo falle en IPython/Jupyter, el traceback trae contexto de cada nivel de la pila, y `%debug` te deja inspeccionar variables post-mortem en el punto exacto del fallo — infinitamente mejor que sembrar `print`.
:::

## 1.8 · Archivos y context managers

```python
ruta = "/tmp/resultados.csv"
with open(ruta, "w", encoding="utf-8") as f:      # with cierra SOLO el archivo
    f.write("modelo,f1\n")
    for fila in [("logistica", 0.81), ("rf", 0.88)]:
        f.write(f"{fila[0]},{fila[1]}\n")
with open(ruta, encoding="utf-8") as f:
    print(f.read().strip())
print("¿cerrado tras el with?:", f.closed)
```

**Salida**

```text
modelo,f1
logistica,0.81
rf,0.88
¿cerrado tras el with?: True
```

:::note[CONCEPTO CLAVE]
`with` garantiza que el recurso se libere aunque ocurra una excepción a mitad de camino. Es el mismo protocolo que usan `sqlite3.connect`, los locks de `threading`… y la razón por la que `pd.read_csv(ruta)` nunca te deja archivos abiertos colgando. Técnicamente, `with` es azúcar sintáctico sobre el patrón `try/finally: f.close()` de la sección anterior: cerrar el archivo devuelve sus recursos al sistema operativo, y olvidarlo es una fuga de recursos silenciosa (McKinney, cap. 3).
:::

Los **modos de apertura** importan más de lo que parece, porque uno de ellos destruye datos sin preguntar:

| Modo | Significado |
|---|---|
| `r` | solo lectura (el default) |
| `w` | escritura; **crea el archivo borrando cualquier contenido previo** |
| `x` | escritura; crea el archivo pero **falla si ya existe** (el modo "seguro") |
| `a` | añadir al final (crea si no existe) |
| `r+` | lectura y escritura |
| `b` | sufijo binario (`rb`, `wb`): bytes crudos, sin decodificar |
| `t` | sufijo texto (default): decodifica bytes a Unicode automáticamente |

McKinney señala el peligro explícitamente: un simple `open(path, 'w')` ya creó un archivo nuevo encima del anterior — "¡cuidado!". Para logs y resultados acumulativos quieres `a`; para no pisar un artefacto de modelo, `x`.

Dos idiomas más de su capítulo de archivos que usarás a diario:

```python
with open(ruta, encoding="utf-8") as f:
    lineas = [linea.rstrip() for linea in f]   # itera línea a línea, sin \n
print(lineas)
```

**Salida**

```text
['modelo,f1', 'logistica,0.81', 'rf,0.88']
```

El objeto archivo es **iterable línea a línea** (no carga todo en RAM — anticipo directo de la sección 1.9), y las líneas llegan con su salto de línea `\n` incluido, de ahí el `rstrip()`. Y sobre `encoding="utf-8"`: en modo texto, "carácter" lo define la codificación; en modo binario (`rb`) lees bytes a secas. Declarar el encoding explícitamente en `open` —como hace la nota— evita depender del default del sistema operativo, que difiere entre Linux/macOS y Windows.

## 1.9 · Generadores: procesar sin cargar todo en memoria

```python
def lotes(iterable, tam):
    # Genera lotes de tamaño tam SIN materializar la lista completa
    lote = []
    for x in iterable:
        lote.append(x)
        if len(lote) == tam:
            yield lote                       # 'yield' pausa y entrega
            lote = []
    if lote:
        yield lote
for i, lote in enumerate(lotes(range(10), 4)):
    print(f"lote {i}: {lote}")
gen = (x**2 for x in range(1_000_000))       # generator expression: paréntesis
print("ocupa casi nada:", gen, "| primer valor:", next(gen))
```

**Salida**

```text
lote 0: [0, 1, 2, 3]
lote 1: [4, 5, 6, 7]
lote 2: [8, 9]
ocupa casi nada: <generator object <genexpr> at 0x7fc3336bc040> | primer valor: 0
```

Este patrón es exactamente el de los mini-batches del descenso de gradiente estocástico (sección 8) y el de `pd.read_csv(..., chunksize=...)` para archivos que no caben en RAM.

**El protocolo de iteración, por debajo.** Cuando escribes `for x in coleccion`, Python primero intenta crear un **iterador** con `iter(coleccion)`; un iterador es cualquier objeto que entrega elementos uno a uno al intérprete, y casi todo lo que espera una lista (los constructores `list`, `tuple`, los built-ins `min`, `max`, `sum`) acepta cualquier iterable (McKinney, cap. 3). Un **generador** es la forma más cómoda de construir un iterable propio: se escribe como una función normal pero con `yield` en vez de `return`, y la diferencia semántica es radical — una función ejecuta y devuelve **un** resultado; un generador devuelve una **secuencia perezosa** (*lazy*) de resultados, pausándose tras cada `yield` hasta que se le pide el siguiente.

Dos consecuencias de la pereza que conviene tatuarse:

1. **Llamar al generador no ejecuta nada.** `gen = lotes(range(10), 4)` devuelve el objeto generador instantáneamente; el cuerpo solo empieza a correr cuando el `for` (o `next`) pide el primer valor. Por eso `print(gen)` muestra `<generator object ...>` y no datos.
2. **Memoria $O(\text{tam})$ en vez de $O(n)$.** `[x**2 for x in range(1_000_000)]` materializa un millón de floats; `(x**2 for x in range(1_000_000))` ocupa unas decenas de bytes y produce valores bajo demanda. Las *generator expressions* pueden pasarse directamente como argumento de función — `sum(x**2 for x in range(100))`, sin paréntesis extra ni lista intermedia; es exactamente lo que hicimos en `evaluar` (sección 1.5).

:::caution[ERROR TÍPICO]
**Los generadores se agotan.** Son de un solo uso: tras consumirlos (con un `for`, `list()`, `sum()`…), el siguiente intento de iterarlos produce la secuencia vacía, sin error ni aviso. Si ves que tu segunda pasada sobre "los mismos datos" devuelve cero filas, busca un generador reutilizado. Cuando necesites varias pasadas, materialízalo una vez con `list(gen)` — la función `list` se usa constantemente en datos justamente para materializar iteradores — o vuelve a crear el generador.
:::

:::tip[NIVEL EXPERTO]
La librería estándar trae una caja de herramientas de generadores ya escritos: `itertools`. Destacan `groupby(secuencia, f)` (agrupa elementos **consecutivos** por clave — requiere ordenar antes, a diferencia del groupby de pandas), `combinations` y `permutations` (todos los k-subconjuntos, sin y con orden) y `product` (producto cartesiano, equivalente a bucles anidados). `product` es la forma elegante de generar mallas de hiperparámetros a mano: `itertools.product([0.01, 0.1], [50, 100])` produce las 4 combinaciones de `lr` × `n_árboles` sin escribir bucles anidados.
:::

¿Y por qué tanto énfasis en procesar por lotes? Porque a escala industrial es la norma, no la excepción: Huyen señala que entrenar con datos que **no caben en memoria** es habitual (imágenes médicas, genómica, los corpus de los LLM), y que entonces el preprocesado, el barajado y el *batching* deben ejecutarse *out of core* — fuera de la RAM, en flujo (Huyen, cap. 6). El generador `lotes` de arriba es la versión de juguete de esa maquinaria: misma idea que los `DataLoader` de PyTorch o los datasets en streaming de TensorFlow.

## 1.10 · La trampa más famosa de Python: el default mutable

```python
def agregar_mal(x, lista=[]):       # ¡la lista se crea UNA vez, al definir!
    lista.append(x)
    return lista
print(agregar_mal(1))               # [1]
print(agregar_mal(2))               # [1, 2]  <- ¡recuerda la llamada anterior!
def agregar_bien(x, lista=None):
    if lista is None:
        lista = []                  # se crea en CADA llamada
    lista.append(x)
    return lista
print(agregar_bien(1), agregar_bien(2))
```

**Salida**

```text
[1]
[1, 2]
[1] [2]
```

**Por qué pasa: junta tres piezas de esta sección.** (1) Las funciones son objetos (sección 1.5), y los valores por defecto se evalúan **una sola vez**, al ejecutarse el `def`, quedando almacenados en el objeto función. (2) Las listas son mutables y se manejan por referencia (sección 1.1): cada llamada sin argumento recibe una referencia a **esa misma lista** guardada, y `append` la muta como efecto colateral (McKinney, cap. 2). (3) La comprobación correcta es `lista is None` — con `is`, no con `==`, porque `None` es único y `is` compara identidad. Con un default **inmutable** (un número, un string, una tupla, `None`) la trampa es imposible: no hay nada que mutar entre llamadas. Es el consejo de McKinney de favorecer la inmutabilidad convertido en regla sintáctica.

:::caution[ERROR TÍPICO]
Los valores por defecto se evalúan una sola vez, al definir la función. Un default mutable (lista, dict, array) queda compartido entre llamadas. Regla: defaults mutables → `None` + crear adentro. sklearn sigue esta regla en todos sus estimadores. El bug es especialmente traicionero porque la función parece funcionar bien la primera vez — solo falla a partir de la segunda llamada, y en un notebook con celdas re-ejecutadas en desorden puede tardar días en manifestarse.
:::

:::note[PRACTÍCALO]
Ejercicio. Escribe `contar_palabras(texto)` que devuelva un dict palabra→frecuencia, en minúsculas y sin signos, usando `.get`.

<details>
<summary>Ver solución</summary>

**Solución:** `d = {}; [d.update({w: d.get(w, 0) + 1}) for w in texto.lower().split()]` — o la versión limpia: `for w in texto.lower().split(): d[w] = d.get(w, 0) + 1`. (En la vida real: `collections.Counter(texto.lower().split())`.)
Ampliación: el patrón `d.get(w, 0) + 1` es uno de los tres idiomas estándar de conteo/agrupación que ofrece Python — los otros dos son `d.setdefault(clave, []).append(x)` y `defaultdict` del módulo `collections`, que generan el valor por defecto automáticamente al tocar una clave nueva (McKinney, cap. 3). `Counter`, del mismo módulo, es la versión final: ya trae `.most_common(n)` para el top-n de frecuencias.

</details>
:::

## Aplicaciones reales

- **Limpieza de datos de encuestas y formularios.** El patrón "lista de funciones de limpieza" (`str.strip`, quitar puntuación, `str.title`) aplicado en cadena viene directamente del flujo de trabajo con datos reales sucios de McKinney (cap. 3) y es la antesala conceptual del `Pipeline` de sklearn: transformaciones componibles, configurables y reutilizables.
- **Validación de esquemas en pipelines de producción.** `set(df.columns) - columnas_esperadas` detecta columnas faltantes o nuevas en O(1) por elemento; `a_numero` con `try/except` específico convierte cargas sucias en `NaN` controlados en vez de caídas a las 3 a.m.
- **Prevención de data leakage en preprocesado.** El contrato `fit`/`transform` del `CapadorOutliers` hace estructural la regla «divide primero, ajusta solo con train» (ver §5).
- **Procesamiento de archivos más grandes que la RAM.** Generadores + `chunksize` en pandas son la versión doméstica del procesamiento *out of core* que Huyen describe para datos médicos y corpus de LLM (Huyen, cap. 6); el mismo patrón de lotes alimenta los mini-batches del SGD y, en el extremo de despliegue, distingue la *batch prediction* periódica de la predicción online (Huyen, cap. 7).
- **Auditoría de outliers antes de modelar.** La regla 1.5·IQR y la pregunta de Albon ("¿es una casa de 100 habitaciones o un hotel mal clasificado?") convierten la detección de outliers de un paso mecánico en una decisión de negocio: eliminar, marcar como feature o recortar (Albon, cap. 4).

## Errores comunes y malinterpretaciones

*(Salvo indicación contraria, el respaldo de estas trampas está en McKinney, caps. 2-3.)*

1. **"`b = a` copia la lista."** No: vincula otro nombre al mismo objeto. Copia real: `a.copy()`, `list(a)` o `a[:]` — y aun así es copia superficial.
2. **"`==` y `is` son intercambiables."** `==` compara contenido; `is` compara identidad de objeto. Solo `is` es correcto para `None`.
3. **"Las funciones no pueden modificar mis datos."** Si el argumento es mutable, sí pueden — y lo hacen sin avisar (efecto colateral). Documenta o evita la mutación de argumentos.
4. **"Una tupla es 100 % inmutable."** Su estructura lo es; un elemento mutable interno (una lista) sigue siendo mutable, y esa tupla deja de ser hashable.
5. **"Buscar en una lista es igual de rápido que en un set."** Lista: barrido lineal $O(n)$; set/dict: tabla hash $O(1)$. En bucles, la diferencia domina el tiempo total.
6. **"`except:` desnudo es inofensivo."** Atrapa también bugs reales (`TypeError` por pasar el objeto equivocado) y hasta `KeyboardInterrupt`. Captura tipos específicos; McKinney distingue explícitamente el `ValueError` esperado del `TypeError` que delata un bug.
7. **"Mi generador devuelve vacío, los datos se perdieron."** Los generadores se agotan tras una pasada; materialízalo con `list()` o recréalo.
8. **"Recortar outliers con percentiles de TODO el dataset es válido."** Es leakage de manual: percentiles solo del train — el `Pipeline` lo automatiza (ver §5).
9. **"`open(ruta, 'w')` es seguro."** Borra el archivo existente al instante, antes de escribir nada. Para no pisar artefactos usa `'x'`; para acumular, `'a'`.
10. **"El default `lista=[]` se reinicia en cada llamada."** Se evalúa una vez, al `def`; queda compartido entre llamadas. Regla: `None` + crear adentro.

## Conexiones con otros temas

- **→ NumPy y pandas (secciones siguientes):** el slicing de listas se generaliza al slicing de arrays; la comprehension "filtrar + transformar" se vectoriza como máscara booleana (`df[df.ventas > 100]`); el ternario escala a `np.where`; y la semántica de referencias reaparece como vistas vs copias de un DataFrame (el Copy-on-Write de pandas 3, sección 3.1).
- **→ Preprocesado y feature engineering:** el contrato `fit`/`transform` de la sección 1.6 es la base de todo el preprocesado en sklearn; las causas típicas de fuga de datos se evitan estructuralmente con `Pipeline` (ver §5).
- **→ Descenso de gradiente estocástico (sección 8):** el generador `lotes` es literalmente la fábrica de mini-batches; la pereza de los generadores es lo que permite entrenar con datos que no caben en memoria (Huyen, cap. 6).
- **→ Despliegue:** procesar por lotes vs por evento anticipa la dicotomía *batch prediction* vs *online prediction* de los sistemas en producción (Huyen, cap. 7).
- **→ Depuración profesional:** tracebacks con contexto, `%debug` post-mortem y `repr` (`!r`) para inspeccionar datos sospechosos (McKinney, caps. 2-3).

## Ideas clave para recordar

- Asignar **nunca copia**: vincula nombres a objetos. Mutables (lista, dict, set) se comparten; inmutables (int, str, tupla) no pueden causar sorpresas a distancia.
- Elige la estructura por su coste: pertenencia y búsqueda por clave → dict/set ($O(1)$, hash); orden y posición → lista; datos fijos o claves compuestas → tupla (hashable si sus elementos lo son).
- Comprehension = filtrar + transformar en una expresión; es el patrón mental de las máscaras de pandas/NumPy.
- Las funciones son objetos: se pasan, se guardan en listas, se parcializan (`functools.partial`) y capturan contexto (closures). `*` fuerza keywords; `**kwargs` absorbe extras; `return a, b` devuelve una tupla.
- Duck typing: sklearn no pregunta "¿de qué clase eres?" sino "¿sabes hacer `fit` y `transform`?". Guion bajo final = atributo aprendido; sin guion = hiperparámetro.
- `try/except` específico convierte datos sucios en `NaN` controlados sin silenciar bugs; `finally`/`with` garantizan la liberación de recursos pase lo que pase.
- `yield` crea secuencias perezosas: memoria constante, evaluación bajo demanda, un solo uso. Es el patrón de los mini-batches y del procesamiento out-of-core.
- Defaults mutables se evalúan una vez y se comparten: `None` + crear adentro, siempre.
- Toda estadística de preprocesado se aprende en `fit` **solo con train** y se aplica en `transform` (ver §5).

## Preguntas de estudio

1. **¿Qué imprime `a = [1, 2]; b = a; b.append(3); print(a)` y por qué?**
   *`[1, 2, 3]`. `b = a` vincula otro nombre al mismo objeto (no copia); `append` muta esa única lista compartida (McKinney, cap. 2).*

2. **¿Por qué `{[1, 2]: "x"}` lanza `TypeError` y `{(1, 2): "x"}` no?**
   *Las claves de dict deben ser hashables (inmutables): una lista puede mutar y su hash dejaría de ser válido; la tupla de inmutables es hashable (McKinney, cap. 3).*

3. **Tienes `if cliente in coleccion` dentro de un bucle sobre un millón de registros. ¿Qué tipo debería ser `coleccion` y cuál es el coste en cada caso?**
   *Un set (o dict): la búsqueda en tabla hash es $O(1)$; en una lista es un barrido lineal $O(n)$, es decir, hasta $10^6$ comparaciones por consulta.*

4. **¿Qué diferencia hay entre `a == b` y `a is b`, y cuál se usa para comparar con `None`?**
   *`==` compara contenido, `is` compara identidad (mismo objeto en memoria). Con `None` se usa `is`, porque `None` es una instancia única.*

5. **En sklearn, ¿qué distingue a `n_estimators` de `feature_importances_` y qué error obtienes si pides el segundo antes de `fit`?**
   *Sin guion bajo = hiperparámetro definido por el usuario en `__init__`; con guion bajo final = atributo aprendido que solo existe tras `fit`. Pedirlo antes lanza `NotFittedError`.*

6. **¿Qué es duck typing y cómo lo aprovecha `Pipeline`?**
   *Importa el comportamiento, no el tipo: un objeto es válido si "responde" a los métodos esperados. `Pipeline` acepta cualquier paso que implemente `fit`/`transform`, sin exigir una clase concreta.*

7. **¿Por qué calcular los percentiles del `CapadorOutliers` sobre el dataset completo antes del split es data leakage, y cómo lo evita el `Pipeline`?**
   *Porque las estadísticas del test se filtran al entrenamiento e inflan las métricas offline; el `Pipeline` con CV llama a `fit` solo con el fold de entrenamiento en cada iteración (ver §5).*

8. **¿Qué imprime `def f(x, l=[]): l.append(x); return l` tras llamar `f(1)` y luego `f(2)`, y cuál es la corrección?**
   *`[1]` y luego `[1, 2]`: el default se evalúa una vez al `def` y la lista queda compartida. Corrección: `l=None` y `if l is None: l = []` dentro.*

9. **¿Cuál es la diferencia entre `[x**2 for x in range(10**6)]` y `(x**2 for x in range(10**6))`, en memoria y en reutilización?**
   *La lista materializa el millón de valores ($O(n)$ en memoria, reutilizable); la generator expression es perezosa ($O(1)$ en memoria, produce bajo demanda) pero se agota tras una sola pasada.*

10. **En `try/except/else/finally`, ¿cuándo corre cada bloque, y por qué `with open(...)` sustituye al patrón `try/finally`?**
    *`except` solo con excepción del tipo capturado; `else` solo sin excepción; `finally` siempre. `with` implementa ese `finally: f.close()` automáticamente mediante el protocolo de context manager, garantizando el cierre incluso con excepciones.*
