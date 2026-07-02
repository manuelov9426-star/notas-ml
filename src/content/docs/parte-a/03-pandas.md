---
title: "3 · pandas: datos tabulares"
kicker: "Parte A · Fundamentos del manual"
chapterMeta: "3 figuras · 2 ejercicios"
---


pandas pone nombres (índice y columnas) sobre arrays de NumPy y añade el vocabulario del análisis: filtrar, agrupar, unir, completar. El 80% del tiempo de un proyecto de ML se va aquí, en preparar la matriz X y el vector y que los modelos consumen.

Antes de tocar código conviene fijar las dos estructuras que articulan toda la librería (McKinney, cap. 5):

| Estructura | Qué es | Analogía |
|---|---|---|
| `Series` | Array 1D de NumPy + un **índice** de etiquetas alineado con los valores | Un diccionario ordenado de longitud fija |
| `DataFrame` | Colección de Series (columnas) que **comparten el mismo índice** de filas | Una hoja de cálculo / tabla SQL con etiquetas en ambos ejes |

Esa capa de etiquetas no es cosmética: es semántica ejecutable. El índice permite que pandas **alinee automáticamente** los datos por etiqueta en cualquier operación aritmética o de combinación — si sumas dos Series con índices distintos, pandas empareja por etiqueta y rellena con `NaN` donde no hay coincidencia, en lugar de emparejar a ciegas por posición como haría NumPy. Muchos de los errores silenciosos de un Data Analyst que migra a pandas vienen de no saber que esta alineación está ocurriendo.

```python
df = pd.DataFrame({
    "ciudad":  ["Bogotá", "Medellín", "Bogotá", "Cali", "Medellín", "Bogotá"],
    "producto":["A", "A", "B", "B", "B", "A"],
    "ventas":  [120, 85, 200, 45, 300, 150],
    "fecha":   pd.to_datetime(["2026-01-05", "2026-01-12", "2026-02-02",
                               "2026-02-15", "2026-03-01", "2026-03-09"])})
print(df.head(3)); print()
print(df.dtypes.to_string())
```

**Salida**

```text
     ciudad producto  ventas      fecha
0    Bogotá        A     120 2026-01-05
1  Medellín        A      85 2026-01-12
2    Bogotá        B     200 2026-02-02
ciudad                 str
producto               str
ventas               int64
fecha       datetime64[us]
```

Fíjate en `df.dtypes`: **cada columna tiene un dtype propio y homogéneo** (a diferencia del array de NumPy, donde el dtype es único para toda la matriz). Internamente cada columna es un array de NumPy; el DataFrame es, conceptualmente, un diccionario de columnas que comparten índice.

:::tip[NIVEL EXPERTO (ampliación)]
pandas es *column-major*. Un punto sutil que provoca muchos malos usos: pandas está construido alrededor del formato **columnar** — los elementos de una misma columna viven contiguos en memoria, no los de una misma fila. Quien llega desde NumPy (cuyo `ndarray` es *row-major* por defecto) tiende a recorrer el DataFrame por filas y lo encuentra inexplicablemente lento: en el experimento que reporta Huyen, iterar un mismo DataFrame por columnas tardó 0.07 s y por filas 2.41 s, y al convertirlo a `ndarray` el acceso por filas volvió a ser rápido (Huyen, cap. 3). La misma lógica explica los formatos de archivo: CSV es *row-major* (rápido para escribir ejemplos uno a uno), Parquet es *column-major* (rápido para leer solo las 4 columnas que necesitas de entre 1 000). Moraleja doble: en pandas, opera por columnas; y para datasets grandes, considera Parquet en lugar de CSV.
:::

En la práctica casi nunca construirás el DataFrame a mano: lo cargarás de un archivo. `pd.read_csv(ruta)` es el caballo de batalla; tiene más de 30 parámetros, y los que más usarás son `sep` (separador, cuando el "CSV" usa tabuladores u otro carácter), `header` (`None` si el archivo no trae fila de cabeceras) y `na_values` (lista de centinelas que deben leerse como nulos: `'NONE'`, `-999`, `'N/A'`...) (Albon, caps. 2 y 3). Un buen hábito antes de cargar: mirar el archivo crudo (las primeras líneas) para saber qué parámetros necesitas. Y después de cargar, siempre: `df.head()`, `df.info()`, `df.describe()` — forma, tipos, nulos y estadísticas en tres líneas.

## 3.1 · Selección: loc, iloc y filtros booleanos

```python
print(df.loc[df.ciudad == "Bogotá", ["producto", "ventas"]])   # por etiqueta
print(df.iloc[0:2, 0:3])                                       # por posición
cond = (df.ventas > 100) & (df.producto == "A")                # filtro compuesto
print("ventas A > 100:\n", df[cond])
```

**Salida**

```text
  producto  ventas
0        A     120
2        B     200
5        A     150
     ciudad producto  ventas
0    Bogotá        A     120
1  Medellín        A      85
ventas A > 100:
    ciudad producto  ventas      fecha
0  Bogotá        A     120 2026-01-05
5  Bogotá        A     150 2026-03-09
```

La división del trabajo es tajante, y tiene historia: en las primeras versiones de pandas existía un operador único (`ix`) que mezclaba etiquetas y posiciones, y generó tantos casos ambiguos — sobre todo con índices de enteros — que el equipo lo deprecó y creó dos operadores **estrictos** (McKinney, cap. 5):

- **`loc`** selecciona **por etiqueta** (del índice y de las columnas). Acepta una etiqueta, una lista, un slice de etiquetas o una máscara booleana. Detalle que sorprende: el slice con etiquetas **incluye el extremo final** (`df.loc['a':'c']` devuelve también `'c'`), porque con etiquetas no existe "el siguiente" obvio.
- **`iloc`** selecciona **por posición entera**, con la semántica habitual de Python (extremo final excluido).
- Ambos aceptan la forma `df.loc[filas, columnas]` — seleccionar en los dos ejes en **una sola operación**, que es la clave de la caja de abajo.

El corchete simple `df[...]` es un atajo sobrecargado: con un nombre selecciona una columna, con una lista varias columnas, con un slice corta filas y con una máscara booleana filtra filas. Es cómodo para leer, pero esa ambigüedad es exactamente lo que `loc`/`iloc` vinieron a eliminar; cuando asignes, usa siempre `loc`.

Sobre los filtros booleanos: los operadores son `&` (y), `|` (o), `~` (no) — **no** `and`/`or`/`not`, que solo funcionan con escalares — y **cada condición va entre paréntesis**, porque `&` y `|` tienen mayor precedencia que `>` o `==`. Dos atajos que limpian mucho código: `df[df.ciudad.isin(["Bogotá", "Cali"])]` para pertenencia a un conjunto, y `df[df.ventas.between(100, 200)]` para rangos. Filtrar por condiciones es de las operaciones más frecuentes de todo el flujo de datos (Albon, cap. 3): domínala hasta que sea reflejo.

:::caution[ERROR TÍPICO]
`df[df.ventas > 100]['ventas'] = 0` no modifica **nada**: desde pandas 3, el primer corchete se comporta siempre como copia (*Copy-on-Write*) y pandas lo denuncia con un aviso `ChainedAssignmentError`. La forma correcta de asignar con filtro es una sola operación: `df.loc[df.ventas > 100, 'ventas'] = 0`.
:::

El porqué merece un minuto: la expresión encadenada son **dos indexaciones independientes** — primero `df[df.ventas > 100]` construye un objeto intermedio, y después la asignación `['ventas'] = 0` escribe sobre ese objeto intermedio, no sobre `df`. En pandas ≥ 3, con el mecanismo **Copy-on-Write**, ese intermedio se comporta **siempre** como copia: la asignación encadenada **nunca** llega al original — comportamiento determinista — y pandas emite el aviso `ChainedAssignmentError` para que no descubras el fallo tres celdas después. (En pandas < 3 era peor: el intermedio podía ser copia o vista sin garantía de cuál, el resultado era indeterminado — a veces modificaba, a veces no — y el aviso era el hoy extinto `SettingWithCopyWarning`, eliminado en pandas 3.) `df.loc[cond, 'col'] = valor` resuelve filas y columnas en **una única llamada**, sin objeto intermedio, y siempre escribe sobre el original. Corolario: cuando extraigas un subconjunto para trabajarlo aparte, `sub = df[cond].copy()` sigue siendo buen estilo — con Copy-on-Write ya no es necesario para protegerte (el subconjunto se comporta como copia de todos modos), pero deja tu intención escrita y el código legible para quien venga de versiones antiguas.

:::tip[NIVEL EXPERTO (ampliación)]
Selección dentro de cadenas de métodos. Cuando encadenas operaciones (`df.merge(...).query(...)`), el DataFrame intermedio no tiene nombre, así que no puedes escribir `df[df.col > 0]`. La solución es pasar un *callable*: `df.merge(...)[lambda x: x.ventas > 100]` — la lambda recibe el objeto en ese punto de la cadena (McKinney, cap. 12). El mismo patrón funciona en `.loc` y en `.assign`, y es la base del *method chaining* que veremos en 3.5.
:::

## 3.2 · groupby: dividir → aplicar → combinar

```python
resumen = (df.groupby("ciudad")["ventas"]
             .agg(total="sum", promedio="mean", n="count")
             .sort_values("total", ascending=False))
print(resumen)
fig, ax = plt.subplots(figsize=(5.6, 2.7))
resumen["total"].plot(kind="barh", color=AZUL, ax=ax)
ax.set(title="Ventas totales por ciudad", xlabel="ventas"); ax.invert_yaxis()
plt.tight_layout(); plt.show()
```

**Salida**

```text
          total    promedio  n
ciudad                        
Bogotá      470  156.666667  3
Medellín    385  192.500000  2
Cali         45   45.000000  1
```

![Gráfico de barras horizontales de ventas totales por ciudad](../../../assets/figuras/fig_p015.png)

*Figura 3.1 — Barras horizontales con las ventas totales por ciudad, ordenadas de mayor a menor: Bogotá (470) encabeza, seguida de Medellín (385) y Cali muy por detrás (45). Es la salida gráfica del `groupby` anterior, dibujada con `plot(kind="barh")` sobre el resultado agregado.*

El nombre del patrón — ***split-apply-combine*** — lo acuñó Hadley Wickham (autor de buena parte del ecosistema de R) y describe exactamente las tres fases (McKinney, cap. 10): **dividir** los datos en grupos según una o más claves, **aplicar** una función a cada grupo de forma independiente, y **combinar** los resultados en un objeto nuevo. Es el mismo patrón conceptual que `GROUP BY` en SQL y que MapReduce en sistemas distribuidos: una vez lo internalizas, lo reconoces en todas partes.

Tres detalles que separan al usuario casual del que entiende lo que pasa:

1. **`groupby` es perezoso.** `df.groupby("ciudad")` no calcula nada: devuelve un objeto `GroupBy` que solo guarda la información de qué fila pertenece a qué grupo. El cómputo ocurre cuando pides una agregación (`mean()`, `agg(...)`). Por eso puedes reutilizar el mismo objeto agrupado para varias agregaciones sin pagar el coste de partir dos veces.
2. **La clave de agrupación no tiene por qué ser una columna.** Puede ser una lista de columnas (`groupby(["ciudad", "producto"])`, que produce un índice jerárquico — un `MultiIndex` — con un nivel por clave), un array externo de la misma longitud, un diccionario o incluso una función aplicada sobre el índice. Con varias claves, `.unstack()` convierte el resultado en tabla ancha.
3. **La sintaxis `agg(total="sum", ...)` de las notas se llama *named aggregation***: cada argumento con nombre define una columna de salida. Es la evolución moderna de lo que McKinney muestra con listas de funciones (`agg(['mean', 'std'])`, que nombra las columnas según la función) y con listas de tuplas `(nombre, función)` para controlar los nombres. También puedes aplicar **funciones distintas por columna** pasando un diccionario: `grouped.agg({'ventas': ['min', 'max', 'mean'], 'unidades': 'sum'})`.

```python
# groupby con dos claves: un valor por combinación ciudad × producto
print(df.groupby(["ciudad", "producto"])["ventas"].sum().unstack(fill_value=0))
# as_index=False devuelve las claves como columnas (estilo SQL), no como índice
print(df.groupby("ciudad", as_index=False)["ventas"].mean())
```

**Salida**

```text
producto    A    B
ciudad            
Bogotá    270  200
Cali        0   45
Medellín   85  300
     ciudad      ventas
0    Bogotá  156.666667
1      Cali   45.000000
2  Medellín  192.500000
```

`as_index=False` evita que las claves de grupo acaben en el índice — útil cuando el resultado va a seguir procesándose como tabla normal o a guardarse en CSV; equivale a encadenar `.reset_index()` pero ahorra cómputo. Y si ninguna función predefinida te sirve, `grouped.apply(funcion)` aplica cualquier función a cada grupo completo (recibe el sub-DataFrame del grupo y puede devolver un escalar, una Series o un DataFrame): es la herramienta más general y también la más lenta del arsenal (Albon, cap. 3).

:::note[CONCEPTO CLAVE (ampliación)]
Pregúntate siempre qué forma tiene la salida. `agg` colapsa: una fila **por grupo**. `transform` (sección 3.5) conserva: una fila **por observación original**. `apply` puede hacer ambas cosas según lo que devuelva tu función. Elegir mal entre las tres es la fuente número uno de índices desalineados y features rotas en el feature engineering con grupos.
:::

## 3.3 · merge: unir tablas (y su trampa)

```python
metas = pd.DataFrame({"ciudad": ["Bogotá", "Medellín", "Cali"],
                      "meta":   [400, 350, 100]})
u = df.merge(metas, on="ciudad", how="left")
print(u[["ciudad", "ventas", "meta"]].head(4))
# La trampa: claves duplicadas inflan filas (producto cartesiano)
a = pd.DataFrame({"k": [1, 1], "x": ["a", "b"]})
b = pd.DataFrame({"k": [1, 1], "y": ["c", "d"]})
print("shape tras merge con duplicados:", pd.merge(a, b, on="k").shape, "(¡2x2=4 filas!)")
```

**Salida**

```text
     ciudad  ventas  meta
0    Bogotá     120   400
1  Medellín      85   350
2    Bogotá     200   400
3      Cali      45   100
shape tras merge con duplicados: (4, 3) (¡2x2=4 filas!)
```

`merge` es el `JOIN` de SQL traído a pandas: combina datasets enlazando filas por una o más claves (McKinney, cap. 8). Toda operación de merge exige decidir tres cosas (Albon, cap. 3): **qué dos tablas** unes (la primera es la *izquierda*, la segunda la *derecha*), **por qué columnas** (con `on` si se llaman igual; con `left_on`/`right_on` si no; con `left_index=True`/`right_index=True` si la clave vive en el índice), y **qué tipo de join** aplicar con `how`. La jerarquía de joins:

| `how` | Qué filas conserva | Uso típico en ML |
|---|---|---|
| `'inner'` (defecto) | Solo claves presentes en **ambas** tablas | Cruces estrictos; cuidado: descarta filas en silencio |
| `'left'` | **Todas** las de la izquierda; rellena con `NaN` lo que falte de la derecha | El estándar para añadir features a tu tabla base sin perder instancias |
| `'right'` | Todas las de la derecha | Simétrico de left (raro: mejor invertir y usar left) |
| `'outer'` | La **unión** de claves de ambas | Auditorías: ver qué no cruzó de cada lado |

Dos sutilezas que las notas convierten en hábito:

- **Si no especificas `on`, merge usa todas las columnas con nombre coincidente** como clave. Funciona... hasta que ambas tablas comparten una columna accidental. Especifica la clave siempre, explícitamente.
- **La trampa cartesiana tiene definición formal**: un merge *many-to-one* (varias filas de la izquierda casan con una de la derecha, como nuestro `df`-`metas`) replica los datos de la derecha de forma controlada. Pero un merge *many-to-many* forma el **producto cartesiano**: si la clave `'b'` aparece 3 veces a la izquierda y 2 a la derecha, el resultado tiene 3×2 = 6 filas para `'b'`. Eso casi nunca es lo que quieres en una tabla de entrenamiento.

pandas trae dos paracaídas integrados para esta trampa:

```python
u2 = df.merge(metas, on="ciudad", how="left", indicator=True,
              validate="many_to_one")
print(u2["_merge"].value_counts().to_string())
```

**Salida**

```text
_merge
both          6
left_only     0
right_only    0
```

`indicator=True` añade la columna `_merge` que dice de dónde vino cada fila (`'both'`, `'left_only'`, `'right_only'`) — perfecta para auditar cuántas filas no cruzaron. `validate="many_to_one"` declara tu supuesto sobre las claves: si la tabla derecha trae duplicados, el merge **lanza error en vez de inflar los datos en silencio**. Convierte el desastre silencioso en una excepción ruidosa, que es exactamente lo que quieres en un pipeline. Completa el cuadro `suffixes=("_ventas", "_metas")`: controla los sufijos que pandas añade cuando ambas tablas comparten columnas que no son clave (por defecto `_x`, `_y`).

:::caution[ERROR TÍPICO]
Verifica `df.shape` antes y después de cada merge. Si las filas crecieron sin que lo esperaras, hay claves duplicadas y acabas de inflar tus datos — un modelo entrenado sobre eso aprende duplicados, no patrones.
:::

La versión sistémica de este accidente son los duplicados que sobreviven hasta el split de train/test: la misma instancia cae a ambos lados y el test deja de medir generalización — una de las causas catalogadas de fuga de datos (ver §5). Receta: chequea duplicados **antes y después** de dividir.

## 3.4 · Valores faltantes y fechas

```python
s = pd.Series([10, np.nan, 30, np.nan, 50])
print("nulos:", s.isna().sum(),
      "| media ignora NaN:", s.mean(),
      "| imputada:", s.fillna(s.median()).tolist())
mensual = df.set_index("fecha").resample("ME")["ventas"].sum()
print("\nventas por mes:"); print(mensual.to_string())
```

**Salida**

```text
nulos: 2 | media ignora NaN: 30.0 | imputada: [10.0, 30.0, 30.0, 30.0, 50.0]
ventas por mes:
fecha
2026-01-31    205
2026-02-28    245
2026-03-31    450
Freq: ME
```

**La mecánica en pandas.** El valor centinela para datos numéricos faltantes es el flotante `NaN`, y el `None` de Python también se trata como nulo (McKinney, cap. 7). De ahí una consecuencia práctica: una columna de enteros con un solo nulo se convierte en `float64` (el `NaN` es un flotante). Las cuatro herramientas básicas:

| Método | Qué hace |
|---|---|
| `isna()` / `notna()` | Máscara booleana de nulos / no nulos (`isna().sum()` = censo de nulos por columna) |
| `dropna()` | Elimina filas con algún nulo; `how='all'` solo las totalmente vacías; `thresh=k` exige al menos k valores presentes; `axis=1` opera sobre columnas |
| `fillna(valor)` | Imputa con constante o con un dict `{columna: valor}` para imputar distinto por columna; para propagar el último valor observado usa `.ffill()`/`.bfill()` (sustituyen al `method='ffill'/'bfill'` que documenta McKinney, eliminado en pandas 3) |
| Estadísticas | `mean()`, `sum()`, etc. **excluyen los nulos por defecto** — por eso la media de la salida es 30 y no NaN |

Y no olvides la frontera de entrada: muchos datasets codifican lo faltante con centinelas propios (`'NONE'`, `-999`, `'.'`); `pd.read_csv(ruta, na_values=[...])` los convierte en `NaN` desde la carga (Albon, cap. 3).

**La taxonomía que cambia la decisión.** Antes de elegir entre borrar e imputar, pregunta *por qué* falta el dato. Huyen distingue tres mecanismos (Huyen, cap. 5):

- **MNAR** (*missing not at random*): el valor falta **por causa del propio valor**. Ejemplo canónico: los encuestados con ingresos altos son los que no declaran su ingreso. El hueco *es información*.
- **MAR** (*missing at random*): el valor falta por causa de **otra variable observada** — p. ej., las personas de un género concreto tienden a no declarar su edad.
- **MCAR** (*missing completely at random*): no hay patrón alguno. Es el caso que todos asumen y el que **casi nunca ocurre** en la práctica; cuando veas nulos, investiga antes de asumir azar.

De ahí se deriva el coste real de cada estrategia: **borrar columnas** con muchos nulos puede tirar una variable predictiva (estado civil con 50% de nulos... que correlaciona fuerte con comprar vivienda); **borrar filas** solo es razonable si el mecanismo es MCAR y afecta a una fracción mínima (≪1%) — si es MNAR destruyes la señal que llevaba el hueco, y si es MAR sesgas el dataset (borras sistemáticamente a un subgrupo y el modelo deja de predecir bien para él). **Imputar** evita perder filas, pero con sus propias minas: nunca imputes con un **valor posible** de la variable (rellenar hijos faltantes con 0 hace indistinguible "no sé" de "no tiene"; Huyen relata un modelo en producción escupiendo basura porque las edades faltantes se rellenaban con 0, un valor que el modelo jamás vio en entrenamiento). Conclusión honesta del libro: **no existe forma perfecta** de tratar nulos — borrar arriesga información y sesgo; imputar arriesga ruido, sesgo inyectado y data leakage.

**Fechas y `resample`.** `pd.to_datetime` convierte strings a `datetime64`, lo que habilita el índice temporal. `resample` es la conversión de frecuencia: **downsampling** cuando agregas de frecuencia alta a baja (diario → mensual, como aquí), **upsampling** cuando vas de baja a alta (y aparecen huecos que decides cómo rellenar). Su API es deliberadamente gemela de `groupby`: llamas `resample("ME")` para agrupar por periodo y luego una agregación (`sum`, `mean`...) (McKinney, cap. 11). `"ME"` = *month end*, fin de mes; existen alias para semanas, trimestres, horas, etc.

:::tip[NIVEL EXPERTO]
Imputar con la mediana de todo el dataset antes de partir train/test es fuga de datos (el test contaminó la mediana). La imputación es un paso aprendido: va dentro del Pipeline (`SimpleImputer`) para que se ajuste solo con el train de cada fold. Regla: divide primero, ajusta solo con train (ver §5).
:::

## 3.4b · Calidad de datos: duplicados y tipos

```python
sucio = pd.DataFrame({"id": [1, 2, 2, 3], "ciudad": ["Bogotá", "Cali", "Cali", "Bogotá"],
                      "monto": ["10.5", "8.0", "8.0", "12.3"]})
print("duplicados exactos:", sucio.duplicated().sum())
limpio = sucio.drop_duplicates()
limpio = limpio.assign(monto=limpio.monto.astype(float),
                       ciudad=limpio.ciudad.astype("category"))
print(limpio.dtypes.to_string())
print("memoria ciudad object vs category:",
      sucio.ciudad.memory_usage(deep=True), "->",
      limpio.ciudad.memory_usage(deep=True), "bytes")
```

**Salida**

```text
duplicados exactos: 1
id           int64
ciudad    category
monto      float64
memoria ciudad object vs category: 396 -> 159 bytes
```

**Duplicados, con bisturí.** `duplicated()` devuelve una máscara booleana que marca cada fila ya vista antes; `drop_duplicates()` las elimina (McKinney, cap. 7). Los dos parámetros que debes dominar:

- `subset=[...]`: por defecto ambos métodos comparan **todas** las columnas — dos filas solo son duplicadas si coinciden en todo. Albon lo ilustra con el Titanic: `drop_duplicates()` sobre el dataset completo no elimina ni una fila de 1 313, porque ninguna es idéntica en todas las columnas; el lector despistado cree que ha deduplicado y no ha hecho nada (Albon, cap. 3). Si tu noción de duplicado es "mismo `id`", dilo: `drop_duplicates(subset=['id'])`.
- `keep`: ante un grupo de duplicados se conserva la **primera** aparición por defecto; `keep='last'` conserva la última (útil si las filas más recientes corrigen a las antiguas), `keep=False` las elimina todas.

**Tipos categóricos: qué pasa por dentro.** El dtype `category` usa la representación *dictionary-encoded*: en lugar de almacenar el string `"Bogotá"` mil veces, pandas guarda una tabla única de **categorías** (`['Bogotá', 'Cali']`) y un array compacto de **códigos enteros** (`[0, 1, 1, 0]`) que apuntan a ella (McKinney, cap. 12). De ahí salen los dos beneficios:

1. **Memoria**: en el benchmark de McKinney, una Series de 10 millones de strings con 4 valores distintos pasa de 80 MB como `object` a 10 MB como `category` — un orden de magnitud. Nuestra mini-tabla ya lo insinúa (396 → 159 bytes); en un dataset real con columnas de baja cardinalidad (ciudad, país, segmento) la diferencia decide si el dataset cabe en RAM.
2. **Velocidad**: los `groupby` sobre categóricas son notablemente más rápidos porque los algoritmos operan sobre los códigos enteros en vez de comparar strings. La conversión tiene un coste único (`astype('category')` recorre la columna una vez), que se amortiza a la primera agregación.

Bajo el accesor `.cat` viven los detalles (`limpio.ciudad.cat.codes`, `.cat.categories`), y las categóricas pueden declararse **ordenadas** (`talla S < M < L`), lo que habilita comparaciones y ordenamientos semánticos. Regla práctica: conviene cuando la cardinalidad es baja respecto al número de filas; una columna de IDs únicos como `category` es contraproducente (la tabla de categorías sería tan grande como la columna).

**El tercer protagonista silencioso: `astype` y `to_numeric`.** La columna `monto` llegó como texto (`"10.5"`) — pasa siempre que el CSV trae un solo valor no numérico. `astype(float)` la rescata si todos los valores son convertibles; cuando hay basura mezclada, `pd.to_numeric(col, errors="coerce")` convierte lo convertible y deja `NaN` en lo demás, transformando un error de tipo en un problema de nulos que ya sabes manejar (sección 3.4).

:::caution[ERROR TÍPICO]
Dos clásicos silenciosos: (1) números leídos como `object` (texto) porque una fila traía `'N/A'` — toda la columna deja de ser operable hasta el `astype`/`to_numeric`; (2) duplicados que llegan de un merge inflado (3.3) y que el modelo cuenta dos veces. `df.info()` tras cada carga es el hábito que los detecta a ambos.
:::

`df.info()` muestra de un vistazo el dtype de cada columna y el conteo de no-nulos. La versión preventiva del problema (1) es `na_values` en `read_csv`; la del problema (2) es `validate=` en el merge.

Nota de estilo que ya usamos arriba sin anunciarla: `assign` es la alternativa **funcional** a `df[col] = valor` — en lugar de mutar el DataFrame in place, devuelve uno nuevo con las columnas añadidas/modificadas, lo que permite encadenar transformaciones sin variables temporales. Volveremos sobre esto en 3.5.

## 3.5 · apply, map y transform: las tres formas de aplicar funciones

```python
df2 = df.copy()
df2["categoria"] = df2.ventas.map(lambda v: "alta" if v >= 150 else "baja")
df2["iva"] = df2.ventas * 0.19                       # vectorizado: SIEMPRE primero
# transform: agrega por grupo PERO devuelve el tamaño original (ideal p/ features)
df2["pct_de_su_ciudad"] = (df2.ventas /
                           df2.groupby("ciudad")["ventas"].transform("sum"))
print(df2[["ciudad", "ventas", "categoria", "pct_de_su_ciudad"]].round(2))
```

**Salida**

```text
     ciudad  ventas categoria  pct_de_su_ciudad
0    Bogotá     120      baja              0.26
1  Medellín      85      baja              0.22
2    Bogotá     200      alta              0.43
3      Cali      45      baja              1.00
4  Medellín     300      alta              0.78
5    Bogotá     150      alta              0.32
```

El reparto de papeles:

- **`map`** opera **elemento a elemento sobre una Series**. Además de funciones acepta un **diccionario** de correspondencias — el idioma natural para recodificar categorías: `df.producto.map({"A": "alimentos", "B": "bebidas"})` (McKinney, cap. 7). Si algún valor no está en el dict, devuelve `NaN` (lo cual, bien mirado, es un detector gratuito de categorías imprevistas).
- **`apply`** es el generalista: sobre una Series aplica función a cada elemento (equivale a `map`); sobre un DataFrame aplica función a cada **columna** (o a cada fila con `axis=1`, la variante más lenta de todo pandas); sobre un `GroupBy` aplica función a cada grupo completo (Albon, cap. 3). Albon lo presenta como la salida "pythónica" frente al bucle `for` sobre la columna: antes de iterar a mano, escribe una función y pásala a `apply` — y antes de `apply`, pregúntate si existe la versión vectorizada.
- **`transform`** sobre un `GroupBy` es `agg` con una promesa extra: el resultado **vuelve con el índice original**, una fila por observación. Sus reglas formales: la función puede producir un escalar (que se *difunde* a todas las filas del grupo) o un objeto del mismo tamaño que el grupo, y **no debe mutar su entrada** (McKinney, cap. 12). Con funciones de agregación conocidas, pásalas como string (`transform("sum")`): pandas usa la ruta rápida compilada en lugar de tu lambda.

El patrón de las notas — dividir cada valor por el total de su grupo — es el ejemplo canónico de *feature* por grupo. El segundo clásico es el **z-score dentro del grupo**, que normaliza cada observación respecto a su contexto:

$$z_i = \frac{x_i - \mu_{g(i)}}{\sigma_{g(i)}}$$

```python
g = df2.groupby("ciudad")["ventas"]
df2["z_en_ciudad"] = (df2.ventas - g.transform("mean")) / g.transform("std")
print(df2[["ciudad", "ventas", "z_en_ciudad"]].round(2).head(3))
```

**Salida**

```text
     ciudad  ventas  z_en_ciudad
0    Bogotá     120        -0.91
1  Medellín      85        -0.71
2    Bogotá     200         1.07
```

McKinney llama a esto *unwrapped group operation*: combinar varias `transform` en una expresión vectorizada aprovecha las rutas rápidas del GroupBy y suele ganar por mucho al `apply` equivalente.

:::tip[NIVEL EXPERTO]
`agg` colapsa cada grupo a un valor; `transform` devuelve un valor por fila alineado con el índice original — perfecto para crear features como 'porcentaje dentro de su grupo' o el z-score por categoría sin perder filas. Y la jerarquía de velocidad: operación vectorizada > `map`/`transform` > `apply` fila a fila (que es casi un bucle de Python disfrazado).
:::

La explicación de fondo conecta con la sección 2 (NumPy) y con el apunte *column-major* de la introducción: lo vectorizado corre en C sobre columnas contiguas; `apply(axis=1)` reconstruye cada fila como objeto de Python — lo más caro que puede pedirse a una estructura columnar (Huyen, cap. 3). Antes de escribir un `apply`, agota las alternativas: ¿hay ufunc de NumPy? ¿método `.str`/`.dt`? ¿`np.where`/`np.select` para condiciones? ¿`transform` con string?

:::note[PRACTÍCALO (ampliación)]
Ejercicio. Añade a `df2` una columna `ranking_en_ciudad` con la posición de cada venta dentro de su ciudad (1 = la mayor). Pista: `transform` admite cualquier función que devuelva el mismo tamaño del grupo.

<details>
<summary>Ver solución</summary>

Solución: `df2.groupby("ciudad")["ventas"].transform(lambda x: x.rank(ascending=False))` — el rank por grupo es otro patrón de feature engineering directo de McKinney.

</details>
:::

Cierre de la subsección, ya anunciado en 3.4b: estas piezas (`assign` + callables + `pipe`) componen el estilo de **method chaining** — escribir la preparación de datos como una única expresión encadenada sin variables temporales:

```python
reporte = (df
           .assign(iva=lambda x: x.ventas * 0.19)
           [lambda x: x.ventas > 50]
           .groupby("ciudad", as_index=False)["iva"].sum())
print(reporte)
```

**Salida**

```text
     ciudad    iva
0    Bogotá  89.30
1  Medellín  73.15
```

(Cali desaparece del reporte: su única venta, 45, no superó el filtro — otro recordatorio de que los filtros con `inner`-lógica descartan en silencio.)

Las lambdas dentro de `assign` y de los corchetes reciben *el DataFrame en ese punto de la cadena* — imprescindible porque el intermedio no tiene nombre. Y cuando necesitas insertar una función propia en la cadena, `df.pipe(mi_funcion, args)` equivale a `mi_funcion(df, args)` sin romper el encadenado. Es cuestión de gusto (McKinney advierte que trocear en pasos con nombre también es legítimo y a veces más legible), pero el chaining reduce el riesgo de operar por error sobre una variable temporal vieja — el primo de la asignación encadenada de 3.1.

## 3.6 · Texto con .str y fechas con .dt

```python
clientes = pd.Series(["  ANA-Pérez ", "luis_GÓMEZ", "Eva  Rojas "])
print(clientes.str.strip().str.lower()
              .str.replace(r"[-_]+|\s+", " ", regex=True)
              .str.title().tolist())
print(df.fecha.dt.month_name().tolist()[:3], "| día semana:",
      df.fecha.dt.dayofweek.tolist())
```

**Salida**

```text
['Ana Pérez', 'Luis Gómez', 'Eva Rojas']
['January', 'January', 'February'] | día semana: [0, 0, 0, 6, 6, 0]
```

¿Por qué `.str.lower()` y no `apply(lambda s: s.lower())`? Dos razones (McKinney, cap. 7): los métodos del accesor `.str` están **vectorizados** (una llamada para toda la columna) y, crucialmente, **saltan los `NaN` sin morir** — un `map`/`apply` con métodos de string lanza excepción en cuanto encuentra un nulo, mientras que `.str.contains(...)` simplemente propaga el `NaN`. Limpiar texto sucio es el caso de uso arquetípico: el patrón de las notas (strip → lower → normalizar separadores con regex → title) es una *cadena de normalización* que conviene memorizar como unidad.

El arsenal `.str` va mucho más allá: `contains` (¿contiene el patrón? — ideal para filtrar), `replace` con `regex=True`, `split`, `extract` (captura grupos de una regex en columnas nuevas), `findall`, `match`, `startswith`/`endswith`, slicing directo (`col.str[:5]`)... y todos aceptan expresiones regulares con sus flags (`re.IGNORECASE`). Para ML, de aquí salen features baratas y sorprendentemente potentes: longitud del texto (`str.len()`), presencia de palabras clave (`str.contains`), dominio del email (`str.extract(r"@(\w+)")`).

El accesor `.dt` es el gemelo para fechas: una vez la columna es `datetime64`, expone `year`, `month`, `day`, `dayofweek` (0 = lunes, como muestra la salida), `month_name()`, `quarter`, `is_month_end`... De nuevo, cantera de features: en demanda comercial, el día de la semana y el mes suelen explicar más varianza que cualquier transformación sofisticada. Nota el guiño de la salida: los tres primeros registros caen en lunes (0) y los días 6 son domingos — el dato crudo ya insinúa estacionalidad semanal.

:::note[CONCEPTO CLAVE (ampliación)]
Los accesores `.str`, `.dt` y `.cat` son espacios de nombres sobre la Series: agrupan métodos que solo tienen sentido para ese dtype (texto, fechas, categorías). Si pandas te dice `Can only use .str accessor with string values!`, el mensaje real es "tu columna no es del tipo que crees" — vuelve a `df.dtypes` (hábito de 3.4b) antes de pelearte con el método.
:::

## 3.7 · pivot_table, crosstab y concat

```python
tabla = pd.pivot_table(df, values="ventas", index="ciudad",
                       columns="producto", aggfunc="sum", fill_value=0,
                       margins=True, margins_name="TOTAL")
print(tabla)
extra = pd.DataFrame({"ciudad": ["Cali"], "producto": ["A"],
                      "ventas": [95], "fecha": [pd.Timestamp("2026-03-20")]})
df_total = pd.concat([df, extra], ignore_index=True)   # apilar filas
print("\nfilas antes/después de concat:", len(df), "->", len(df_total))
```

**Salida**

```text
producto    A    B  TOTAL
ciudad                   
Bogotá    270  200    470
Cali        0   45     45
Medellín   85  300    385
TOTAL     355  545    900
filas antes/después de concat: 6 -> 7
```

**`pivot_table` no es magia nueva: es `groupby` + reordenamiento.** Una pivot table agrega por una o más claves y dispone el resultado en un rectángulo, con unas claves en filas y otras en columnas — exactamente lo que harías con `groupby(["ciudad","producto"]).sum().unstack()`, como vimos en 3.2, pero con extras de serie (McKinney, cap. 10): `aggfunc` elige la agregación (por defecto `mean`, aquí `sum`; con `aggfunc='count'` o `len` obtienes tablas de frecuencias), `fill_value` rellena las combinaciones vacías (Cali no vendió producto A: 0 en lugar de `NaN`), y `margins=True` añade los **totales parciales** — la fila y columna `TOTAL` calculan la estadística sobre todos los datos de su franja sin desagregar.

**`crosstab`** es el caso particular para **conteos**: `pd.crosstab(df.ciudad, df.producto)` cuenta cuántas observaciones caen en cada celda, sin que tengas que señalar columna de valores ni `aggfunc`. Es la tabla de contingencia clásica de estadística — la que luego alimenta un test de chi-cuadrado o, en ML, te muestra de un vistazo si una categoría está desbalanceada por segmento.

**`concat`** apila objetos a lo largo de un eje. A diferencia de `merge` (que **cruza** por claves), `concat` **yuxtapone**: con `axis=0` apila filas (el caso de las notas: añadir registros nuevos), con `axis=1` pega columnas alineando por índice. Las decisiones que pandas te pide tener claras (McKinney, cap. 8): qué hacer con los ejes no concatenados (`join='outer'` une etiquetas — el defecto —, `join='inner'` interseca), si conservar la identidad de cada bloque (`keys=[...]` crea un índice jerárquico que recuerda de qué fuente vino cada fila) y qué hacer con el índice de filas (`ignore_index=True`, como en las notas, lo descarta y renumera — lo correcto cuando los índices originales son enteros sin significado). Albon resume el criterio operativo: concat para apilar datos *con la misma estructura* (los archivos mensuales de un mismo reporte), merge para *enriquecer* con información de otra tabla (Albon, cap. 3).

:::caution[ERROR TÍPICO (ampliación)]
`pd.concat([a, b], axis=1)` alinea **por índice**, no por posición. Si `a` y `b` traen índices distintos (porque uno fue filtrado y conserva los índices originales 0, 2, 5...), el resultado se llena de `NaN` en las filas que no casan — el mismo fantasma de la alineación de la introducción. Antes de concatenar por columnas: `reset_index(drop=True)` en ambos, o asegúrate de que comparten índice de verdad. Y tras todo concat de filas, el chequeo gemelo del merge: ¿`len(resultado)` es la suma de las partes?
:::

Para completar el mapa del *reshape*: la operación inversa a pivotar es `pd.melt`, que pasa de formato ancho a largo (una fila por combinación variable-valor) — el formato que prefieren seaborn y las bases de datos; y `stack`/`unstack` mueven niveles entre el índice de filas y el de columnas. No las necesitas hoy, pero te las cruzarás en cuanto un dataset llegue "con los meses como columnas".

## 3.8 · Series de tiempo: rolling y la media móvil

```python
fechas = pd.date_range("2026-01-01", periods=60, freq="D")
serie = pd.Series(100 + np.cumsum(np.random.randn(60) * 3), index=fechas)
suave = serie.rolling(window=7).mean()                 # media móvil de 7 días
fig, ax = plt.subplots(figsize=(7.6, 2.7))
ax.plot(serie, color=GRIS, alpha=.6, lw=1, label="diaria")
ax.plot(suave, color=AZUL, lw=2, label="media móvil 7d")
ax.set(title="rolling(7).mean(): quitar ruido para ver la tendencia")
ax.legend(fontsize=8); plt.tight_layout(); plt.show()
```

![Serie diaria ruidosa y su media móvil de 7 días](../../../assets/figuras/fig_p018.png)

*Figura 3.2 — La serie diaria (gris, dentada) frente a su media móvil de 7 días (azul, suave): el rolling elimina el ruido de alta frecuencia y deja visible la tendencia ascendente de enero a febrero de 2026 y la meseta posterior. Nótese que la curva azul arranca una semana tarde: las primeras 6 posiciones son `NaN` hasta completar la ventana.*

`rolling(7)` se comporta como un `groupby` deslizante: en lugar de partir los datos en grupos disjuntos, crea una ventana de 7 observaciones que avanza fila a fila, y sobre cada ventana aplicas la agregación que quieras — `mean()` para la media móvil, pero igual de útiles son `std()` (volatilidad local), `sum()`, `min()`/`max()` (McKinney, cap. 11). La media móvil de 7 días sobre datos diarios tiene además una virtud concreta: al cubrir exactamente una semana, **cancela la estacionalidad semanal** junto con el ruido.

Matemáticamente, la media móvil simple en el instante $t$ con ventana $w$ es

$$\tilde{x}_t = \frac{1}{w}\sum_{i=0}^{w-1} x_{t-i}$$

— nota que solo usa el presente y el **pasado** ($x_t, x_{t-1}, \dots$): es una ventana *trailing*, y esa asimetría es justo lo que la hace legal para features de ML (ver la caja).

Tres parámetros/variantes que completan el kit:

- **`min_periods`**: por defecto, las primeras `window-1` posiciones son `NaN` porque la ventana no está completa. `rolling(7, min_periods=3).mean()` acepta calcular desde que haya 3 observaciones — decide tú si prefieres huecos o estimaciones tempranas más ruidosas.
- **`expanding()`**: la ventana que **crece desde el inicio** en lugar de deslizarse — "todo lo visto hasta hoy". `serie.expanding().mean()` es la media acumulada; útil como baseline y para features tipo "promedio histórico del cliente".
- **Ventanas por tiempo, no por filas**: `rolling("20D")` define la ventana como un intervalo temporal — imprescindible cuando la serie es irregular (no hay un registro por día) y "7 filas" no significa "7 días".

:::caution[ERROR TÍPICO]
Una media móvil centrada o un rolling aplicado antes de partir train/test usa el futuro para suavizar el pasado: fuga temporal. En series de tiempo, además, el split es cronológico (`TimeSeriesSplit`), nunca aleatorio — barajar mezclaría el futuro dentro del entrenamiento.
:::

El split aleatorio de datos temporales y el *group leakage* (dos scans del mismo paciente repartidos entre train y test) son dos de las causas catalogadas de fuga de datos (ver §5).

## 3.9 · Bonus del manual: matplotlib en 10 minutos

Todas las figuras de este documento usan el mismo esqueleto: crear figura y ejes, dibujar sobre los ejes, etiquetar, mostrar. Dominar esa anatomía (Figure → Axes → Artists) vale más que memorizar cien recetas:

```python
x = np.linspace(0, 4 * np.pi, 120)
datos_h = np.random.normal(170, 8, 400)
fig, axes = plt.subplots(2, 2, figsize=(8.8, 4.6))
axes[0, 0].plot(x, np.sin(x), color=AZUL); axes[0, 0].set_title("plot: líneas / series")
axes[0, 1].scatter(np.random.rand(80), np.random.rand(80),
                   c=np.random.rand(80), cmap="viridis", s=22)
axes[0, 1].set_title("scatter: relaciones entre variables")
axes[1, 0].bar(["A", "B", "C"], [3, 7, 5], color=[AZUL, NARANJA, VERDE])
axes[1, 0].set_title("bar: comparar categorías")
axes[1, 1].hist(datos_h, bins=25, color=MORADO, alpha=.8)
axes[1, 1].axvline(datos_h.mean(), color=ROJO, ls="--", lw=1.5)
axes[1, 1].set_title("hist: distribuciones")
for ax in axes.flat:
    ax.tick_params(labelsize=8)
plt.tight_layout(); plt.show()
```

![Panel 2×2 con los cuatro tipos de gráfico básicos de matplotlib](../../../assets/figuras/fig_p019.png)

*Figura 3.3 — Rejilla 2×2 con los cuatro gráficos del análisis exploratorio: `plot` (línea, una senoide), `scatter` (puntos coloreados para relaciones entre variables), `bar` (comparación de las categorías A, B y C) e `hist` (distribución aproximadamente normal con la media marcada por la línea roja discontinua de `axvline`).*

La jerarquía, desglosada (McKinney, cap. 9): la **Figure** es el lienzo completo (controla tamaño con `figsize` y resolución con `dpi`); dentro viven uno o más **Axes** (cada panel con su sistema de coordenadas — ojo, *Axes* es el panel, no "los ejes x/y", que son *Axis*); y dentro de cada Axes, los **Artists** (líneas, barras, textos). `plt.subplots(2, 2)` crea figura y rejilla de Axes de una vez y devuelve el array `axes` que indexas como NumPy (`axes[0, 1]`, o `axes.flat` para iterar) — el patrón exacto del código de arriba. Las cuatro gráficas del panel cubren el 90% del análisis exploratorio: línea para evolución, scatter para relación entre dos variables, barras para comparar categorías, histograma para la forma de una distribución (y la línea vertical en la media, `axvline`, es el toque que convierte el histograma en argumento).

Dos integraciones que ya usaste sin mirar: pandas trae `.plot()` incorporado (en 3.2: `resumen["total"].plot(kind="barh", ax=ax)`) — por debajo llama a matplotlib, y el parámetro `ax=` le dice **sobre qué panel** dibujar, que es como pandas y matplotlib se reparten el trabajo. Y `plt.tight_layout()` ajusta los márgenes para que títulos y etiquetas no se pisen entre paneles.

:::note[CONCEPTO CLAVE]
Usa siempre la interfaz orientada a objetos (`fig, ax = plt.subplots()` y luego `ax.plot...`), no la de estado global (`plt.plot` suelto): con varios paneles, el estado global se vuelve ingobernable. Para guardar con calidad: `fig.savefig('figura.png', dpi=150, bbox_inches='tight')`. Y la regla de oro de visualización: cada figura debe responder UNA pregunta — si necesitas explicarla en tres párrafos, son dos figuras.
:::

Sobre ese `savefig`: `dpi` controla la resolución y `bbox_inches='tight'` recorta el espacio en blanco sobrante; el formato sale de la extensión (`.png`, `.pdf`, `.svg`).

## 3.10 · Chuleta rápida de la Parte A

```python
# ---------- NumPy ----------
# np.array / zeros / ones / arange / linspace / default_rng(semilla)
# a.shape  a.ndim  a.dtype  a.reshape(-1, 1)  a.T
# máscaras: a[(a > 0) & (a < 5)]   np.where(cond, si, no)
# ejes: a.sum(axis=0) por columna · a.mean(axis=1) por fila
# álgebra: A @ b   np.linalg.solve(A, b)   np.linalg.norm(v)
# apilar: np.vstack / np.hstack / np.c_[a, b]   ordenar: np.argsort
# ---------- pandas ----------
# pd.read_csv(ruta)  df.head()  df.info()  df.describe()
# seleccionar: df.loc[filas, cols]  df.iloc[pos]  df[df.col > x]
# asignar con filtro: df.loc[cond, "col"] = valor   (¡una sola operación!)
# grupos: df.groupby("k")["v"].agg(...)  ·  .transform("sum") conserva filas
# unir: df.merge(otro, on="k", how="left")   apilar: pd.concat([a, b])
# faltantes: df.isna().sum()  df.fillna(...)  df.dropna()
# fechas: pd.to_datetime  .dt.month  .resample("ME")  .rolling(7).mean()
# texto: .str.lower() .str.strip() .str.replace(..., regex=True)
```

A la chuleta original cabe añadirle, tras esta sección enriquecida, la fila de los paracaídas: `merge(..., validate="many_to_one", indicator=True)` · `drop_duplicates(subset=, keep=)` · `astype("category")` para baja cardinalidad · `pd.to_numeric(col, errors="coerce")` · `assign`/`pipe` para encadenar.

:::note[PRACTÍCALO]
Ejercicio. Con el `df` de ventas: promedio de ventas por producto, solo para productos cuyo total supere 250.

<details>
<summary>Ver solución</summary>

Solución: `t = df.groupby('producto')['ventas'].agg(['mean', 'sum']); t.loc[t['sum'] > 250, 'mean']` — agregar dos métricas a la vez y filtrar sobre el resultado.

</details>
:::

Variante para consolidar 3.5: resuélvelo sin tabla intermedia usando `transform` — `df.loc[df.groupby('producto')['ventas'].transform('sum') > 250]` te da las *filas* de esos productos (nota la diferencia: el filtro sobre `agg` selecciona grupos resumidos; el filtro sobre `transform` selecciona observaciones originales).

## Aplicaciones reales

- **Construcción de la matriz de diseño.** Todo proyecto tabular de ML termina en un `merge` de fuentes (transacciones + catálogo + cliente), un `groupby/transform` para features agregadas (gasto medio del cliente, porcentaje sobre su segmento) y un `pivot_table` de control. El "80% del tiempo" de la introducción no es retórica: Huyen dedica capítulos enteros a la ingeniería de datos y features porque ahí — no en el modelo — se ganan o pierden los proyectos (Huyen, caps. 3 y 5).
- **Detección de fraude y scoring crediticio.** Las features ganadoras suelen ser ratios por grupo vía `transform`: importe de la transacción / gasto medio histórico del cliente, frecuencia respecto a su percentil. Y el split temporal de 3.8 es obligatorio: entrenar con transacciones de mañana para predecir las de hoy infla las métricas y estalla en producción (ver §5).
- **Demanda y retail.** El pipeline de las notas en miniatura: `resample("ME")` para agregaciones por periodo, `.dt.dayofweek`/`.dt.month` como features de estacionalidad, `rolling(7).mean()` como feature de tendencia reciente — siempre con ventana *trailing*.
- **Limpieza de datos de clientes (MDM/CRM).** La cadena `.str` de 3.6 (strip → lower → normalizar separadores → title) es literalmente el primer paso de cualquier deduplicación de personas; después, `drop_duplicates(subset=["nombre_normalizado"])` con criterio de `keep` explícito.
- **Reporting reproducible.** `pivot_table` con `margins=True` reproduce en una línea las tablas dinámicas de Excel que el área de negocio espera, pero versionables y auditables — el puente cultural más corto entre el Data Analyst que eras y el ML Engineer que serás.

## Errores comunes y malinterpretaciones

- **Asignar a través de indexación encadenada** (`df[cond]['col'] = ...`): con Copy-on-Write (pandas ≥ 3) nunca modifica el original y pandas avisa con `ChainedAssignmentError`; en pandas < 3 el resultado era indeterminado y el aviso, `SettingWithCopyWarning`. Siempre `df.loc[cond, 'col'] = valor`; el `.copy()` al extraer subconjuntos ya no es imprescindible, pero documenta la intención.
- **No verificar `shape` tras un merge.** Claves duplicadas → producto cartesiano → dataset inflado → el modelo aprende duplicados (McKinney, cap. 8). Antídotos: `validate=`, `indicator=True`, y el hábito de imprimir `shape` antes/después.
- **Tratar todos los nulos como MCAR.** Borrar filas con nulos cuando el mecanismo es MAR sesga el dataset contra un subgrupo; cuando es MNAR, destruye la señal que el propio hueco contenía (Huyen, cap. 5). Primero diagnostica el mecanismo, luego decide.
- **Imputar con un valor posible de la variable** (0 hijos, 0 años): hace indistinguible "falta el dato" de "el valor es cero" y puede romper el modelo en producción.
- **Creer que `drop_duplicates()` sin argumentos deduplicó algo.** Por defecto compara todas las columnas; si tu noción de duplicado es por clave, usa `subset=` (Albon, cap. 3).
- **`apply(axis=1)` como primera opción.** Es un bucle de Python disfrazado sobre una estructura column-major: la peor combinación posible (Huyen, cap. 3). Jerarquía: vectorizado > `map`/`transform` > `apply`.
- **Confundir el split aleatorio con el split correcto en series temporales.** Barajar mezcla el futuro en el train; el split es cronológico, y las ventanas rolling, siempre hacia atrás (ver §5).
- **Olvidar que `concat(axis=1)` alinea por índice**, no por posición: tras filtrar, los índices ya no coinciden y aparecen `NaN` fantasma.

## Conexiones con otros temas

- **Con la sección 2 (NumPy):** cada columna de un DataFrame es un array de NumPy; la jerarquía de velocidad (vectorizado primero) es la misma, y las máscaras booleanas de 3.1 son las de NumPy con etiquetas encima. La diferencia nueva es la **alineación por índice** y el orden de memoria column-major (Huyen, cap. 3).
- **Con el diseño experimental (Clase 4):** las advertencias de este capítulo sobre fugas de datos (duplicados, imputación, split temporal) son la antesala directa de la receta anti-leakage y su taxonomía (ver §5).
- **Con feature engineering (clases de modelos tabulares):** `transform` por grupo, `.dt`/`.str` y los tipos `category` son la fábrica de features; el dtype `category` además conecta con el one-hot encoding (los `codes` enteros son el paso previo) (McKinney, cap. 12).
- **Con SQL y la ingeniería de datos:** `groupby` ≡ `GROUP BY`, `merge` ≡ `JOIN` con la misma jerarquía inner/left/right/outer (Albon, cap. 3), `concat` ≡ `UNION ALL`. Quien domina uno razona en el otro; en sistemas reales la frontera (qué se agrega en la base y qué en pandas) es una decisión de arquitectura.
- **Con la visualización (3.9 y clases siguientes):** la anatomía Figure → Axes reaparece en cada gráfico del curso; pandas `.plot(ax=...)` y seaborn dibujan sobre esos mismos Axes.

## Ideas clave para recordar

- Un DataFrame es un diccionario de columnas (Series) que comparten índice; **cada columna tiene su dtype** y pandas **alinea por etiquetas**, no por posición (McKinney, cap. 5).
- `loc` por etiqueta (slice inclusivo), `iloc` por posición (slice exclusivo); asignación con filtro **en una sola operación** `df.loc[cond, col] = valor`.
- `groupby` es *split-apply-combine* perezoso; `agg` colapsa a una fila por grupo, `transform` devuelve una fila por observación — la herramienta reina para features por grupo (McKinney, caps. 10 y 12).
- La jerarquía de joins (`inner`/`left`/`right`/`outer`) decide qué filas sobreviven; los merges many-to-many forman producto cartesiano — `shape` antes y después, `validate=` para convertir el silencio en error (McKinney, cap. 8).
- Los nulos tienen mecanismo (MNAR/MAR/MCAR) y el mecanismo decide el tratamiento; no existe método perfecto, y la imputación con estadísticas es un paso **aprendido** que va dentro del Pipeline (Huyen, cap. 5).
- `category` = códigos enteros + tabla de categorías: hasta 8× menos memoria y groupbys más rápidos en columnas de baja cardinalidad.
- Jerarquía de velocidad: vectorizado > `map`/`transform` > `apply`; pandas es column-major — opera por columnas (Huyen, cap. 3).
- `resample` agrega por periodos (API gemela de groupby), `rolling` por ventana deslizante *trailing*; en series temporales el split es cronológico, jamás aleatorio (McKinney, cap. 11).
- `pivot_table` = groupby + reshape con `margins`; `crosstab` = su caso particular de conteos; `concat` apila (alineando por índice), `merge` cruza.
- matplotlib: interfaz orientada a objetos siempre (`fig, ax = plt.subplots()`); una figura, una pregunta.

## Preguntas de estudio

1. **¿Por qué `df[df.ventas > 100]['ventas'] = 0` no modifica `df` y qué forma es la correcta?** — *Porque son dos indexaciones encadenadas: la primera devuelve un intermedio que, con Copy-on-Write (pandas ≥ 3), se comporta siempre como copia — la asignación escribe sobre ese intermedio, nunca sobre `df`, y pandas avisa con `ChainedAssignmentError`. La forma correcta resuelve filas y columna en una sola operación: `df.loc[df.ventas > 100, 'ventas'] = 0`.*
2. **¿Qué diferencia a `agg` de `transform` en un groupby y cuándo usarías cada uno?** — *`agg` colapsa cada grupo a un valor (una fila por grupo): resúmenes. `transform` devuelve un valor por fila alineado con el índice original: features por grupo (porcentaje del total del grupo, z-score por categoría) sin perder filas.*
3. **Haces un merge y el número de filas crece inesperadamente. ¿Qué pasó y cómo lo previenes?** — *Hay claves duplicadas en alguna tabla: el merge many-to-many forma el producto cartesiano de las filas coincidentes. Se previene verificando `shape` antes/después, con `validate="many_to_one"` (lanza error si la derecha trae duplicados) y auditando con `indicator=True`.*
4. **Define MNAR, MAR y MCAR y da la implicación práctica de cada uno.** — *MNAR: falta por causa del propio valor (ingresos altos no declarados) — el hueco es señal, no borres. MAR: falta por otra variable observada — borrar filas sesga contra un subgrupo. MCAR: sin patrón (raro) — único caso donde borrar pocas filas es inocuo (Huyen, cap. 5).*
5. **¿Por qué imputar con la mediana de todo el dataset antes del split es data leakage y cuál es la práctica correcta?** — *Porque la mediana se calculó también con los datos de test y la métrica de evaluación queda inflada; divide primero y ajusta la imputación solo con el train (`SimpleImputer` dentro del Pipeline) (ver §5).*
6. **¿Qué gana exactamente una columna al convertirla a dtype `category` y cuándo NO conviene?** — *Se almacena como códigos enteros más una tabla única de categorías: mucha menos memoria (80 MB → 10 MB en el benchmark de McKinney) y groupbys más rápidos. No conviene en columnas de alta cardinalidad (p. ej., IDs únicos): la tabla de categorías sería tan grande como la columna.*
7. **¿En qué se diferencian `merge` y `concat`?** — *`merge` cruza dos tablas emparejando filas por claves (semántica JOIN, con jerarquía inner/left/right/outer). `concat` yuxtapone objetos a lo largo de un eje: apila filas (axis=0) o pega columnas alineando por índice (axis=1), sin emparejar por claves.*
8. **¿Por qué una media móvil centrada es ilegal como feature y qué split se usa en series de tiempo?** — *Porque usa observaciones futuras para calcular el valor presente: en producción ese futuro no existe (fuga temporal). Las ventanas deben ser trailing (solo pasado) y el split, cronológico (`TimeSeriesSplit`): entrenar con el pasado, evaluar con el futuro.*
9. **Una columna numérica aparece como dtype `object`. ¿Causa probable y dos remedios?** — *Algún valor no numérico (p. ej. 'N/A') contaminó la columna al cargar. Remedios: `na_values=[...]` en `read_csv` para declararlo nulo desde la carga, o `pd.to_numeric(col, errors="coerce")` a posteriori. `df.info()` tras cada carga lo detecta.*
10. **¿Por qué iterar un DataFrame por filas es lento y cuál es la alternativa?** — *pandas es column-major: los datos contiguos en memoria son los de cada columna, y reconstruir filas exige saltar por la memoria y crear objetos de Python (0.07 s por columnas vs 2.41 s por filas en el experimento de Huyen, cap. 3). Alternativa: operaciones vectorizadas por columna, `transform`/`map`, y solo como último recurso `apply`.*
