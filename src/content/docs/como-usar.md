---
title: "Cómo usar estas notas"
kicker: "Antes de empezar"
chapterMeta: "23 secciones · 11 algoritmos · todo el código ejecutado de verdad"
---

Este documento junta dos fuentes que se complementan: el **manual práctico** (la parte de programación: Python, NumPy, pandas y el uso profesional de scikit-learn) y las **diapositivas del curso** (la teoría: formulación de cada algoritmo, sus funciones de costo y sus reglas de aprendizaje). No es un resumen superficial: cada algoritmo se desarrolla desde su intuición hasta su matemática y su implementación, y donde tiene sentido se implementa desde cero además de usar sklearn.

Las cajas de colores marcan el tipo de contenido, igual que en el notebook:

| Caja | Significado |
|---|---|
| **CONCEPTO CLAVE** | La idea central que hay que retener. |
| **DE LAS DIAPOSITIVAS** | Viene directo del material de clase: misma notación y mismos énfasis. |
| **ERROR TÍPICO** | Lo que rompe un análisis o un examen; cómo evitarlo. |
| **NIVEL EXPERTO** | El detalle que diferencia una respuesta correcta de una excelente. |
| **PRACTÍCALO** | Ejercicio para teclear; la solución viene incluida (tras "Ver solución"). |

:::note[Regla de oro del manual]
Por cada hora leyendo, dos tecleando. Todo el código es copiable y ejecutable tal cual en un notebook.
:::

## Mapa: de cada clase del curso a sus secciones

| Clase del curso | Dónde está en estas notas |
|---|---|
| Clase 1 · Introducción | Sección 4 (definición de Mitchell, terminología, primer modelo) |
| Clase 2 · Regresión lineal | Sección 8 (+ normalización en 2.3 y 8.2) |
| Clase 3 · Regresión logística y métricas | Secciones 9 y 6 (+ parsimonia en 8) |
| Clase 4 · Diseño experimental | Sección 5 (+ fugas en 3.4, 5.1 y ejercicio 2) |
| Clase 5 · Naive Bayes | Sección 10 |
| Clase 6 · Perceptrón y Adaline | Sección 11 |
| Clase 7 · Redes poco profundas | Sección 12 |
| Clase 8 · Redes modernas | Sección 13 |
| Ensambles | Sección 14 (árboles incluidos) |
| Clase 11 · k-medias y jerárquico | Sección 15 |
| Clase 12 · GMM y DBSCAN | Sección 16 |
| Material del manual | Secciones 1–3, 17 (PCA, SVM, k-NN) y 19.4 (producción) |

## Las fuentes de esta edición

Esta edición conserva la estructura y el enfoque de las notas del curso, enriquecidas sección a sección con tres libros de referencia:

| Fuente | Autor | Aporta principalmente |
|---|---|---|
| *Designing Machine Learning Systems* (O'Reilly, 2022) | Chip Huyen | La perspectiva de producción: framing de negocio, fugas de datos, selección de modelos, despliegue y monitoreo. |
| *Machine Learning with Python Cookbook* (O'Reilly, 2018) | Chris Albon | Recetas prácticas de scikit-learn para cada algoritmo: preprocesamiento, evaluación, ajuste de hiperparámetros. |
| *Python for Data Analysis* (O'Reilly) | Wes McKinney | El fundamento del stack de datos: Python, NumPy y pandas explicados por el creador de pandas. |

Los aportes tomados de la bibliografía se citan inline como **(Huyen, cap. N)**, **(Albon, cap. N)** o **(McKinney, cap. N)**; las referencias completas están en la sección 21. Cada sección cierra con bloques de **Aplicaciones reales**, **Errores comunes**, **Conexiones con otros temas**, **Ideas clave** y **Preguntas de estudio**.
