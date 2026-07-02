---
title: "La capa filosófica: causa, medida y límites"
kicker: "Frontera del conocimiento"
chapterMeta: "15 fuentes verificadas"
---

En algún dashboard, ahora mismo, un coeficiente afirma que subir el precio "causa" una caída de ventas y un score asegura que cierto cliente "tiene" baja afinidad de marca. Suena a ingeniería; es metafísica con SQL. "Causar" y "medir" son verbos que el gremio usa a diario sin pedir permiso, y cada uno arrastra un compromiso filosófico que la filosofía de la ciencia, la psicometría y las ciencias sociales llevan un siglo disputando.

El asunto se pone serio cuando el objeto del modelo es una persona: su personalidad, su bienestar, su probabilidad de ser desahuciada, su "propensión". Ahí la frontera deja de ser técnica (qué arquitectura usar) y se vuelve conceptual: ¿qué autoriza a un modelo a decir que X causa Y? ¿Y qué autoriza a decir que una columna numérica "mide" un rasgo humano real, en vez de predecir un proxy ruidoso con etiqueta bonita?

Lo que sigue destila un dossier con fecha de corte de búsqueda del 2026-06-12: quince fuentes verificadas una a una (tres de ellas solo a nivel de abstract; está marcado en la lista final). Tres bloques: qué es una causa, qué es una medida, y qué pasa cuando intentamos predecir vidas humanas.

## Dónde está la frontera

### Causa: el grafo no viene con los datos

Hume abrió el expediente: no observamos "conexión necesaria" entre causa y efecto, solo *conjunción constante* —eventos que se siguen con regularidad—; la necesidad vive en el hábito de la mente, no en los objetos [1]. Y dejó dos definiciones de causa, una de regularidad y otra ya contrafactual ("si el primer objeto no hubiera existido, el segundo nunca habría existido"): los dos bandos del debate, fundados de una tacada [2]. Las teorías de regularidad ingenuas tropiezan con objeciones conocidas: regularidades accidentales (el gallo no causa el amanecer), asimetría temporal, causas comunes que fabrican correlaciones espurias, causación singular sin regularidad [1]. Ese catálogo es, punto por punto, el muro del ML observacional: un modelo aprende conjunciones constantes y no distingue, por sí solo, causa de correlación [1].

Lewis (1973) tomó la vía contrafactual: c causa e si, de no haber ocurrido c, e no habría ocurrido; mundos posibles ordenados por similitud, causación como cadena de dependencias contrafactuales [2]. Sus problemas duros —*preempción* (una causa se adelanta a otra) y *sobredeterminación* (varias causas suficientes a la vez)— se mitigan con las cadenas, pero no se resuelven del todo [2]. De este linaje viene el marco de resultados potenciales (Rubin) que usas en cada A/B test.

Pearl puso orden con lo que Bareinboim, Correa, Ibeling e Icard formalizan como **Pearl Causal Hierarchy**: tres niveles que no se reducen entre sí —ver (P(y|x)), hacer (P(y|do(x))), imaginar (contrafactuales)— y un **Teorema de la Jerarquía Causal**: salvo en un conjunto de medida cero, los datos de un nivel inferior no determinan las respuestas del superior [3]. El *do*-calculus decide cuándo un efecto intervencional es *identificable* desde datos observacionales **dado un DAG supuesto** y, cuando lo es, lo deriva sin supuestos extra no testeables [3]. La letra pequeña que casi nadie lee: el grafo es input, no output.

Cartwright había avisado en 1979: las leyes causales no se reducen a leyes de asociación; una causa eleva la probabilidad de su efecto solo dentro de poblaciones causalmente homogéneas, y definir esas poblaciones exige fijar los demás factores causales —hay que saber causalidad antes de empezar (Simpson manda recuerdos) [5]. La *Stanford Encyclopedia* lo remata: especificar los "contextos de fondo" apela a relaciones causales, la teoría deja de ser reductiva, y no siempre es posible identificar la estructura causal solo desde probabilidades [4]. El lema "no causes in, no causes out" da título a un capítulo de su libro de 1989 —que el dossier no llegó a abrir—, pero el argumento sustantivo está verificado [4][5].

Por el flanco contrario dispara Dawid (2000): el problema no es la estadística sino los contrafactuales mismos, que descansan en cantidades que "por definición nunca se pueden observar, ni se puede evaluar empíricamente la validez de los supuestos de modelado hechos sobre ellas"; propone en su lugar un marco decisión-teórico bayesiano anclado en observables [6]. Pearl y Rubin: indispensables. Dawid: metafísica prescindible. Nadie ha ganado.

:::note[Establecido]
Los tres niveles de la PCH y su no-reducibilidad; el *do*-calculus identifica efectos *dado* un DAG [3]; las teorías de regularidad ingenuas no distinguen causa de correlación [1].
:::

:::caution[En debate]
Si los contrafactuales son necesarios (Pearl/Rubin) o prescindibles y potencialmente engañosos (Dawid) [6]; su estatus ante preempción y sobredeterminación [2].
:::

:::tip[Problema abierto]
Cómo descubrir y validar el grafo causal desde datos cuando el conocimiento experto es parcial: el "input causal" que exige Cartwright [4][5] sigue sin receta general.
:::

### Medida: el score no es la cosa

La psicometría llegó a este problema mucho antes que el deep learning. Cronbach y Meehl (1955) inventaron la **validez de constructo** para el caso incómodo: cuando ningún criterio ni universo de contenido es aceptado como definición adecuada del atributo, la validación exige situar el constructo en una **red nomológica** —un sistema interconectado de leyes que liga observables entre sí, constructos con observables y constructos entre sí—, con consecuencias observables contrastables [7]. Léelo dos veces: casi todo lo que el marketing quiere medir —afinidad, intención, satisfacción, engagement— no tiene criterio externo. Es validez de constructo o nada.

Borsboom, Mellenbergh y van Heerden (2004) suben la vara: un test es válido si (a) el atributo **existe** y (b) sus variaciones **causan** variaciones en el puntaje [8]. Su crítica a la tradición, red nomológica incluida: se ocupa de "epistemología, significado y correlación" cuando debería ocuparse de "ontología, referencia y causalidad"; lo que hay que estudiar es el proceso causal por el que el atributo afecta al puntaje [8]. Aquí vive la **reificación**: medir no es descubrir una cosa, y tratar un output como "la extraversión" o "el riesgo" es confundir el proxy con el objeto. Correlacionar bien no demuestra que el constructo exista ni que cause el puntaje [8].

¿Y el ML que "predice personalidad" desde texto y huellas digitales? Fang et al. catalogan unos quince retos en seis áreas —taxonomías de personalidad, calidad de la medición, datasets, evaluación, modelado y ética/equidad— y piden investigación válida y fiable en lugar de adopción acrítica de scores algorítmicos [10]. El riesgo recurrente es el atajo espurio: exactitud alta montada sobre señales irrelevantes, como el clasificador canónico que distingue husky de lobo por la nieve del fondo. Jacobs y Wallach (2021) cierran el arco importando al ML el **modelado de medición** de las ciencias sociales: los constructos no observables (riesgo, "efectividad docente", estatus socioeconómico) se operacionalizan vía un modelo de medición, y los desajustes entre constructo y operacionalización generan daños; descomponen la validez de constructo en siete caras (aparente, de contenido, convergente, discriminante, predictiva, de hipótesis y consecuencial) y sitúan la fiabilidad como prerrequisito de la justicia [15].

:::note[Establecido]
La validez de constructo (Cronbach-Meehl) es el marco estándar cuando no hay criterio externo y exige red nomológica con consecuencias observables [7]; exactitud predictiva alta es compatible con atajos espurios y no garantiza validez [10][15].
:::

:::caution[En debate]
Qué teoría de validez es la correcta: red nomológica y correlación (Cronbach-Meehl) frente a la realista-causal de Borsboom [7][8]; si un constructo debe "existir" para que la medida sea válida [8].
:::

:::tip[Problema abierto]
Cómo establecer que un score de ML satisface el criterio causal de validez (atributo→medida) y no solo correlación; cómo operacionalizar la red nomológica para constructos aprendidos por modelos opacos [8][10][15].
:::

### Límites: predecir vidas tiene techo

Shmueli (2010) formalizó algo que el gremio intuye y olvida: explicar y predecir son **objetivos distintos** que conducen a modelos distintos en cada paso —variables, complejidad, evaluación—, y creer que un buen modelo explicativo es automáticamente buen predictor es un error frecuente [11]. La raíz es el trade-off sesgo-varianza: un modelo "verdadero" mal estimado puede predecir peor que uno sesgado pero estable; el mejor explicativo y el mejor predictivo no coinciden en general [11]. Yarkoni y Westfall (2017) lo llevan a la psicología: la disciplina premia explicaciones elegantes que ajustan a los datos a la mano (p-valores bajos) y fallan fuera de muestra —de ahí el lazo con la crisis de replicación— y proponen importar del ML la validación cruzada y la predicción out-of-sample [9]. Su frase: "si la ciencia explicativa ideal no es en general la ciencia predictiva ideal, y viceversa, entonces el investigador debe elegir conscientemente: explicar o predecir" [9].

¿Y si elegimos predecir, con todo el arsenal? El **Fragile Families Challenge** es el experimento más limpio sobre el techo. Salganik et al. (2020) montaron una *tarea común* —estándar en ML, exótica en ciencias sociales—: 160 equipos, datos del *Fragile Families and Child Wellbeing Study* (4.242 familias, 12.942 variables desde el nacimiento hasta los 15 años) y seis resultados a predecir a los 15 años: GPA, "grit", desahucio del hogar, penuria material, despido del cuidador y su participación en formación laboral [12]. Resultado: las mejores predicciones fueron poco precisas y solo marginalmente mejores que una regresión con **cuatro** predictores (raza/etnia, estado civil y educación de la madre, y la medición previa del resultado); los mejores R² rondaron 0,2 (penuria material, GPA) y 0,05 el resto [12]. El hallazgo fino: el error se asoció fuertemente con la familia concreta y débilmente con la técnica usada [12]. Ciento sesenta equipos, doce mil variables, y la sofisticación del modelo era casi lo de menos. Garip (2020) recoge tres lecturas en disputa —faltan dimensiones por medir, hay un techo inherente (vidas idiosincrásicas), o los datos eran demasiado limitados para que el ML brille— y subraya que el fracaso predictivo no invalida la ciencia social: explicar mecanismos, describir agregados y diseñar intervenciones siguen en pie [13].

La equidad algorítmica cierra el círculo. Kusner, Loftus, Russell y Silva (2017) definen la **equidad contrafactual**: una decisión es justa hacia un individuo si su distribución es la misma en el mundo actual y en el contrafactual donde pertenece a otro grupo demográfico [14]. Los criterios observacionales (FTU, paridad demográfica, equalized odds) pueden ser insuficientes —o introducir injusticia— al ignorar el mecanismo causal [14]. Jacobs y Wallach añaden que muchos daños no nacen del clasificador sino de medir mal un constructo no observable: la validez de medición es prerrequisito de la equidad [15]. La ironía estructural: el enfoque causal de la equidad hereda íntegra la dependencia de supuestos del primer bloque —necesita un grafo que casi nunca es verificable con datos.

:::note[Establecido]
Explicar y predecir son objetivos distintos, con implicaciones de modelado distintas (sesgo-varianza) [11]; los resultados del Fragile Families Challenge, cifras incluidas, y el hallazgo "error ligado a la familia, no a la técnica" [12]; la paridad demográfica no captura mecanismos causales de sesgo [14].
:::

:::caution[En debate]
*Por qué* fallan las predicciones de resultados vitales: medición insuficiente, límite inherente o datos insuficientes [13]; si la equidad debe definirse causalmente (y bajo qué grafo) o de forma observacional [14][15].
:::

:::tip[Problema abierto]
El techo de predictibilidad de resultados sociales y cómo estimarlo; cómo validar el grafo que requiere la equidad contrafactual cuando la estructura no es testeable [12][13][14].
:::

## Por qué te importa si trabajas en esto

- **Pricing.** Estimar el efecto de un precio sobre la demanda es una pregunta de nivel 2: do(precio). El *do*-calculus la identifica solo si el DAG asumido es correcto [3], y ese DAG es input causal que los datos no regalan [4][5]. Traducción: sin experimento o sin un supuesto causal fuerte y declarado, el coeficiente "precio→ventas" de un modelo observacional es asociación con ínfulas. La elección Pearl-vs-Dawid [3][6] —grafos y contrafactuales, o decisión-teoría sobre observables— es, de paso, la de cómo justificas la metodología ante stakeholders.

- **Segmentación.** "Afinidad", "intención de compra", "valor de marca" son constructos sin criterio externo: aplica de lleno la validez de constructo [7] y la vara realista de Borsboom [8]. Un cluster que predice bien no demuestra que el segmento exista ni que sea causalmente accionable. La literatura de personalidad por ML [10] y la de medición-y-equidad [15] dan el vocabulario para auditar si un score reifica un proxy.

- **Forecast y propensión.** Shmueli [11] y Yarkoni-Westfall [9] son la defensa metodológica del out-of-sample y la validación cruzada frente al ajuste in-sample que no generaliza. El Fragile Families Challenge [12] es el contraejemplo sobrio para tener a mano: hay problemas —resultados humanos individuales— con techo de predictibilidad bajo, y prometer precisión ahí es vender humo.

- **Riesgo regulatorio.** En scoring de clientes, crédito o targeting sensible, la equidad contrafactual [14] y el marco de medición-y-equidad [15] son el estándar conceptual para argumentar y anticipar auditorías: la justicia "estadística" puede ser insuficiente, y el daño suele empezar en una medición mal validada de un constructo no observable.

## Preguntas dignas de tesis

**1. ¿Cuál es el techo de predictibilidad de los constructos de marketing (intención, churn, valor de cliente) y de qué depende?**
*Qué se sabe:* para resultados vitales humanos, el error está dominado por la unidad (la familia) y no por la técnica, con R² techo en torno a 0,2 [12]; por qué ocurre sigue en disputa [13]; Shmueli formaliza por qué el mejor modelo explicativo no es el mejor predictivo [11]. *El aporte:* replicar el diseño de tarea común (multi-equipo, mismo holdout) sobre datasets reales de marketing para estimar el techo por constructo y descomponer cuánto del error es estocasticidad irreducible, cuánto medición y cuánto datos —algo que la literatura aplicada casi nunca cuantifica. *Fundamento:* [12][13][11].

**2. Validez causal de scores de constructo aprendidos por ML: ¿pasan la vara de Borsboom?**
*Qué se sabe:* la validez de constructo exige red nomológica con consecuencias observables [7]; Borsboom et al. exigen además que el atributo exista y cause el puntaje [8]; la computación de personalidad documenta atajos espurios [10] y Jacobs-Wallach formalizan validez y fiabilidad como prerrequisito de equidad [15]. *El aporte:* un protocolo reproducible que combine intervenciones (manipular causalmente el atributo y observar el cambio en el score, al estilo del criterio causal de [8]) con tests de robustez frente a atajos, para certificar —o refutar— que un score de ML mide el constructo en vez de reificar un proxy. *Fundamento:* [7][8][10][15].

**3. Equidad contrafactual cuando el grafo causal no es verificable: ¿cuán frágiles son las garantías?**
*Qué se sabe:* la equidad contrafactual requiere un DAG [14]; el Teorema de la Jerarquía Causal implica que la estructura no se identifica solo con observación [3]; Cartwright y la SEP sostienen que el input causal es ineludible [4][5]; Dawid cuestiona la base contrafactual misma [6]. *El aporte:* un estudio de sensibilidad sistemático que cuantifique cómo varían las garantías al perturbar el grafo supuesto (aristas plausibles alternativas), entregando bounds de robustez accionables para auditorías —cerrando el hueco entre la elegancia teórica de [14] y la no-verificabilidad de [3][4][5]. *Fundamento:* [3][4][5][6][14].

## Fuentes

Fecha de corte de la búsqueda: **2026-06-12**. Todas las URL fueron abiertas y verificadas; donde solo se pudo verificar el abstract, se indica.

1. Stanford Encyclopedia of Philosophy — "Regularity and Inferential Theories of Causation". https://plato.stanford.edu/entries/causation-regularity/ — *Verificada (texto completo).*
2. Stanford Encyclopedia of Philosophy — "Counterfactual Theories of Causation". https://plato.stanford.edu/entries/causation-counterfactual/ — *Verificada (texto completo).*
3. Bareinboim, E., Correa, J. D., Ibeling, D. & Icard, T. (2020/2022). "On Pearl's Hierarchy and the Foundations of Causal Inference". Technical Report R-60, Columbia CausalAI Lab; en *Probabilistic and Causal Inference: The Works of Judea Pearl* (ACM, 2022), pp. 507–556. https://causalai.net/r60.pdf — *Verificada (texto completo).*
4. Stanford Encyclopedia of Philosophy — "Probabilistic Causation". https://plato.stanford.edu/entries/causation-probabilistic/ — *Verificada (texto completo).*
5. Cartwright, N. (1979). "Causal Laws and Effective Strategies". *Noûs* 13(4), 419–437. https://diversityreadinglist.org/causal-laws-and-effective-strategies/ — *Verificada solo vía abstract curado; el libro "Nature's Capacities and Their Measurement" (1989), origen del lema "no causes in, no causes out", no fue abierto.*
6. Dawid, A. P. (2000). "Causal Inference Without Counterfactuals". *Journal of the American Statistical Association* 95(450), 407–424. https://www.academia.edu/2426155/Causal_inference_without_counterfactuals — *Verificada solo vía abstract.*
7. Cronbach, L. J. & Meehl, P. E. (1955). "Construct Validity in Psychological Tests". *Psychological Bulletin* 52, 281–302. https://psychclassics.yorku.ca/Cronbach/construct.htm — *Verificada (texto completo).*
8. Borsboom, D., Mellenbergh, G. J. & van Heerden, J. (2004). "The Concept of Validity". *Psychological Review* 111(4), 1061–1071. https://eric.ed.gov/?id=EJ688630 — *Verificada solo vía abstract oficial (ERIC).*
9. Yarkoni, T. & Westfall, J. (2017). "Choosing Prediction Over Explanation in Psychology: Lessons From Machine Learning". *Perspectives on Psychological Science* 12(6), 1100–1122. https://www.psychologicalscience.org/publications/observer/obsonline/psych-scientists-push-predictions-over-explanations.html — *Verificada vía nota oficial de la APS, la sociedad que publica la revista.*
10. Fang, Q., Giachanou, A., Bagheri, A., Boeschoten, L., van Kesteren, E.-J., Shafiee Kamalabad, M. & Oberski, D. L. (2022/2023). "On Text-based Personality Computing: Challenges and Future Directions". arXiv:2212.06711. https://arxiv.org/abs/2212.06711 — *Verificada (página de abstract).*
11. Shmueli, G. (2010). "To Explain or to Predict?". *Statistical Science* 25(3), 289–310. DOI 10.1214/10-STS330. https://projecteuclid.org/journals/statistical-science/volume-25/issue-3/To-Explain-or-to-Predict/10.1214/10-STS330.full — *Verificada (página del journal).*
12. Salganik, M. J. et al. (2020). "Measuring the predictability of life outcomes with a scientific mass collaboration". *PNAS* 117(15), 8398–8403. DOI 10.1073/pnas.1915006117. https://pmc.ncbi.nlm.nih.gov/articles/PMC7165437/ — *Verificada (texto completo en PMC).*
13. Garip, F. (2020). "What failure to predict life outcomes can teach us". *PNAS* 117(15), 8234–8235. https://pmc.ncbi.nlm.nih.gov/articles/PMC7165448/ — *Verificada (texto completo en PMC).*
14. Kusner, M. J., Loftus, J., Russell, C. & Silva, R. (2017). "Counterfactual Fairness". *Advances in Neural Information Processing Systems 30* (NIPS 2017). https://proceedings.neurips.cc/paper_files/paper/2017/file/a486cd07e4ac3d270571622f4f316ec5-Paper.pdf — *Verificada (PDF completo).*
15. Jacobs, A. Z. & Wallach, H. (2021). "Measurement and Fairness". *Proceedings of the 2021 ACM FAccT*. arXiv:1912.05511. https://arxiv.org/pdf/1912.05511 — *Verificada (PDF completo).*
