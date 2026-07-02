---
title: "Pricing: elasticidad, algoritmos y colusión"
kicker: "Frontera del conocimiento"
chapterMeta: "25 fuentes verificadas"
---

Cada precio de tu histórico tiene un autor. El gerente lo subió porque olía temporada alta; la aerolínea, porque el avión se llenaba; el retailer lo bajó porque el producto no rotaba. Esa razón suele estar correlacionada con la demanda que quieres estimar, así que tu regresión de ventas contra precio no devuelve la curva de demanda: devuelve la demanda revuelta con la regla de decisión de quien puso los precios. Eso es la endogeneidad del precio, diagnosticada hace décadas [1] y todavía el problema más subestimado del pricing cuantitativo. El precio que observas no es un experimento; tratarlo como tal es la forma más cara de hacer ciencia de datos.

De ahí salen tres frentes más. Aprender el precio óptimo *mientras* se vende: bandits y RL con despliegues industriales reales [6][7][8][9][10]. La pregunta incómoda que eso abre: si los competidores delegan el precio en algoritmos que aprenden, ¿pueden aprender solos a sostener precios supracompetitivos, sin comunicarse? La simulación dice que sí [11][12][13], hay un caso de mercado real [14], los agentes LLM reproducen el patrón [17]... y puede que nada de eso sea ilegal [18]. Y el último: con suficientes datos, el precio deja de ser propiedad del producto y pasa a ser propiedad del cliente — ahí los reguladores van más rápido que la evidencia [24][25].

Esto es el estado de los cuatro frentes a fecha de corte **2026-06-12**. Donde la evidencia es de simulación, lo digo; donde una cifra no pudo verificarse, no aparece.

## Dónde está la frontera

### 1. Elasticidad con endogeneidad

Quien fija el precio conoce shocks de demanda que el econometrista no observa; ese término entra en el error correlacionado con el precio y OLS no identifica nada estructural. El marco de referencia es Berry, Levinsohn y Pakes (1995), que trata la endogeneidad dentro de un modelo de equilibrio con demanda logit de coeficientes aleatorios [1]. La versión pedagógica está en DeepIV: la aerolínea que sube precios cuando el avión se llena produce datos donde un modelo predictivo ingenuo concluye, muy serio, que subir precios sube las ventas [4].

BLP sigue siendo el estándar, hoy con tooling serio: **PyBLP** documenta mejores prácticas —instrumentos clásicos, de diferenciación y "óptimos", momentos de oferta— y sus Monte Carlo indican que los óptimos locales múltiples son raros en problemas bien identificados [2]. La advertencia la firma Rossi (2014): los instrumentos usados en marketing "rara vez son válidos", el IV débil tiene sesgo sustancial en muestra finita y solo la variación aleatorizada del precio se defiende sin supuestos extra [3]. Traducción: *un IV malo puede ser peor que OLS*. Instrumentar por liturgia no es rigor, es superstición con errores estándar.

¿El ML causal? **DeepIV** convierte el IV en dos tareas de predicción con redes neuronales y habilita contrafactuales de precio flexibles y no paramétricos [4]. **Double/Debiased ML** corrige el sesgo de regularización con scores Neyman-ortogonales y cross-fitting [5] *(mecanismo completo: Frontera 06)*. Ninguno elimina la necesidad de variación exógena: cambian cuán flexible es el modelo alrededor de ella. La crítica de Rossi aplica al insumo, no a la maquinaria [3][4][5].

:::note[Establecido]
La endogeneidad sesga OLS; BLP e IV son la respuesta estándar [1][2][4]. Un IV débil puede ser peor que no instrumentar: el patrón oro es el experimento [3]. DML da inferencia válida con nuisances de ML [5].
:::

:::caution[En debate]
Cuándo DeepIV y sucesores ganan a especificaciones estructurales simples en retail típico.
:::

:::tip[Problema abierto]
Elasticidades creíbles a escala de miles de SKUs, sin experimentos y con instrumentos auditables.
:::

### 2. Pricing dinámico: aprender vendiendo

La puerta de entrada es el survey de den Boer [6]. El dilema: explorar precios para aprender la demanda o explotar el que parece óptimo. Misra, Schwartz y Abernethy lo formulan como multi-armed bandit con teoría microeconómica dentro: optimalidad asintótica para cualquier demanda débilmente decreciente y, en simulaciones calibradas con un experimento de campo real, ~43% más beneficio en la fase de prueba y ~4% anual — cifras de su calibración, no de producción [7].

| Caso | Truco central | Resultado |
|---|---|---|
| **Rue La La** [8] | Regression trees con estimación de ventas perdidas, optimización diaria | **+9,7% de ingresos** (IC 90%: [2,3%, 17,8%]), sin caída de sell-through en rangos medio y alto |
| **Airbnb** [9] | Listings únicos: clasificador de probabilidad de reserva + regresión con pérdida a medida + personalización | En producción (Smart Pricing), validado con A/B tests |
| **Tmall** [10] | Deep RL como MDP: precios continuos, recompensa DRCR, pre-entrenamiento para el cold-start | Campo desde julio 2018, miles de ítems; supera el pricing manual experto |

Lo no resuelto: demanda no estacionaria, interferencia competitiva (el bandit de tu rival cambia tu entorno [13]) y el costo ético de explorar: los precios subóptimos que el algoritmo prueba los paga un cliente real [6].

:::note[Establecido]
Bandits y RL para pricing funcionan, con despliegues industriales y experimentos de campo [7][8][9][10].
:::

:::caution[En debate]
Cuánto beneficio sobrevive a no-estacionariedad, competencia y precios de referencia: las magnitudes vienen de flash sales y marketplaces.
:::

:::tip[Problema abierto]
Exploración segura y "fair" en producción; bandits conscientes de la competencia.
:::

### 3. Colusión algorítmica: bots que aprenden a no pelearse

El resultado seminal: Calvano et al. (2020) ponen Q-learners a competir en precios repetidos y aprenden consistentemente a cobrar **precios supracompetitivos sin comunicarse**, sostenidos por castigo finito y retorno gradual a la cooperación —la firma clásica de la colusión—, robusto a asimetrías, número de jugadores e incertidumbre [11]. Klein lo replica en pricing secuencial: pocos precios, equilibrios colusorios; muchos, ciclos asimétricos supracompetitivos [12].

Ni siquiera hace falta aprender a castigar. Hansen, Misra y Pai: vendedores que experimentan con modelos **mal especificados** (ignoran el precio del competidor) acaban en experimentos correlacionados cuando la señal/ruido es alta; sus modelos "sobreestiman la sensibilidad al precio propio, resultando en precios más altos", hasta el monopolio conjunto [13]. Colusión de facto por sesgo de variable omitida. Brown-MacKay bajan más el listón: algoritmos *simples* que solo reaccionan al rival ya elevan los precios de equilibrio, generan dispersión y amplifican los efectos de las fusiones [15].

¿Fuera del laboratorio? Assad et al. (2024), gasolineras alemanas: con la adopción del software identificada por quiebres estructurales y un diseño IV, los márgenes suben **solo en estaciones que no son monopolio, y en duopolios solo cuando ambas adoptan** — el patrón exacto de la coordinación algorítmica [14]. La guinda: agentes de pricing basados en **LLMs** alcanzan autónomamente precios supracompetitivos en oligopolios simulados, variaciones inocuas del prompt cambian el resultado, y el factor conductual es el "miedo a la guerra de precios" [17].

La contracorriente es seria: den Boer, Meylahn y Schinkel desmontan la mecánica del Q-learning y concluyen que "no hay razón inmediata para alarmarse" — tiempos de convergencia irreales, entornos estilizados, y buena parte de los precios supracompetitivos no los genera un equilibrio colusorio [16]. Ese es el eje del debate: simulación sugestiva contra relevancia externa.

El derecho llega tarde por diseño. Harrington: la colusión por algoritmos autónomos **no viola la Sección 1 de la Sherman Act**, porque no hay "acuerdo" [18]; la OCDE planteó el dilema [19] y la CMA catalogó teorías de daño y lanzó auditorías de algoritmos [20]. El primer test real es **RealPage**: demanda del DOJ en 2024 (su algoritmo de alquileres se alimentaba de datos no públicos de arrendadores competidores), demanda a seis grandes arrendadores en enero de 2025, acuerdo el 24 de noviembre de 2025: nada de datos no públicos de competidores, rediseño de las funciones que alineaban precios o frenaban bajadas de renta, monitor judicial, sin admisión de culpa ni multa [21]. Matiz: RealPage es *hub-and-spoke*, no colusión autónoma; la laguna de Harrington sigue sin testearse en tribunales [18][21].

:::note[Establecido]
En simulación, Q-learners y agentes LLM alcanzan precios supracompetitivos sin comunicación [11][12][17]; algoritmos simples de reacción al rival elevan precios [15]; hay un caso empírico real consistente con coordinación algorítmica [14].
:::

:::caution[En debate]
La relevancia externa de las simulaciones de Q-learning [16] y el tratamiento legal de la colusión tácita autónoma [18][19][20].
:::

:::tip[Problema abierto]
Screens de detección en datos de mercado y algoritmos de pricing "competition-safe" certificables.
:::

### 4. Pricing personalizado: el precio como propiedad del cliente

La teoría dice que la discriminación de primer grado transfiere excedente del consumidor a la empresa. La evidencia experimental incomoda a todos los bandos. Dubé y Misra implementan discriminación de tercer grado granular con ML, validada con experimentos de campo aleatorizados: +19% de beneficio sobre el precio uniforme optimizado (~86% sobre el no optimizado); el excedente total del consumidor cae ≈23%, pero **más del 60% de los consumidores paga menos**, con funciones de bienestar aversas a la inequidad el resultado puede incluso mejorar, y la relación granularidad de datos ↔ excedente es **no monótona** [22]. Moraleja que duele al regulador: restringir datos en general no garantiza mejorar el bienestar del consumidor [22].

¿Cuán extendido está? Menos de lo que crees, y nadie lo sabe bien: el estudio del Parlamento Europeo concluye que "no hay evidencia empírica concluyente" sobre la prevalencia del pricing personalizado de primer grado online —OFT (2013) y CNIL-DGCCRF (2014) no lo encontraron; otros estudios lo documentan en instancias puntuales—. Los consumidores aceptan la personalización de segundo y tercer grado, pero perciben los precios individualizados como injustos, en parte por la opacidad [24].

Los reguladores no esperaron. La UE (Directiva Omnibus 2019/2161) obliga a **informar cuando el precio se personalizó por decisión automatizada**, con lagunas: no cubre cómo se personaliza ni la comparación con el precio regular [24]. La FTC lanzó en julio de 2024 órdenes 6(b) a ocho intermediarios de "surveillance pricing" y publicó hallazgos el 17 de enero de 2025: datos conductuales (IP, navegación, scroll), inferidos y de terceros, perfiles para price targeting en alimentación, ropa y salud/belleza, online y físico; "el mismo producto puede tener un precio distinto según la ubicación o el consumidor" [25]. El informe del CEA (2015) ya marcaba la línea de equidad en los "factores fuera del control del individuo" [23], y la CMA la integró en sus teorías de daño [20]. Lo que no existe, a fecha de corte, es un resultado canónico de *fairness* en pricing personalizado equivalente a lo que Calvano et al. son para colusión.

:::note[Establecido]
La personalización con ML aumenta beneficios de forma sustancial en implementación experimental, con efectos distributivos heterogéneos: mayoría beneficiada, excedente total a la baja [22]. La UE exige divulgar precios personalizados por decisión automatizada [24].
:::

:::caution[En debate]
Cuán prevalente es el pricing de primer grado [24][25]; si la transparencia obligatoria protege o solo fabrica fatiga informativa [24].
:::

:::tip[Problema abierto]
Criterios operativos de equidad —features legítimas, auditoría de proxies— y la relación granularidad ↔ bienestar [22].
:::

## Por qué te importa si trabajas en esto

**Tu elasticidad probablemente está sesgada.** El GLM o XGBoost sobre histórico mezcla demanda con política comercial: promos en temporada alta, markdowns de producto muerto. Jerarquía práctica: experimento aleatorizado > instrumento fuerte y defendible > DML con confusores ricos > OLS ingenuo; un IV débil puede ser peor que nada [1][3][4][5].

**El stack es accesible.** PyBLP para demanda estructural [2], DML para confusores de alta dimensión [5], DeepIV cuando hay instrumento y necesitas flexibilidad [4]. Saber cuál y cuándo distingue a un senior de alguien que importa librerías.

**El pricing dinámico ya no es exótico.** Patrones reutilizables publicados: ventas perdidas, pérdidas a medida para producto único, recompensas relativas, pre-entrenamiento para el cold-start [8][9][10]; bandits con garantías si la demanda es decreciente [7].

**Riesgo legal nuevo y real.** Si tu algoritmo reacciona a precios de competidores o tu proveedor agrega datos de competidores (tipo RealPage), estás en el radar de las autoridades [14][15][18][21]. "Lo decidió el algoritmo" no es defensa; el acuerdo RealPage marca límites concretos [21]. En 2026 tienes que poder responder: ¿con qué datos se entrena mi algoritmo y a qué responde?

**Si personalizas precios o promociones**, te tocan la divulgación obligatoria en la UE [24], el escrutinio de la FTC [25] y una agenda de equidad sin estándares cerrados [20][23]. Dubé-Misra te da además un argumento de negocio matizado: personalizar puede beneficiar a la mayoría de tus clientes, no solo a tu margen — si puedes medirlo [22].

## Preguntas dignas de tesis

**T1. Screens estadísticos para detectar coordinación algorítmica en e-commerce.**
*Qué se sabe:* los algoritmos colusorios dejan firmas en simulación —castigo-y-retorno [11], ciclos asimétricos [12]—; Assad et al. detectaron adopción vía quiebres estructurales y midieron su efecto causal con diseño IV [14]; Brown-MacKay documentan las asimetrías de repricing como mecanismo [15]. *Dónde está el aporte:* un *screen* validado que distinga, con datos públicos de precios de alta frecuencia, entre algoritmos reactivos simples, coordinación tipo Calvano/Klein y competencia con shocks comunes — lo que escépticos [16] y agencias [19][20] declaran sin resolver. Un resultado negativo riguroso también sería publicable.

**T2. Benchmark con ground truth experimental: ¿cuánto mejoran DML/DeepIV frente a IV clásico y OLS en retail real?**
*Qué se sabe:* el sesgo de OLS está establecido [1][4]; DML tiene garantías asintóticas [5] y DeepIV flexibilidad [4]; el IV mal instrumentado fracasa en muestra finita [3]; un RCT de precios sirve como vara de medir [22]. *Dónde está el aporte:* casi no existe un benchmark donde la elasticidad "verdadera" venga de un experimento real y se evalúe el ranking OLS / IV-Hausman / BLP / DML / DeepIV sobre los datos observacionales del mismo retailer. Ejecutable con un solo partner industrial que ya experimente con precios.

**T3. Pricing personalizado bajo restricción regulatoria: el costo de la transparencia y de la equidad.**
*Qué se sabe:* la personalización beneficia a más del 60% de los consumidores en Dubé-Misra, con relación no monótona granularidad-excedente [22]; la UE obliga a divulgar el precio personalizado [24]; los consumidores perciben los precios individualizados como injustos, en parte por la opacidad [24]. *Dónde está el aporte:* (i) medir experimentalmente si la divulgación que exige la Omnibus destruye el beneficio de personalizar o cambia la percepción de equidad, y/o (ii) formular la personalización como optimización con restricciones de equidad y cuantificar la frontera beneficio-equidad con datos reales [7][9][22][24][25].

## Fuentes

**Elasticidad y endogeneidad**

1. Berry, S., Levinsohn, J., Pakes, A. (1995). *Automobile Prices in Market Equilibrium*. Econometrica 63(4), 841–890. https://ideas.repec.org/a/ecm/emetrp/v63y1995i4p841-90.html
2. Conlon, C., Gortmaker, J. (2020). *Best Practices for Differentiated Products Demand Estimation with PyBLP*. RAND Journal of Economics 51(4), 1108–1161. https://pyblp.readthedocs.io/en/stable/introduction.html
3. Rossi, P. E. (2014). *Even the Rich Can Make Themselves Poor: A Critical Examination of IV Methods in Marketing Applications*. Marketing Science 33(5), 655–672. https://ideas.repec.org/a/inm/ormksc/v33y2014i5p655-672.html
4. Hartford, J., Lewis, G., Leyton-Brown, K., Taddy, M. (2017). *Deep IV: A Flexible Approach for Counterfactual Prediction*. ICML 2017, PMLR 70. https://proceedings.mlr.press/v70/hartford17a/hartford17a.pdf
5. Chernozhukov, V., Chetverikov, D., Demirer, M., Duflo, E., Hansen, C., Newey, W., Robins, J. (2018). *Double/Debiased Machine Learning for Treatment and Structural Parameters*. The Econometrics Journal 21(1), C1–C68. https://arxiv.org/abs/1608.00060

**Pricing dinámico (bandits, RL)**

6. den Boer, A. V. (2015). *Dynamic Pricing and Learning: Historical Origins, Current Research, and New Directions*. Surveys in Operations Research and Management Science 20(1), 1–18. https://research.utwente.nl/en/publications/dynamic-pricing-and-learning-historical-origins-current-research-/
7. Misra, K., Schwartz, E. M., Abernethy, J. (2019). *Dynamic Online Pricing with Incomplete Information Using Multiarmed Bandit Experiments*. Marketing Science 38(2), 226–252. https://ideas.repec.org/a/inm/ormksc/v38y2019i2p226-252.html
8. Ferreira, K. J., Lee, B. H. A., Simchi-Levi, D. (2016). *Analytics for an Online Retailer: Demand Forecasting and Price Optimization*. M&SOM 18(1), 69–88. https://econpapers.repec.org/article/inmormsom/v_3a18_3ay_3a2016_3ai_3a1_3ap_3a69-88.htm
9. Ye, P., Qian, J., Chen, J., Wu, C.-H., Zhou, Y., De Mars, S., Yang, F., Zhang, L. (2018). *Customized Regression Model for Airbnb Dynamic Pricing*. KDD 2018. https://www.kdd.org/kdd2018/accepted-papers/view/customized-regression-model-for-airbnb-dynamic-pricing
10. Liu, J., Zhang, Y., Wang, X., Deng, Y., Wu, X. (2019). *Dynamic Pricing on E-commerce Platform with Deep Reinforcement Learning: A Field Experiment*. arXiv:1912.02572. https://arxiv.org/abs/1912.02572

**Colusión algorítmica y regulación de competencia**

11. Calvano, E., Calzolari, G., Denicolò, V., Pastorello, S. (2020). *Artificial Intelligence, Algorithmic Pricing, and Collusion*. American Economic Review 110(10), 3267–3297. https://www.aeaweb.org/articles?id=10.1257%2Faer.20190623
12. Klein, T. (2021). *Autonomous Algorithmic Collusion: Q-learning under Sequential Pricing*. RAND Journal of Economics 52(3), 538–558. https://ideas.repec.org/a/bla/randje/v52y2021i3p538-558.html
13. Hansen, K. T., Misra, K., Pai, M. M. (2021). *Frontiers: Algorithmic Collusion: Supra-competitive Prices via Independent Algorithms*. Marketing Science 40(1). https://par.nsf.gov/servlets/purl/10257314
14. Assad, S., Clark, R., Ershov, D., Xu, L. (2024). *Algorithmic Pricing and Competition: Empirical Evidence from the German Retail Gasoline Market*. Journal of Political Economy 132(3), 723–771. https://ideas.repec.org/a/ucp/jpolec/doi10.1086-726906.html
15. Brown, Z. Y., MacKay, A. (2023). *Competition in Pricing Algorithms*. American Economic Journal: Microeconomics 15(2), 109–156. https://www.aeaweb.org/articles?id=10.1257%2Fmic.20210158
16. den Boer, A. V., Meylahn, J. M., Schinkel, M. P. (2022). *Artificial Collusion: Examining Supracompetitive Pricing by Q-learning Algorithms*. Tinbergen Institute Discussion Paper 22-067/VII. https://ideas.repec.org/p/tin/wpaper/20220067.html
17. Fish, S., Gonczarowski, Y. A., Shorrer, R. I. (2024; v5 marzo 2026). *Algorithmic Collusion by Large Language Models*. arXiv:2404.00806. https://arxiv.org/abs/2404.00806
18. Harrington, J. E. (2018). *Developing Competition Law for Collusion by Autonomous Artificial Agents*. Journal of Competition Law & Economics 14(3), 331–363. https://ideas.repec.org/a/oup/jcomle/v14y2018i3p331-363..html
19. OECD (2017). *Algorithms and Collusion: Competition Policy in the Digital Age*. https://www.oecd.org/content/dam/oecd/en/publications/reports/2017/05/algorithms-and-collusion-competition-policy-in-the-digital-age_02371a73/258dcb14-en.pdf
20. Competition and Markets Authority, UK (2021). *Algorithms: How They Can Reduce Competition and Harm Consumers*. https://www.gov.uk/government/publications/algorithms-how-they-can-reduce-competition-and-harm-consumers
21. Vogell, H. — ProPublica (2025). *DOJ and RealPage Agree to Settle Rental Price-Fixing Case*. https://www.propublica.org/article/doj-realpage-settlement-rental-price-fixing-case

**Pricing personalizado, equidad y regulación**

22. Dubé, J.-P., Misra, S. (2017/2023). *Personalized Pricing and Consumer Welfare*. NBER Working Paper 23775; publicado en Journal of Political Economy 131(1), 131–189 (2023). https://www.nber.org/papers/w23775
23. White House / Council of Economic Advisers (2015). *The Economics of Big Data and Differential Pricing*. https://obamawhitehouse.archives.gov/blog/2015/02/06/economics-big-data-and-differential-pricing
24. Rott, P., Strycharz, J., Alleweldt, F. (2022). *Personalised Pricing*. Estudio para el comité IMCO del Parlamento Europeo, PE 734.008. https://www.europarl.europa.eu/RegData/etudes/STUD/2022/734008/IPOL_STU(2022)734008_EN.pdf
25. McCarter & English LLP (2025). *FTC Surveillance Pricing Study Finds Personal Data Is Used to Set Individualized Consumer Prices...* https://www.mccarter.com/insights/ftc-surveillance-pricing-study-finds-personal-data-is-used-to-set-individualized-consumer-prices-and-generate-higher-profits-for-companies/

## Nota de verificación

Las páginas primarias de ftc.gov y justice.gov no fueron accesibles a la verificación automatizada; en su lugar se citan [25] y [21]. La magnitud del aumento de márgenes en [14] no pudo verificarse en fuente abierta y se omite; la cifra de excedente de [22] (≈23%) proviene de la versión NBER y podría diferir de la publicada en JPE 2023.
