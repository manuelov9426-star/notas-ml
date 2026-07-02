// @ts-check
import { defineConfig } from 'astro/config';
import starlight from '@astrojs/starlight';
import remarkMath from 'remark-math';
import rehypeKatex from 'rehype-katex';

// reveal-on-scroll para el contenido (respeta prefers-reduced-motion)
const revealScript = `
(function(){
  if (matchMedia('(prefers-reduced-motion: reduce)').matches || !('IntersectionObserver' in window)) return;
  addEventListener('DOMContentLoaded', function(){
    var els = document.querySelectorAll('.sl-markdown-content > :is(h2, table, .starlight-aside), .sl-markdown-content p:has(> img), .cards-grid > *');
    var io = new IntersectionObserver(function(es){
      es.forEach(function(e){ if(e.isIntersecting){ e.target.classList.add('in'); io.unobserve(e.target); } });
    }, { threshold: 0.08, rootMargin: '0px 0px -6% 0px' });
    els.forEach(function(el){ el.classList.add('rv'); io.observe(el); });
  });
})();
`;

// https://astro.build/config
export default defineConfig({
	// GitHub Pages: repo de proyecto bajo el usuario manuelov9426-star
	// URL pública: https://manuelov9426-star.github.io/notas-ml/
	site: 'https://manuelov9426-star.github.io',
	base: '/notas-ml',
	markdown: {
		// NOTA: en Astro 6 estas claves están deprecadas en favor de
		// markdown.processor (unified). Siguen funcionando en toda la v6;
		// migrar cuando Starlight documente el camino con processor.
		remarkPlugins: [remarkMath],
		rehypePlugins: [rehypeKatex],
	},
	integrations: [
		starlight({
			title: 'Notas de Machine Learning',
			locales: {
				root: { label: 'Español', lang: 'es' },
			},
			customCss: ['./src/styles/apple-dark.css', 'katex/dist/katex.min.css'],
			components: {
				PageTitle: './src/components/PageTitle.astro',
			},
			head: [{ tag: 'script', content: revealScript }],
			sidebar: [
				{ label: 'Cómo usar estas notas', slug: 'como-usar' },
				{
					label: 'Parte A · Fundamentos',
					items: [
						{ label: 'Panorama de la Parte A', slug: 'parte-a' },
						{ label: '0 · Configuración del entorno', slug: 'parte-a/00-entorno' },
						{ label: '1 · Python esencial', slug: 'parte-a/01-python' },
						{ label: '2 · NumPy', slug: 'parte-a/02-numpy' },
						{ label: '3 · pandas', slug: 'parte-a/03-pandas' },
					],
				},
				{
					label: 'Parte B · Conceptos transversales',
					items: [
						{ label: 'Panorama de la Parte B', slug: 'parte-b' },
						{ label: '4 · ¿Qué es Machine Learning?', slug: 'parte-b/04-que-es-ml' },
						{ label: '5 · Diseño experimental', slug: 'parte-b/05-diseno-experimental' },
						{ label: '6 · Métricas', slug: 'parte-b/06-metricas' },
						{ label: '7 · Regularización', slug: 'parte-b/07-regularizacion' },
					],
				},
				{
					label: 'Parte C · Los algoritmos',
					items: [
						{ label: 'Panorama de la Parte C', slug: 'parte-c' },
						{ label: '8 · Regresión lineal', slug: 'parte-c/08-regresion-lineal' },
						{ label: '9 · Regresión logística', slug: 'parte-c/09-regresion-logistica' },
						{ label: '10 · Naive Bayes', slug: 'parte-c/10-naive-bayes' },
						{ label: '11 · Perceptrón y Adaline', slug: 'parte-c/11-perceptron-adaline' },
						{ label: '12 · Redes poco profundas', slug: 'parte-c/12-redes-poco-profundas' },
						{ label: '13 · Redes modernas', slug: 'parte-c/13-redes-modernas' },
						{ label: '14 · Árboles y ensambles', slug: 'parte-c/14-arboles-ensambles' },
						{ label: '15 · k-medias y jerárquico', slug: 'parte-c/15-kmedias-jerarquico' },
						{ label: '16 · GMM y DBSCAN', slug: 'parte-c/16-gmm-dbscan' },
					],
				},
				{
					label: 'Parte D · Complementos y cierre',
					items: [
						{ label: 'Panorama de la Parte D', slug: 'parte-d' },
						{ label: '17 · PCA y SVM', slug: 'parte-d/17-pca-svm' },
						{ label: '18 · Caso integrador: churn', slug: 'parte-d/18-caso-churn' },
						{ label: '19 · Cheat sheet', slug: 'parte-d/19-cheat-sheet' },
						{ label: '20 · Ejercicios integradores', slug: 'parte-d/20-ejercicios' },
						{ label: '21 · Glosario y referencias', slug: 'parte-d/21-glosario' },
						{ label: '22 · Recetario sklearn', slug: 'parte-d/22-recetario' },
					],
				},
				{
					label: 'Frontera del conocimiento',
					items: [
						{ label: 'Las siete áreas', slug: 'frontera' },
						{ label: 'F1 · Causal en marketing', slug: 'frontera/01-causal-marketing' },
						{ label: 'F2 · Marketing Mix Modeling', slug: 'frontera/02-mmm' },
						{ label: 'F3 · Pricing', slug: 'frontera/03-pricing' },
						{ label: 'F4 · Forecasting', slug: 'frontera/04-forecasting' },
						{ label: 'F5 · Segmentación causal', slug: 'frontera/05-segmentacion' },
						{ label: 'F6 · Econometría × ML', slug: 'frontera/06-econometria-ml' },
						{ label: 'F7 · La capa filosófica', slug: 'frontera/07-filosofia-interdisciplinar' },
					],
				},
			],
		}),
	],
});
