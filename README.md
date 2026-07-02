# Notas de Machine Learning

**De Data Analyst a ML Engineer** — manual completo del curso de Aprendizaje de Máquina:
Python, NumPy, pandas, 11 algoritmos a fondo, diseño experimental, métricas, un caso
integrador de churn y la frontera del conocimiento. 23 secciones, 63 figuras, todo el
código ejecutado de verdad.

Construido con [Astro](https://astro.build) + [Starlight](https://starlight.astro.build).

## Desarrollo local

```bash
npm install
npm run dev        # servidor de desarrollo en localhost:4321
npm run build      # build de producción en dist/
npm run preview    # sirve el build (la búsqueda solo funciona aquí, no en dev)
```

## Publicar en GitHub Pages

1. Crea el repositorio en GitHub (p. ej. `notas-ml`) y sube este proyecto a la rama `main`.
2. En `astro.config.mjs`, descomenta y ajusta:
   ```js
   site: 'https://TU-USUARIO.github.io',
   base: '/notas-ml',
   ```
   (Si el repo se llama `TU-USUARIO.github.io`, omite `base`.)
3. En GitHub: **Settings → Pages → Source: "GitHub Actions"**.
4. Haz push a `main`: el workflow `.github/workflows/deploy.yml` construye y publica solo.

## Estructura

- `src/content/docs/` — las 23 secciones del manual (generadas con `convertir.py` desde `../libro/`)
- `src/pages/index.astro` — la portada
- `src/styles/apple-dark.css` — el sistema de diseño (Apple Dark editorial)
- `convertir.py` — conversor manual → Starlight (estructural; nunca reescribe el contenido)
