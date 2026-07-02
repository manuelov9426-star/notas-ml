#!/usr/bin/env python3
"""Convierte las secciones del manual (libro/sec_XX.md) a páginas Starlight (.md).

Transformación 100% estructural — el texto del manual se transcribe fiel:
  - H1 → frontmatter `title`
  - Cajas (blockquotes "> **ETIQUETA** · ...") → asides de Starlight
      CONCEPTO CLAVE / DE LAS DIAPOSITIVAS → :::note[ETIQUETA]
      NIVEL EXPERTO                        → :::tip[ETIQUETA]
      ERROR TÍPICO                         → :::caution[ETIQUETA]
      PRACTÍCALO → :::note[PRACTÍCALO] con la solución dentro de <details>
  - Rutas de figuras libro/figuras/X.png → ../../../assets/figuras/X.png
Uso: python3 convertir.py 03 08   (o sin args: todas)
"""
import re, sys, os

BASE = os.path.dirname(os.path.abspath(__file__))
FUENTE = os.path.join(BASE, "..", "libro")
DOCS = os.path.join(BASE, "src", "content", "docs")

DESTINOS = {
    "00": ("parte-a", "00-entorno"), "01": ("parte-a", "01-python"),
    "02": ("parte-a", "02-numpy"), "03": ("parte-a", "03-pandas"),
    "04": ("parte-b", "04-que-es-ml"), "05": ("parte-b", "05-diseno-experimental"),
    "06": ("parte-b", "06-metricas"), "07": ("parte-b", "07-regularizacion"),
    "08": ("parte-c", "08-regresion-lineal"), "09": ("parte-c", "09-regresion-logistica"),
    "10": ("parte-c", "10-naive-bayes"), "11": ("parte-c", "11-perceptron-adaline"),
    "12": ("parte-c", "12-redes-poco-profundas"), "13": ("parte-c", "13-redes-modernas"),
    "14": ("parte-c", "14-arboles-ensambles"), "15": ("parte-c", "15-kmedias-jerarquico"),
    "16": ("parte-c", "16-gmm-dbscan"),
    "17": ("parte-d", "17-pca-svm"), "18": ("parte-d", "18-caso-churn"),
    "19": ("parte-d", "19-cheat-sheet"), "20": ("parte-d", "20-ejercicios"),
    "21": ("parte-d", "21-glosario"), "22": ("parte-d", "22-recetario"),
}

KICKERS = {
    "parte-a": "Parte A · Fundamentos del manual",
    "parte-b": "Parte B · Conceptos transversales",
    "parte-c": "Parte C · Los algoritmos del curso",
    "parte-d": "Parte D · Complementos y cierre",
}

ETIQUETAS = {
    "CONCEPTO CLAVE": "note", "DE LAS DIAPOSITIVAS": "note",
    "NIVEL EXPERTO": "tip", "ERROR TÍPICO": "caution", "PRACTÍCALO": "note",
}
RE_CAJA = re.compile(
    r"^>\s*\*\*(CONCEPTO CLAVE|DE LAS DIAPOSITIVAS|NIVEL EXPERTO|ERROR TÍPICO|PRACTÍCALO)"
    r"(\s*\(ampliaci[oó]n\))?\*\*\s*[·—–-]?\s*(.*)$"
)
RE_SOLUCION = re.compile(r"(\*\*Soluci[oó]n[^*]{0,40}\*\*|(?<![\w*])Soluci[oó]n\s*:)")


def quitar_prefijo_quote(linea):
    if linea.startswith("> "):
        return linea[2:]
    if linea == ">":
        return ""
    return linea


def convertir_caja(lineas_caja, avisos):
    """Recibe las líneas crudas del blockquote; devuelve las líneas del aside."""
    m = RE_CAJA.match(lineas_caja[0])
    etiqueta, ampliacion, resto = m.group(1), m.group(2) or "", m.group(3)
    titulo = etiqueta + (" (ampliación)" if ampliacion else "")
    tipo = ETIQUETAS[etiqueta]
    cuerpo = [resto] if resto else []
    cuerpo += [quitar_prefijo_quote(l) for l in lineas_caja[1:]]

    if etiqueta == "PRACTÍCALO":
        texto = "\n".join(cuerpo)
        m_sol = RE_SOLUCION.search(texto)
        if m_sol:
            enunciado = texto[: m_sol.start()].rstrip()
            solucion = texto[m_sol.start():].strip()
            return (
                [f":::note[{titulo}]", enunciado, "", "<details>",
                 "<summary>Ver solución</summary>", "", solucion, "",
                 "</details>", ":::"],
            )[0]
        avisos.append(f"PRACTÍCALO sin marcador de solución (queda visible): {texto[:60]}…")
    return [f":::{tipo}[{titulo}]"] + cuerpo + [":::"]


def convertir(sec_id):
    carpeta, nombre = DESTINOS[sec_id]
    src = os.path.join(FUENTE, f"sec_{sec_id}.md")
    lineas = open(src, encoding="utf-8").read().splitlines()
    avisos, salida = [], []

    # título desde el H1
    titulo = None
    i = 0
    while i < len(lineas):
        if lineas[i].startswith("# "):
            titulo = lineas[i][2:].strip()
            i += 1
            break
        i += 1
    if titulo is None:
        raise SystemExit(f"{src}: sin H1")

    en_fence = False
    while i < len(lineas):
        l = lineas[i]
        if l.lstrip().startswith("```"):
            en_fence = not en_fence
            salida.append(l)
            i += 1
            continue
        if not en_fence and RE_CAJA.match(l):
            bloque = [l]
            i += 1
            while i < len(lineas) and (lineas[i].startswith(">") ):
                bloque.append(lineas[i])
                i += 1
            salida.extend(convertir_caja(bloque, avisos))
            continue
        salida.append(l)
        i += 1

    texto = "\n".join(salida)
    # figuras → ruta relativa a src/assets
    texto = texto.replace("](libro/figuras/", "](../../../assets/figuras/")

    # metadatos reales del capítulo (clase del curso, figuras, ejercicios)
    n_figs = texto.count("../../../assets/figuras/")
    n_ejer = texto.count(":::note[PRACTÍCALO")
    m_clase = re.search(r"\(Clase (\d+)\)", titulo)
    partes_meta = []
    if m_clase:
        partes_meta.append(f"Clase {m_clase.group(1)} del curso")
    if n_figs:
        partes_meta.append(f"{n_figs} figura{'s' if n_figs != 1 else ''}")
    if n_ejer:
        partes_meta.append(f"{n_ejer} ejercicio{'s' if n_ejer != 1 else ''}")
    meta = " · ".join(partes_meta)

    fm_titulo = titulo.replace('"', '\\"')
    fm = [f'title: "{fm_titulo}"', f'kicker: "{KICKERS[carpeta]}"']
    if meta:
        fm.append(f'chapterMeta: "{meta}"')
    doc = "---\n" + "\n".join(fm) + "\n---\n\n" + texto + "\n"
    destino_dir = os.path.join(DOCS, carpeta)
    os.makedirs(destino_dir, exist_ok=True)
    destino = os.path.join(destino_dir, f"{nombre}.md")
    open(destino, "w", encoding="utf-8").write(doc)
    n_asides = doc.count(":::") // 2
    print(f"sec_{sec_id} → {carpeta}/{nombre}.md · {len(doc):,}c · {n_asides} cajas"
          + (f" · AVISOS: {avisos}" if avisos else ""))


if __name__ == "__main__":
    ids = sys.argv[1:] or list(DESTINOS)
    for s in ids:
        convertir(s)
