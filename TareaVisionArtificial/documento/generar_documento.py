"""
Arma el informe .docx sobre la plantilla oficial de la asignatura.

Se edita plantilla.docx en vez de crear un documento desde cero: así se conservan
el membrete con el logo, los márgenes y la configuración de página exactamente
como los entregó el docente. Lo único que se reemplaza es el cuerpo.

Formato del cuerpo: Lato en todo el documento, 11 pt para el texto corrido,
12 pt en negrita para subtítulos y 13 pt en negrita para títulos. Sin cursivas y
sin líneas decorativas; los únicos bordes son los de las tablas.

El texto vive en contenido.py, que es el mismo módulo que usa el generador de PDF.

Uso:
    python generar_documento.py
    python generar_documento.py --salida otro_nombre.docx
"""

import argparse
import re
import tempfile
import zipfile
from pathlib import Path
from xml.sax.saxutils import escape

import contenido

AQUI = Path(__file__).resolve().parent
PLANTILLA = AQUI / "plantilla.docx"
SALIDA = AQUI / "Informe_ModelosPreentrenados_VisionArtificial.docx"

FUENTE = "Lato"
SZ_TEXTO = 22       # medios puntos: 11 pt
SZ_SUBTITULO = 24   # 12 pt
SZ_TITULO = 26      # 13 pt
SZ_TABLA = 20       # 10 pt, solo dentro de tablas para que quepan las columnas

ANCHO_UTIL = 8504   # twips: A4 menos los márgenes de la plantilla
NUM_ID_VINETA = 2   # lista con viñeta ya definida en numbering.xml de la plantilla


def _rpr(negrita=False, sz=SZ_TEXTO):
    b = "<w:b/>" if negrita else ""
    return (f'<w:rPr><w:rFonts w:ascii="{FUENTE}" w:hAnsi="{FUENTE}" w:cs="{FUENTE}"/>'
            f'{b}<w:color w:val="000000"/><w:sz w:val="{sz}"/>'
            f'<w:szCs w:val="{sz}"/></w:rPr>')


def _run(texto, negrita=False, sz=SZ_TEXTO):
    return f'<w:r>{_rpr(negrita, sz)}<w:t xml:space="preserve">{escape(texto)}</w:t></w:r>'


def _ppr(negrita, sz, antes, despues, alineacion, numeracion=None):
    # El orden de los hijos de w:pPr lo impone el esquema OOXML:
    # numPr -> spacing -> jc -> rPr. Si se altera, Word y LibreOffice rechazan
    # el archivo entero sin decir dónde está el problema.
    partes = ["<w:pPr>"]
    if numeracion is not None:
        partes.append(f'<w:numPr><w:ilvl w:val="0"/><w:numId w:val="{numeracion}"/></w:numPr>')
    partes.append(f'<w:spacing w:before="{antes}" w:after="{despues}" '
                  f'w:line="276" w:lineRule="auto"/>')
    partes.append(f'<w:jc w:val="{alineacion}"/>')
    partes.append(_rpr(negrita, sz))
    partes.append("</w:pPr>")
    return "".join(partes)


def parrafo(texto, negrita=False, sz=SZ_TEXTO, antes=0, despues=120,
            alineacion="both", numeracion=None):
    ppr = _ppr(negrita, sz, antes, despues, alineacion, numeracion)
    return f"<w:p>{ppr}{_run(texto, negrita, sz)}</w:p>"


def parrafo_mixto(partes, antes=0, despues=120):
    """Párrafo con tramos en negrita y tramos normales: [(texto, negrita), ...]."""
    runs = "".join(_run(t, n) for t, n in partes)
    return f"<w:p>{_ppr(False, SZ_TEXTO, antes, despues, 'both')}{runs}</w:p>"


def _celda(texto, ancho, negrita=False, fondo=None):
    # Orden dentro de w:tcPr: tcW -> shd -> vAlign.
    sombreado = f'<w:shd w:val="clear" w:color="auto" w:fill="{fondo}"/>' if fondo else ""
    ppr = (f'<w:pPr><w:spacing w:before="40" w:after="40" w:line="240" '
           f'w:lineRule="auto"/><w:jc w:val="left"/>{_rpr(negrita, SZ_TABLA)}</w:pPr>')
    return (f'<w:tc><w:tcPr><w:tcW w:w="{ancho}" w:type="dxa"/>{sombreado}'
            f'<w:vAlign w:val="center"/></w:tcPr>'
            f'<w:p>{ppr}{_run(texto, negrita, SZ_TABLA)}</w:p></w:tc>')


def tabla(cabecera, filas, pesos=None):
    """Tabla de ancho fijo. `pesos` reparte el ancho útil entre columnas."""
    n = len(cabecera)
    pesos = pesos or [1] * n
    total = sum(pesos)
    anchos = [int(ANCHO_UTIL * p / total) for p in pesos]
    anchos[-1] += ANCHO_UTIL - sum(anchos)

    bordes = "<w:tblBorders>" + "".join(
        f'<w:{lado} w:val="single" w:sz="4" w:space="0" w:color="808080"/>'
        for lado in ("top", "left", "bottom", "right", "insideH", "insideV")
    ) + "</w:tblBorders>"

    # Dentro de w:tblPr el orden es tblW -> tblBorders -> tblLayout.
    partes = [f'<w:tbl><w:tblPr><w:tblW w:w="{ANCHO_UTIL}" w:type="dxa"/>'
              f'{bordes}<w:tblLayout w:type="fixed"/></w:tblPr><w:tblGrid>'
              + "".join(f'<w:gridCol w:w="{a}"/>' for a in anchos) + "</w:tblGrid>"]

    partes.append('<w:tr><w:trPr><w:tblHeader/></w:trPr>'
                  + "".join(_celda(c, a, negrita=True, fondo="EDEDED")
                            for c, a in zip(cabecera, anchos)) + "</w:tr>")
    for fila in filas:
        partes.append("<w:tr>" + "".join(_celda(str(v), a)
                                         for v, a in zip(fila, anchos)) + "</w:tr>")
    partes.append("</w:tbl>")
    # Word necesita un párrafo después de la tabla para no pegarla al siguiente bloque.
    return "".join(partes) + parrafo("", despues=60)


RENDER = {
    "titulo": lambda v: parrafo(v, negrita=True, sz=SZ_TITULO, antes=280,
                                despues=140, alineacion="left"),
    "subtitulo": lambda v: parrafo(v, negrita=True, sz=SZ_SUBTITULO, antes=220,
                                   despues=100, alineacion="left"),
    "parrafo": lambda v: parrafo(v),
    "mixto": lambda v: parrafo_mixto(v),
    "vineta": lambda v: parrafo(v, despues=80, numeracion=NUM_ID_VINETA),
    "tabla": lambda v: tabla(v[0], v[1], v[2]),
    "pie": lambda v: parrafo(v, sz=SZ_TABLA, despues=180),
}


def cuerpo() -> str:
    return "".join(RENDER[tipo](valor) for tipo, valor in contenido.bloques())


def construir(plantilla: Path, salida: Path) -> None:
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        with zipfile.ZipFile(plantilla) as z:
            z.extractall(tmp)

        # El membrete de la plantilla trae dos líneas en cursiva. El informe se
        # pidió sin cursivas en ninguna parte, así que se quitan sin tocar el
        # texto ni el logo.
        ruta_hdr = tmp / "word" / "header1.xml"
        if ruta_hdr.exists():
            hdr = ruta_hdr.read_text(encoding="utf-8")
            ruta_hdr.write_text(hdr.replace("<w:i/>", ""), encoding="utf-8")

        ruta_doc = tmp / "word" / "document.xml"
        xml = ruta_doc.read_text(encoding="utf-8")

        # Se conserva sectPr (márgenes, tamaño de hoja y referencia al membrete)
        # y se reemplaza todo lo demás dentro de <w:body>.
        sectpr = re.search(r"<w:sectPr\b.*?</w:sectPr>", xml, re.S).group(0)
        nuevo = f"<w:body>{cuerpo()}{sectpr}</w:body>"
        xml = re.sub(r"<w:body>.*</w:body>", lambda _: nuevo, xml, flags=re.S)
        ruta_doc.write_text(xml, encoding="utf-8")

        salida.parent.mkdir(parents=True, exist_ok=True)
        if salida.exists():
            salida.unlink()
        with zipfile.ZipFile(salida, "w", zipfile.ZIP_DEFLATED) as z:
            for archivo in sorted(tmp.rglob("*")):
                if archivo.is_file():
                    z.write(archivo, archivo.relative_to(tmp))
    print(f"Documento generado: {salida}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plantilla", type=Path, default=PLANTILLA)
    parser.add_argument("--salida", type=Path, default=SALIDA)
    args = parser.parse_args()
    construir(args.plantilla, args.salida)


if __name__ == "__main__":
    main()
