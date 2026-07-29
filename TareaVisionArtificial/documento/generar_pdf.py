"""
Genera el PDF del informe a partir del mismo contenido.py que alimenta el .docx.

No se convierte el .docx: se compone el PDF directamente con ReportLab. La razón
es práctica, en el entorno donde se preparó el trabajo LibreOffice viene sin el
módulo Writer, así que no hay conversor de Word a PDF disponible. Componerlo
aparte también garantiza que la tipografía Lato quede incrustada en el archivo y
se vea igual en cualquier computadora.

El membrete replica el de la plantilla: logo de la universidad a la izquierda y
los datos del estudiante alineados a la derecha, en todas las páginas.

Uso:
    python generar_pdf.py
    python generar_pdf.py --salida informe.pdf
"""

import argparse
import importlib.util
import zipfile
from pathlib import Path

from reportlab.lib import colors
from reportlab.lib.enums import TA_JUSTIFY, TA_LEFT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import cm
from reportlab.lib.utils import ImageReader
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import (BaseDocTemplate, Frame, ListFlowable, ListItem,
                                PageTemplate, Paragraph, Spacer, Table, TableStyle)

import contenido

AQUI = Path(__file__).resolve().parent
PLANTILLA = AQUI / "plantilla.docx"
SALIDA = AQUI / "Informe_ModelosPreentrenados_VisionArtificial.pdf"
LOGO = AQUI / "membrete_logo.png"

MARGEN_LATERAL = 3 * cm
MARGEN_SUPERIOR = 2.5 * cm
MARGEN_INFERIOR = 2.5 * cm
ALTO_MEMBRETE = 2.0 * cm

MEMBRETE = [
    ("Angel Paladines", True),
    ("Ingeniería en Software", True),
    ("Facultad de Ciencias Técnicas", False),
    ("Ingeniería en Tecnologías de la Información", False),
]


def registrar_lato() -> tuple[str, str]:
    """Registra Lato en ReportLab. El paquete font-lato trae los .ttf; si no
    está instalado, se cae a Helvetica para no dejar sin PDF a nadie."""
    spec = importlib.util.find_spec("font_lato")
    if spec is None:
        print("Aviso: el paquete font-lato no está instalado, se usa Helvetica.")
        return "Helvetica", "Helvetica-Bold"

    dir_fuentes = Path(spec.origin).parent / "files"
    pdfmetrics.registerFont(TTFont("Lato", dir_fuentes / "Lato-Regular.ttf"))
    pdfmetrics.registerFont(TTFont("Lato-Bold", dir_fuentes / "Lato-Bold.ttf"))
    pdfmetrics.registerFontFamily("Lato", normal="Lato", bold="Lato-Bold")
    return "Lato", "Lato-Bold"


def extraer_logo() -> Path | None:
    """Saca el logo del membrete de la plantilla .docx para no duplicar la imagen."""
    if LOGO.exists():
        return LOGO
    if not PLANTILLA.exists():
        return None
    with zipfile.ZipFile(PLANTILLA) as z:
        medios = [n for n in z.namelist() if n.startswith("word/media/")]
        if not medios:
            return None
        LOGO.write_bytes(z.read(medios[0]))
    return LOGO


def construir_estilos(normal: str, negrita: str) -> dict:
    base = dict(fontName=normal, fontSize=11, leading=15.5, textColor=colors.black)
    return {
        "parrafo": ParagraphStyle("parrafo", alignment=TA_JUSTIFY, spaceAfter=6, **base),
        "titulo": ParagraphStyle("titulo", fontName=negrita, fontSize=13, leading=17,
                                 alignment=TA_LEFT, spaceBefore=14, spaceAfter=7,
                                 textColor=colors.black),
        "subtitulo": ParagraphStyle("subtitulo", fontName=negrita, fontSize=12, leading=16,
                                    alignment=TA_LEFT, spaceBefore=11, spaceAfter=5,
                                    textColor=colors.black),
        "vineta": ParagraphStyle("vineta", alignment=TA_JUSTIFY, spaceAfter=4, **base),
        "pie": ParagraphStyle("pie", fontName=normal, fontSize=10, leading=13.5,
                              alignment=TA_JUSTIFY, spaceAfter=9, textColor=colors.black),
        "celda": ParagraphStyle("celda", fontName=normal, fontSize=10, leading=12.5,
                                alignment=TA_LEFT, textColor=colors.black),
        "celda_cab": ParagraphStyle("celda_cab", fontName=negrita, fontSize=10, leading=12.5,
                                    alignment=TA_LEFT, textColor=colors.black),
    }


def dibujar_membrete(canvas, doc, normal: str, negrita: str, logo: Path | None) -> None:
    canvas.saveState()
    ancho, alto = A4
    y = alto - 1.25 * cm

    if logo and logo.exists():
        img = ImageReader(str(logo))
        w_px, h_px = img.getSize()
        ancho_logo = 3.3 * cm
        alto_logo = ancho_logo * h_px / w_px
        canvas.drawImage(img, MARGEN_LATERAL, y - alto_logo + 0.35 * cm,
                         width=ancho_logo, height=alto_logo, mask="auto")

    canvas.setFillColor(colors.black)
    for texto, en_negrita in MEMBRETE:
        canvas.setFont(negrita if en_negrita else normal, 10)
        canvas.drawRightString(ancho - MARGEN_LATERAL, y, texto)
        y -= 0.42 * cm

    canvas.setFont(normal, 9)
    canvas.drawRightString(ancho - MARGEN_LATERAL, MARGEN_INFERIOR - 0.9 * cm,
                           str(canvas.getPageNumber()))
    canvas.restoreState()


def construir_tabla(cabecera, filas, pesos, estilos):
    ancho_util = A4[0] - 2 * MARGEN_LATERAL
    total = sum(pesos)
    anchos = [ancho_util * p / total for p in pesos]

    datos = [[Paragraph(str(c), estilos["celda_cab"]) for c in cabecera]]
    datos += [[Paragraph(str(v), estilos["celda"]) for v in fila] for fila in filas]

    t = Table(datos, colWidths=anchos, repeatRows=1, hAlign="LEFT")
    t.setStyle(TableStyle([
        ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#808080")),
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#EDEDED")),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("LEFTPADDING", (0, 0), (-1, -1), 4),
        ("RIGHTPADDING", (0, 0), (-1, -1), 4),
        ("TOPPADDING", (0, 0), (-1, -1), 3),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 3),
    ]))
    return t


def _escapar(texto: str) -> str:
    return texto.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def flowables(estilos, negrita: str):
    elementos = []
    vinetas_pendientes = []

    def volcar_vinetas():
        if vinetas_pendientes:
            elementos.append(ListFlowable(
                [ListItem(p, leftIndent=14) for p in vinetas_pendientes],
                bulletType="bullet", start="•", bulletFontName=estilos["celda"].fontName,
                bulletFontSize=9, leftIndent=16))
            elementos.append(Spacer(1, 5))
            vinetas_pendientes.clear()

    for tipo, valor in contenido.bloques():
        if tipo != "vineta":
            volcar_vinetas()

        if tipo == "vineta":
            vinetas_pendientes.append(Paragraph(_escapar(valor), estilos["vineta"]))
        elif tipo == "mixto":
            html = "".join(f"<b>{_escapar(t)}</b>" if n else _escapar(t) for t, n in valor)
            elementos.append(Paragraph(html, estilos["parrafo"]))
        elif tipo == "tabla":
            cab, filas, pesos = valor
            elementos.append(construir_tabla(cab, filas, pesos, estilos))
            elementos.append(Spacer(1, 7))
        else:
            elementos.append(Paragraph(_escapar(valor), estilos[tipo]))

    volcar_vinetas()
    return elementos


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--salida", type=Path, default=SALIDA)
    args = parser.parse_args()

    normal, negrita = registrar_lato()
    estilos = construir_estilos(normal, negrita)
    logo = extraer_logo()

    doc = BaseDocTemplate(
        str(args.salida), pagesize=A4,
        leftMargin=MARGEN_LATERAL, rightMargin=MARGEN_LATERAL,
        topMargin=MARGEN_SUPERIOR + ALTO_MEMBRETE, bottomMargin=MARGEN_INFERIOR,
        title="Informe de modelos preentrenados en visión artificial",
        author="Angel Paladines")

    marco = Frame(doc.leftMargin, doc.bottomMargin, doc.width, doc.height, id="cuerpo")
    doc.addPageTemplates([PageTemplate(
        id="principal", frames=[marco],
        onPage=lambda c, d: dibujar_membrete(c, d, normal, negrita, logo))])

    doc.build(flowables(estilos, negrita))
    print(f"PDF generado: {args.salida}")


if __name__ == "__main__":
    main()
