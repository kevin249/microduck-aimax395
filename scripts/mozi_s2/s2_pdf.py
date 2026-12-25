"""把 S2 图纸/*.png 合并成 S2-加工图.pdf（reportlab，A4 横向）。用 Python314 运行。"""
from pathlib import Path
from reportlab.pdfgen import canvas
from reportlab.lib.pagesizes import A4, landscape
from reportlab.lib.utils import ImageReader

OUT = Path(r'D:\microduck\microduck-aimax395\runs\mozi-shell-concept\S2')
DRAW = OUT / '图纸'


def main():
    files = sorted(DRAW.glob('*.png'))
    w, h = landscape(A4)
    pdf = canvas.Canvas(str(OUT / 'S2-加工图.pdf'), pagesize=(w, h))
    for f in files:
        img = ImageReader(str(f))
        iw, ih = img.getSize()
        scale = min(w / iw, h / ih)
        pdf.drawImage(img, (w - iw * scale) / 2, (h - ih * scale) / 2, iw * scale, ih * scale)
        pdf.setTitle('MOZI V3-S2 加工图')
        pdf.showPage()
    pdf.save()
    print('pdf', OUT / 'S2-加工图.pdf', 'pages', len(files))


if __name__ == '__main__':
    main()
