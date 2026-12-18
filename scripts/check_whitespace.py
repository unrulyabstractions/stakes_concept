"""Flag wasted vertical space in the main body of the paper PDF.

For each page before the Impact Statement, each column is scanned for the largest vertical gap with no text block
(figures carry axis and label text, so a figure is not a gap). A gap over --max-gap of the text height is reported.

  python scripts/check_whitespace.py path/to/main.pdf [--max-gap 0.12]
Exit 1 when any column has a gap over the limit.
"""
import argparse
import re
import subprocess
import sys
import xml.etree.ElementTree as ET


def blocks(pdf: str):
    html = subprocess.run(['pdftotext', '-bbox-layout', pdf, '-'], capture_output=True, text=True, check=True).stdout
    html = re.sub(r'<!DOCTYPE[^>]*>', '', html)
    html = re.sub(r'xmlns="[^"]*"', '', html, count=1)
    root = ET.fromstring(html)
    for n, page in enumerate(root.iter('page'), 1):
        w, h = float(page.get('width')), float(page.get('height'))
        bs = []
        for b in page.iter('block'):
            words = ' '.join(x.text or '' for x in b.iter('word'))
            bs.append((float(b.get('xMin')), float(b.get('yMin')), float(b.get('xMax')), float(b.get('yMax')), words))
        yield n, w, h, bs


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument('pdf', help='the compiled paper PDF')
    ap.add_argument('--max-gap', type=float, default=0.12, help='largest allowed empty share of the text height')
    a = ap.parse_args()
    bad = 0
    for n, w, h, bs in blocks(a.pdf):
        text = ' '.join(b[4] for b in bs)
        if re.search(r'\bImpact Statement\b', text) and n > 1:
            last = n
        else:
            last = None
        body = [b for b in bs if 0.06 * h < b[1] < 0.92 * h and not re.fullmatch(r'[\d\s]+', b[4])]
        if not body:
            continue
        top, bot = min(b[1] for b in body), 0.90 * h
        for name, lo, hi in (('left', 0, w / 2), ('right', w / 2, w)):
            # A block that crosses the page centre (the title, a full-width figure) fills both columns.
            col = sorted((b for b in body if lo <= (b[0] + b[2]) / 2 < hi or b[0] < w / 2 < b[2]),
                         key=lambda b: b[1])
            spans = [(top, top)] + [(b[1], b[3]) for b in col] + [(bot, bot)]
            if len(col) == 0:
                continue
            gap, at, end = 0.0, 0.0, spans[0][1]
            for y0, y1 in spans[1:]:
                if y0 - end > gap:
                    gap, at = y0 - end, end
                end = max(end, y1)
            share = gap / (bot - top)
            if share > a.max_gap and not (last and name == 'right'):
                bad += 1
                print(f'page {n} {name} column: empty {share:.0%} of the text height from y={at:.0f}')
        if last:
            break
    print('ok' if not bad else f'{bad} columns with wasted space')
    return 1 if bad else 0


if __name__ == '__main__':
    sys.exit(main())
