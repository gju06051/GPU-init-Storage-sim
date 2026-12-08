#!/usr/bin/env python3
"""Extract calibration coordinates from the pinned BaM v3 PDF (requires PyMuPDF).

These are figure-derived estimates, not reconstructed raw experimental logs.
Run with --pdf /path/to/2203.04910v3.pdf; --check verifies tracked outputs.
"""
import argparse
import csv
import hashlib
import io
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / 'docs/data/bam_paper_calibration_20261005'
PDF_SHA256 = '1a7b12045b44869b2aa2b38cad32b29a3102925a9c46b3b006864e9c9b7ed63e'
PDF_URL = 'https://arxiv.org/pdf/2203.04910v3'
FIELDS = ['figure', 'page', 'series', 'metric', 'unit', 'ssd_count', 'request_bytes',
          'requests', 'threads', 'cache_gb_paper', 'queue_pairs', 'value',
          'reporting_step', 'evidence', 'pdf_drawing', 'pdf_x', 'pdf_y']


def extract(pdf):
    if hashlib.sha256(pdf.read_bytes()).hexdigest() != PDF_SHA256:
        raise ValueError('Unexpected PDF hash: review axes/series before extracting another version')
    import pymupdf
    doc = pymupdf.open(pdf)
    rows, axes = [], []

    def axis(fig, page, bounds, low, high, metric, unit, step):
        a = dict(figure=fig, page=page, bounds_pdf=list(bounds), min=low, max=high,
                 metric=metric, unit=unit, reporting_step=step)
        axes.append(a)
        return a

    def emit(a, series, drawing, x, y, **conditions):
        top, bottom = a['bounds_pdf'][1], a['bounds_pdf'][3]
        v = a['min'] + (bottom-y)/(bottom-top)*(a['max']-a['min'])
        step = a['reporting_step']
        rows.append(dict(figure=a['figure'], page=a['page'], series=series,
                         metric=a['metric'], unit=a['unit'], value=round(round(v/step)*step, 4),
                         reporting_step=step, evidence='fig', pdf_drawing=drawing,
                         pdf_x=round(x, 5), pdf_y=round(y, 5), **conditions))

    def line(a, series, index, conditions):
        d = doc[a['page']-1].get_drawings()[index]
        items = d['items']
        assert len(items) == len(conditions)-1 and all(i[0] == 'l' for i in items)
        points = [items[0][1]] + [i[2] for i in items]
        assert all(points[i].x < points[i+1].x for i in range(len(points)-1))
        for p, c in zip(points, conditions):
            emit(a, series, index, p.x, p.y, **c)

    # Page 8: 16 request counts per series, 10 SSD counts, read and write.
    for operation, border, indexes, high, step in (
        ('read', 59, [61,93,126,159,192,225,258,291,324,357], 50, .1),
        ('write', 422, [424,455,486,519,550,581,612,644,676,709], 12, .02),
    ):
        a = axis(4, 8, doc[7].get_drawings()[border]['rect'], 0, high,
                 f'random_{operation}_throughput', 'MIOPS', step)
        for n, index in enumerate(indexes, 1):
            line(a, f'BaM_{operation}_{n}SSD', index,
                 [dict(ssd_count=n, request_bytes=512, requests=2**k, threads=2**k)
                  for k in range(10,26)])

    # Page 9: Figure 5 PCIe utilization, seven size points.
    a = axis(5, 9, doc[8].get_drawings()[3]['rect'], 0, 120,
             'peak_pcie_bandwidth_fraction', 'percent', 1)
    for series, index in [('GDS',5), ('BaM',20)]:
        line(a, series, index, [dict(ssd_count=4, request_bytes=2**k) for k in range(12,19)])

    # Figure 6 has TWO y scales: blue hot bars use 0..500; orange cold 0..25.
    bounds = doc[8].get_drawings()[43]['rect']
    for hot, indexes in [(True,range(45,57)), (False,range(57,69))]:
        a = axis(6, 9, bounds, 0, 500 if hot else 25,
                 'hot_effective_bandwidth' if hot else 'cold_effective_bandwidth',
                 'GBps_paper', 1 if hot else .1)
        bars = sorted([(i,doc[8].get_drawings()[i]['rect']) for i in indexes], key=lambda x:x[1].x0)
        assert len(bars) == 12
        for j,(index,r) in enumerate(bars):
            impl = 'BaM' if j%2 else 'ActivePointers'
            emit(a, impl, index, (r.x0+r.x1)/2, r.y0,
                 ssd_count=4 if impl=='BaM' else '', request_bytes=[512,4096,8192][j//4],
                 threads=65536 if j%4<2 else 1048576, cache_gb_paper=8)

    # Page 11: Figure 10 cache sensitivity: bars and hit-rate lines use separate axes.
    bounds = doc[10].get_drawings()[3]['rect']
    a = axis(10, 11, bounds, 0, 1.2, 'slowdown_vs_8GB', 'ratio', .01)
    sizes = [1,2,4,8,16,32,64]
    for series,index in [('BFS',4),('CC',6)]:
        items = doc[10].get_drawings()[index]['items']
        assert len(items)==7 and all(i[0]=='re' for i in items)
        for item,size in zip(items,sizes):
            r=item[1]
            emit(a,series,index,(r.x0+r.x1)/2,r.y0,cache_gb_paper=size,ssd_count=4,request_bytes=4096)
    a = axis(10, 11, bounds, 0, 100, 'cache_hit_rate', 'percent', 1)
    for series,index in [('BFS',9),('CC',24)]:
        line(a,series,index,[dict(cache_gb_paper=s,ssd_count=4,request_bytes=4096) for s in sizes])

    a = axis(11, 11, doc[10].get_drawings()[53]['rect'], .5, 2,
             'slowdown_vs_128QP', 'ratio', .01)
    for series,index in [('BFS',55),('CC',70)]:
        line(a,series,index,[dict(queue_pairs=q,ssd_count=4,request_bytes=4096,cache_gb_paper=8)
                             for q in [128,96,80,64,48,40,32]])

    assert len(rows)==400
    for row in rows:
        assert row['value'] >= 0
    metadata = dict(source_url=PDF_URL, pdf_sha256=PDF_SHA256, source_version='arXiv v3, 2023-02-06',
                    evidence='fig', coordinate_system='PDF points, top-left origin', axes=axes,
                    row_count=len(rows),
                    method='Polyline vertices and bar tops mapped through visually verified linear axes. '
                           'Series assignments were checked against legends. Values rounded to reporting_step.',
                    limitations=['Vector coordinates do not recover raw measurements or run variance.',
                                 'reporting_step is not a confidence interval.',
                                 'Figure 6 hot and cold bars use different scales.',
                                 'Paper GB/KB labels retained; binary/decimal conventions are not silently inferred.',
                                 'Figure 4 includes 9/10 SSDs for research; the README remains limited to 8.'])
    return rows,metadata


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--pdf',type=Path,required=True)
    ap.add_argument('--check',action='store_true')
    args=ap.parse_args()
    rows,metadata=extract(args.pdf)
    buf=io.StringIO(newline='')
    writer=csv.DictWriter(buf,fieldnames=FIELDS,lineterminator='\n')
    writer.writeheader();writer.writerows(rows)
    outputs={'figure_points.csv':buf.getvalue(),'digitization.json':json.dumps(metadata,indent=2)+'\n'}
    if not args.check:
        OUT.mkdir(parents=True,exist_ok=True)
    for name,content in outputs.items():
        p=OUT/name
        if args.check:
            if not p.exists() or p.read_text()!=content:
                ap.exit(1,f'Stale extraction: {p}\n')
        else:
            p.write_text(content)
    print(f'PASS: {len(rows)} figure-derived points; {"verified" if args.check else "written"}')


if __name__=='__main__':
    main()
