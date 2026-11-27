from __future__ import annotations
import argparse, json, sys, time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from quality_engine import EngineConfig, run_collection


def main():
    p=argparse.ArgumentParser(description='4SightAI v2.4.2 shadow extraction quality audit')
    p.add_argument('--pdf-dir',required=True)
    p.add_argument('--output-dir',required=True)
    p.add_argument('--ocr',choices=['auto','on','off'],default='auto')
    p.add_argument('--tesseract',default=None,help='Optional full path to the Tesseract executable')
    p.add_argument('--dpi',type=int,default=180)
    p.add_argument('--window-pages',type=int,default=20,help='Pages per isolated worker; smaller windows cap native memory use.')
    args=p.parse_args()
    pdf_dir=Path(args.pdf_dir).resolve(); out=Path(args.output_dir).resolve()
    pdfs=sorted(pdf_dir.glob('*.pdf'))
    if not pdfs:
        raise SystemExit(f'No PDF files found in {pdf_dir}')
    from quality_engine import _tesseract_available
    enabled=False
    ocr_probe=None
    if args.ocr != 'off':
        enabled, ocr_probe = _tesseract_available(args.tesseract)
        if args.ocr == 'on' and not enabled:
            raise SystemExit(f'OCR was explicitly requested but Tesseract is unavailable: {ocr_probe}')
    cfg=EngineConfig(render_dpi=args.dpi,ocr_dpi=max(250,args.dpi),ocr_enabled=enabled,tesseract_cmd=args.tesseract)
    print(f'4SightAI v2.4.2 extraction-quality audit: {len(pdfs)} PDFs | OCR={enabled} | Tesseract={ocr_probe} | output={out}',flush=True)
    last_doc=''
    def progress(s):
        nonlocal last_doc
        name=s.get('current_document') or s.get('document') or ''
        if name and name!=last_doc:
            last_doc=name
            print(f'\n[{s.get("completed_documents",0)+1}/{len(pdfs)}] {name}',flush=True)
        if s.get('stage')=='page_analysis':
            pct=s.get('percent',0)
            print(f'  page {s.get("completed")}/{s.get("total")} ({pct:.0f}%)',end='\r',flush=True)
    result=run_collection(pdfs,out,cfg,progress,chunk_pages=args.window_pages)
    print('\nCompleted:',result['status'])
    print('Documents:',len(result['documents']),'Pages:',result['total_pages'])
    print('Candidates:',result['total_candidates'])
    print('Targeted review queue:',result['manual_review_queue'])
    print('Elapsed:',result['elapsed_seconds'],'seconds')
    print('Failed pages:',result['failed_page_count'])
    print('Summary:',out/'collection-quality-summary.json')
    return 2 if result['failed_page_count'] else 0

if __name__=='__main__': raise SystemExit(main())
