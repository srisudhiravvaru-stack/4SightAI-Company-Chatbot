from __future__ import annotations
import argparse, csv, json, os, sys, time
from pathlib import Path
from datetime import datetime, timezone

from app.config import UPLOAD_DIR, RESULT_DIR
from app.extract import extract_tables, extract_figures, extract_equations

DEFAULT_IDS = [
    ("19720026079.pdf", "87983a2fe2fd9e900494438023e8fabf6dcc3c1ce36874efb48a01dfaed969ac"),
    ("19740023268.pdf", "aa6825c8fd92d89707818b6b85f6d7512e81e6bc7145b137b9b7f7f0507a066a"),
    ("19940018573.pdf", "d894be521139ffb479f0167260b35a606326f5167c9d8052ecf8722c0caa2967"),
    ("20040085915.pdf", "0d16c7cf41a45a63eae823bd135a7771d621ac53809b4ac11ae20ab6303a061a"),
    ("20150016318.pdf", "6cff3dc25110d17c071766655ea45a5e0dd327786cc2b359e3327f4ccf18df13a"),
    ("20160008013.pdf", "1faa7f9bf126b1feafe65460bf770af4ad5614a87efe6c1478668010bc6b63eb"),
    ("20170000439.pdf", "6fc9b381225fa7f013fbc498575d07331fa404c9926c9d6c18a9c179b56a8705"),
]

def atomic_json(path: Path, payload):
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.replace(path)

def main():
    parser = argparse.ArgumentParser(description="Resumable 4SightAI scientific PDF asset extraction")
    parser.add_argument("--output-dir", default=str(RESULT_DIR / "asset-extractions"))
    parser.add_argument("--force", action="store_true", help="Recompute existing result files")
    parser.add_argument("--ids", nargs="*", help="Optional document SHA256 IDs; defaults to the seven registered NASA PDFs")
    args = parser.parse_args()
    out_root = Path(args.output_dir).resolve()
    out_root.mkdir(parents=True, exist_ok=True)
    selected = [x for x in DEFAULT_IDS if not args.ids or x[1] in args.ids]
    summary = []
    for filename, doc_id in selected:
        pdf = UPLOAD_DIR / f"{doc_id}.pdf"
        if not pdf.exists():
            print(f"SKIP {filename}: registered PDF not found at {pdf}", flush=True)
            summary.append({"document": filename, "document_id": doc_id, "status": "missing_pdf"})
            continue
        doc_dir = out_root / doc_id
        doc_dir.mkdir(parents=True, exist_ok=True)
        record = {"document": filename, "document_id": doc_id, "status": "running"}
        print(f"\n=== {filename} ===", flush=True)
        for kind, fn in (("tables", extract_tables), ("figures", extract_figures), ("equations", extract_equations)):
            target = doc_dir / f"{kind}.json"
            if target.exists() and not args.force:
                data = json.loads(target.read_text(encoding="utf-8"))
                print(f"RESUME {kind}: existing {len(data)} candidates", flush=True)
            else:
                started = time.time()
                print(f"Extracting {kind}...", flush=True)
                data = fn(pdf, doc_id)
                atomic_json(target, data)
                print(f"Saved {len(data)} {kind} in {time.time()-started:.1f}s", flush=True)
            record[kind] = len(data)
            record[f"{kind}_file"] = str(target)
        record["status"] = "completed"
        record["completed_utc"] = datetime.now(timezone.utc).isoformat()
        atomic_json(doc_dir / "manifest.json", record)
        summary.append(record)
    summary_path = out_root / "extraction-summary.json"
    atomic_json(summary_path, summary)
    csv_path = out_root / "extraction-summary.csv"
    fields = ["document", "document_id", "tables", "figures", "equations", "status"]
    with csv_path.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        writer.writeheader(); writer.writerows(summary)
    print(f"\nSummary: {summary_path}\nCSV: {csv_path}", flush=True)
    if any(x.get("status") != "completed" for x in summary):
        return 2
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
