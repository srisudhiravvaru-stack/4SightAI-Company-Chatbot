from __future__ import annotations

"""Short-lived page-window worker for the v2.4.2 quality engine."""

import argparse
import json
import os
import sys
import traceback
from dataclasses import asdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from quality_engine import EngineConfig, analyze_document  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--pdf", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--page-start", type=int, required=True)
    parser.add_argument("--page-end", type=int, required=True)
    parser.add_argument("--config", required=True)
    parser.add_argument("--source-document-id", required=True)
    parser.add_argument("--source-filename", required=True)
    parser.add_argument("--source-sha256", required=True)
    parser.add_argument("--progress-file", required=True)
    args = parser.parse_args()
    try:
        config = EngineConfig(**json.loads(args.config))
        progress_path = Path(args.progress_file)
        progress_path.parent.mkdir(parents=True, exist_ok=True)
        def progress(state: dict) -> None:
            with progress_path.open("a", encoding="utf-8") as stream:
                stream.write(json.dumps(state, ensure_ascii=False) + "\n")
                stream.flush()
        report = analyze_document(
            Path(args.pdf), config, progress,
            page_start=args.page_start, page_end=args.page_end,
            source_document_id=args.source_document_id,
            source_filename=args.source_filename,
            source_sha256=args.source_sha256,
        )
        output = Path(args.output)
        output.parent.mkdir(parents=True, exist_ok=True)
        temp = output.with_suffix(output.suffix + ".tmp")
        temp.write_text(json.dumps(report, ensure_ascii=False), encoding="utf-8")
        temp.replace(output)
        print(json.dumps({"type": "complete", "page_start": args.page_start,
                          "page_end": args.page_end, "output": str(output)}, ensure_ascii=False), flush=True)
        return 0
    except Exception as exc:
        print(json.dumps({"type": "error", "error_type": type(exc).__name__,
                          "error": str(exc), "traceback": traceback.format_exc()}, ensure_ascii=False), flush=True)
        return 1


if __name__ == "__main__":
    # The worker is disposable. PyMuPDF/OpenCV/Tesseract native libraries can
    # retain non-daemon shutdown hooks after the report is safely persisted.
    # Flush all output, then exit with the real worker result without running
    # third-party interpreter atexit hooks.
    exit_code = int(main())
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(exit_code)
