from __future__ import annotations

import re
import sys
from pathlib import Path


def main() -> int:
    if len(sys.argv) != 2:
        print("Usage: install_quality_v242.py <scientific-pdf-service>", file=sys.stderr)
        return 2
    service = Path(sys.argv[1]).resolve()
    main_py = service / "app" / "main.py"
    requirements = service / "requirements.txt"
    if not main_py.is_file() or not requirements.is_file():
        raise SystemExit("Unexpected PDF service structure: app/main.py or requirements.txt is missing.")
    source = main_py.read_text(encoding="utf-8-sig")
    marker = "# FOUR_SIGHT_QUALITY_V242_BEGIN"
    if marker in source:
        raise SystemExit("Quality v2.4.2 route hook is already present; refusing a duplicate installation.")
    if not re.search(r"(?m)^\s*app\s*=\s*FastAPI\s*\(", source):
        raise SystemExit("Unexpected app structure: no FastAPI app = FastAPI(...) declaration was found.")
    for required_name in ("UPLOAD_DIR", "RESULT_DIR"):
        if not re.search(rf"\b{required_name}\b", source):
            raise SystemExit(f"Unexpected app structure: {required_name} is not referenced in app/main.py.")
    hook = (
        "\n\n# FOUR_SIGHT_QUALITY_V242_BEGIN\n"
        "from .quality_api import install_quality_routes as _install_quality_routes_v242\n"
        "_install_quality_routes_v242(app, UPLOAD_DIR, RESULT_DIR)\n"
        "# FOUR_SIGHT_QUALITY_V242_END\n"
    )
    main_py.write_text(source.rstrip() + hook, encoding="utf-8")

    req = requirements.read_text(encoding="utf-8-sig")
    additions = []
    if not re.search(r"(?im)^numpy(?:[<=>~!].*)?$", req):
        additions.append("numpy>=1.26,<3")
    if not re.search(r"(?im)^(?:opencv-python-headless|opencv-python)(?:[<=>~!].*)?$", req):
        additions.append("opencv-python-headless>=4.10,<5")
    if not re.search(r"(?im)^pillow(?:[<=>~!].*)?$", req):
        additions.append("Pillow>=10,<13")
    if not re.search(r"(?im)^pytesseract(?:[<=>~!].*)?$", req):
        additions.append("pytesseract>=0.3.13,<1")
    if additions:
        requirements.write_text(req.rstrip() + "\n\n# 4SightAI v2.4.2 quality engine\n" + "\n".join(additions) + "\n", encoding="utf-8")
    print("Installed additive v2.4.2 quality routes and dependency declarations.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
