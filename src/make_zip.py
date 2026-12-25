"""Pack the whole project: ../NLBSE24_Proje_<student no>.zip

The dataset CSVs (licence: not redistributed), caches and old drafts are left out.
"""
import zipfile

from data import ROOT

_no = ROOT / "student_no.txt"
OUT = ROOT.parent / f"NLBSE24_Proje_{_no.read_text().strip() if _no.exists() else 'XXXXXXXXXX'}.zip"
SKIP_DIRS = {".git", ".cache", "__pycache__", ".venv", "archive"}
SKIP_FILES = {".DS_Store", "proposal.html", "run_all.log"}


def wanted(path):
    rel = path.relative_to(ROOT)
    if SKIP_DIRS & set(rel.parts) or path.name in SKIP_FILES:
        return False
    return not (rel.parts[0] == "data" and path.suffix == ".csv")


def main():
    files = sorted(p for p in ROOT.rglob("*") if p.is_file() and wanted(p))
    with zipfile.ZipFile(OUT, "w", zipfile.ZIP_DEFLATED) as z:
        for p in files:
            z.write(p, f"{ROOT.name}/{p.relative_to(ROOT)}")
    print(f"written {OUT} ({len(files)} files, {OUT.stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
