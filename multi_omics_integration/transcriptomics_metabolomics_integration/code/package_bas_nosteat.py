"""Build the BARIA five-year handoff with no-steatosis results."""

import hashlib
import shutil
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile


PROJECT = Path(__file__).resolve().parent
PACKAGE = PROJECT / "bas_handoff_20261009_nosteat"
ARCHIVE = PROJECT / "bas_handoff_20261009_nosteat.zip"
RESULTS = PROJECT / "analysis/20261009_no_steat/results"
FIGURES = PROJECT / "analysis/20261009_no_steat/figures"
ORIGINAL = PROJECT / "bas_handoff_20261009"


def copy_file(source, destination):
    if not source.is_file():
        raise FileNotFoundError(source)
    if destination.exists():
        raise FileExistsError(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(source, destination)


def package_files():
    return sorted(
        path for path in PACKAGE.rglob("*") if path.is_file()
        and not any(part.startswith(".") for part in path.relative_to(PACKAGE).parts)
    )


def main():
    if ARCHIVE.exists():
        raise FileExistsError(ARCHIVE)
    if len(list(RESULTS.glob("*.tsv"))) != 14:
        raise ValueError("Expected 14 no-steatosis result tables")
    for source in sorted(RESULTS.glob("*.tsv")):
        copy_file(source, PACKAGE / "tables" / source.name)
    extra_tables = (
        "20261009_modules/bulk_module_genes.tsv",
        "20261009_modules/bulk_module_atlas_representation.tsv",
        "20261009_coexpr_twl/bulk_coexpression.tsv",
        "20261009_coexpr_twl/atlas_gene_twl.tsv",
        "20261009_cell_states/hsc_q_vs_a.tsv",
    )
    for name in extra_tables:
        source = ORIGINAL / "tables" / name
        copy_file(source, PACKAGE / "tables" / source.name)
    for source in sorted((ORIGINAL / "figures").glob("F[1-5]_*.png")):
        copy_file(source, PACKAGE / "figures" / source.name)
    for source in sorted((ORIGINAL / "figures").glob("F[1-5]_*.pdf")):
        copy_file(source, PACKAGE / "figures" / source.name)
    for extension in ("png", "pdf"):
        source = FIGURES / f"F6_metabolite_program_correlations.{extension}"
        copy_file(source, PACKAGE / "figures" / source.name)
    scripts = (
        "analyze_twl_links.py",
        "analyze_23_metabolite_cell_links.py",
        "analyze_modules_and_pathways.py",
        "analyze_coexpression_and_atlas_twl.py",
        "analyze_cell_states.py",
        "render_bas_handoff_figures.py",
        "rerun_no_steatosis.py",
        "render_f6_no_steatosis.py",
        "create_histoindex_handoff.py",
        "package_bas_nosteat.py",
    )
    for name in scripts:
        copy_file(PROJECT / name, PACKAGE / "code" / name)
    required = ("README.md", "RESULTS_FOR_BAS.txt", "METHODS_FOR_BAS.txt",
                "FIGURE_LEGENDS.txt", "metadata/README.md",
                "metadata/histoindex_digital_288.tsv",
                "metadata/histoindex_bas_188.tsv")
    for name in required:
        if not (PACKAGE / name).is_file():
            raise FileNotFoundError(PACKAGE / name)
    if len(list((PACKAGE / "figures").glob("F*.png"))) != 6 or \
            len(list((PACKAGE / "figures").glob("F*.pdf"))) != 6:
        raise ValueError("Expected six paired PNG/PDF figures")
    files = package_files()
    if any(len(str(path)) > 340 for path in files):
        raise ValueError("OneDrive path-length limit exceeded")
    checksums = [
        f"{hashlib.sha256(path.read_bytes()).hexdigest()}  {path.relative_to(PACKAGE).as_posix()}"
        for path in files
    ]
    (PACKAGE / "SHA256SUMS.txt").write_text("\n".join(checksums) + "\n", encoding="utf-8")
    with ZipFile(ARCHIVE, "x", compression=ZIP_DEFLATED, compresslevel=6) as zip_file:
        for path in package_files():
            zip_file.write(path, arcname=f"{PACKAGE.name}/{path.relative_to(PACKAGE).as_posix()}")
    with ZipFile(ARCHIVE) as zip_file:
        if zip_file.testzip() is not None:
            raise ValueError("ZIP integrity check failed")
    print(f"Created {ARCHIVE}")


if __name__ == "__main__":
    main()
