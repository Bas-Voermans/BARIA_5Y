"""Export HistoIndex grades for the BARIA five-year Bas handoff.

Run from any directory with the project's existing Python interpreter. The
source CSV and Bas export ZIP are read without modifying either input.
"""

import csv
import zipfile
from pathlib import Path


ROOT = Path(__file__).resolve().parent.parent
FIVE_YEAR = ROOT / "five-year-validation"
SOURCE = ROOT / "manuscript/histoindex scoring results/newscores_histoindex.csv"
BASELINE_ZIP = FIVE_YEAR / "export_sets.zip"
DESTINATION = FIVE_YEAR / "bas_handoff_20261009_nosteat/metadata"


def patient_id(value):
    value = str(value).strip()
    if not value or value.upper() == "NA":
        raise ValueError("Missing patient identifier")
    if value.endswith(".0") and value[:-2].isdigit():
        value = value[:-2]
    return value


def grade(value):
    value = str(value).strip()
    if value == "" or value.upper() == "NA":
        return ""
    numeric = float(value)
    if not numeric.is_integer():
        raise ValueError(f"Non-integer pathology grade: {value}")
    return str(int(numeric))


def write_tsv(path, columns, rows):
    with path.open("w", newline="", encoding="utf-8") as output:
        writer = csv.DictWriter(output, fieldnames=columns, delimiter="\t")
        writer.writeheader()
        writer.writerows(rows)


def main():
    with SOURCE.open(newline="", encoding="utf-8-sig") as source:
        digital_source = list(csv.DictReader(source))
    digital = {}
    for row in digital_source:
        key = patient_id(row["Subject_ID"])
        if key in digital:
            raise ValueError(f"Duplicate HistoIndex Subject_ID: {key}")
        digital[key] = {
            "Subject_ID": key,
            "histoindex_steatosis_grade": grade(row["steatosis_new"]),
            "histoindex_ballooning_grade": grade(row["ballooning_new"]),
            "histoindex_fibrosis_stage": grade(row["fibrosis_new"]),
            "histoindex_MASLD_class": row["MASLD_new"].strip(),
        }

    with zipfile.ZipFile(BASELINE_ZIP) as archive:
        matches = [name for name in archive.namelist() if name.endswith("df_baseline.csv")]
        if len(matches) != 1:
            raise ValueError(f"Expected one df_baseline.csv in ZIP, found {matches}")
        with archive.open(matches[0]) as source:
            baseline = list(csv.DictReader(line.decode("utf-8-sig") for line in source))

    joined = []
    seen = set()
    for row in baseline:
        key = patient_id(row[""])
        if key in seen:
            raise ValueError(f"Duplicate Bas baseline patient ID: {key}")
        seen.add(key)
        fields = digital.get(key, {
            "Subject_ID": key,
            "histoindex_steatosis_grade": "",
            "histoindex_ballooning_grade": "",
            "histoindex_fibrosis_stage": "",
            "histoindex_MASLD_class": "",
        }).copy()
        fields["histoindex_available"] = "yes" if key in digital else "no"
        joined.append(fields)

    assert len(digital) == 288, len(digital)
    assert len(joined) == 188, len(joined)
    assert sum(r["histoindex_available"] == "yes" for r in joined) == 153

    DESTINATION.mkdir(parents=True, exist_ok=True)
    digital_columns = [
        "Subject_ID", "histoindex_steatosis_grade", "histoindex_ballooning_grade",
        "histoindex_fibrosis_stage", "histoindex_MASLD_class",
    ]
    write_tsv(DESTINATION / "histoindex_digital_288.tsv", digital_columns, digital.values())
    write_tsv(
        DESTINATION / "histoindex_bas_188.tsv",
        digital_columns + ["histoindex_available"],
        joined,
    )
    print("Exported 288 HistoIndex records and 188 linked Bas records")


if __name__ == "__main__":
    main()
