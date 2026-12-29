"""Compare displayed cells with the paper, keeping every discrepancy visible."""
from hashlib import sha256
import csv
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "outputs"


def check_inputs():
    manifest = json.loads((ROOT / "reference/manifest.json").read_text())
    for path, item in manifest.items():
        if sha256((ROOT / path).read_bytes()).hexdigest() != item["sha256"]:
            raise ValueError(f"Changed input file {path}")
    print(f"Verified {len(manifest)} input files")


def check_cases():
    from PIL import Image

    hashes = json.loads((ROOT / "reference/case_pixels.json").read_text())
    for name, expected in hashes.items():
        with Image.open(OUT / "figures" / name) as img:
            if sha256(img.convert("RGB").tobytes()).hexdigest() != expected:
                raise ValueError(f"Rendered pixels differ for {name}")
    print("All five case grids match the archived PNGs")


def main():
    check_inputs()
    reference = json.loads((ROOT / "reference/paper_values.json").read_text())
    differences = []
    total = 0
    for name, expected in reference.items():
        folder = "tables" if name.startswith("table") else "statistics"
        with (OUT / folder / (name + ".csv")).open(newline="") as f:
            header, *rows = csv.reader(f)
        offset = 2 if name == "table_05" else 1
        count = 0
        for row, values in zip(rows, expected, strict=True):
            for col, actual, paper in zip(header[offset:], row[offset:], values, strict=True):
                total += 1
                v = round(float(actual), 1 if name == "figure_11" and col == "Length" else 2)
                if v != paper:
                    count += 1
                    differences.append(
                        [name, " / ".join(row[:offset]), col, paper, v, round(v - paper, 2)]
                    )
        print(f"{name}   {count} differences")
    with (OUT / "differences.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["Result", "Row", "Column", "Paper", "Computed", "Delta"])
        writer.writerows(differences)
    print(f"{total-len(differences)}/{total} exact matches. See outputs/differences.csv")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--cases", action="store_true", help="Also compare five locally rendered PNGs"
    )
    args = parser.parse_args()
    main()
    if args.cases:
        check_cases()
