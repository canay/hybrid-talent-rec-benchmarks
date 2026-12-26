# -*- coding: utf-8 -*-
"""Takes the columns that stated.py reads out of the public file of the National Longitudinal Survey of Youth 1979.

python nlsy_columns.py

Reads   NLSY_DATA/nlsy79_all_1979-2022.zip (https://www.nlsinfo.org/accessing-data-cohorts, NLSY79, all variables, 1979 to 2022)
Writes  names.txt (reference number, year, title and question of every column), small.csv (these columns) and household.csv (case and household of 1979) beside it
The records of the survey stay in this folder, and stated.py writes totals only.
Environment: NLSY_DATA (default data/nlsy79), NLSY_LINES (number of records, for a trial only).
"""
import io
import os
import re
import zipfile
from itertools import chain, islice
from pathlib import Path

DATA = Path(os.environ.get("NLSY_DATA", str(Path(__file__).resolve().parents[1] / "data/nlsy79")))
OUT = Path(os.environ.get("NLSY_OUT", str(DATA)))
NAME = "nlsy79_all_1979-2022"
ALWAYS = ("R0000100 R0214700 R0214800 R0000300 R0000500 R0170000 R0170100 R0170200 R0170300 R0170400 R0170500 R0170600 R0170700 R0170800 R0171900 R0172000 R0172100 "
          "R0808200 R0808300 R0808400 R0808500 R0808600 R0808700 R0808800 R0808900 R0809000").split()


def variables(z):
    """Reference number, year, title and question of every variable of the codebook."""
    var = {}
    with z.open(NAME + ".sdf") as f:
        for line in io.TextIOWrapper(f, encoding="latin-1"):
            m = re.match(r"([A-Z]\d{5}\.\d\d)\s+(\S+)\s+(.*?)\s{2,}(\S+)\s*$", line)
            if m:
                var[m[1].replace(".", "")] = (m[2], m[3].strip(), m[4])
    return var


if __name__ == "__main__":
    lines = int(os.environ.get("NLSY_LINES", "0")) or None
    OUT.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(DATA / (NAME + ".zip")) as z:
        var = variables(z)
        want = ALWAYS + [k for k, (_, _, q) in var.items() if re.match(r"EMPLOYERS_ALL_(OCC\w*|STARTWEEK|STOPWEEK)_(19|20)\d\d\.\d\d$", q)]
        with z.open(NAME + ".csv") as f, open(OUT / "small.csv", "wb") as small, open(OUT / "household.csv", "wb") as house:
            head = f.readline()
            names = head.decode("latin-1").strip().replace('"', "").split(",")
            at = {n: i for i, n in enumerate(names)}
            cols, home = sorted(at[w] for w in want if w in at), sorted((at["R0000100"], at["R0000149"]))
            for line in chain([head], islice(f, lines)):
                x = line.rstrip(b"\r\n").split(b",")
                small.write(b",".join([x[c] for c in cols]) + b"\n")
                house.write(b",".join([x[c] for c in home]) + b"\n")
    (OUT / "names.txt").write_text("\n".join(names[c] + "\t" + "\t".join(var.get(names[c], ("", "", ""))) for c in cols), encoding="utf-8", newline="\n")
    print("columns", len(cols), "of", len(names))
