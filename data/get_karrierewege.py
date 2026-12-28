# -*- coding: utf-8 -*-
"""Karrierewege, from the files of its source to the two forms that the study reads. KARRIEREWEGE.md beside this file tells which fields are taken and which careers stay.

python data/get_karrierewege.py download    fetches the twelve files of the source and checks each of them
python data/get_karrierewege.py careers     careers of all occupations, the form of the paper
python data/get_karrierewege.py subset      careers in information technology, the form of the earlier model
python data/get_karrierewege.py             the three steps in this order

Files that are there and right are not fetched again.
Environment: HCF_DATA (folder with the public files, default this folder).
"""
import ast
import hashlib
import json
import os
import re
import subprocess
import sys
import urllib.request
from collections import Counter
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
RAW = Path(os.environ.get("HCF_DATA", str(HERE))) / "karrierewege/raw"
SUBSET = ROOT / "earlier_form/data/prepared/karrierewege_ict_benchmark_v1"

# parquet conversion that Hugging Face made of revision e69e98a0f00f, named by its commit so that the address always gives the same files
SOURCE = "https://huggingface.co/datasets/ElenaSenger/Karrierewege/resolve/f6d4c429f8f2b77706e3b94cef8a6d060c6ef6ad/default"
PARTS = [("train", k) for k in range(9)] + [("validation", 0), ("test", 0), ("test", 1)]
# addresses that the earlier study used for the same files, they stay in its metadata
FIRST_ADDRESS = "https://huggingface.co/api/datasets/ElenaSenger/Karrierewege/parquet/default/{}/{}.parquet"

# fields of the source that the subset takes. The careers of the paper need the first three
FIELDS = ["_id", "experience_order", "preferredLabel_en", "description_en", "skills"]
MIN_RECORDS = 3  # records of a career
MIN_CAREERS = 25  # careers of an occupation

# the occupations in information technology and their families, chosen by hand from the English titles
OCCUPATION_FAMILY_MAP = {
    "application engineer": "software_engineering",
    "artificial intelligence engineer": "data_ai",
    "automation engineer": "hardware_automation",
    "blockchain developer": "software_engineering",
    "business intelligence manager": "data_ai",
    "chief ict security officer": "infrastructure_security",
    "cloud architect": "infrastructure_security",
    "cloud devops engineer": "infrastructure_security",
    "computer hardware engineer": "hardware_automation",
    "computer hardware engineering technician": "hardware_automation",
    "computer hardware test technician": "hardware_automation",
    "computer scientist": "data_ai",
    "cybersecurity risk manager": "infrastructure_security",
    "data analyst": "data_ai",
    "data centre operator": "infrastructure_security",
    "data engineer": "data_ai",
    "data scientist": "data_ai",
    "data warehouse designer": "data_ai",
    "database integrator": "infrastructure_security",
    "digital games designer": "digital_experience",
    "digital games developer": "digital_experience",
    "digital media designer": "digital_experience",
    "digital transformation manager": "tech_management",
    "e-learning developer": "digital_experience",
    "embedded systems software developer": "hardware_automation",
    "enterprise architect": "tech_management",
    "geographic information systems specialist": "data_ai",
    "green ict consultant": "tech_management",
    "ict account manager": "tech_management",
    "ict application configurator": "software_engineering",
    "ict application developer": "software_engineering",
    "ict business development manager": "tech_management",
    "ict capacity planner": "tech_management",
    "ict consultant": "tech_management",
    "ict help desk agent": "infrastructure_security",
    "ict help desk manager": "infrastructure_security",
    "ict information and knowledge manager": "tech_management",
    "ict network administrator": "infrastructure_security",
    "ict network technician": "infrastructure_security",
    "ict operations manager": "tech_management",
    "ict project manager": "tech_management",
    "ict quality assurance manager": "tech_management",
    "ict research manager": "tech_management",
    "ict system administrator": "infrastructure_security",
    "ict system analyst": "software_engineering",
    "ict system developer": "software_engineering",
    "ict system tester": "software_engineering",
    "ict technician": "infrastructure_security",
    "ict test analyst": "software_engineering",
    "ict trainer": "tech_management",
    "iot developer": "hardware_automation",
    "robotics engineer": "hardware_automation",
    "software architect": "software_engineering",
    "software developer": "software_engineering",
    "software tester": "software_engineering",
    "web content manager": "digital_experience",
    "web designer": "digital_experience",
    "web developer": "software_engineering",
}

DIGITAL_SKILL_KEYWORDS = ("software", "program", "coding", "developer", "web", "database", "data", "cloud", "devops", "security", "cyber", "network", "system", "ict", "digital", "ai", "machine learning", "analytics", "robot",
                          "automation", "embedded", "iot", "blockchain")
INNOVATION_KEYWORDS = ("ai", "artificial intelligence", "machine learning", "cloud", "devops", "cyber", "security", "robot", "automation", "embedded", "iot", "blockchain", "data")

# SHA-256 of the six files of the subset as the study used them, with line ends of one character
STUDY = {
    "canonical_split.csv": "68c77f92f780ef737da68765528a7e5b3c05d654c612b7c3e79dc2c75dcb4e68",
    "interactions.csv": "e884ec2f15ce3f155466d238a0fc3f0dee7fd42a45b8b5f4d82a833e9d640dfd",
    "items.csv": "2a3914b10201ed7cda968e845bec2ed5f0a4e3512bcf6babbef8cf952d53521c",
    "metadata.json": "535b10e5cb86266479647a896cbf204ec2e3299be631cb5c2237e08bceaef372",
    "occupation_allowlist.csv": "a39825dbdec5e4202db2490e6c69e0305d5894f61de1430f2c0ac8aaf33529a4",
    "repeated_split_config.json": "f6960d7e074681bc4b5477a1918619882b207406d45ad8d8a929fc5c74bd69b8",
}


def sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


# ---------------------------------------------------------------- the files of the source


def download():
    """Twelve files of about 540 MB. Their SHA-256 values are in src/inputs.json."""
    want = json.loads((ROOT / "src/inputs.json").read_text(encoding="utf-8"))
    RAW.mkdir(parents=True, exist_ok=True)
    for split, k in PARTS:
        name = f"{split}_{k:04d}.parquet"
        to, right = RAW / name, want[f"karrierewege/raw/{name}"]
        if to.exists() and sha(to) == right:
            print(name, "is there")
            continue
        part = to.with_suffix(".part")
        ask = urllib.request.Request(f"{SOURCE}/{split}/{k:04d}.parquet", headers={"User-Agent": "Mozilla/5.0 (compatible; research-data/1.0)"})
        with urllib.request.urlopen(ask, timeout=300) as a, open(part, "wb") as b:
            for block in iter(lambda: a.read(1 << 20), b""):
                b.write(block)
        if sha(part) != right:
            raise SystemExit(f"STOP, {name} is not the file of the study")
        os.replace(part, to)
        print(name, "fetched", flush=True)


# ---------------------------------------------------------------- careers of all occupations


def careers():
    """The selection of the paper is made by src/hcf_data.py, which also counts careers and records and stops when they differ from the study."""
    subprocess.run([sys.executable, str(ROOT / "src/hcf_data.py"), "karrierewege"], check=True)


# ---------------------------------------------------------------- careers in information technology


def slugify(text):
    return re.sub(r"[^a-z0-9]+", "_", text.lower()).strip("_")


def parse_skill_list(value):
    text = str(value or "").strip()
    try:
        parsed = ast.literal_eval(text)
        if isinstance(parsed, list):
            return [str(item).strip() for item in parsed if str(item).strip()]
    except (ValueError, SyntaxError):
        pass
    return [chunk.strip() for chunk in text.split("|") if chunk.strip()]


def digital_skill_density(skills):
    """Share of the skills with a digital word."""
    if not skills:
        return 0.0
    return sum(any(w in s.lower() for w in DIGITAL_SKILL_KEYWORDS) for s in skills) / len(skills)


def innovation_score(label, skills):
    """Words of new technology in title and skills, one from four words on."""
    text = " ".join([label] + skills).lower()
    return min(1.0, sum(1 for w in INNOVATION_KEYWORDS if w in text) / 4.0)


def role_level_score(label):
    """Level of a role by the words of its title."""
    lowered = label.lower()
    if any(w in lowered for w in ("chief", "head", "director")):
        return 1.0
    if any(w in lowered for w in ("manager", "architect", "lead")):
        return 0.8
    if any(w in lowered for w in ("consultant", "scientist")):
        return 0.6
    if any(w in lowered for w in ("engineer", "developer", "analyst", "administrator")):
        return 0.45
    if any(w in lowered for w in ("technician", "operator", "designer", "trainer")):
        return 0.3
    return 0.2


def selected_records():
    """Records of the chosen occupations from all twelve files, by career and place in the career."""
    frames = []
    for split, k in PARTS:
        d = pd.read_parquet(RAW / f"{split}_{k:04d}.parquet", columns=FIELDS)
        d["preferredLabel_en"] = d["preferredLabel_en"].astype(str).str.strip().str.lower()
        frames.append(d[d["preferredLabel_en"].isin(OCCUPATION_FAMILY_MAP)])
    d = pd.concat(frames, ignore_index=True).rename(columns={"_id": "user_id", "preferredLabel_en": "label"})
    d["user_id"] = d["user_id"].astype(str)
    return d.sort_values(["user_id", "experience_order"]).reset_index(drop=True)


def frequent(d):
    """Leaves out short careers and rare occupations in turn until both limits hold at once."""
    while True:
        n = len(d)
        d = d[d.groupby("user_id")["label"].transform("size") >= MIN_RECORDS]
        d = d[d.groupby("label")["user_id"].transform("nunique") >= MIN_CAREERS]
        if len(d) == n:
            break
    d = d.sort_values(["user_id", "experience_order"]).reset_index(drop=True)
    d["sequence_pos"] = d.groupby("user_id").cumcount()
    return d


def item_table(d):
    """One row for each occupation, its description and skills as the source gives them, and the scores of the earlier model."""
    rows, support, count = [], d.groupby("label")["user_id"].nunique(), d["label"].value_counts()
    for label in sorted(d["label"].unique()):
        g = d[d["label"] == label]
        text = g["description_en"].dropna().astype(str).str.strip().replace("", pd.NA).dropna().mode().iloc[0]
        skills = parse_skill_list(g["skills"].dropna().astype(str).iloc[0])
        rows.append({"item_id": slugify(label), "label": label, "family": OCCUPATION_FAMILY_MAP[label], "description_en": text, "skills_json": json.dumps(skills, ensure_ascii=True), "skill_count": len(skills),
                     "digital_skill_density": digital_skill_density(skills), "innovation_score": innovation_score(label, skills), "role_level_score": role_level_score(label), "interaction_count": int(count[label]), "user_support": int(support[label])})
    return pd.DataFrame(rows).sort_values(["family", "label"]).reset_index(drop=True)


def subset():
    raw = selected_records()
    d = frequent(raw)
    items = item_table(d)
    x = d[["user_id", "sequence_pos", "label"]].copy()
    x["item_id"], x["family"] = x["label"].map(dict(zip(items["label"], items["item_id"]))), x["label"].map(dict(zip(items["label"], items["family"])))
    x = x[["user_id", "sequence_pos", "item_id", "label", "family"]]
    # the last record of a career is the test target, the one before it the validation target
    split = []
    for user, g in x.groupby("user_id"):
        s = g["item_id"].tolist()
        split.append({"user_id": user, "train_length": len(s) - 2, "val_position": len(s) - 2, "test_position": len(s) - 1, "val_item_id": s[-2], "test_item_id": s[-1]})
    size = x.groupby("user_id").size()
    meta = {
        "dataset_name": "karrierewege_ict_benchmark_v1",
        "source_name": "KARRIEREWEGE",
        "source_parquet_urls": [FIRST_ADDRESS.format(s, k) for s, k in PARTS],
        "created_on": "2026-03-31",
        "task": "next_occupation_recommendation",
        "domain_scope": "skills-aware technology talent recommendation",
        "filtering": {"manual_ict_scan_size": len(OCCUPATION_FAMILY_MAP), "min_user_sequence_length": MIN_RECORDS, "min_item_user_support": MIN_CAREERS, "collapse_consecutive_duplicates": False},
        "stats": {
            "raw_manual_filter_interactions": len(raw),
            "raw_manual_filter_users": int(raw["user_id"].nunique()),
            "raw_manual_filter_items": int(raw["label"].nunique()),
            "filtered_interactions": len(x),
            "filtered_users": int(x["user_id"].nunique()),
            "filtered_items": int(x["item_id"].nunique()),
            "avg_sequence_length": float(size.mean()),
            "max_sequence_length": int(size.max()),
            "min_sequence_length": int(size.min()),
            "family_distribution": dict(Counter(items["family"])),
        },
    }
    repeated = {"mode": "chronological_random_cut", "seed_start": 100, "repeats": 10,
                "rule": "For each user, choose test_index uniformly from [2, len(sequence)-1]; validation is test_index-1 and train is the prefix before validation."}
    allow = pd.DataFrame([{"label": k, "family": v, "selected_for_scan": True} for k, v in sorted(OCCUPATION_FAMILY_MAP.items())])
    SUBSET.mkdir(parents=True, exist_ok=True)
    for name, table in (("items.csv", items), ("interactions.csv", x), ("canonical_split.csv", pd.DataFrame(split)), ("occupation_allowlist.csv", allow)):
        table.to_csv(SUBSET / name, index=False, lineterminator="\n")
    for name, note in (("repeated_split_config.json", repeated), ("metadata.json", meta)):
        (SUBSET / name).write_bytes(json.dumps(note, indent=2).encode("utf-8"))
    print(f"{len(raw)} records of {len(OCCUPATION_FAMILY_MAP)} occupations, after the limits {len(x)} records, {len(size)} careers, {len(items)} occupations")
    other = [n for n, h in STUDY.items() if sha(SUBSET / n) != h]
    if other:
        raise SystemExit(f"STOP, not the files of the study: {other}")
    print("the six files are those of the study,", SUBSET.relative_to(ROOT).as_posix())


if __name__ == "__main__":
    steps = {"download": download, "careers": careers, "subset": subset}
    for s in sys.argv[1:] or steps:
        steps[s]()
