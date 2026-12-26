# Data card, karrierewege_ict_benchmark_v1

- Source: Karrierewege, https://huggingface.co/datasets/ElenaSenger/Karrierewege, the parquet conversion of the training, validation and test files
- Downloaded: 2026-03-31
- Revision of the source: e69e98a0f00f75a7ea1a1fb09936ae46105f6c8d of 2024-11-25, the newest one on the day of the download
- Script: `src/prepare_karrierewege_benchmark.py`, run with its default values
- Filtering: records of 58 occupations in information technology were kept (26,757 records of 15,437 careers). Careers with at least 3 records and occupations with at least 25 careers remain. Repeated occupations in a row were kept.
- Size: 2,617 careers, 35 occupations, 10,492 records, 3 to 23 records in a career
- Split: the last record of a career is the test target and the one before it the validation target (`canonical_split.csv`), repeated splits follow `repeated_split_config.json`
- Fields: number of the career in the source, place of the record, occupation and its family. Titles, descriptions and skill counts of `items.csv` come from ESCO. This service uses the ESCO classification of the European Commission.

## License and attribution

The files are derived from Karrierewege (E. Senger, Y. Campbell, R. van der Goot and B. Plank, KARRIEREWEGE: A Large Scale Career Path Prediction Dataset, COLING 2025 Industry Track, https://aclanthology.org/2025.coling-industry.46/). The MIT License of this repository does not cover them. They will be removed at the request of the rights holders.

## Files

| File | Bytes | SHA-256 |
|---|---|---|
| `canonical_split.csv` | 142,039 | `2f91a70d913754d1d81f0e7c4b18634e408bd685b734c3e65511f198e04e5e60` |
| `interactions.csv` | 722,660 | `ece51c26924cac5e2236b224c3f9f4f932dae1a0f5cf52774bec7de26ac8b99f` |
| `items.csv` | 87,561 | `f183d4215913442b6340da06327b3255b3327885d05a061eea621c188a531dfc` |
| `metadata.json` | 2,221 | `ba797e47dc83616debc23918d233a2baba79152fad056fd21e1a87fd73ca4dd8` |
| `occupation_allowlist.csv` | 2,760 | `d94a513e0c441ad0257de755cbac390f966ba2003bc923524ac39696aef779e6` |
| `repeated_split_config.json` | 236 | `9e08cecc038a34003f27563bb5b9638d55b1b3544e20510cdbd1bd68dae117d6` |
| `results_repeated.json` | 65,780 | `74d5815690537bb1220545fb1bd22107086081db4d8f203ddf6e3f3b2016c313` |
