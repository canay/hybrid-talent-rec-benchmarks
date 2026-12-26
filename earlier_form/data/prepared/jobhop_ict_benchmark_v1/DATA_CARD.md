# Data card, jobhop_ict_benchmark_v1

- Source: JobHop, https://huggingface.co/datasets/aida-ugent/JobHop, JobHop_train.csv, JobHop_val.csv and JobHop_test.csv
- Downloaded: 2026-03-31
- Revision of the source: f3f7adcc039e0bc30d09f0381657f4df604eca51 of 2025-08-22, the newest one on the day of the download
- Script: `src/prepare_jobhop_benchmark.py`, run with its default values
- Filtering: records of 76 occupations in information technology were kept (30,000 records of 18,111 careers). Careers with at least 3 records and occupations with at least 25 careers remain. Repeated occupations in a row were kept.
- Size: 2,778 careers, 47 occupations, 10,826 records, 3 to 11 records in a career
- Split: the last record of a career is the test target and the one before it the validation target (`canonical_split.csv`), repeated splits follow `repeated_split_config.json`
- Fields: number of the career in the source, place of the record, occupation and its family. Titles, descriptions and skill counts of `items.csv` come from ESCO. This service uses the ESCO classification of the European Commission.

## License and attribution

The source is published under CC BY 4.0 (https://creativecommons.org/licenses/by/4.0/) by the Artificial Intelligence & Data Analytics Group of Ghent University. These files are shared under the same license. They were changed, the careers were filtered and split again as described above.

## Files

| File | Bytes | SHA-256 |
|---|---|---|
| `canonical_split.csv` | 157,357 | `87466c59419f3401d6e024b84716c64e8a4597713635dc9a8e7e5bb658bee654` |
| `interactions.csv` | 1,009,433 | `fdbc1ad81447c46375b0cfb1a6c416329ccf523b0fa112f9c14c4e345e3c9d75` |
| `items.csv` | 19,907 | `fa275dff66658db64e807266c0e1a6ffd29f1efa8187d11eaeebcc6d87fa9bd5` |
| `metadata.json` | 1,286 | `1aa25da147cde7af8261fa40766ccab62ce41de7c60b83341798965fdf9e7f1f` |
| `occupation_allowlist.csv` | 1,905 | `c5a8f275cadf9ed10a34d04a18fa54952a192a895175d525380ae4d574e5b25c` |
| `repeated_split_config.json` | 236 | `9e08cecc038a34003f27563bb5b9638d55b1b3544e20510cdbd1bd68dae117d6` |
| `results_repeated.json` | 65,141 | `15f3cee41530444bac1b446dc52dbbbaa4e741dfcb3ce0582af9d99e790567f9` |
