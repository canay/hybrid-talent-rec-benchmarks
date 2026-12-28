# Karrierewege, from the source to the form used here

The files of Karrierewege are not part of this repository. Everybody takes them from the source, and one program turns them into the two forms that the study reads.

```bash
python data/get_karrierewege.py             # all three steps, or one of them by its name
python data/get_karrierewege.py download    # fetches the files of the source, about 540 MB
python data/get_karrierewege.py careers     # careers of all occupations, the form of the paper
python data/get_karrierewege.py subset      # careers in information technology, the form of the earlier model
```

Every step checks its result against the study, by SHA-256 for files and by counts for careers, and stops when something differs.

## Source

- Dataset page: <https://huggingface.co/datasets/ElenaSenger/Karrierewege>, revision `e69e98a0f00f75a7ea1a1fb09936ae46105f6c8d` of 25 November 2024
- Files: the parquet conversion that Hugging Face made of this revision, twelve files with 2,480,369 records. The address names the commit of the conversion and always gives the same files.
  `https://huggingface.co/datasets/ElenaSenger/Karrierewege/resolve/f6d4c429f8f2b77706e3b94cef8a6d060c6ef6ad/default/<split>/<number>.parquet`, with `train/0000` to `train/0008`, `validation/0000`, `test/0000` and `test/0001`
- Place here: `data/karrierewege/raw/train_0000.parquet` and so on. The SHA-256 values are in `README.md` beside this file and in `src/inputs.json`.
- Paper: E. Senger, Y. Campbell, R. van der Goot and B. Plank, KARRIEREWEGE: A Large Scale Career Path Prediction Dataset, COLING 2025 Industry Track, <https://aclanthology.org/2025.coling-industry.46/>. Please cite it when you use the data.

## Fields

| Field of the source | Meaning | Paper | Earlier model |
|---|---|---|---|
| `_id` | number of the career | yes | yes |
| `experience_order` | place of the record in the career | yes | yes |
| `preferredLabel_en` | English title of the occupation in ESCO | yes | yes |
| `description_en` | English description of the occupation in ESCO | no | yes |
| `skills` | skills of the occupation | no | yes |
| `preferredLabel_de`, `description_de` | the same in German | no | no |
| `preferredLabel_skills` | title and skills in one text | no | no |

A record is one job of a career. The source has no dates.

## Careers of all occupations, the form of the paper

`src/hcf_data.py karrierewege` applies these rules, and the step `careers` runs it.

1. The split of the source into training, validation and test careers is kept.
2. Records are ordered by `_id` and `experience_order`.
3. The title is matched with the list of candidates, 3,007 occupations of ESCO 1.1.2 and the 19 occupations of `esco_v1.1.2/karrierewege_extra_labels.csv` that come from a later version. Every record of the source finds its occupation, and none is left out.
4. Careers with at least two records are used, which are all careers of the source.
5. Equal occupations in a row stay in the career. They are no move and no step.
6. Twins are marked. Two careers are twins when one list of occupations equals the other or is its beginning, with at least five records and four different occupations in the shorter one. Validation careers with a twin in the training file and test careers with a twin in the training or validation file are not scored.

| | Training | Validation | Test |
|---|---|---|---|
| Records | 1,984,657 | 248,465 | 247,247 |
| Careers | 455,129 | 56,909 | 56,850 |
| Careers without a twin | | 55,746 | 55,618 |

The result is `data/prepared/karrierewege.npz`. Career numbers stay in this file and enter no array that a model reads. `src/goal_prep.py` then takes steps and goals from it. A step is a move to another occupation, and a goal is an occupation that the career holds for the first time after the step.

## Careers in information technology, the form of the earlier model

The step `subset` applies these rules to all twelve files together.

1. Titles are trimmed and written in small letters. Records of the 58 occupations of `OCCUPATION_FAMILY_MAP` in the program are kept, which were chosen by hand and put into six families. This gives 26,757 records of 15,437 careers.
2. Careers with fewer than 3 records and occupations with fewer than 25 careers are left out in turn until both limits hold at once. This leaves 10,492 records, 2,617 careers and 35 occupations, with 3 to 23 records in a career.
3. Equal occupations in a row stay in the career.
4. The last record of a career is the test target and the one before it the validation target. Repeated splits draw another target for every career, by the rule in `repeated_split_config.json`.

The files are written to `earlier_form/data/prepared/karrierewege_ict_benchmark_v1/`.

| File | Content |
|---|---|
| `interactions.csv` | number of the career, place of the record, occupation and its family |
| `items.csv` | the 35 occupations with description, skills, counts and the scores that the earlier model reads |
| `canonical_split.csv` | validation and test target of every career |
| `repeated_split_config.json` | rule and seeds of the repeated splits |
| `occupation_allowlist.csv` | the 58 occupations and their families |
| `metadata.json` | addresses, limits and counts |

Three programs need them. The model in `earlier_form/` is trained and tested on them. `src/goal_prep.py` marks the test careers on which the earlier form was developed, so that the claims can also be tested without them. `src/goal_tables.py` and its second reading `checks/goal_second.py` take from `items.csv` which occupations belong to information technology.

No attempt was made to identify anyone, and none should be made with these files.
