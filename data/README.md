# Data

The careers are not part of this repository. They are public and are read from the folders below, which `HCF_DATA` names (default `data/`). `src/hcf_data.py` stops when a file is not the one of the study.

`python data/get_karrierewege.py` fetches the files of Karrierewege from their source and makes the forms that the study reads. `KARRIEREWEGE.md` tells which fields are taken and how careers are selected.

| Source | Version | Place |
|---|---|---|
| [JobHop v2](https://huggingface.co/datasets/aida-ugent/JobHop), CC BY 4.0 | revision `766921f12b66` | `jobhop_v2/JobHop_v2_train.parquet`, `_val`, `_test` |
| [Karrierewege](https://huggingface.co/datasets/ElenaSenger/Karrierewege) | revision `e69e98a0f00f`, parquet conversion of Hugging Face | `karrierewege/raw/train_0000.parquet` to `train_0008`, `validation_0000`, `test_0000`, `test_0001`, all by `python data/get_karrierewege.py download` |
| [ESCO 1.1.2](https://esco.ec.europa.eu) | service of the European Commission | `esco_v1.1.2/`, included, pages with the skills by `python data/get_esco.py` |
| [National Longitudinal Survey of Youth 1979](https://www.nlsinfo.org/accessing-data-cohorts) | public file 1979 to 2022, all variables | `nlsy79/nlsy79_all_1979-2022.zip`, columns by `python src/nlsy_columns.py` |

## Files of ESCO

- `esco_v1.1.2/occupations_en.csv` holds address, title and code of the 3,007 occupations.
- `esco_v1.1.2/df_occupations_en_v112.parquet` holds title, description and other labels for the text encoder of STEP.
- `esco_v1.1.2/karrierewege_extra_labels.csv` holds 19 occupations of version 1.2.0 that occur in Karrierewege.

This service uses the ESCO classification of the European Commission. The three files are an adapted selection.

## SHA-256 of the files that are read

| File | SHA-256 |
|---|---|
| `esco_v1.1.2/df_occupations_en_v112.parquet` | `2eeb20faf1c7f3a8bcb1f8bfc9aa4648154ae35ae241e23b905eeeb623fbe53d` |
| `esco_v1.1.2/karrierewege_extra_labels.csv` | `3d2d43de6c0f31f3b79e36a096681370a6a76a0649140b8a1a5bd029479f6c98` |
| `esco_v1.1.2/occupations_en.csv` | `95c528173f812e2380143a0d5b631063f753ef5a746ca059b143a32440e77f3c` |
| `jobhop_v2/JobHop_v2_test.parquet` | `5d07a51386ec2df136ba7ceb280602bad702de6160e6b50550a280462f3e01ac` |
| `jobhop_v2/JobHop_v2_train.parquet` | `b2c0073161f4ac237d3b6b522a338f0d44a6860d2e7f4bdc613a71b8a1663a90` |
| `jobhop_v2/JobHop_v2_val.parquet` | `8794f96ea7ff5525de02bc0c010f9c56b1db7ec85c0718128f8ec26c70372be0` |
| `karrierewege/raw/test_0000.parquet` | `7a0857aeda59938653086550e4ecd5261931002bc7776444acc0ef4b81165a66` |
| `karrierewege/raw/test_0001.parquet` | `536797a504074ba256d58cb6c5d10de0e22e7167a882df9693abdd2d7405533e` |
| `karrierewege/raw/train_0000.parquet` | `815deba7255f81d081663f509c1dacc1de43393c0bb4a8aa0ba44ded03dfb814` |
| `karrierewege/raw/train_0001.parquet` | `ecd967769ab5fcf73121f144fea82ebe1b64b4e7aa7d5ffe548c798a265ba206` |
| `karrierewege/raw/train_0002.parquet` | `064ee714497086f7288ebc4b5a31769fc04a6922757bf48c2a8f21dbd88a872c` |
| `karrierewege/raw/train_0003.parquet` | `2c81886438cc018eb44543dfaa5861f07c7b4486f0272adaf0737abe7fd55f71` |
| `karrierewege/raw/train_0004.parquet` | `eecb97fc761a60bc1a1b60abbd3ea146a5db1ee1efc278422022a33c1bd9b118` |
| `karrierewege/raw/train_0005.parquet` | `d030b8895266dbb8410ab235712b2f36ac0959d9f1c112b8b63c909bd8386a91` |
| `karrierewege/raw/train_0006.parquet` | `86c65cabac125f66af2c04b70ed9adb48ca24d5712f7ca552fe6267f93a0e4c5` |
| `karrierewege/raw/train_0007.parquet` | `a023542d301b5fa62f0461cf7f39c71c7e5c59ac1d5c15d9daab3471d12658dc` |
| `karrierewege/raw/train_0008.parquet` | `69f71c8069a330786dc2af9d14156f6385ec3cd7233d4d417e68d7c37ef9c930` |
| `karrierewege/raw/validation_0000.parquet` | `1a9868eb518ab1f171567e12fe0d8e9116fc78c0ff03a5e1686b0ade9e29d86e` |
