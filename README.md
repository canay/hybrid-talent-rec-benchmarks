# Same past, different goal

Code, settings and results of the paper *Same Past, Different Goal: Hybrid Career Recommendation with Learned Arrival Probabilities* by Özkan Canay (Sakarya University).

A person names the occupation to reach, and the hybrid model ranks the next career step toward it, so that the same past can lead to different steps when the goals differ. The CF branch estimates how probable a step is after the career so far, the RL branch learns the arrival value, the probability that the goal is reached after this step on any path, and TOPSIS joins both with the skills of the goal that the step brings. Every number is computed from counts of careers. The same table of arrival values directs any other recommender that states probabilities, without training it again.

## Contents

| Folder | Content |
|---|---|
| `src/` | data preparation, the model, networks and comparators, tables, and the test with goals stated in advance (`stated.py`) |
| `additions/` | count of the pair (G11), worked example, and the estimates that were added after the test |
| `checks/` | a second program that computes the values of the tables again, written apart from the first one |
| `tests/` | tests on made-up careers, no data needed |
| `jobs/` | shell scripts that run the stages in their order |
| `results/` | every number of the paper, totals only |
| `figures/` | the data figures and the program that draws them |
| `plans/` | what was to be tested on the two collections and on the survey, written before the results |
| `data/` | where the public files come from, their versions and SHA-256 values, the program that takes Karrierewege from its source and selects the careers (`KARRIEREWEGE.md`), and the occupations of ESCO |
| `earlier_form/` | the earlier form of the model without a goal, reported in versions 1 and 2 of the preprint [arXiv:2605.24155](https://arxiv.org/abs/2605.24155) |
| `third_party/` | the model file of STEP, unchanged |

## From the paper to the files

| In the paper | File | Program |
|---|---|---|
| Tables 5 and 6, planned comparisons, Figs. 2 to 4 | `results/tables.json`, readable in `results/tables.md` | `src/goal_tables.py` |
| Settings that validation chose, price of the skills | `results/choose.json` | `src/goal_run.py` |
| Table 7, goals stated in advance | `results/stated_goals/result.json`, settings of every fold beside it | `src/stated.py` |
| Table 8, worked example | `results/additions/example.json` | `additions/make_example.py` |
| Second look, Fig. 5 (its stated goals from `results/stated_goals/result.json`), order placebo, evidence behind the steps, wider grids, training without a tenth | `results/additions/panel_look.json` | `additions/panel_look.py` with `panel_gpu.py`, `panel_back.py` and `panel_train.py` |
| G11, count of the pair | `results/additions/pair.json` | `additions/pair_count.py` |
| Best path, recursion and product | `results/additions/path_look.json` | `additions/path_look.py` |
| One career with two goals | `results/additions/panel_steps.json` | `additions/panel_steps.py` |
| Records left out | `results/additions/exclusions.json` | `additions/exclusions.py` |
| Share of skills under both rules for equal scores | `results/additions/tie_cover.json` | `additions/tie_cover.py` |
| Sweeps of the recursion and time for one table of values | `results/additions/sweeps.json` | `additions/sweeps.py` |
| Steps followed by the goal in proportion to the list without a goal, goals named and exchanged | `results/additions/relative_lift.json`, sums of every round in `results/stated_goals/rounds_1979.csv` and `rounds_1982.csv` | `additions/relative_lift.py` |
| Values computed again | `results/second.json` | `checks/goal_second.py` |

Names in the code: `COUNT` is the CF branch and `RULE` the return model, whose rows count all moves and which has no history term, `cs` is the arrival value, `cu` the recursion alone, `p1` the one-step lookahead, `path` the best single path (G2) and `mc` the corrected frequency (G9). `t:` marks a TOPSIS list, `x:` a plain product and `p:` a list without a goal. The planned comparisons C1 to C9 of the paper are S1 to S9 in the files. The earlier form of the model is called `submitted`, and a person in the code is one career in the files.

## Installation

```bash
python -m venv .venv && source .venv/bin/activate    # on Windows .venv\Scripts\activate
pip install -r requirements.txt
```

The study ran in two places. Careers, counts, tables, figures and the survey were computed on Windows with Python 3.12 and the versions of `requirements.txt`. The networks and all lists of the two collections were computed on Linux with Python 3.12.3, NumPy 1.26.4 and PyTorch 2.13.0 for CUDA 13.0 on one card with 8 GB, where all stages of `run_stages.sh` together took about five hours. The counted model needs no graphics card.

The tests pass on Windows with the versions of `requirements.txt` and PyTorch 2.11.0 without a card. The whole study was not repeated in one single environment.

## A quick look without the data

```bash
python -m pytest tests -q                 # made-up careers, all stages from training to tables, a few minutes
python tests/test_stated.py small         # the program of the survey against the engine of the study
python figures/plot_figures.py            # the data figures from the files in results/
```

## Reproduction

`data/get_karrierewege.py` fetches Karrierewege. Put the other public files into `data/` as `data/README.md` describes. All commands start in the folder of the repository.

```bash
export HCF_DATA=$PWD/data GOAL_DATA=$PWD/data/goal GOAL_OUT=$PWD/out GOAL_FREEZE=$PWD/out/PLAN_FROZEN

# careers of both collections, twins, candidates. The first command also fetches Karrierewege and selects the careers of the earlier form
python data/get_karrierewege.py
python src/hcf_data.py jobhop && python data/get_esco.py
# counts of the training careers and arrays of the validation careers
python src/goal_prep.py fit jobhop && python src/goal_prep.py fit karrierewege
# text tables and networks of the STEP comparator
for s in jobhop karrierewege; do python src/step_networks.py texts $s; for x in 42 43 44 45 46; do python src/step_networks.py train $s $x; done; done

# nothing starts without a written plan. protocol.md states what will be tested, LOCK holds its SHA-256
cp plans/two_collections.md protocol.md && sha256sum protocol.md | cut -d' ' -f1 > LOCK
bash jobs/run_stages.sh $PWD 3 tune over seeds look choose
python src/goal_run.py freeze protocol.md          # programs, arrays, choices and networks are fixed by their hashes
python src/goal_prep.py test jobhop && python src/goal_prep.py test karrierewege
bash jobs/run_stages.sh $PWD 1 test
python src/goal_tables.py out data/goal results

# G11, worked example and the estimates added after the test
bash jobs/run_additions.sh $PWD
# goals stated in advance
python src/nlsy_columns.py && bash jobs/run_survey.sh $PWD
```

`goal_prep.py test` opens the test careers only when the marker of the frozen plan exists. Trained networks (1.2 GB) and the rank files of single test careers are not part of this repository.

The programs are those that computed the results. For this release comments, names of folders and default paths were edited, and `step_networks.py`, `nlsy_columns.py`, `get_esco.py`, `get_karrierewege.py`, `plot_figures.py` and two shell scripts were put together from the steps of the study. `get_karrierewege.py` was run on the files of the source, and its careers are those of the study.

## License and sources

- The code is under the MIT License (`LICENSE`). The results in `results/` and `figures/` may be used in the same way with a reference to the paper.
- JobHop and JobHop v2 are published by the AI and Data Analytics Group of Ghent University under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). `earlier_form/data/prepared/jobhop_ict_benchmark_v1/` holds careers that were filtered from JobHop and split again, under the same license.
- Karrierewege (Senger et al., 2025, [paper](https://aclanthology.org/2025.coling-industry.46/), [data](https://huggingface.co/datasets/ElenaSenger/Karrierewege)) is not part of this repository. `data/get_karrierewege.py` takes it from its source and makes the forms used here, `data/KARRIEREWEGE.md` describes fields and selection.
- This service uses the ESCO classification of the European Commission. The files in `data/esco_v1.1.2/` are an adapted selection of fields of ESCO 1.1.2, with 19 occupations of version 1.2.0 that occur in Karrierewege.
- `third_party/step_158e2e81/` holds one file of [STEP](https://arxiv.org/abs/2607.11722) under its own MIT License (copyright Ghent University Artificial Intelligence & Data Analytics Group).
- The National Longitudinal Survey of Youth 1979 is provided by the U.S. Bureau of Labor Statistics. No record of it is part of this repository.

No attempt was made to identify anyone, and none should be made with these files.

## Citation

Until the article has appeared, please cite the preprint [arXiv:2605.24155](https://arxiv.org/abs/2605.24155). `CITATION.cff` holds the entry for this repository.

## Contact

Özkan Canay, Department of Information Systems and Technologies, Faculty of Computer and Information Sciences, Sakarya University, canay@sakarya.edu.tr, ORCID [0000-0001-7539-6001](https://orcid.org/0000-0001-7539-6001)
