# Earlier form of the model without a goal

The model of versions 1 and 2 of the preprint [arXiv:2605.24155](https://arxiv.org/abs/2605.24155), which recommends the next occupation from a transition table, a bandit over occupation families and an entropy-weighted TOPSIS over six proxies. The paper describes it in Online Resource 1, Sect. S3. Its data are careers in information technology from JobHop and Karrierewege.

All commands below start in this folder.

## Contents

- `data/prepared/`: benchmark files of `jobhop_ict_benchmark_v1`. Those of `karrierewege_ict_benchmark_v1` are made on your computer from the source (`../data/KARRIEREWEGE.md`)
- `data/raw/`: retrieval notes for the original public source files
- `src/`: preparation of the JobHop files and core training/evaluation code
- `scripts/`: focused analysis utilities for figure generation and robustness checks
- `output/`: result files of these versions regenerated from the frozen benchmarks

## Installation

```bash
pip install -r requirements.txt
```

## Quick reproduction

Make the Karrierewege files first. The program fetches the source, applies the selection of the study and checks the result.

```bash
python ../data/get_karrierewege.py download subset
```

Run the two main evaluations:

```bash
python src/train_eval_talent_hybrid.py --dataset-dir data/prepared/jobhop_ict_benchmark_v1 --output-path output/jobhop_with_gru4rec_results.json
python src/train_eval_talent_hybrid.py --dataset-dir data/prepared/karrierewege_ict_benchmark_v1 --output-path output/karrierewege_with_gru4rec_results.json
```

Regenerate the further analyses:

```bash
python scripts/analyze_proxy_sensitivity.py --dataset-dir data/prepared/jobhop_ict_benchmark_v1 --dataset-dir data/prepared/karrierewege_ict_benchmark_v1 --output-path output/review/proxy_sensitivity_results.json
python scripts/benchmark_model_runtime.py --dataset-dir data/prepared/jobhop_ict_benchmark_v1 --dataset-dir data/prepared/karrierewege_ict_benchmark_v1 --output-path output/review/runtime_benchmark_results.json
python scripts/analyze_effect_sizes.py --input-path output/jobhop_with_gru4rec_results.json --output-path output/review/jobhop_effect_sizes.json
python scripts/analyze_effect_sizes.py --input-path output/karrierewege_with_gru4rec_results.json --output-path output/review/karrierewege_effect_sizes.json
python scripts/analyze_dqn_ablation.py --dataset-dir data/prepared/jobhop_ict_benchmark_v1 --output-path output/review/jobhop_dqn_ablation.json
python scripts/analyze_dqn_ablation.py --dataset-dir data/prepared/karrierewege_ict_benchmark_v1 --output-path output/review/karrierewege_dqn_ablation.json
python scripts/generate_interpretability_case.py --dataset-dir data/prepared/jobhop_ict_benchmark_v1 --user-id 57220 --output-path output/review/jobhop_interpretability_case_57220.json
python scripts/generate_result_figures.py
```

## Output mapping

- `output/jobhop_with_gru4rec_results.json` and `output/karrierewege_with_gru4rec_results.json`: main repeated-split benchmark results
- `output/review/proxy_sensitivity_results.json`: leave-one-proxy-out sensitivity analysis
- `output/review/runtime_benchmark_results.json`: coarse runtime comparison
- `output/review/jobhop_effect_sizes.json` and `output/review/karrierewege_effect_sizes.json`: paired standardized effect sizes
- `output/review/jobhop_dqn_ablation.json` and `output/review/karrierewege_dqn_ablation.json`: family-level DQN robustness check
- `output/review/jobhop_interpretability_case_57220.json`: worked JobHop interpretability example

## Raw public data

The original public source files are not mirrored here. `data/raw/README.md` holds retrieval notes. Source, version and selection are described in `data/prepared/jobhop_ict_benchmark_v1/DATA_CARD.md` for JobHop, also its license, and in `../data/KARRIEREWEGE.md` for Karrierewege.
