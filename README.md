# LCATS

LCATS is an LLM-guided framework for constraint-aware tabular data synthesis. The framework combines executable constraint discovery, diffusion-based generation, diagnostic bucketing, and adaptive weighted repair to produce synthetic tables that are both statistically faithful and logically valid. Given a real dataset, LCATS first discovers and validates deterministic integrity constraints, then generates an initial synthetic dataset using a diffusion-based tabular generator. Constraint-violating records are further grouped by violation patterns and repaired through weighted optimization, enabling strict constraint satisfaction while preserving the learned data distribution.

## Installing Dependencies

Python version: 3.10

### Create the TabSyn environment

```bash
conda create -n tabsyn python=3.10
conda activate tabsyn
```

Install PyTorch:

```bash
pip install torch torchvision torchaudio
```

Or install PyTorch via conda:

```bash
conda install pytorch==2.0.1 torchvision==0.15.2 torchaudio==2.0.2 pytorch-cuda=11.7 -c pytorch -c nvidia
```

Install other dependencies:

```bash
pip install -r requirements.txt
```


### Create the SynthCity environment for evaluation

Create another environment for the quality metric package `synthcity`:

```bash
conda create -n synthcity python=3.10
conda activate synthcity

pip install synthcity
pip install category_encoders
```

## Preparing Datasets

Place each dataset under:

```text
data/[NAME_OF_DATASET]/
```

The expected dataset files include the CSV data file and its metadata file, for example:

```text
data/[NAME_OF_DATASET]/[NAME_OF_DATASET].csv
data/[NAME_OF_DATASET]/info.json
```

## Running LCATS

From the repository root, run:

```bash
python LCATS/run.py --dataname [NAME_OF_DATASET]
```


The pipeline will execute the LCATS phases and write generated outputs under:

```text
synthetic/[NAME_OF_DATASET]/
```

