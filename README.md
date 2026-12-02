# SETA-CCC

SETA-CCC is a self-supervised edge-set attention framework for inferring cell–cell communication from spatial transcriptomics data.

## System Requirements

- Python 3.11.13
- PyTorch 2.5.1
- CUDA 12.1

## Installation

Clone the repository and install the required dependencies:

```bash
git clone https://github.com/ChenSJ-Research/SETA-CCC.git
cd SETA-CCC
pip install -r requirements.txt
```

## Usage

We provide a step-by-step [tutorial](Tutorial.ipynb) using the seqFISH+ mouse cortex dataset.

The tutorial covers data preprocessing, model training, communication event inference, and GMM-based score stratification.

It also generates separate cell-type maps, communication heatmaps, L–R bubble plots, communication flows and spatial communication maps. Each figure is displayed individually and saved as a PDF under the run's `figures/` directory.

