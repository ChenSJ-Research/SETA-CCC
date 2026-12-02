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

## Data resources

The seqFISH+ H5AD contains converted counts, spatial coordinates and cell-type annotations from [drieslab/spatial-datasets](https://github.com/drieslab/spatial-datasets/tree/master/data/2019_seqfish_plus_SScortex), distributed under the [MIT License](data/LICENSE-spatial-datasets-MIT.txt). It contains no raw microscopy images. Study: [Eng et al., Nature (2019)](https://doi.org/10.1038/s41586-019-1049-y); source data: [CaiGroup/seqFISH-PLUS](https://github.com/CaiGroup/seqFISH-PLUS).

`LRdatabase/cellchat_mouse_v2.csv` is a modified export of the interaction table in [CellChatDB.mouse](https://github.com/jinworks/CellChat/blob/main/data/CellChatDB.mouse.rda), distributed under [GPL-3.0](LRdatabase/LICENSE-CellChat-GPL-3.0.txt). The export retains Secreted Signaling, ECM-Receptor and Cell-Cell Contact records, prefers gene-symbol fields, keeps combined receptor rows, adds receptor-subunit rows and removes exact duplicates. Source: [CellChat](https://github.com/jinworks/CellChat); citation: [Jin et al., Nature Protocols (2024)](https://doi.org/10.1038/s41596-024-01045-4).
