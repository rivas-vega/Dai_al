# Geodesic Tractography and the Geometry of the Brain Connectome

Pedro Rivas-Vega, Paula España-Fontán  
École Normale Supérieure Paris-Saclay

Critical study of Dai et al. (2023), *Modeling the Shape of the Brain Connectome via Deep Neural Networks* (IPMI 2023). We evaluate the identifiability of the Riemannian metric learned by their 2D DenseED across five random weight initializations on the same HCP brain slice (`100610`), compare pairwise SPD distances between learned metrics, and test geodesic shooting along observed and unobserved directions.

## Contents

- `report.pdf` / `report.tex`: final 7-page report and LaTeX source.
- `figures/`: architecture TikZ diagram and experimental figures used in the report.
- `experimentos sin llm/experimentos_2d.ipynb`: self-contained Colab notebook reproducing the 5-seed training, `pyriemann` distance matrices, tensor ellipse plots, and geodesic shooting experiments using the official 2D repository (`aarentai/Metric-Cnn-2D-IPMI`).
- `Modeling the Shape of the Brain Connectome via Deep Neural Networks-with-annotations (2).pdf`: annotated reference paper.
- `Plan_experimental_GDA.pdf`, `PROJECT_INSTRUCTIONS.md`, `Goal Method Result.md`: project roadmap and notes.

## Running the experiments

Open the notebook directly in Google Colab (GPU runtime recommended):

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/rivas-vega/Dai_al/blob/main/experimentos%20sin%20llm/experimentos_2d.ipynb)

## Compiling the report

```bash
latexmk -pdf report.tex
```
