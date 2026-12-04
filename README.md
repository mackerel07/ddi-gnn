# DDI-GNN

An educational drug–drug interaction (DDI) prototype. RDKit converts SMILES strings to molecular graphs, and PyTorch Geometric encodes each molecule before scoring the pair.

**Educational demo. Do not use its scores to make medication decisions.** The scripts fit six and five built-in examples, respectively. The example structures and labels have not been independently verified, and neither model has been clinically validated. The scores are uncalibrated demonstration outputs. The GAT visualization uses the norm of each atom's embedding as a visualization heuristic.

## Run locally

```sh
python -m pip install -r requirements.txt
python DDI-GNN.py
python DDI-GNN-V2.py
```

- `DDI-GNN.py` trains a graph convolutional network (GCN) and prints scores for sample pairs.
- `DDI-GNN-V2.py` trains a graph attention network (GAT) and prompts for names from its built-in list. It opens a molecular visualization for the pair. Enter `q` to exit.

Both scripts train from scratch. The example scores can vary across runs. In a smoke test, the GCN returned the same score for all six displayed pairs.
