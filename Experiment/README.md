# Neural Pairwise Compatibility for Jigsaw Puzzle Reconstruction

CS 5640 Artificial Neural Networks — Nathan Quinnell

Five-way pairwise relative-position classification on gapped Imagenette pieces (`left`, `right`, `above`, `below`, `none`). All experiment code lives in `journal.ipynb`.

### Note
Had to delete Kronecker to upload to git due to size. Must be remade.

## Dependencies

- Python 3.10+
- PyTorch
- torchvision
- numpy
- Pillow

Example install:

```bash
pip install torch torchvision numpy pillow
```

A CUDA GPU is recommended for training. CPU will work but is much slower.

## How to run

1. Clone this repository.
2. Install the dependencies above.
3. Open `journal.ipynb` in Jupyter / VS Code / Cursor.
4. Set the working directory to this repo folder (so `data/` and checkpoint paths resolve).
5. Run the notebook top to bottom.

### Notebook steps

| Step | What it does |
|------|----------------|
| 1 | Downloads Imagenette, builds gapped puzzles, train/val/test splits, pair loader |
| 2 | Defines the shared pair networks |
| 3 | Trains from-scratch models (Kronecker, concat, spatial) |
| 4 | Trains pretrained ResNet-18 |
| 5 | Summarizes validation and held-out test results |

## Outputs

Running the notebook writes:

- `data/` — puzzle piece folders by grid size and split
- `pair_net_*.pt` — best checkpoints
- `training_log_*.json` — per-epoch metrics

If those files are already present, later cells can load them without full retraining.
