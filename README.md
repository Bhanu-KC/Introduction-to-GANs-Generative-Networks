# GAN on MNIST

This project implements a basic **Generative Adversarial Network (GAN)** using **PyTorch** to generate handwritten digit-like images from the MNIST dataset.

## Project Structure

- `gan_mnist.py` - Main training script for Generator and Discriminator.
- `requirements.txt` - Python dependencies.
- `GAN_Project_Report.md` - Theory, case study, and architecture diagrams.
- `data/` - MNIST data directory.
- `outputs/` - Generated sample images and model checkpoints.

## Setup

1. Create and activate a virtual environment (recommended).
2. Install dependencies:

```bash
pip install -r requirements.txt
```

## Run Training

```bash
python gan_mnist.py --epochs 20 --batch-size 128
```

Optional arguments:

- `--latent-dim` (default: 100)
- `--lr` (default: 0.0002)
- `--beta1` (default: 0.5)
- `--sample-interval` (default: 1)

## Outputs

- Epoch sample images are saved to `outputs/` as `epoch_XXX.png`.
- Model weights are saved to `outputs/models/`:
  - `generator.pth`
  - `discriminator.pth`

## Notes

- If you get import errors (e.g., `torchvision` not found), install dependencies from `requirements.txt`.
- First run may take time while dataset files are checked/downloaded.

## Team Memebers
- Bhanu Prakash KC
- Bistrit Pandey
- Bibisha Adhikari
- Rajjupriya Singh
  
