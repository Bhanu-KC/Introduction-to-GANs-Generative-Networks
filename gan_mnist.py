import argparse
import os
from pathlib import Path

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
from torchvision.utils import make_grid, save_image


class Generator(nn.Module):
    def __init__(self, latent_dim: int = 100):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(latent_dim, 256),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Linear(256, 512),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Linear(512, 1024),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Linear(1024, 28 * 28),
            nn.Tanh(),
        )

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        x = self.net(z)
        return x.view(z.size(0), 1, 28, 28)


class Discriminator(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Flatten(),
            nn.Linear(28 * 28, 512),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Dropout(0.3),
            nn.Linear(512, 256),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Dropout(0.3),
            nn.Linear(256, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def sample_and_save(generator: nn.Module, fixed_noise: torch.Tensor, out_dir: Path, epoch: int) -> None:
    generator.eval()
    with torch.no_grad():
        fake = generator(fixed_noise)
        grid = make_grid(fake, nrow=8, normalize=True, value_range=(-1, 1))
        save_image(grid, out_dir / f"epoch_{epoch:03d}.png")
    generator.train()


def train(args: argparse.Namespace) -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    transform = transforms.Compose(
        [
            transforms.ToTensor(),
            transforms.Normalize((0.5,), (0.5,)),
        ]
    )

    dataset = datasets.MNIST(root=args.data_dir, train=True, download=True, transform=transform)
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=True, num_workers=0)

    generator = Generator(args.latent_dim).to(device)
    discriminator = Discriminator().to(device)

    criterion = nn.BCEWithLogitsLoss()
    g_optimizer = optim.Adam(generator.parameters(), lr=args.lr, betas=(0.5, 0.999))
    d_optimizer = optim.Adam(discriminator.parameters(), lr=args.lr, betas=(0.5, 0.999))

    fixed_noise = torch.randn(64, args.latent_dim, device=device)

    for epoch in range(1, args.epochs + 1):
        g_loss_epoch = 0.0
        d_loss_epoch = 0.0

        for real_images, _ in loader:
            real_images = real_images.to(device)
            batch_size = real_images.size(0)

            real_labels = torch.ones(batch_size, 1, device=device)
            fake_labels = torch.zeros(batch_size, 1, device=device)

            # Train Discriminator: maximize log(D(x)) + log(1 - D(G(z)))
            d_optimizer.zero_grad()

            real_logits = discriminator(real_images)
            d_real_loss = criterion(real_logits, real_labels)

            noise = torch.randn(batch_size, args.latent_dim, device=device)
            fake_images = generator(noise)
            fake_logits = discriminator(fake_images.detach())
            d_fake_loss = criterion(fake_logits, fake_labels)

            d_loss = d_real_loss + d_fake_loss
            d_loss.backward()
            d_optimizer.step()

            # Train Generator: maximize log(D(G(z)))
            g_optimizer.zero_grad()
            noise = torch.randn(batch_size, args.latent_dim, device=device)
            generated = generator(noise)
            gen_logits = discriminator(generated)
            g_loss = criterion(gen_logits, real_labels)
            g_loss.backward()
            g_optimizer.step()

            d_loss_epoch += d_loss.item()
            g_loss_epoch += g_loss.item()

        avg_d = d_loss_epoch / len(loader)
        avg_g = g_loss_epoch / len(loader)
        print(f"Epoch [{epoch}/{args.epochs}]  D_loss: {avg_d:.4f}  G_loss: {avg_g:.4f}")

        sample_and_save(generator, fixed_noise, output_dir, epoch)

    model_dir = output_dir / "models"
    model_dir.mkdir(exist_ok=True)
    torch.save(generator.state_dict(), model_dir / "generator.pth")
    torch.save(discriminator.state_dict(), model_dir / "discriminator.pth")
    print(f"Saved models to {model_dir}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train a basic GAN on MNIST digits")
    parser.add_argument("--epochs", type=int, default=20, help="Number of training epochs")
    parser.add_argument("--batch-size", type=int, default=128, help="Batch size")
    parser.add_argument("--latent-dim", type=int, default=100, help="Latent space dimension")
    parser.add_argument("--lr", type=float, default=2e-4, help="Learning rate")
    parser.add_argument("--data-dir", type=str, default="./data", help="Directory for MNIST data")
    parser.add_argument("--output-dir", type=str, default="./outputs", help="Directory to save generated samples and models")
    args = parser.parse_args()

    os.makedirs(args.data_dir, exist_ok=True)
    train(args)
