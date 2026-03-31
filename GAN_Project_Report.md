# GAN Project Report (Option B - Python Implementation)

## Part 1: Conceptual Understanding (Theory)

### 1) What is a Generative Model?
A generative model learns the probability distribution of data and then creates new samples that look like the original dataset. 

If a dataset has distribution $p_{data}(x)$, a generative model learns an approximation of this distribution so it can sample new $x$ values that are realistic.

### 2) What is a GAN?
GAN stands for Generative Adversarial Network. It is a framework with two neural networks trained together in a competitive game:
- Generator (G): tries to create fake samples that look real.
- Discriminator (D): tries to distinguish real samples from generated (fake) samples.

The minimax objective is:

$$
\min_G \max_D V(D, G) = \mathbb{E}_{x \sim p_{data}(x)}[\log D(x)] + \mathbb{E}_{z \sim p_z(z)}[\log(1 - D(G(z)))]
$$

### 3) Components: Generator and Discriminator
- Generator:
Learns a mapping from random noise $z$ (latent space) to data space $x$.
It tries to produce outputs that fool the discriminator.

- Discriminator:
A binary classifier that predicts whether an input sample is real (from dataset) or fake (from generator).

### 4) Working of GAN (Step-by-Step)
1. Sample a batch of real data from the dataset.
2. Sample random noise vectors $z$ from a simple distribution (usually Gaussian or uniform).
3. Generator creates fake samples $G(z)$ from noise.
4. Train Discriminator on:
- real samples labeled 1
- fake samples labeled 0
5. Train Generator by passing generated samples through Discriminator and updating G to make D predict 1 for fakes.
6. Repeat this adversarial process over many epochs until generated data quality improves.

### 5) Applications of GANs (at least 3)
- Image synthesis (faces, artwork, product mockups)
- Super-resolution and image restoration
- Style transfer and domain translation (e.g., summer-to-winter scenes)
- Data augmentation for low-data ML tasks
- Deepfake video/audio generation

## Part 2: Case Study (Two Examples)

### Case Study A: Image Generation (MNIST/Fashion/Faces)
Problem it solves:
- Creating realistic images for design prototyping, synthetic datasets, and creative media.

How it works:
- GAN learns image patterns from a training set.
- Generator turns latent vectors into new images.
- Discriminator pushes generator toward realism through adversarial feedback.

Real-world usage:
- Marketing teams generate concept visuals.
- Game studios generate texture/asset ideas.
- ML teams generate additional synthetic training images.

### Case Study B: Deepfake Technology
Problem it solves:
- Face reenactment and identity transfer for media effects, dubbing, and virtual avatars.

How it works:
- GAN-based pipelines generate a target face or frame conditioned on source expressions.
- Discriminator enforces realism in face detail, motion consistency, and texture.

Real-world usage:
- Film post-production and VFX.
- Localized content creation (lip-sync adjustments).
- Virtual influencers and digital humans.

Note:
- Deepfake systems can be misused. Responsible use includes consent, watermarking, and detection mechanisms.

## Part 3: Mini Practical (Option B)

Implemented a basic GAN in Python using PyTorch.

### Files
- `gan_mnist.py`: trains a GAN on MNIST digits.
- `requirements.txt`: required Python packages.

### What the implementation does
- Downloads MNIST dataset.
- Trains:
  - Generator: noise vector -> 28x28 digit image
  - Discriminator: image -> real/fake score
- Saves generated sample grid each epoch in `outputs/epoch_XXX.png`.
- Saves trained model weights in `outputs/models/`.

### How to run
1. Create and activate a Python environment.
2. Install dependencies:

```bash
pip install -r requirements.txt
```

3. Train GAN:

```bash
python gan_mnist.py --epochs 20 --batch-size 128
```

4. Check outputs:
- Generated images: `outputs/epoch_001.png`, `outputs/epoch_002.png`, ...
- Trained models: `outputs/models/generator.pth` and `outputs/models/discriminator.pth`

## Part 4: Visualization

### GAN Architecture Diagram
```mermaid
flowchart LR
    Z[Random Noise z] --> G[Generator G]
    G --> Xf[Generated Image G(z)]

    Xr[Real Image x] --> D[Discriminator D]
    Xf --> D

    D --> Pr[Probability Real/Fake]

    Pr -->|Gradient for D| D
    D -->|Adversarial Signal| G
```

### Generator vs Discriminator Flow
```mermaid
sequenceDiagram
    participant Data as Real Dataset
    participant G as Generator
    participant D as Discriminator
    participant Z as Noise Sampler

    Data->>D: Real image (label=1)
    Z->>G: Sample noise z
    G->>D: Fake image G(z) (label=0 for D step)
    D-->>D: Update D to classify real vs fake

    Z->>G: New noise z
    G->>D: Fake image G(z)
    D-->>G: Backprop signal (want D(G(z)) -> 1)
    G-->>G: Update G to fool D
```

## Short Conclusion
GANs are powerful generative models trained through competition between Generator and Discriminator. In this project, the implemented PyTorch GAN demonstrates how simple adversarial training can generate handwritten digit-like images from random noise.
