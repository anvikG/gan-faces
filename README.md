# Face generation with GANs

Convolutional, conditional and energy-based GANs that generate 64×64 faces, trained in PyTorch on [Glasses or No Glasses](https://www.kaggle.com/datasets/jeffheaton/glasses-or-no-glasses).

![GAN samples](results/gan.png)

*Samples from the convolutional GAN: FID 102.90, Inception Score 1.348 ± 0.011.*

This is the GAN part of a team project on image generation. The other parts (a VAE and a diffusion model) are not included here.

## Fixing the data first

Many glasses labels in the original dataset are wrong. The team checked all 4,500 training images by hand in three batches and flipped **484 labels (about 11%)**:

| Images | Labels flipped |
|---|---|
| 1–1500 | 182 |
| 1501–3000 | 178 |
| 3001–4500 | 124 |

The 500 unlabelled test images were labelled too. The lists are in `data/corrections/`; apply them with:

```
python data/apply_corrections.py path/to/train.csv train_corrected.csv
```

## Convolutional GAN

A DCGAN-style generator (1.2 million parameters) and discriminator, trained for 50 epochs with Adam at 2e-4, mixed precision, label smoothing and light augmentation. Samples come from an averaged (EMA) copy of the generator, which is steadier than the raw weights.

| File | Purpose |
|---|---|
| `notebooks/gan.ipynb` | Full run with outputs, loss curves and scores |
| `gan/model.py` | Generator, discriminator and EMA |
| `gan/train.py` | Training script |
| `gan/generate.py` | Sampling, FID and Inception Score |

## Conditional GAN

The generator takes noise plus a label: glasses or no glasses. The label is embedded and added to the 128-dimensional noise. The discriminator sees it as a fourth image channel.

| Notebook | Epochs | Images | Notable choices |
|---|---|---|---|
| `conditional_gan_200_epochs.ipynb` | 200 | 5,000 | DCGAN weight initialisation, one-sided label smoothing, noisy labels |
| `conditional_gan_ema.ipynb` | 50 | 4,500 | Averaged (EMA) generator, augmentation, mixed precision |

**200 epochs**

![Conditional GAN, 200 epochs](results/conditional_200_epochs.png)

**50 epochs with EMA** (each column uses the same noise with the label switched)

![Conditional GAN, EMA](results/conditional_ema.png)

The longer run is much sharper, but several samples are near-identical, which points to mode collapse, and faint frames remain on some "no glasses" faces. The shorter run follows the label more cleanly but is blurrier. These runs were judged by eye, not scored.

## Energy-based GAN

`energy_gan.ipynb` replaces the discriminator with an energy model that should give real images low energy and generated ones high energy. The generator also gets a term that rewards variety.

| Generator | FID (lower is better) | Inception Score (higher is better) |
|---|---|---|
| Standard-deviation variety term | 354.88 | 1.145 ± 0.005 |
| Pairwise-distance variety term (saved checkpoint) | 355.20 | 1.443 ± 0.019 |

![Energy-based GAN, pairwise term](results/energy_pairwise.png)

The two FID scores are effectively equal, yet the pairwise samples look like faces and the others do not. Both look far worse than the convolutional GAN.

## About the scores

FID and Inception Score use 4,000 real and 4,000 generated images. They are custom implementations without ImageNet normalisation, so do not compare them with published numbers. The convolutional GAN and energy-based notebooks also scale images differently before scoring (`[-1, 1]` and `[0, 1]`), so **their scores are not directly comparable with each other**.

## Sample from a trained generator

`checkpoints/` holds the energy-based generator trained with the pairwise term (1.2 million parameters).

```
pip install -r requirements.txt
python sample.py --n 16 --seed 0 --out samples.png
```

## Known gaps

- Training code for the pairwise-distance run is not included, only its checkpoint. The notebook trains the standard-deviation version.
- `n_experts` in `EnergyModel` has no effect: the expert layer it controlled is commented out.
- Notebooks and `gan/` scripts use Kaggle paths. Most per-epoch images were removed from the 200-epoch notebook to keep it small.
