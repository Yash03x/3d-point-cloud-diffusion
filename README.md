# Generating 3D point clouds with diffusion

[Interactive comparison](https://yash03x.github.io/?view=compare#diffusion) · [How the viewer works](docs/replay.md) · [Experiment report](report.pdf) · [Checkpoints](models/)

How much does the noise schedule matter when a diffusion model learns a shape? We trained denoising diffusion probabilistic models (DDPMs) on two distributions, a **helix** and a **sine surface**. The best schedule depended on the shape.

[![Final frame of the replay showing a helix on the left and a sine surface on the right](docs/compare.png)](https://yash03x.github.io/?view=compare#diffusion)

**Try it.** Drag the slider to zero to see identical clouds of 2,048 points. Press play to follow all 100 denoising steps. Select **Rotate** to turn both clouds together.

## Results

We compared linear, quadratic, biquadratic, sigmoid and cosine schedules. Negative log-likelihood changed little across the runs. Earth mover’s distance (EMD) made the differences easier to see. A lower EMD means the generated point cloud more closely matches the reference distribution.

| Target | Schedule with lowest test EMD | Evidence in the [report](report.pdf) |
| --- | --- | --- |
| Helix | Quadratic schedule | Figure 13, page 9 |
| Sine surface | Linear schedule | Figure 26, page 18 |

On the helix, the linear schedule had the lowest training EMD, but the quadratic schedule performed slightly better on the test set. On the sine surface, those two schedules traded places. The report also compares network depth, training duration and the number of diffusion steps.

## Explore the implementation

- [`model.py`](model.py) defines the PyTorch Lightning module, the five noise schedules and the forward and reverse diffusion processes.
- [`models/`](models/) contains the helix and sine checkpoints with their corresponding hyperparameter files.
- [`train.py`](train.py) configures training. The `--ns` argument selects the schedule, numbered 0 through 4 in the order listed above.
- [`eval.py`](eval.py) loads a checkpoint, generates samples and compares them with the training and test data.

**Reproducing the experiments.** The scripts depend on `dataset.py`, `eval_utils.py` and the training and test arrays (`.npy`). These files are absent from this repository. Training needs the dataset loader and training array. Evaluation needs the utility module and both arrays. The [interactive replay](https://yash03x.github.io/#diffusion) works independently of those files.

## Team

Sainath Vavilapalli, Suman Chaitanya and Yash Mailapalli worked on the CS 726 experiments at IIT Bombay. Yash built the [sample exporter and browser replay](docs/replay.md) from our saved checkpoints.
