# Can Dynamic Tanh replace LayerNorm in ESM-2?

This [interactive marimo notebook](notebook.py) tests an idea from Zhu et al., [*Transformers without Normalization* (2025)](https://arxiv.org/abs/2503.10622v2), on a protein language model. The task is to predict hidden amino acids from the surrounding sequence.

**At step 100, LayerNorm had a slightly lower evaluation loss than Dynamic Tanh (DyT), 2.6848 versus 2.6896.** Both models learned over this short run. The gap of 0.0048 is too little evidence to declare a winner, especially because the runs used different learning-rate schedules.

## Why try tanh?

LayerNorm centers and rescales each token's features using their mean and variance. Zhu et al. observed that plotting individual activations before and after LayerNorm across many inputs often reveals an S-shaped curve. That suggested a simpler way to compress large activations.

The notebook first probes a **pretrained** ESM-2 model. In the layer selector, compare the input on the horizontal axis with the output on the vertical axis. Color shows how many activation pairs fall in each bin. Look for a steep middle and flatter tails. The spread at a given input matters too. LayerNorm's output depends on the other features of the token, so a single curve can only approximate that behavior.

DyT applies a learned transformation to each feature:

$$y_i = \gamma_i \tanh(\alpha x_i) + \beta_i$$

A shared scalar $\alpha$ controls how quickly the curve saturates. Each feature has its own scale $\gamma_i$ and offset $\beta_i$. DyT needs no per-token mean or variance.

## What happened during training?

For the training comparison, the notebook starts with **random weights** using the 8M-parameter ESM-2 architecture. It copies the model and replaces every LayerNorm in the copy with DyT. Both runs stream UniRef30, use a 512-token limit and a batch size of 64 per device, and select 15% of eligible tokens for masked prediction.

![Training loss over 100 steps for LayerNorm and Dynamic Tanh](figures/loss.svg)

Both curves start near 3.5 and finish near 2.7. Each point measures a training batch, so small fluctuations are expected. The saved logs contain just one evaluation per model, on the UniRef30 test split. Lower loss means the model assigned higher probability to the correct hidden amino acids on average.

| Model | Training loss at step 100 | Evaluation loss at step 100 | Warmup steps |
|---|---:|---:|---:|
| [LayerNorm log](trainer_state_original.json) | 2.6702 | 2.6848 | 10 |
| [DyT log](trainer_state_new.json) | 2.6852 | 2.6896 | 100 |

![LayerNorm learning rate peaks early and decays while DyT warms up for the full plotted interval](figures/learning_rate.svg)

The second figure shows why the comparison is hard to interpret. LayerNorm reaches a learning rate of 0.0001 early and then decays. DyT spends the entire plotted interval warming up toward 0.0004. By the time the models are evaluated, they are at different stages of optimization.

Both figures use the 100 logged training steps from the linked checkpoint files. The notebook targets 101 steps. Its separate 2.44 reference line is omitted because these logs contain no matching evaluation of pretrained ESM-2.

## How to explain it in an interview

> I wanted to see whether a learned S-shaped function could replace LayerNorm in a protein transformer. I used pretrained ESM-2 to inspect activations, then trained two small models from the same random initialization. After 100 steps, their evaluation losses were about five thousandths apart. That shows DyT can learn in this setup. The most important caveat is that I also changed the learning-rate schedule, so I can't isolate the effect of replacing LayerNorm.

**What would you test next?** Run both architectures under each schedule with several paired random seeds and identical evaluation masks. Train beyond warmup and report the mean and spread of evaluation loss. To assess efficiency, measure tokens per second and peak memory on the same hardware.

## Open the notebook

With [uv](https://docs.astral.sh/uv/) installed, run from the repository root:

```bash
uv run --with pip marimo edit notebook.py
```

The notebook invokes pip during setup and needs network access for model weights and data. Use the layer selector to explore the activation heatmaps. Training runs through separate buttons. The notebook embeds the baseline loss and reads new runs from local checkpoint directories. The figures above let you compare both saved runs without retraining.
