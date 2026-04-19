# Self-Pruning Neural Network

## Overview

This project implements a neural network that prunes itself during training using learnable gates.

## Idea

Each weight is multiplied by a gate:

* Gate ≈ 1 → active
* Gate ≈ 0 → pruned

Loss:
Total Loss = CrossEntropy + λ * L1(Gates)

## Run

python train.py --lambda_sparse 1e-4

## Output

* Accuracy
* Sparsity %
* Gate distribution plot
