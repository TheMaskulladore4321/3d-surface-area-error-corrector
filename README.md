# 3D Surface Area Estimation from Voxelized Data

A machine learning project exploring whether 3D neural networks can estimate the surface area of an object directly from its voxel representation, particularly when the input is affected by discretization and noise.

The project compares learned approaches against classical geometric methods across multiple shape families, voxel resolutions, and noise levels.

## Overview

Estimating the surface area of a 3D object from voxelized data is not straightforward. Converting a continuous object into a discrete voxel grid introduces geometric approximation errors, and noise can make surface reconstruction even less reliable.

This project investigates whether machine learning models can learn to correct these errors and produce more accurate surface area estimates.

The main approaches explored are:

- **3D CNN:** Learns spatial features directly from voxel grids.
- **PointNet:** Estimates surface area from point clouds extracted from voxelized objects.
- **Voxel face counting:** A simple geometric baseline based on exposed voxel faces.
- **Marching Cubes:** Reconstructs a triangular mesh from the voxel representation and calculates its surface area.

## Dataset

A synthetic dataset was generated using five families of 3D shapes:

| Shape family | Number of instances |
| :--- | ---: |
| Sphere | 1,250 |
| Ellipsoid | 1,250 |
| Cylinder | 1,250 |
| Superellipsoid | 1,250 |
| GRF blob | 10,000 |
| **Total** | **15,000** |

The dataset varies across three voxel resolutions and three noise levels.

- **Voxel resolutions:** 32^3, 64^3, 128^3
- **Noise levels:** 0.00, 0.02, 0.05

This gives 135,000 voxelized variants in total, with each underlying shape represented across all resolution and noise configurations.

### Shape generation

The shapes are represented using implicit functions, where the zero-level surface defines the object's boundary.

The dataset includes:

- Spheres and cylinders with analytically calculable surface areas.
- Ellipsoids and superellipsoids with varying geometric parameters.
- Irregular GRF blobs generated using smoothed Gaussian random fields.

Reference surfaces are generated at a resolution of $256^3$. Analytic surface areas are used where available; otherwise, the reference area is estimated using Marching Cubes.

### Noise and preprocessing

Noise is added to the sampled implicit field before binary voxelization. The same underlying noise realization is scaled to produce the different noise levels for each resolution.

Voxel volumes are bit-packed for more efficient storage. Metadata records include shape parameters, resolution, noise level, reference area, voxel spacing, random seed, and dataset split.

### Dataset splitting

The dataset uses an instance-level split:

- 70% training
- 15% validation
- 15% testing

All resolution and noise variants of a particular shape inherit the same split. This prevents different versions of the same underlying geometry from appearing in both training and testing data.

## Methods

### 1. Classical geometric baselines

Two conventional approaches are used for comparison.

#### Voxel face counting

The surface area is approximated by counting the exposed faces of occupied voxels:

A_voxel = N_exposed × h²

where $N_{\text{exposed}}$ is the number of exposed voxel faces and $h$ is the voxel spacing.

#### Marching Cubes

Marching Cubes extracts a triangular mesh from the voxel representation. The surface area is then calculated by summing the areas of its triangular faces.

These methods provide reference points for evaluating the learned approaches.

### 2. 3D Convolutional Neural Network

The CNN operates directly on 3D voxel grids and learns spatial features through successive convolutional layers.

The architecture consists of:

- 3D convolutional layers with increasing channel dimensions.
- Batch normalization and ReLU activations.
- Max pooling for spatial downsampling.
- Adaptive average pooling.
- Fully connected regression layers.
- Dropout for regularization.

The network outputs a single scalar: the estimated surface area.

Training uses the Smooth L1 loss, with Adam optimization, weight decay, validation-based checkpoint selection, and early stopping.

### 3. PointNet

PointNet provides an alternative representation of the input geometry.

Instead of processing the voxel grid directly, it operates on point clouds extracted from the voxelized object using surface reconstruction. This allows the project to explore a point-based neural network approach alongside the volumetric CNN.

## Experiments and Evaluation

The experiments investigate the effect of:

- Voxel resolution.
- Input noise.
- Underlying shape family.
- Choice of model and geometric estimation method.

The models are evaluated using:

**Mean Absolute Error (MAE)**

MAE = (1/N) × Σ |Âᵢ − Aᵢ|

**Root Mean Squared Error (RMSE)**

RMSE = √[(1/N) × Σ (Âᵢ − Aᵢ)²]

**Mean Absolute Percentage Error (MAPE)**

MAPE = (100/N) × Σ |(Âᵢ − Aᵢ) / Aᵢ|

Mean signed error is also used to examine systematic overestimation or underestimation.

Results are examined both across the complete test set and by shape family, resolution, and noise level.

## Results

The experiments indicate that learned approaches can improve upon conventional geometric estimators for this synthetic dataset.

The CNN generally demonstrates better noise robustness than voxel face counting and Marching Cubes. Its performance is also examined across all five shape families and three voxel resolutions.

The training and evaluation visualizations include:

- Training and validation loss/MAE curves.
- Predicted versus reference surface area.
- Relative error distributions.
- Error comparisons across noise levels.
- Shape-family-wise and resolution-wise comparisons.

The project also explores PointNet as an alternative to direct volumetric processing.

*See the results and experiment notebooks for the corresponding plots and detailed comparisons.*

## Repository Structure

The repository contains notebooks covering the main stages of the project:

| Component | Description |
| :--- | :--- |
| Dataset generation | Synthetic shape generation, voxelization, noise injection, metadata and checkpoint handling |
| Dataset preparation | Loading, preprocessing, and splitting voxelized data |
| Classical baselines | Voxel face counting and Marching Cubes |
| CNN experiments | Model implementation, training, validation, and testing at different resolutions |
| PointNet experiments | Point-cloud-based surface area regression |
| Results | Performance comparisons and visualizations |

## Technologies

- Python
- NumPy
- SciPy
- Pandas
- scikit-image
- PyTorch
- Matplotlib
- Kaggle Notebooks

## Reproducibility

The experiments were developed using Kaggle notebooks. Dataset generation and model training can be computationally intensive, particularly at higher voxel resolutions.

The dataset-generation workflow uses deterministic random seeds, sharded storage, and a manifest to track completed instances. The notebooks document the generation and experimental pipeline; paths and dataset locations may need to be adjusted when running them in a different environment.

## Motivation

This project explores the intersection of computational geometry, 3D image processing, and machine learning.

Beyond estimating surface area, the broader motivation is to investigate how learned models can compensate for information lost during discretization and how different representations of 3D geometry affect regression performance.
