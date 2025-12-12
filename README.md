# Machine Learning Project – 3D Camera Position Prediction

## Overview

This project investigates the use of supervised machine learning techniques to predict the three-dimensional position of a moving camera using pose-related numerical data extracted from RGB-D odometry. The work is based on a public benchmark dataset and focuses on regression models applied to structured, time-dependent pose data.

The objective is not to replace classical SLAM systems, but to study how data-driven regression models behave on a realistic localization problem and to evaluate their strengths and limitations.

## Problem Statement

Given a sequence of camera poses obtained from RGB-D odometry, the task is to predict the camera position vector:

(tx, ty, tz)

at each time step using numerical features such as orientation components, temporal information and engineered motion descriptors.

This problem is directly related to robotics and autonomous systems, where localization is a fundamental requirement for navigation, mapping and decision making, especially in indoor or GPS-denied environments.

## Dataset

### Source

The dataset used in this project comes from the **TUM RGB-D benchmark**, specifically the `freiburg1_xyz` sequence.

Reference:
- J. Sturm et al., *A Benchmark for the Evaluation of RGB-D SLAM Systems*, IROS 2012

### Content

Each sample corresponds to a timestamped camera pose and includes:
- Position: `tx`, `ty`, `tz`
- Orientation (quaternion): `qx`, `qy`, `qz`, `qw`

The original dataset also provides RGB and depth images, but this project focuses exclusively on pose-related numerical data.

### Preprocessing

The raw pose logs were:
- Temporally ordered to preserve causality
- Cleaned to remove inconsistent entries
- Transformed into a tabular CSV dataset
- Enriched with engineered features, such as rolling means of position coordinates, to capture short-term motion trends and reduce noise

The final dataset is stored as `dataset_ml_ready.csv`.

## Project Structure

camera-position-ml/
│
├── data/
│ └── dataset_ml_ready.csv
│
├── notebooks/
│ ├── Etape_1.ipynb # Data preparation and exploration
│ ├── Etape_2.ipynb # Baseline regression models
│ └── Etape_3.ipynb # Model optimization and ensemble
│
├── figures/
│ ├── trajectory_3d.png
│ ├── correlation_matrix.png
│ ├── trajectory_colored.png
│ ├── velocity_analysis.png
│ ├── prediction_scatter.png
│ ├── feature_importance.png
│ └── model_comparison.png
│
├── report/
│ └── report.tex # LaTeX report
│
├── requirements.txt
└── README.md

## Methodology

The project is organized into three main stages.

### Step 1 – Data Preparation and Exploration

- Loading and inspection of the dataset
- Feature engineering (rolling means, temporal features)
- Visualization of the 3D camera trajectory
- Correlation analysis between position and orientation variables
- Analysis of temporal dynamics and velocity profiles

The goal of this step is to understand the structure, complexity and nonlinearity of the data.

### Step 2 – Baseline Models

Several regression models are implemented as baselines:

- Linear Regression
- Ridge Regression
- Random Forest
- Gradient Boosting

Models are evaluated using:
- Root Mean Squared Error (RMSE)
- Mean Absolute Error (MAE)
- Coefficient of determination (R²)

Scatter plots comparing predicted and true values are used to visually assess model behavior.

### Step 3 – Model Optimization and Ensemble

- Chronological train/validation split to avoid temporal leakage
- Hyperparameter tuning to control overfitting
- Analysis of underfitting and model bias
- Construction of an ensemble model combining tuned Random Forest and Gradient Boosting

The ensemble approach aims to reduce variance and improve prediction stability.

## Results

Key observations:

- Linear models underfit the data and fail to capture nonlinear motion patterns
- Tree-based ensemble models significantly improve prediction accuracy
- Hyperparameter tuning reduces overfitting
- The ensemble model achieves the best overall performance across all three coordinates

Results are analyzed using both numerical metrics and graphical visualizations.

## Limitations and Perspectives

Despite strong performance, several limitations remain:
- Prediction accuracy decreases during abrupt trajectory changes
- Models rely on local temporal information only
- No explicit sequential model (e.g. RNN, LSTM) is used

Possible extensions include:
- Using sequence-based models
- Incorporating visual features from RGB images
- Exploring longer temporal windows

## Requirements

Main Python dependencies:

numpy
pandas
matplotlib
seaborn
scikit-learn


Install them using:

```bash
pip install -r requirements.txt
