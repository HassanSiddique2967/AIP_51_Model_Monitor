# Adult Income Prediction - AWS AI Deployment & Monitoring

This repository contains the implementation and deployment of an Adult Income Prediction model using AWS AI services, focusing on model monitoring and data drift detection.

## Project Overview

This project demonstrates machine learning model deployment and monitoring practices on AWS, specifically for predicting adult income levels. The implementation includes data preprocessing, model inference, monitoring setup, and drift detection capabilities.

## Repository Structure

```
├── data/                           # Dataset files
│   ├── processed/                  # Processed datasets
│   ├── splits/                     # Train/validation/test splits
│   └── test_prepared.csv          # Prepared test data
├── datacapture/                    # Model inference data capture
├── drifted_datasets/              # Synthetic datasets with various drift patterns
├── model_monitor_run1/            # First monitoring run results
├── model_monitor_run2/            # Second monitoring run results
├── income_prediction_data_monitor.ipynb  # Main monitoring notebook
├── single_inference.py           # Single prediction inference script
├── multi_inference.py            # Batch inference script
├── syntethic_drifted_datasets.py # Script to generate drifted datasets
└── Adult_Income_Prediction_Deployment_Report.pdf  # Project documentation
```

## Key Features

- **Model Deployment**: Implementation of single and batch inference endpoints
- **Data Monitoring**: Comprehensive monitoring setup for detecting data drift
- **Drift Detection**: Generation and analysis of various types of data drift
- **AWS Integration**: Utilization of AWS AI/ML services for deployment and monitoring

## Files Description

### Core Scripts
- `single_inference.py` - Handles individual prediction requests
- `multi_inference.py` - Processes batch predictions
- `syntethic_drifted_datasets.py` - Generates synthetic datasets with different drift patterns

### Notebooks
- `income_prediction_data_monitor.ipynb` - Main notebook containing monitoring and analysis workflows

### Data Drift Analysis
The project includes analysis of various drift types:
- Feature shift drift
- Variance change drift
- Category distribution drift
- Feature collapse
- Outlier injection
- Multi-feature noise injection

## Getting Started

### Prerequisites
- Python 3.8+
- AWS Account with appropriate permissions
- Virtual environment (recommended)

### Installation

1. Clone the repository
```bash
git clone <repository-url>
cd AIP_51_Week_7
```

2. Create and activate virtual environment
```bash
python -m venv venv
# On Windows
venv\Scripts\activate
# On macOS/Linux
source venv/bin/activate
```

3. Install required dependencies
```bash
pip install -r requirements.txt
```

## Usage

### Single Inference
```bash
python single_inference.py
```

### Batch Inference
```bash
python multi_inference.py
```

### Generate Drifted Datasets
```bash
python syntethic_drifted_datasets.py
```

### Run Monitoring Analysis
Open and run the Jupyter notebook in your sagemaker environment:
```bash
jupyter notebook income_prediction_data_monitor.ipynb
```

## Model Monitoring

The project implements comprehensive model monitoring including:
- **Data Quality Monitoring**: Tracking data quality metrics and constraints
- **Drift Detection**: Identifying various types of data drift patterns
- **Constraint Violations**: Monitoring and alerting on data constraint violations
- **Statistical Analysis**: Comprehensive statistical analysis of model inputs and outputs

## Documentation

Detailed project documentation is available in:
- `Adult_Income_Prediction_Deployment_Report.pdf` - Complete project report with methodology and results for EDA file refer to AIP_84 repo

## AWS Services Used

- Amazon SageMaker (Model deployment and monitoring)
- Amazon S3 (Data storage)
- AWS CloudWatch (Logging and monitoring)
- Additional AWS AI/ML services as configured

---

**Course**: AWS AI - Week 7  
**Topic**: Model Deployment and Monitoring  
**Date**: October 2025