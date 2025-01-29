# Loan Approval Prediction


This project implements a solution for predicting loan approvals based on various customer characteristics. The dataset originates from the [Kaggle Challenge - Playground Series Season 4, Episode 10](https://www.kaggle.com/competitions/playground-series-s4e10). The objective is to develop a neural network / ML model that can predict future decisions based on historical loan approval data.

## Directory Structure

```
.
├── data/                   # Training and test data
│   ├── train.csv           # Training data
│   ├── test.csv            # Test data
│   ├── sample_submission.csv # Sample submission format
├── notebooks/              # Jupyter Notebooks for analysis and modeling
│   ├── loan_approval_prediction_main.ipynb # Main implementation
│   ├── loan_approval_prediction_other.ipynb # Evaluation of alternative models (RF, XGBoost)
├── outputs/                # Results and model predictions
│   ├── submission.csv
├── src/                    # Source code (if required)
├── requirements.txt        # Dependencies
└── README.md               # Project description
└── Borucki_DeepLearning_Loan_Approval_Prediction.pdf       # Seminar paper
```

## Installation & Dependencies

Ensure you have Python (>=3.8) installed. It's recommended to use a venv. Install all dependencies with:

```bash
pip install -r requirements.txt
```

## Usage

The Jupyter Notebooks contain the code for data processing, model training, and evaluation.

Open the notebooks in the `notebooks/` directory.

## Model Description

The core model consists of a multi-layer neural network implemented using `KerasClassifier` (SciKeras). The key steps include:

- Preprocessing numerical, categorical, and ordinal features
- Imputation of missing values and feature scaling
- Training an MLP (Multi-Layer Perceptron) model
- Evaluation using accuracy, classification report, and confusion matrix
- Comparison with alternative models such as Random Forest and XGBoost (evaluated in `loan_approval_prediction_other.ipynb`)
- Implementation of a soft-voting ensemble to improve prediction quality (integrated in `loan_approval_prediction_main.ipynb`)

## Results

The model predictions are stored in the `outputs/` directory, including:

- `submission.csv`: Ensemble output for submission at kaggle.

The final soft-voting ensemble, which combines the predictions of MLP, Random Forest, and XGBoost, achieved a **ROC-AUC of 0.93847 (approximately 94%)** on the private Kaggle test dataset.

The final submission can be viewed on Kaggle: [Loan Approval Prediction - DL Submission](https://www.kaggle.com/code/onyxmoon/loan-approval-prediction-dl?scriptVersionId=219544587).

## Author

Philipp Borucki, Flensburg University of Applied SciencesEmail: [philipp.borucki@stud.hs-flensburg.de](mailto:philipp.borucki@stud.hs-flensburg.de)


