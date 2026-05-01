# Mango Datathon UPC Challenge - Demand Forecasting

This repository contains the solution for the Mango Datathon UPC Challenge. The goal of the project is to forecast the production quantity/demand for garments in the upcoming season based on historical data, garment attributes, and image embeddings.

## Project Structure
- `model.py`: Python script containing the entire modeling pipeline (data loading, preprocessing, feature engineering, cross-validation, and inference).
- `model.ipynb`: Jupyter notebook version of the modeling process.
- `statement.pdf`: Official problem description and challenge details.
- `test.csv`: Test data containing product attributes, image embeddings, and sales history.
- `sample_submission.csv`: Template for the final submission.
- `submission.csv`: Final generated predictions.

## Methodology
1. **Data Preparation**: Group the training data by `ID` to aggregate target weekly demand variables.
2. **Feature Engineering**: Extract information from image embeddings, and handle categorical product features (family, color, fabric, etc.).
3. **Modeling**: Use LightGBM Regressor with `GroupKFold` cross-validation based on season/product groups.
4. **Post-processing**: Ensure that predictions are non-negative and aligned correctly with the submission template.

## Requirements
To run this project, you need:
- `pandas`
- `numpy`
- `scikit-learn`
- `lightgbm`

## Usage
1. Place the `train.csv`, `test.csv`, and `sample_submission.csv` files in the project directory.
2. Run `model.py` or execute the cells in `model.ipynb`.
3. The output will be saved as `submission.csv`.
