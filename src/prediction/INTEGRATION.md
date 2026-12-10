# Purchase Order Delay Prediction - Integration Guide

## Overview
This module predicts potential purchase order delivery delays and estimates delay duration.

## Main Function
The main integration function is predict_new_purchase_orders() in src/prediction/predict.py.

## Required New Order Fields
- supplier_id
- sku_id
- warehouse
- order_date
- promised_delivery_date
- quantity_ordered
- unit_cost

## Historical Data
Historical purchase orders provide previous delivery information for calculating supplier performance features. Only information available before the new order date is used.

## Model Files
- models/purchase_order_classifier.joblib
- models_regression_experiment/conditional_delay_regressor.joblib

Model files are excluded from Git and must be shared separately.

## Prediction Output
- delay_probability
- predicted_status
- estimated_delay_days

## Testing
Run python -m pytest -q to execute the automated tests.
Run python -m src.prediction.smoke_test_inference to test the inference pipeline.

## Limitation
Predictions indicate delivery risk and are not guaranteed delivery commitments.

## Prediction Workflow

The prediction pipeline follows these steps:

1. Accept new purchase order records.
2. Validate the required input columns.
3. Process historical purchase order records.
4. Generate calendar and planned lead-time features.
5. Calculate supplier performance using eligible historical orders.
6. Load the trained classification model.
7. Calculate the probability of a delivery delay.
8. Compare the probability against the configured classification threshold.
9. Estimate delay duration for orders classified as delayed.
10. Return the prediction results in a structured DataFrame.

## Integration Notes

The integrating application should provide new orders as a Pandas DataFrame.
Historical records should contain the delivery information needed for feature engineering.
The model artifact directories must be available at the paths supplied to the prediction function.
The prediction function does not require actual delivery dates for new orders.
The output can be used by the dashboard to display delivery risk and estimated delay.

## Error Handling

Before running predictions, verify that the input DataFrames contain the required columns.
Ensure that the trained model files exist in their expected directories.
Use the inference smoke test to check that the prediction pipeline can load the models and process a sample order.
