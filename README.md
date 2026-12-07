# Predicting-Breakout-Success-of-Emerging-Artists
Our project is focused on determining if an up and coming artist has the potential to become a breakout artist using early career signals. Our focus will be to analyze features such as release activity, listener count, repeating listeners, genre patterns, as well as collaboration networks. 

The app predicts sustained growth for a planned single or album using the selected release type and date. It loads `random_forest_pipeline.pkl`, containing the trained Random Forest, its input features, and its validation-selected F1 threshold. Run the training and threshold-selection cells in `logistic_model_training_and_evaluation.ipynb`, including the artifact-saving cell, to regenerate it. Older artifacts without `release_type` must be retrained.

