Pulmonary_Disease_Predictor

Description:
Predicts pulmonary disease using PyTorch. A neural network classifies whether a patient has a pulmonary condition based on 17 health-related features. Includes data preprocessing, model training, and evaluation with accuracy metrics.

Dataset

Custom dataset with 5000+ records containing numeric health parameters and a PULMONARY_DISEASE label (YES/NO).

Model

Input layer: 17 features

Hidden layers: 32 → 16 → 1

Activation: ReLU

Output: Sigmoid with BCE Loss

How to Run



pip install torch pandas scikit-learn


python pulmonary_nn.py
