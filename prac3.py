import torch
import torch.nn as nn
import torch.optim as optim
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import confusion_matrix, roc_curve, auc
import matplotlib.pyplot as plt
import seaborn as sns

file = "67f168da45518.csv"
data = pd.read_csv(file)

disease_to_label = {"YES": 1, "NO": 0}
data['PULMONARY_DISEASE'] = data['PULMONARY_DISEASE'].map(disease_to_label)

features = ["AGE", "GENDER", "SMOKING", "FINGER_DISCOLORATION", "MENTAL_STRESS",
            "EXPOSURE_TO_POLLUTION", "LONG_TERM_ILLNESS", "ENERGY_LEVEL",
            "IMMUNE_WEAKNESS", "BREATHING_ISSUE", "ALCOHOL_CONSUMPTION",
            "THROAT_DISCOMFORT", "OXYGEN_SATURATION", "CHEST_TIGHTNESS",
            "FAMILY_HISTORY", "SMOKING_FAMILY_HISTORY", "STRESS_IMMUNE"]

X = data[features].values
y = data[["PULMONARY_DISEASE"]].values

scaler = StandardScaler()
X = scaler.fit_transform(X)

X = torch.tensor(X, dtype=torch.float32)
y = torch.tensor(y, dtype=torch.float32)

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

model = nn.Sequential(
    nn.Linear(17, 32),
    nn.ReLU(),
    nn.Linear(32, 16),
    nn.ReLU(),
    nn.Linear(16, 1),
)

pos_weight = torch.tensor([2.0]) 
criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
optimizer = optim.Adam(model.parameters(), lr=0.01)

epochs = 1000

for epoch in range(epochs):
    output = model(X_train)
    loss = criterion(output, y_train)
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()
    if epoch % 100 == 0:
        print(f"EPOCH : {epoch} | LOSS : {loss}")

with torch.no_grad():
    outputs = model(X_test)
    threshold = 0.4
    predictions = (outputs > threshold).float()

    accuracy = (predictions == y_test).sum() / y_test.size(0)
print(f"Test Accuracy: {accuracy * 100:.2f}%")

with torch.no_grad():
    preds = (model(X_test) > 0.4).int().numpy()
    y_true = y_test.int().numpy()

cm = confusion_matrix(y_true, preds)
plt.figure(figsize=(5,5))
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues")
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.title("Confusion Matrix")
plt.show()

with torch.no_grad():
    probs = model(X_test).numpy()
plt.hist(probs, bins=20)
plt.xlabel("Predicted probability")
plt.ylabel("Count")
plt.title("Prediction Probability Distribution")
plt.show()

with torch.no_grad():
    probs = model(X_test).numpy()
fpr, tpr, thresholds = roc_curve(y_true, probs)
roc_auc = auc(fpr, tpr)
plt.plot(fpr, tpr, label=f"AUC = {roc_auc:.2f}")
plt.plot([0,1],[0,1],'--', color='gray')
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("ROC Curve")
plt.legend()
plt.show()
