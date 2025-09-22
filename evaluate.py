import joblib
import os
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from pathlib import Path
import sys

# Include the root directory in the module search path
PACKAGE_ROOT = Path(os.path.abspath(os.path.dirname(__file__))).parent
sys.path.append(str(PACKAGE_ROOT))

from my_model.config import config
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
)


# -----------------------
# 1. Load the saved model
# -----------------------
model_path = os.path.join(config.SAVE_MODEL_PATH, config.MODEL_NAME)
print(f"Loading model from: {model_path}")

model = joblib.load(model_path)
print("Model loaded successfully.")


# -----------------------------------
# 2. Load your test dataset directly
# -----------------------------------
test_filepath = os.path.join(config.DATAPATH, config.TEST_FILE)
test_df = pd.read_csv(test_filepath)
test_df.columns = [c.strip() for c in test_df.columns]  # Clean column names

X_test = test_df.drop(columns=[config.TARGET])
y_test = test_df[config.TARGET]

# Clean labels: strip spaces
y_test = y_test.str.strip()

print(f"Test data loaded. Shape: {X_test.shape}")


# ---------------------------
# 3. Predict and evaluate
# ---------------------------
y_pred = model.predict(X_test)

# If predictions are strings, strip spaces as well
if isinstance(y_pred[0], str):
    y_pred = pd.Series(y_pred).str.strip()

# Map string labels to 0 and 1 for y_test and y_pred
label_mapping = {'Approved': 1, 'Rejected': 0}  # adjust keys if your labels differ

y_test_mapped = y_test.map(label_mapping)
y_pred_mapped = pd.Series(y_pred).map(label_mapping)

print("Evaluation Metrics:")
print("-------------------")
print("Accuracy:", accuracy_score(y_test_mapped, y_pred_mapped))
print("Precision:", precision_score(y_test_mapped, y_pred_mapped))
print("Recall:", recall_score(y_test_mapped, y_pred_mapped))
print("F1 Score:", f1_score(y_test_mapped, y_pred_mapped))
print("\nClassification Report:")
print(classification_report(y_test_mapped, y_pred_mapped))


# ---------------------------
# 4. Confusion Matrix Plot
# ---------------------------
cm = confusion_matrix(y_test_mapped, y_pred_mapped)

plt.figure(figsize=(6, 5))
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", cbar=False,
            xticklabels=["Pred Rejected (0)", "Pred Approved (1)"],
            yticklabels=["Actual Rejected (0)", "Actual Approved (1)"])
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.title("Confusion Matrix")
plt.tight_layout()
plt.show()
