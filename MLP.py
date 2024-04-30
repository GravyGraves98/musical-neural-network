"""
This class is where we can implement Our MPL process and implement pytorch functions.
Everything in this class has been copied over for testing purposes to see if it works
"""
import os

import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
from sklearn.datasets import load_wine
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder, OneHotEncoder
from torch.utils.data import DataLoader, TensorDataset
import pytorch_lightning as pl
from pytorch_lightning.loggers import CSVLogger
import matplotlib.pyplot as plt
import seaborn as sn


class MLP(pl.LightningModule):
    def __init__(self, input_size, hidden_size, output_size, dropout_rate=0.2):
        super(MLP, self).__init__()
        self.fc1 = nn.Linear(input_size, hidden_size)
        self.fc2 = nn.Linear(hidden_size, output_size)
        self.dropout = nn.Dropout(dropout_rate)
        self.tanh = nn.Tanh()   # Changed from nn.Relu() to nn.Tanh()
        self.cost = nn.CrossEntropyLoss()

    def forward(self, x):
        x = self.tanh(self.fc1(x))  # Made a change here to reflect the above Tanh()
        x = self.dropout(x)
        x = self.fc2(x)
        return x

    def evaluate(self, batch, stage=None):
        x, y = batch
        y_hat = self.forward(x)
        loss = self.cost(y_hat, y)
        preds = torch.argmax(y_hat, dim=1)
        acc = (preds == y).float().mean()
        if stage:
            self.log(f"{stage}_loss", loss, on_epoch=True, prog_bar=True, logger=True)  #
            self.log(f"{stage}_acc", acc, on_epoch=True, prog_bar=True, logger=True)
        return loss

    def training_step(self, batch, batch_idx):
        return (self.evaluate(batch, "train"))

    def validation_step(self, batch, batch_idx):
        return (self.evaluate(batch, "val"))

    def test_step(self, batch, batch_idx):
        return (self.evaluate(batch, "test"))

    def on_train_epoch_end(self):
        print(
            f"Train Loss: {self.trainer.callback_metrics['train_loss'].item()}, Train Accuracy: {100 * self.trainer.callback_metrics['train_acc'].item():.2f}%")

    def on_validation_epoch_end(self):
        print(
            f"Validation Loss: {self.trainer.callback_metrics['val_loss'].item()}, Validation Accuracy: {100 * self.trainer.callback_metrics['val_acc'].item():.2f}%")

    def configure_optimizers(self):
        optimizer = optim.Adam(self.parameters(), lr=0.001, weight_decay=0.01)
        return optimizer

    def predict_step(self, batch, batch_idx, dataloader_idx=0):
        x = batch[0]
        return self(x)


# Load and preprocess data
music = pd.read_csv('all_features.csv')
final_test = pd.read_csv('test_features.csv')
# wine = load_wine()
X = music.iloc[:, :-1].values
y_labels = music.iloc[:, -1]
# X, y = wine.data, wine.target

label_encoder = LabelEncoder()
y_encoded = label_encoder.fit_transform(y_labels)

encoder = OneHotEncoder(sparse_output=False)
y_one_hot = encoder.fit_transform(y_labels.to_numpy().reshape(-1, 1))

scaler = StandardScaler()

X_train, X_test_val, y_train_encoded, y_test_encoded \
    = train_test_split(X, y_encoded, test_size=0.2, random_state=42, stratify=y_labels)

X_train = scaler.fit_transform(X_train)
X_test_val = scaler.transform(X_test_val)
X_test, X_val, y_test, y_val = train_test_split(X_test_val, y_test_encoded, test_size=0.5, random_state=42,
                                                stratify=y_test_encoded)

# Create PyTorch datasets and dataloaders
train_dataset = TensorDataset(torch.tensor(X_train, dtype=torch.float32),
                              torch.tensor(y_train_encoded, dtype=torch.long))
val_dataset = TensorDataset(torch.tensor(X_val, dtype=torch.float32), torch.tensor(y_val, dtype=torch.long))
test_dataset = TensorDataset(torch.tensor(X_test, dtype=torch.float32), torch.tensor(y_test, dtype=torch.long))

# originaly 32
batch_size = 32
train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=4)
val_loader = DataLoader(val_dataset, batch_size=batch_size, num_workers=4)
test_loader = DataLoader(test_dataset, batch_size=batch_size, num_workers=4)

# Initialize MLP model
input_size = X_train.shape[1]
hidden_size = 62
output_size = len(np.unique(y_encoded))  # Number of classes

model = MLP(input_size, hidden_size, output_size)
print(model)

# Train the model using PyTorch Lightning Trainer
trainer = pl.Trainer(max_epochs=25, logger=CSVLogger(save_dir="logs/"),
                     log_every_n_steps=10)
trainer.fit(model, train_loader, val_loader)

# Test the model
test1 = trainer.test(model, dataloaders=test_loader)
print("WHERE IS THIS HAPPENING")

# Plot the logs

logs_base_dir = "logs/lightning_logs/"

# Get all subdirectories in the logs directory
subdirs = [os.path.join(logs_base_dir, d) for d in os.listdir(logs_base_dir) if
           os.path.isdir(os.path.join(logs_base_dir, d))]
# Sort subdirectories by creation time
subdirs.sort(key=lambda x: os.path.getmtime(x), reverse=True)

# Assuming the latest training run directory is the one with the most recent timestamp
latest_run_dir = subdirs[0]  # This is the directory of the latest run
latest_metrics_file = os.path.join(latest_run_dir, 'metrics.csv')

# Load the metrics from the latest file
try:
    metrics = pd.read_csv(latest_metrics_file)

    # Handle NaN values by forward filling
    metrics.fillna(method='ffill', inplace=True)

    # Group by 'epoch' and take the mean of the metrics
    grouped_metrics = metrics.groupby('epoch').mean()

    # Plot the aggregated metrics
    plt.figure(figsize=(10, 6))
    grouped_metrics[
        ['train_acc_epoch', 'val_acc', 'train_loss_epoch', 'val_loss']].plot()  # Update with actual column names
    plt.title('Training and Validation Metrics Over Epochs')
    plt.xlabel('Epoch')
    plt.ylabel('Metrics')
    plt.legend(title='Metrics')
    plt.grid(True)
    plt.show()

except FileNotFoundError:
    print(f"No metrics.csv file found in directory {latest_run_dir}")


"""
This portion does the final Test predictions
"""

X_final = final_test.iloc[:, :-1].values
filenames = final_test['filename'].values

X_M_final = scaler.transform(X_final)

final_test_dataset = TensorDataset(torch.tensor(X_M_final, dtype=torch.float32))
final_test_loader = DataLoader(final_test_dataset, batch_size=batch_size)


genres = ['blues', 'classical', 'country', 'disco', 'hiphop', 'jazz', 'metal', 'pop', 'reggae', 'rock']
# Predict genres
model.eval()  # Set the model to evaluation mode
predictions = []
with torch.no_grad():
    for batch in final_test_loader:
        outputs = model.predict_step(batch, None)
        _, predicted_indices = torch.max(outputs, 1)
        predictions.extend(predicted_indices.cpu().numpy())

# Convert numeric indices to genre names using the genres list
predicted_labels = [genres[idx] for idx in predictions]

# Save predictions to CSV
predictions_df = pd.DataFrame({
    'id': filenames,
    'class': predicted_labels
})
predictions_df.to_csv('predictions.csv', index=False)
print("Predictions saved to predictions.csv")


