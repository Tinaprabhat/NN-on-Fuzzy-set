# src/neural_network.py (PyTorch version)
import torch
import torch.nn as nn
import torch.optim as optim

class EnergyNet(nn.Module):
    def __init__(self, input_dim, neurons=64, dropout=0.1):
        super(EnergyNet, self).__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, neurons),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(neurons, max(8, neurons // 2)),
            nn.ReLU(),
            nn.Linear(max(8, neurons // 2), 1)
        )

    def forward(self, x):
        return self.net(x)

def train_model(model, X_train, y_train, X_val, y_val, lr=1e-3, epochs=50, batch_size=64):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)

    criterion = nn.MSELoss()
    optimizer = optim.Adam(model.parameters(), lr=lr)

    X_train = torch.tensor(X_train, dtype=torch.float32).to(device)
    y_train = torch.tensor(y_train, dtype=torch.float32).view(-1, 1).to(device)

    X_val = torch.tensor(X_val, dtype=torch.float32).to(device)
    y_val = torch.tensor(y_val, dtype=torch.float32).view(-1, 1).to(device)

    for epoch in range(epochs):
        model.train()
        optimizer.zero_grad()

        pred = model(X_train)
        loss = criterion(pred, y_train)
        loss.backward()
        optimizer.step()

        if epoch % 10 == 0:
            model.eval()
            val_loss = criterion(model(X_val), y_val).item()
            print(f"Epoch {epoch}: Train Loss={loss.item():.5f}, Val Loss={val_loss:.5f}")

    return model
