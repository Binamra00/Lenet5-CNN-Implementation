import torch
import torch.optim as optim
import torch.nn.functional as F
from model.lenet5 import LeNet5
from utils import get_mnist_loaders
import os


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[INFO] Using device: {device}")

    # Load data
    train_loader, test_loader = get_mnist_loaders(batch_size=64)
    print(f"[INFO] Loaded MNIST dataset: {len(train_loader.dataset)} train samples, {len(test_loader.dataset)} test samples.")

    # Initialize model
    model = LeNet5().to(device)

    # Optimizer: Adam
    optimizer = optim.Adam(model.parameters(), lr=0.001)

    # Loss function: Cross-entropy
    criterion = F.cross_entropy

    # Metrics
    train_losses, val_losses = [], []
    train_accs, val_accs = [], []

    epochs = 10
    print(f"[INFO] Starting training for {epochs} epochs using Adam optimizer...")

    for epoch in range(epochs):
        print(f"[EPOCH {epoch+1}/{epochs}] Training...")
        # Training
        model.train()
        total_loss = 0
        correct = 0
        total = 0
        for images, labels in train_loader:
            images, labels = images.to(device), labels.to(device)
            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
            correct += (outputs.argmax(dim=1) == labels).sum().item()
            total += labels.size(0)

        train_loss_epoch = total_loss / len(train_loader)
        train_acc_epoch = correct / total
        train_losses.append(train_loss_epoch)
        train_accs.append(train_acc_epoch)

        # Validation
        model.eval()
        val_loss = 0
        correct = 0
        total = 0
        with torch.no_grad():
            for images, labels in test_loader:
                images, labels = images.to(device), labels.to(device)
                outputs = model(images)
                val_loss += criterion(outputs, labels).item()
                correct += (outputs.argmax(dim=1) == labels).sum().item()
                total += labels.size(0)

        val_loss_epoch = val_loss / len(test_loader)
        val_acc_epoch = correct / total
        val_losses.append(val_loss_epoch)
        val_accs.append(val_acc_epoch)

        print(f"[EPOCH {epoch+1}] Train Loss: {train_loss_epoch:.4f}, Train Acc: {train_acc_epoch:.4f} | "
              f"Val Loss: {val_loss_epoch:.4f}, Val Acc: {val_acc_epoch:.4f}")

    # Save outputs
    os.makedirs("outputs/models", exist_ok=True)
    os.makedirs("outputs/metrics", exist_ok=True)
    torch.save(model.state_dict(), "outputs/models/lenet5.pth")
    torch.save({
        "train_losses": train_losses,
        "train_accs": train_accs,
        "val_losses": val_losses,
        "val_accs": val_accs
    }, "outputs/metrics/metrics.pth")

    print("[INFO] Training complete. Model and metrics saved in 'outputs/' folder.")