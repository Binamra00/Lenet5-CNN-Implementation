import torch
from model.lenet5 import LeNet5
from utils import get_mnist_loaders
from utils import compute_metrics
from utils import plot_learning_curves, plot_confusion_matrix
import os
import pandas as pd


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[INFO] Using device: {device} for analysis")

    # Load model
    print("[INFO] Loading trained model...")
    model = LeNet5().to(device)
    model.load_state_dict(torch.load("outputs/models/lenet5.pth"))
    model.eval()

    # Load training metrics
    print("[INFO] Loading training metrics...")
    metrics_data = torch.load("outputs/metrics/metrics.pth")
    train_losses = metrics_data["train_losses"]
    val_losses = metrics_data["val_losses"]
    train_accs = metrics_data["train_accs"]
    val_accs = metrics_data["val_accs"]

    # Create output folders
    os.makedirs("outputs/plots", exist_ok=True)
    os.makedirs("outputs/metrics", exist_ok=True)

    # Plot learning curves
    print("[INFO] Generating learning curve plots...")
    plot_learning_curves(train_losses, val_losses, ylabel="Loss", title="Loss Curve",
                         save_path="outputs/plots/loss_curve.png")
    plot_learning_curves(train_accs, val_accs, ylabel="Accuracy", title="Accuracy Curve",
                         save_path="outputs/plots/accuracy_curve.png")

    # Evaluate on test set
    print("[INFO] Evaluating model on test set...")
    _, test_loader = get_mnist_loaders(batch_size=64)
    all_preds, all_labels = [], []

    with torch.no_grad():
        for images, labels in test_loader:
            images, labels = images.to(device), labels.to(device)
            outputs = model(images)
            predicted = outputs.argmax(dim=1)
            all_preds.append(predicted)
            all_labels.append(labels)

    all_preds = torch.cat(all_preds)
    all_labels = torch.cat(all_labels)

    metrics = compute_metrics(all_labels, all_preds)

    # Save confusion matrix plot
    print("[INFO] Generating confusion matrix plot...")
    plot_confusion_matrix(metrics["confusion_matrix"], labels=list(range(10)),
                          save_path="outputs/plots/confusion_matrix.png")

    # Save test metrics
    torch.save(metrics, "outputs/metrics/test_metrics.pth")

    print("\n[INFO] Generating training log table...")

    df = pd.DataFrame({
        'Epoch': range(1, len(train_losses) + 1),
        'Train Loss': train_losses,
        'Train Accuracy': train_accs,
        'Validation Loss': val_losses,
        'Validation Accuracy': val_accs
    })

    # Index for cleaner printing
    df = df.set_index('Epoch')

    df.to_csv("outputs/metrics/training_log.csv")

    print("\n[INFO] Analysis complete. Plots and metrics saved in 'outputs/' folder.")