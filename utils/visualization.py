import matplotlib.pyplot as plt
import seaborn as sns


def plot_learning_curves(train_values, val_values, ylabel='Loss', xlabel='Epoch', title='Learning Curve', save_path=None):
    plt.figure(figsize=(8,6))
    plt.plot(train_values, label='Train')
    plt.plot(val_values, label='Validation')
    plt.xlabel(xlabel)
    plt.ylabel(ylabel)
    plt.title(title)
    plt.legend()
    if save_path:
        plt.savefig(save_path)
    plt.close()


def plot_confusion_matrix(cm, labels, save_path=None):
    plt.figure(figsize=(8,6))
    sns.heatmap(cm, annot=True, fmt='d', xticklabels=labels, yticklabels=labels, cmap='Blues')
    plt.ylabel('True Label')
    plt.xlabel('Predicted Label')
    if save_path:
        plt.savefig(save_path)
    plt.close()
