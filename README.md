# LeNet-5 Implementation in PyTorch

This project is a complete, from-scratch implementation of the LeNet-5 Convolutional Neural Network (CNN) for the CSE-6363 Machine Learning assignment. The model is trained and evaluated on the MNIST dataset.

The entire pipeline is built with modularity in mind, separating data loading, model architecture, training, and analysis into distinct, easy-to-understand scripts.

## Project Structure

The project is organized into a clean and reusable structure:

```
project_root/
├── main.py               # Main entry point to run the full pipeline
├── train.py              # Script for handling the model training loop
├── test.py               # Script for evaluating the model and generating analysis
│
├── models/
│   ├── __init__.py       # Makes 'models' a Python package
│   └── lenet5.py         # Contains the LeNet5 nn.Module class
│
├── utils/
│   ├── __init__.py       # Makes 'utils' a Python package
│   ├── data_loader.py    # Handles loading and transforming the MNIST dataset
│   ├── metrics.py        # Computes evaluation metrics (accuracy, precision, etc.)
│   └── visualization.py  # Generates plots for loss, accuracy, and confusion matrix
│
├── outputs/              # Directory where all results are saved
│   ├── models/           # Stores the trained model weights (lenet5.pth)
│   ├── metrics/          # Stores training history and test metrics
│   └── plots/            # Stores all generated .png figures
│
└── requirements.txt      # Project dependencies
```

## Requirements

The project relies on several key Python libraries. You can install all of them using the provided `requirements.txt` file.

*   `torch` (PyTorch)
*   `torchvision`
*   `scikit-learn` (for metrics)
*   `pandas` (for analysis report)
*   `seaborn` & `matplotlib` (for plotting)

## Installation & Setup

### 1\. Clone the repository (or unzip the submission folder):

```
git clone [your-repo-url]
cd [project-folder]
```

### 2\. Create a virtual environment (Recommended):

```
python -m venv venv
source venv/bin/activate  # On Windows: .\\venv\\Scripts\\activate
```

### 3\. Install the required packages:

```
pip install -r requirements.txt
```

## How to Run the Project

The entire pipeline (training and analysis) can be run with a single command from the root directory:

```
python main.py
```

### What This Command Does:

**1\. \`\[PIPELINE\] Starting full pipeline...\`**

#### Training (`train.py`):

*   Loads the MNIST dataset.
*   Initializes the LeNet5 model.
*   Trains the model for 30 epochs, printing the loss and accuracy for each epoch to the console.
*   Saves the final trained model to `outputs/models/lenet5.pth`.
*   Saves the complete training history (losses, accuracies) to `outputs/metrics/metrics.pth`.

#### Analysis (`test.py`):

*   Loads the saved `lenet5.pth` model and `metrics.pth` history.
*   Generates and saves the learning curve plots (`loss_curve.png`, `accuracy_curve.png`) to `outputs/plots/`.
*   Evaluates the model on the 10,000-sample test set.
*   Generates and saves the confusion matrix to `outputs/plots/confusion_matrix.png`.
*   Calculates and saves the final test metrics to `outputs/metrics/test_metrics.pth`.
*   Prints a final, formatted table of the epoch-by-epoch training log to the console and saves it to `outputs/metrics/training_log.csv`.

## Expected Output

After the script finishes, the `outputs/` directory will be fully populated with all results, ready for review.

```
outputs/
├── models/
│   └── lenet5.pth
├── metrics/
│   ├── metrics.pth
│   ├── test_metrics.pth
│   └── training_log.csv
└── plots/
    ├── accuracy_curve.png
    ├── confusion_matrix.png
    └── loss_curve.png
```