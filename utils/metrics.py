from sklearn.metrics import confusion_matrix, precision_score, recall_score, f1_score, accuracy_score


def compute_metrics(y_true, y_pred):
    y_true = y_true.cpu().numpy()
    y_pred = y_pred.cpu().numpy()

    acc = accuracy_score(y_true, y_pred)
    prec = precision_score(y_true, y_pred, average='macro')
    rec = recall_score(y_true, y_pred, average='macro')
    f1 = f1_score(y_true, y_pred, average='macro')
    cm = confusion_matrix(y_true, y_pred)

    return {'accuracy': acc, 'precision': prec, 'recall': rec, 'f1_score': f1, 'confusion_matrix': cm}
