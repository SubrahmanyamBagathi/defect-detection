import torch

def accuracy(outputs, labels):
    """Calculate batch accuracy."""
    _, predicted = torch.max(outputs, 1)
    correct = (predicted == labels).sum().item()
    return correct / labels.size(0)

def get_predictions(outputs):
    """Get predicted class indices."""
    _, predicted = torch.max(outputs, 1)
    return predicted