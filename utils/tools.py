import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from prettytable import PrettyTable

def calc_IOU(preds: np.array, labels: np.array, EPSILON=1e-8)->float:
    intersection = np.sum((preds==1) & (labels==1))
    union = np.sum((preds==1) | (labels==1))

    return intersection/(union + EPSILON)

def count_params(model):
    param_count = 0
    for param in model.parameters():
        param_count += param.view(-1).size()[0]
    return param_count

def print_params(model):
    table = PrettyTable(["Modules", "Parameters"])
    total_params = 0
    for name, parameter in model.named_parameters():
        if not parameter.requires_grad:
            continue
        params = parameter.numel()
        table.add_row([name, params])
        total_params += params
    print(table)
    print(f"Total Trainable Params: {total_params}")
    return total_params

def draw_results(path: str, figsize=(10, 10), out: str=None):
    results = pd.read_csv(path)
    fig, axes = plt.subplots(2, 2, figsize=figsize)
    
    axes[0, 0].plot(results["Train losses"])
    axes[0, 0].plot(results["Test losses"])
    axes[0, 0].legend(labels=["Train loss", "Test loss"])
    axes[0, 0].set_title("Loss")

    axes[0, 1].plot(results["IOU"])
    axes[0, 1].set_title("IOU")

    axes[1, 0].plot(results["Precision"])
    axes[1, 0].plot(results["Recall"])
    axes[1, 0].legend(labels=["Precision", "Recall"])
    axes[1, 0].set_title("Precision & recall")

    axes[1, 1].plot(results["F1"])
    axes[1, 1].set_title("F1")
    
    if out:
        fig.savefig(out)
        
    plt.show()
    