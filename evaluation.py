"""evaluation.py — plot training / validation loss."""

import matplotlib.pyplot as plt
import numpy as np


def plot_history(history, save_path='training_history.png'):
    hist = history.history if hasattr(history, 'history') else history
    loss = hist.get('loss', [])
    val_loss = hist.get('val_loss', [])
    epochs = np.arange(1, len(loss) + 1)

    plt.figure(figsize=(10, 5))

    plt.subplot(1, 2, 1)
    plt.plot(epochs, loss, label='Train Loss', marker='o', markersize=3)
    if val_loss:
        plt.plot(epochs, val_loss, label='Val Loss', marker='o', markersize=3)
    plt.title('Model Loss (MSE)')
    plt.xlabel('Epoch')
    plt.ylabel('MSE')
    plt.legend()
    plt.grid(True, alpha=0.3)

    plt.subplot(1, 2, 2)
    plt.axis('off')
    lines = [f'Epochs: {len(loss)}']
    if loss:
        lines.append(f'Final train loss: {loss[-1]:.5f}')
    if val_loss:
        lines.append(f'Final val loss: {val_loss[-1]:.5f}')
        lines.append(f'Best val loss: {min(val_loss):.5f}')
    plt.text(0.5, 0.5, '\n'.join(lines), ha='center', va='center', fontsize=12)
    plt.title('Training Summary')

    plt.tight_layout()
    plt.savefig(save_path, dpi=120)
    plt.close()
    print(f'Training history saved as {save_path}')
