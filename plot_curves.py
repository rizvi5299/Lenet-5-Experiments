from pathlib import Path
import matplotlib.pyplot as plt
import pandas as pd


def plot_curves():
    # compare the two extra runs on the first MNIST validation fold
    models = [
        ('best', 'Best (GELU + learned pooling)', '#165679', 'o-'),
        ('control', 'Control (scaled tanh + learned pooling)', '#b54620', 's--'),
    ]
    style = {'font.size': 7.6, 'axes.spines.top': False, 'axes.spines.right': False}
    with plt.rc_context(style):
        fig, ax = plt.subplots(figsize=(3.26, 1.72))
        for model, label, color, line in models:
            scores = pd.read_csv(f'results/{model}_fold1.csv', float_precision='round_trip')
            ax.plot(scores.epoch, scores.valid_acc * 100, line, color=color,
                    label=label, markersize=3, linewidth=1.1)

        ax.set(xlabel='Epoch', ylabel='Validation accuracy (%)',
               xticks=range(1, 11), ylim=(94, 99))
        ax.legend(loc='lower right', frameon=False, fontsize=7,
                  handlelength=1.6, handletextpad=0.45, borderaxespad=0.05)
        ax.grid(axis='y', alpha=0.25)
        Path('figures').mkdir(exist_ok=True)
        fig.savefig('figures/curves.png', dpi=400, bbox_inches='tight', pad_inches=0.04)
        plt.close(fig)


if __name__ == '__main__':
    plot_curves()
