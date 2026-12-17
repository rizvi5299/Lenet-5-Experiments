# rebuild the report figures from saved predictions and test images
from pathlib import Path
from plot_curves import plot_curves
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap

r = Path('results')
dest = Path('figures')
dest.mkdir(exist_ok=True)
plt.rcParams.update({'font.size': 8, 'axes.spines.top':False, 'axes.spines.right':False})


def save(name):
    plt.savefig(dest / (name+'.png'), dpi=360, bbox_inches='tight', pad_inches=.04)
    plt.close()

def images(ds):
    from data import load
    return load(ds, train=False)[0][:,0,2:-2,2:-2].numpy()

fig, axes = plt.subplots(2, 10, figsize=(3.4,1.14))
for row, ds in enumerate(['mnist','oracle']):
    codes = np.load(r / (ds+'_original_targets.npy'))
    for label, ax in enumerate(axes[row]):
        ax.imshow(codes[label].reshape(12,7), cmap='gray_r', interpolation='nearest')
        ax.axis('off')
        if row == 0:
            ax.set_title(str(label), fontsize=8, pad=2)
save('targets')

plot_curves()

for ds in ['oracle','mnist']:
    fig, ax = plt.subplots(figsize=(3.05,2.88))
    cm = np.load(r / (ds+'_best_confusion.npy'))
    colors = LinearSegmentedColormap.from_list('scale',['white','#92cede','#114966'])
    error = cm.copy()
    np.fill_diagonal(error,0)
    ax.imshow(error, cmap=colors)
    for i in range(10):
        for j in range(10):
            if i==j or not cm[i,j]:
                continue
            color = 'white' if error[i,j] > error.max()*.65 else '#132e44'
            ax.text(j,i,str(cm[i,j]),ha='center',va='center',color=color,fontsize=7.5)
    ax.set(xticks=range(10), yticks=range(10), xlabel='Predicted class', ylabel='True class')
    ax.spines[['left','bottom']].set_visible(False)
    save(ds+'_confusion')

fig, axes = plt.subplots(2,5, figsize=(3.4,1.78))
for row, ds in enumerate(['mnist','oracle']):
    x = images(ds)
    df = pd.read_csv(r / (ds+'_best_predictions.csv'))
    # choose one example from each of the five most frequent error pairs
    errors = df[df.actual != df.predicted]
    pairs = errors.groupby(['actual','predicted']).size().sort_values(ascending=False,kind='stable')
    for ax, (a,b) in zip(axes[row], pairs.index[:5]):
        idx = errors[(errors.actual==a) & (errors.predicted==b)].index[0]
        ax.imshow(x[idx], cmap='gray_r',interpolation='nearest')
        ax.set_title(f'{a} → {b}',pad=2,fontsize=8)
        ax.axis('off')
plt.subplots_adjust(hspace=.67)
save('errors')
