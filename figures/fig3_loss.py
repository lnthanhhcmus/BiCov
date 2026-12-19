"""Fig. 3 of the BiCoV paper: training and validation loss per epoch (mean of five seeds, thin lines = single runs).

Program: Python 3 with matplotlib and pandas (pip install matplotlib pandas).
Run:     python fig3_loss.py            (reads fig3_loss_data.csv next to this script, writes Fig3_loss.png there)
Data:    fig3_loss_data.csv has one row per dataset, seed and epoch, taken from metrics.json of the runs
         msvd_cxn3_s1..s5 and msrvtt_cxn3_s1..s5 (final model).
The two curves differ in line style and marker, so the figure stays readable in greyscale.
"""
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import pandas as pd

here = Path(__file__).resolve().parent
d = pd.read_csv(here / 'fig3_loss_data.csv')
plt.rcParams.update({'font.size': 9, 'axes.labelsize': 9, 'axes.titlesize': 9, 'xtick.labelsize': 7, 'ytick.labelsize': 7,
                     'axes.spines.top': False, 'axes.spines.right': False, 'axes.titlelocation': 'left',
                     'xtick.direction': 'out', 'ytick.direction': 'out', 'savefig.bbox': 'tight'})
COL = {'train_loss': '#0072B2', 'val_loss': '#D55E00'}
fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.7))
for ax, ds, letter in zip(axes, ['MSVD', 'MSR-VTT'], 'ab'):
    x = d[d.dataset == ds]
    for col, ls, mk, name in (('train_loss', '-', 'o', 'Training'), ('val_loss', '--', 's', 'Validation')):
        for _, run in x.groupby('seed'):
            ax.plot(run.epoch, run[col], color=COL[col], lw=0.6, alpha=0.3, ls=ls)
        m = x.groupby('epoch')[col].mean()
        ax.plot(m.index, m.values, color=COL[col], lw=1.5, ls=ls, marker=mk, ms=3.5)
        ax.text(m.index[-1] + 0.3, m.values[-1], name, color=COL[col], va='center', fontsize=9)
    ax.set_title(ds); ax.set_xlabel('Epoch'); ax.set_xticks(range(1, 16, 2)); ax.margins(0.05); ax.set_xlim(0.4, 18.6)
    ax.text(-0.18, 1.02, letter, transform=ax.transAxes, fontweight='bold', fontsize=10)
axes[0].set_ylabel('Loss')
fig.subplots_adjust(wspace=0.28)
fig.savefig(here / 'Fig3_loss.png', dpi=600)
print('saved', here / 'Fig3_loss.png')
