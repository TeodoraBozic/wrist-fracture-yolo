"""Grafikoni za notebook evaluacije; podaci i odluke ostaju u eksperimentalnim modulima."""

from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
import pandas as pd
from PIL import Image


def plot_learning_curves(histories: dict[str, Path]):
    figure, axes = plt.subplots(1, 3, figsize=(16, 4))
    for name, path in histories.items():
        frame = pd.read_csv(path)
        frame.columns = frame.columns.str.strip()
        for axis, column in zip(axes, ['metrics/mAP50-95(B)', 'train/box_loss', 'val/box_loss']):
            axis.plot(frame.epoch, frame[column], label=name)
            axis.set(xlabel='Epoha', ylabel=column)
    axes[0].legend()
    figure.tight_layout()
    return figure


def plot_examples(matches: pd.DataFrame, *, kind='FN', limit=4):
    """Zelena: TP, crvena: FP, narandžasta: propuštena stvarna anotacija."""
    selected = matches.loc[matches.kind.eq(kind)].head(limit)
    if selected.empty:
        raise ValueError(f'Nema primera tipa {kind} pri odabranom pragu.')
    figure, axes = plt.subplots(1, len(selected), figsize=(5 * len(selected), 5), squeeze=False)
    for axis, row in zip(axes.flat, selected.itertuples()):
        with Image.open(row.image) as image:
            axis.imshow(image, cmap='gray')
            width, height = image.size
        left, top, right, bottom = row.box
        axis.add_patch(Rectangle((left * width, top * height), (right - left) * width,
                                (bottom - top) * height, fill=False,
                                edgecolor={'TP': 'green', 'FP': 'red', 'FN': 'orange'}[kind], linewidth=2))
        axis.set_title(f'{kind}: {Path(row.image).stem}')
        axis.axis('off')
    figure.tight_layout()
    return figure
