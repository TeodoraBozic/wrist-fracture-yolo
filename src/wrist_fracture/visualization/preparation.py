"""Comparable original/converted panels and overlays at native image geometry."""

import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
import numpy as np
from PIL import Image

from wrist_fracture.data.image_eda import ImageStore, box_to_pixels


def conversion_comparison(selected, destination):
    """Fixed full-range display, no automatic windowing in either column."""
    if selected.empty:
        return None
    fig, axes = plt.subplots(len(selected), 2, figsize=(9, 3.8 * len(selected)), squeeze=False)
    with ImageStore() as store:
        for (left, right), row in zip(axes, selected.to_dict('records')):
            original, _ = store.decode(row)
            path = destination / 'images' / row['split'] / f"{row['filestem']}.png"
            with Image.open(path) as image:
                converted = np.array(image)
            left.imshow(original, cmap='gray', vmin=0, vmax=65535, interpolation='nearest')
            right.imshow(converted, cmap='gray', vmin=0, vmax=255, interpolation='nearest')
            left.set_title(f"Original · 16 bita\n{row['filestem']}", fontsize=9)
            right.set_title(f"Konverzija · 8 bita · {row['split']}\n"
                            f"{original.shape[1]} × {original.shape[0]} px", fontsize=9)
            left.axis('off')
            right.axis('off')
    fig.suptitle('Isti opseg sivih tonova; bez percentilnog skaliranja za prikaz')
    fig.tight_layout(rect=(0, 0, 1, .97))
    return fig


def prepared_gallery(selected, destination):
    """Read exported labels, so overlays verify the actual training artifacts."""
    if selected.empty:
        return None
    columns = 3
    rows = (len(selected) + columns - 1) // columns
    fig, axes = plt.subplots(rows, columns, figsize=(12, 4 * rows), squeeze=False)
    for ax, row in zip(axes.flat, selected.to_dict('records')):
        image_path = destination / 'images' / row['split'] / f"{row['filestem']}.png"
        label_path = destination / 'labels' / row['split'] / f"{row['filestem']}.txt"
        with Image.open(image_path) as image:
            pixels = np.array(image)
        height, width = pixels.shape
        ax.imshow(pixels, cmap='gray', vmin=0, vmax=255, extent=(0, width, height, 0))
        lines = label_path.read_text('utf-8').splitlines()
        for line in lines:
            _, *coordinates = line.split()
            x0, y0, x1, y1 = box_to_pixels(*map(float, coordinates), width, height)
            ax.add_patch(Rectangle((x0, y0), x1 - x0, y1 - y0,
                                   fill=False, edgecolor='tab:orange', linewidth=1.5))
        ax.set_title(f"{row['split']} · {len(lines)} okvira · klasa 0\n{row['filestem']}", fontsize=9)
        ax.axis('off')
    for ax in list(axes.flat)[len(selected):]:
        ax.axis('off')
    fig.suptitle('Konačne slike i anotacije · fracture (ID 0)')
    fig.tight_layout(rect=(0, 0, 1, .96))
    return fig
