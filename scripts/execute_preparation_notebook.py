"""Execute preparation from the project root and retain partial outputs on failure."""

from pathlib import Path
import nbformat
from nbclient import NotebookClient

root = Path(__file__).resolve().parents[1]
path = root / 'notebooks/04_data_preparation.ipynb'
notebook = nbformat.read(path, 4)


def started(cell, cell_index, **kwargs):
    print(f'Ćelija {cell_index}: {cell.source.splitlines()[0][:100]}', flush=True)


client = NotebookClient(notebook, timeout=None, kernel_name='python3',
                        resources={'metadata': {'path': str(root)}}, on_cell_start=started)
try:
    client.execute()
finally:
    nbformat.write(notebook, path)
print('Notebook je izvršen i sačuvan.', flush=True)
