"""Allocate ordered artifact folders without clocks or opaque content hashes."""
from pathlib import Path


def next_directory(parent):
    parent=Path(parent)
    parent.mkdir(parents=True,exist_ok=True)
    index=max((int(p.name) for p in parent.iterdir() if p.is_dir() and p.name.isdecimal()),default=0)+1
    while True:
        directory=parent/f'{index:06d}'
        try:
            directory.mkdir()
            return directory
        except FileExistsError:
            index+=1
