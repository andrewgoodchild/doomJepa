"""J13 (docs/PREREG.md): J12's training file with the three replay sources swapped for the navigator's walks.

    <venv_lewm>/bin/python jepa/j13_data.py        # -> ext/runs/j8/home/doom13_train.h5, doom13_val.h5

The writer, the 90 % split and the columns are jepa/j8_data.py's. The random sources are read from ext/data and the
walks (jepa/j13_record.py) from ext/data_jepa, through a folder of links, since that writer reads one folder.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import j8_data                                                                # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
LINKS = ROOT / 'ext/runs/j13/sources'
MAPS = ('MAP01', 'MAP02', 'MAP03')

if __name__ == '__main__':
    assert Path('/Volumes/Scratch/doomJepa').is_dir(), 'Scratch is not mounted'
    LINKS.mkdir(parents=True, exist_ok=True)
    for m in MAPS:
        for kind, folder in (('random', ROOT / 'ext/data'), ('nav', ROOT / 'ext/data_jepa')):
            for name in (f'frames_{m}_{kind}.npy', f'meta_{m}_{kind}.npz'):
                link = LINKS / name
                if not link.exists():
                    link.symlink_to((folder / name).resolve())
    j8_data.DATA = LINKS
    j8_data.SOURCES = [f'{m}_{k}' for m in MAPS for k in ('random', 'nav')]
    for part in ('val', 'train'):
        j8_data.write(part, j8_data.OUT / f'doom13_{part}.h5')
