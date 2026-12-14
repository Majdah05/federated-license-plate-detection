"""Rebuild the two held-out detection test sets from their public sources.

The repository ships only the manifests (which source images were sampled). This script
copies those exact images from local clones of the source datasets and writes YOLO labels,
then zips each set in the layout the notebooks expect:

    ALPR_test_set_v1.zip            ealpr_egypt (50) + openalpr_us (50)
    ALPR_test_set_v2_new_regions.zip openalpr_eu (50) + openalpr_br (50)

Usage:
    git clone https://github.com/ahmedramadan96/EALPR
    git clone https://github.com/openalpr/benchmarks
    python scripts/build_test_sets.py --ealpr EALPR --openalpr benchmarks --out build

Labels are YOLO format, one line per plate: `0 cx cy w h` (normalized to 0-1).
"""
import argparse
import csv
import shutil
import zipfile
from pathlib import Path

from PIL import Image

HERE = Path(__file__).resolve().parent.parent
MANIFESTS = {
    'ALPR_test_set_v1': HERE / 'data' / 'test_sets' / 'v1' / 'manifest.csv',
    'ALPR_test_set_v2_new_regions': HERE / 'data' / 'test_sets' / 'v2' / 'manifest.csv',
}
OPENALPR_GROUPS = {'openalpr_us': 'us', 'openalpr_eu': 'eu', 'openalpr_br': 'br'}

DATA_YAML = (
    "# Test-only set. Do NOT use for training or threshold tuning.\n"
    "path: .\n"
    "train: images  # placeholder; this set is never trained on\n"
    "val: images\n"
    "test: images\n"
    "names:\n  0: license_plate\n"
)


def ealpr_dirs(root: Path):
    base = root / 'EALPR Vechicles dataset'  # spelling as in the upstream repository
    return base / 'Vehicles', base / 'Vehicles Labeling'


def openalpr_label(src_dir: Path, image_name: str):
    """OpenALPR stores `file x y w h text` in pixels in a .txt next to the image."""
    for txt in src_dir.glob('*.txt'):
        rows = [l.split('\t') for l in txt.read_text().splitlines() if l.strip()]
        if len(rows) == 1 and len(rows[0]) >= 6 and rows[0][0] == image_name:
            _, x, y, w, h = rows[0][:5]
            W, H = Image.open(src_dir / image_name).size
            x, y, w, h = map(float, (x, y, w, h))
            return [f'0 {(x + w / 2) / W:.6f} {(y + h / 2) / H:.6f} {w / W:.6f} {h / H:.6f}']
    raise FileNotFoundError(f'No OpenALPR label for {image_name} in {src_dir}')


def build(name: str, manifest: Path, ealpr: Path, openalpr: Path, out: Path):
    dest = out / name
    if dest.exists():
        shutil.rmtree(dest)
    ealpr_img, ealpr_lab = ealpr_dirs(ealpr)
    with open(manifest, newline='', encoding='utf-8') as f:
        rows = list(csv.DictReader(f))
    for r in rows:
        group, image, source = r['group'], r['image'], r['source_file']
        if group == 'ealpr_egypt':
            src = ealpr_img / source
            lines = [l.strip() for l in (ealpr_lab / f'{Path(source).stem}.txt').read_text().splitlines() if l.strip()]
        elif group in OPENALPR_GROUPS:
            src_dir = openalpr / 'endtoend' / OPENALPR_GROUPS[group]
            src = src_dir / source
            lines = openalpr_label(src_dir, source)
        else:
            raise ValueError(f'Unknown group {group}')
        (dest / 'images' / group).mkdir(parents=True, exist_ok=True)
        (dest / 'labels' / group).mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dest / 'images' / group / image)
        (dest / 'labels' / group / f'{Path(image).stem}.txt').write_text('\n'.join(lines) + '\n')
    shutil.copy2(manifest, dest / 'manifest.csv')
    (dest / 'data.yaml').write_text(DATA_YAML)
    zpath = out / f'{name}.zip'
    with zipfile.ZipFile(zpath, 'w', zipfile.ZIP_DEFLATED) as z:
        for p in sorted(dest.rglob('*')):
            z.write(p, p.relative_to(out))
    print(f'{name}: {len(rows)} images -> {zpath}')


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--ealpr', type=Path, required=True, help='local clone of github.com/ahmedramadan96/EALPR')
    ap.add_argument('--openalpr', type=Path, required=True, help='local clone of github.com/openalpr/benchmarks')
    ap.add_argument('--out', type=Path, default=Path('build'))
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    for name, manifest in MANIFESTS.items():
        build(name, manifest, a.ealpr, a.openalpr, a.out)


if __name__ == '__main__':
    main()
