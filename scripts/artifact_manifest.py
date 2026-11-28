"""List large local research artifacts with SHA-256 for external storage."""
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PATTERNS = ('*.parquet', '*.npz', '*.pt', '*.joblib', '*.zip', 'splits.csv')
SKIP = {'__pycache__', '.git'}

def main():
    paths = sorted({p for pattern in PATTERNS for p in ROOT.rglob(pattern)
                    if p.is_file() and not SKIP.intersection(p.parts)})
    rows = []
    for path in paths:
        digest = hashlib.sha256()
        with path.open('rb') as stream:
            for block in iter(lambda: stream.read(8 * 1024 * 1024), b''):
                digest.update(block)
        rows.append({'path': path.relative_to(ROOT).as_posix(),
                     'bytes': path.stat().st_size, 'sha256': digest.hexdigest()})
        print(rows[-1]['path'], rows[-1]['bytes'], flush=True)
    out = ROOT / 'artifact_manifest.json'
    out.write_text(json.dumps({'artifacts': rows}, indent=2) + '\n', encoding='utf-8')
    print('Wrote', out)

if __name__ == '__main__':
    main()
