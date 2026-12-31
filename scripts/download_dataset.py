"""Download the user-selected public Animals-10 archive and safely extract it."""
from __future__ import annotations

import json
import shutil
import sys
import time
from datetime import datetime
from pathlib import Path
from urllib.request import Request, urlopen
from zipfile import ZipFile
from zoneinfo import ZoneInfo

ROOT = Path(__file__).resolve().parents[1]
URL = 'https://www.kaggle.com/api/v1/datasets/download/alessiocorrado99/animals10'
sys.stdout.reconfigure(encoding='utf-8')


def main():
    folder = ROOT / 'data' / 'downloads'
    folder.mkdir(parents=True, exist_ok=True)
    archive = folder / 'animals10.zip'
    partial = archive.with_suffix('.zip.part')
    output = ROOT / 'data' / 'raw'
    output.mkdir(parents=True, exist_ok=True)
    evidence = ROOT / 'artifacts' / 'evidence'
    evidence.mkdir(parents=True, exist_ok=True)
    started = datetime.now(ZoneInfo('Asia/Ho_Chi_Minh')).isoformat()
    tick = time.perf_counter()
    if not archive.exists():
        request = Request(URL, headers={'User-Agent': 'AnimalLens-course-project/0.1'})
        with urlopen(request, timeout=60) as response:
            first = response.read(1024 * 1024)
            if not first.startswith(b'PK'):
                raise RuntimeError(f'Public endpoint did not return ZIP; HTTP {response.status}. Authentication or browser access may be required.')
            expected = int(response.headers.get('Content-Length', '0'))
            if expected and shutil.disk_usage(folder).free < expected * 3:
                raise RuntimeError('Not enough free space for archive and extracted data.')
            count = len(first)
            milestone = 32 * 1024 * 1024
            with partial.open('wb') as f:
                f.write(first)
                while chunk := response.read(1024 * 1024):
                    f.write(chunk)
                    count += len(chunk)
                    if count >= milestone:
                        print(f'Downloaded {count // (1024*1024)} MiB', flush=True)
                        milestone += 32 * 1024 * 1024
            if expected and count != expected:
                raise RuntimeError(f'Truncated download: expected {expected}, got {count}')
        partial.replace(archive)
    with ZipFile(archive) as z:
        members = z.infolist()
        for member in members:
            target = (output / member.filename).resolve()
            if not target.is_relative_to(output.resolve()):
                raise RuntimeError(f'Unsafe archive path: {member.filename}')
        for i, member in enumerate(members, 1):
            target = output / member.filename
            if member.is_dir():
                target.mkdir(parents=True, exist_ok=True)
            elif not target.exists():
                target.parent.mkdir(parents=True, exist_ok=True)
                with z.open(member) as source, target.open('wb') as dest:
                    shutil.copyfileobj(source, dest)
            elif target.stat().st_size != member.file_size:
                raise RuntimeError(f'Existing extraction differs in size: {member.filename}')
            if i % 5000 == 0:
                print(f'Extracted/checked {i}/{len(members)} members', flush=True)
    result = {'source': URL, 'archive': archive.relative_to(ROOT).as_posix(), 'archive_bytes': archive.stat().st_size, 'extracted_to': output.relative_to(ROOT).as_posix(), 'members': len(members), 'started_at': started, 'finished_at': datetime.now(ZoneInfo('Asia/Ho_Chi_Minh')).isoformat(), 'wall_seconds': round(time.perf_counter()-tick, 3), 'license_note': 'Verify the dataset page license before redistribution; keep the original dataset source in the report.'}
    (evidence / 'dataset_download.json').write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding='utf-8')
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
