"""작은 JSONL 산출물 묶음. manifest가 있어야만 완료로 읽습니다."""

from hashlib import sha256
import json
import os
from pathlib import Path
import re


def file_sha256(path):
    digest = sha256()
    with Path(path).open('rb') as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def _name(name):
    if not isinstance(name, str) or not re.fullmatch(r'[a-z][a-z0-9_]*', name):
        raise ValueError('unsafe_artifact_path')


def write_json_new(path, value):
    with Path(path).open('x', encoding='utf-8') as handle:
        json.dump(value, handle, ensure_ascii=False, indent=2, allow_nan=False)
        handle.write('\n')
        handle.flush()
        os.fsync(handle.fileno())


def write_bundle(destination, records, metadata):
    for name in records:
        _name(name)
    destination = Path(destination)
    destination.mkdir(parents=True, exist_ok=False)
    files = {}
    for name, rows in sorted(records.items()):
        path = destination / f'{name}.jsonl'
        count = 0
        with path.open('x', encoding='utf-8') as handle:
            for row in rows:
                handle.write(json.dumps(row, ensure_ascii=False, allow_nan=False, sort_keys=True) + '\n')
                count += 1
            handle.flush()
            os.fsync(handle.fileno())
        files[path.name] = {'rows': count, 'sha256': file_sha256(path), 'bytes': path.stat().st_size}
    manifest = {'schema_version': 1, 'files': files, 'metadata': metadata}
    write_json_new(destination / 'manifest.json', manifest)
    return manifest


def read_bundle(destination):
    destination = Path(destination).resolve()
    manifest = json.loads((destination / 'manifest.json').read_text(encoding='utf-8'))
    if manifest.get('schema_version') != 1 or not isinstance(manifest.get('files'), dict):
        raise ValueError('invalid_bundle_manifest')
    records = {}
    for filename, expected in manifest['files'].items():
        if not filename.endswith('.jsonl'):
            raise ValueError('unsafe_artifact_path')
        _name(filename[:-6])
        path = destination / filename
        if path.is_symlink() or path.resolve().parent != destination:
            raise ValueError('unsafe_artifact_path')
        if file_sha256(path) != expected['sha256'] or path.stat().st_size != expected['bytes']:
            raise ValueError('artifact_hash_mismatch')
        rows = [json.loads(line) for line in path.read_text(encoding='utf-8').splitlines()]
        if len(rows) != expected['rows']:
            raise ValueError('artifact_row_count_mismatch')
        records[filename[:-6]] = rows
    return records, manifest['metadata']
