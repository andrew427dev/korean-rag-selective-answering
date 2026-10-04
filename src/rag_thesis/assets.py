"""공식 고정 리비전의 파일을 적재하기 전에 크기와 해시를 검사합니다."""

import hashlib
from pathlib import Path, PurePosixPath
import re


def _inside(parent: Path, name: str) -> Path:
    path = PurePosixPath(name)
    if not name or path.is_absolute() or '..' in path.parts or '\\' in name:
        raise ValueError('invalid_asset_path')
    target = (parent / name).resolve()
    if parent.resolve() not in target.parents:
        raise ValueError('asset_path_escape')
    return target


def verify_assets(root: Path, manifest: dict) -> dict:
    if manifest.get('schema_version') != 1 or not manifest.get('assets'):
        raise ValueError('invalid_asset_manifest')
    identities, directories = set(), set()
    # 모든 경로와 고정 리비전을 확인한 뒤 큰 파일을 읽습니다.
    for asset in manifest['assets']:
        if not re.fullmatch('[0-9a-f]{40}', asset['revision']):
            raise ValueError('asset_revision_must_be_fixed')
        if asset['id'] in identities or asset['directory'] in directories:
            raise ValueError('duplicate_asset')
        identities.add(asset['id'])
        directories.add(asset['directory'])
        directory = _inside(root, asset['directory'])
        if not asset['files']:
            raise ValueError('empty_asset_files')
        names = set()
        for item in asset['files']:
            if item['path'] in names:
                raise ValueError('duplicate_asset_file')
            names.add(item['path'])
            _inside(directory, item['path'])
            if type(item['size']) is not int or item['size'] < 0:
                raise ValueError('invalid_asset_size')
            if not (re.fullmatch('[0-9a-f]{64}', item.get('sha256', ''))
                    or re.fullmatch('[0-9a-f]{40}', item.get('git_blob_sha1', ''))):
                raise ValueError('invalid_asset_hash')
    results, total = [], 0
    for asset in manifest['assets']:
        directory = _inside(root, asset['directory'])
        result = {key: asset[key] for key in ('id', 'repo', 'repo_type', 'revision', 'license')}
        result['files'] = []
        for item in asset['files']:
            path = _inside(directory, item['path'])
            size = path.stat().st_size
            if size != item['size']:
                raise ValueError(f"size_mismatch:{asset['id']}/{item['path']}")
            sha256 = hashlib.sha256()
            git_sha1 = hashlib.sha1(f'blob {size}\0'.encode('ascii'))
            with path.open('rb') as handle:
                for chunk in iter(lambda: handle.read(1024 * 1024), b''):
                    sha256.update(chunk)
                    git_sha1.update(chunk)
            hashes = {'sha256': sha256.hexdigest(), 'git_blob_sha1': git_sha1.hexdigest()}
            if any(key in item and item[key] != value for key, value in hashes.items()):
                raise ValueError(f"hash_mismatch:{asset['id']}/{item['path']}")
            result['files'].append({'path': item['path'], 'size': size, **hashes})
            total += size
        results.append(result)
    return {'total_bytes': total, 'assets': results}
