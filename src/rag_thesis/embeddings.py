"""FP32 임베딩을 완료 shard 단위로 보존하며 설정이 같을 때만 재개합니다."""

from hashlib import sha256
import json
import os
from pathlib import Path
from uuid import uuid4

import numpy as np

from .artifacts import write_json_new


def _vectors(value, rows, dimension):
    if (not isinstance(value, np.ndarray) or value.dtype != np.float32
            or value.shape != (rows, dimension) or not np.isfinite(value).all()
            or not np.allclose(np.linalg.norm(value, axis=1), 1, atol=1e-5, rtol=0)):
        raise ValueError('invalid_embedding_vectors')


def embed_shards(items, encode, destination, config, *, dimension=1024, shard_size=128):
    if (not items or type(dimension) is not int or dimension < 1
            or type(shard_size) is not int or shard_size < 1
            or any(len(row) != 2 or any(not isinstance(s, str) or not s.strip() for s in row) for row in items)
            or len({row[0] for row in items}) != len(items)):
        raise ValueError('invalid_embedding_items_or_shape')
    digest = sha256()
    for row in items:
        digest.update((json.dumps(row, ensure_ascii=False, separators=(',', ':')) + '\n').encode('utf-8'))
    identity = {'schema_version': 1, 'input_sha256': digest.hexdigest(), 'rows': len(items),
                'dimension': dimension, 'shard_size': shard_size, 'config': config}
    serialized = json.dumps(identity, sort_keys=True, ensure_ascii=False, allow_nan=False)
    identity_hash = sha256(serialized.encode('utf-8')).hexdigest()
    destination = Path(destination)
    identity_path = destination / 'identity.json'
    if destination.exists():
        if not identity_path.exists() or json.loads(identity_path.read_text()) != identity:
            raise ValueError('embedding_identity_changed_or_incomplete')
    else:
        destination.mkdir(parents=True, exist_ok=False)
        write_json_new(identity_path, identity)
    shards = []
    for start in range(0, len(items), shard_size):
        chunk = items[start:start + shard_size]
        ids = [row[0] for row in chunk]
        path = destination / f'shard-{start:08d}.npz'
        if path.exists():
            with np.load(path, allow_pickle=False) as archive:
                if set(archive.files) != {'ids', 'vectors', 'identity', 'vectors_sha256'}:
                    raise ValueError('invalid_embedding_shard_fields')
                if archive['ids'].tolist() != ids or archive['identity'].item() != identity_hash:
                    raise ValueError('embedding_shard_identity_mismatch')
                vectors = archive['vectors']
                if sha256(vectors.tobytes(order='C')).hexdigest() != archive['vectors_sha256'].item():
                    raise ValueError('embedding_shard_digest_mismatch')
                _vectors(vectors, len(chunk), dimension)
        else:
            vectors = encode([row[1] for row in chunk])
            _vectors(vectors, len(chunk), dimension)
            temporary = destination / f'.partial-{uuid4().hex}.npz'
            with temporary.open('xb') as handle:
                np.savez(handle, ids=np.asarray(ids), vectors=vectors,
                         identity=np.asarray(identity_hash),
                         vectors_sha256=np.asarray(sha256(vectors.tobytes(order='C')).hexdigest()))
                handle.flush()
                os.fsync(handle.fileno())
            # 완성 파일만 공개하며, 다른 실행이 먼저 쓴 파일은 덮어쓰지 않습니다.
            os.link(temporary, path)
            temporary.unlink()
        shards.append(vectors)
        print(f'임베딩 완료/복원 {start + len(chunk)}/{len(items)}', flush=True)
    return np.concatenate(shards, axis=0)
