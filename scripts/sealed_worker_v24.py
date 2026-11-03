"""Run one signed, ephemeral request; never expose research input in argv or scheduler logs."""

import argparse
import json
import os
from pathlib import Path
import resource
import stat
import sys


class FixtureGenerator:
    """Used exclusively by the explicitly synthetic executable mode without any model."""

    def __init__(self):
        self.events = []

    def __call__(self, messages, *, max_new_tokens, timeout_s):
        from rag_thesis.contracts import GenerationResult

        self.events.append({"event": "synthetic_call", "budget": max_new_tokens})
        raw = (
            '{"sufficient": true}'
            if max_new_tokens == 32
            else "synthetic-private-answer"
        )
        return GenerationResult(raw, "eos", 12, 4, 3.5)

    def close(self):
        pass


class FixtureBackend:
    def __init__(self):
        self.events = [{"event": "synthetic_measurement"}]

    def task_inputs(self, q, row):
        from rag_thesis.contracts import Query, Retrieval, ScoredDocument, Document

        query = Query(q, "synthetic-private-question " + q, "fixture-document")
        docs = tuple(
            ScoredDocument(
                Document(str(i), "synthetic-private-passage " + str(i)), score
            )
            for i, score in enumerate((0.86, 0.72, 0.51))
        )
        return query, Retrieval(q, docs, row["retrieval_ms"])

    def measure(self, queries, previous):
        return {
            q: previous.get(
                q,
                {
                    "query_id": q,
                    "retrieval_ms": 2.5,
                    "document_ids": ["0", "1", "2"],
                    "scores": [0.86, 0.72, 0.51],
                    "remeasured_scores": [0.86, 0.72, 0.51],
                },
            )
            for q in queries
        }

    def open_generator(self, rows):
        return FixtureGenerator()


def _public_certificate(path, allowed):
    if (
        not path.is_absolute()
        or path != path.resolve(strict=True)
        or not path.is_relative_to(allowed)
    ):
        raise ValueError("unexpected_public_certificate_path")
    fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    with os.fdopen(fd, "rb") as cert:
        st = os.fstat(fd)
        if (
            not stat.S_ISREG(st.st_mode)
            or st.st_nlink != 1
            or not 0 < st.st_size <= 4000
        ):
            raise ValueError("invalid_public_certificate_file")
        return cert.read(4001)


def private_main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=("school", "synthetic"), required=True)
    parser.add_argument("--spool", type=Path, required=True)
    parser.add_argument("--public-root", type=Path)
    parser.add_argument("--issuer", type=Path, required=True)
    parser.add_argument("--recipient", type=Path, required=True)
    parser.add_argument("--issuer-sha256", required=True)
    parser.add_argument("--recipient-sha256", required=True)
    parser.add_argument("--source-sha256", required=True)
    parser.add_argument("--nonce", required=True)
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    sys.dont_write_bytecode = True
    os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
    os.umask(0o077)
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    if not (stat.S_ISFIFO(os.fstat(0).st_mode) or stat.S_ISSOCK(os.fstat(0).st_mode)):
        raise ValueError("private_stream_required")
    sys.path.insert(0, str(root / "src"))
    from rag_thesis.sealed_worker_v24 import run_sealed_request

    if args.mode == "school":
        from rag_thesis.execution_environment import configure_environment

        configure_environment(root)
        from rag_thesis.execution_v24 import current_job
        from rag_thesis.experiment_io import verify_execution_environment

        current_job(root)
        if (
            not args.public_root
            or args.public_root.parent != root.parent
            or args.public_root == root
            or args.public_root.resolve(strict=True) != args.public_root
            or args.spool.parent != root
            or args.spool.is_symlink()
            or not args.spool.is_dir()
        ):
            raise ValueError("school_paths_invalid")
        from rag_thesis.fresh_pilot_v24 import FRESH_PILOT
        from rag_thesis.protocol_v23 import contained_path, _hash_matches
        from rag_thesis.sealed_basis_v24 import PILOT_SHA

        _hash_matches(contained_path(args.public_root, FRESH_PILOT), PILOT_SHA)
        verify_execution_environment(args.public_root)
        from rag_thesis.sealed_runtime_v24 import SchoolMemoryBackend

        allowed = root
        backend = SchoolMemoryBackend(args.public_root, root)
        openssl = "/usr/bin/openssl"
    else:
        if args.public_root:
            raise ValueError("synthetic_mode_has_no_school_root")
        allowed = (
            Path("/Volumes/HUFS-Thesis/Project/tmp")
            if sys.platform == "darwin"
            else root / "tmp"
        )
        if not args.spool.resolve(strict=True).is_relative_to(allowed):
            raise ValueError("synthetic_spool_must_be_under_project_tmp")
        backend = FixtureBackend()
        openssl = (
            "/opt/homebrew/bin/openssl"
            if sys.platform == "darwin"
            else "/usr/bin/openssl"
        )
    signed = sys.stdin.buffer.read(64 * 1024 * 1024 + 1)
    return run_sealed_request(
        signed,
        spool=args.spool,
        issuer=_public_certificate(args.issuer, allowed),
        recipient=_public_certificate(args.recipient, allowed),
        issuer_sha256=args.issuer_sha256,
        recipient_sha256=args.recipient_sha256,
        source_sha256=args.source_sha256,
        job_nonce=args.nonce,
        mode=args.mode,
        backend=backend,
        openssl=openssl,
    )


def main():
    # Also silence native library/child stderr. Report only a count or a fixed failure string.
    saved = os.dup(1)
    with open(os.devnull, "wb") as sink:
        os.dup2(sink.fileno(), 1)
        os.dup2(sink.fileno(), 2)
    try:
        count = private_main()
        message = {"worker_status": "finished", "terminal_count": count}
        status = 0
    except (Exception, SystemExit):
        message = {"worker_status": "failed"}
        status = 1
    try:
        os.write(saved, (json.dumps(message) + "\n").encode())
    finally:
        os.close(saved)
    return status


if __name__ == "__main__":
    raise SystemExit(main())
