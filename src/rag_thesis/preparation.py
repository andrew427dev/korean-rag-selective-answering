"""고정 원본에서 검색용 입력과 표집/채점 정보를 명시적으로 분리합니다."""

from dataclasses import asdict

from .contracts import Candidate, Query
from .data import (SourcePassage, build_corpus, document_id,
                   embedding_length_is_eligible, exclude_validation_overlap)
from .artifacts import read_bundle, write_bundle


def _answers(raw, impossible):
    if isinstance(raw, list):
        if any(not isinstance(a, dict) or set(a) != {'text', 'answer_start'} for a in raw):
            raise ValueError('invalid_answer_items')
        raw = {'text': [a['text'] for a in raw], 'answer_start': [a['answer_start'] for a in raw]}
    if (not isinstance(raw, dict) or set(raw) != {'text', 'answer_start'}
            or not isinstance(raw['text'], list) or not isinstance(raw['answer_start'], list)
            or len(raw['text']) != len(raw['answer_start'])
            or any(not isinstance(t, str) or not t.strip() for t in raw['text'])
            or any(type(n) is not int for n in raw['answer_start'])
            or (not impossible and not raw['text'])):
        raise ValueError('invalid_answers')
    return {'text': list(raw['text']), 'answer_start': list(raw['answer_start'])}


def prepare_records(rows_by_split, count_bge_tokens):
    """count_bge_tokens는 특수 토큰 포함, truncation=False인 토큰 수를 반환합니다.

    생성 길이 적격성·표본 선정은 검색 후 단계에서 처리합니다.
    """
    if set(rows_by_split) != {'train', 'validation'}:
        raise ValueError('expected_train_and_validation')
    passages, candidates, labels, split_of = [], {'train': [], 'validation': []}, [], {}
    for split in ('train', 'validation'):
        for row in rows_by_split[split]:
            required = {'guid', 'question', 'context', 'is_impossible', 'answers'}
            if not isinstance(row, dict) or not required <= set(row):
                raise ValueError('missing_required_fields')
            if any(not isinstance(row[k], str) or not row[k].strip() for k in ('guid', 'question', 'context')):
                raise ValueError('invalid_text_field')
            if type(row['is_impossible']) is not bool:
                raise ValueError('nonboolean_is_impossible')
            if row['guid'] in split_of:
                raise ValueError('duplicate_guid')
            split_of[row['guid']] = split
            query = Query(row['guid'], row['question'], document_id(row['context']))
            candidates[split].append(Candidate(query, row['is_impossible']))
            passages.append(SourcePassage(split, query.query_id, row['context']))
            raw = _answers(row['answers'], row['is_impossible'])
            labels.append({'query_id': query.query_id, 'split': split,
                           'source_doc_id': query.source_doc_id,
                           'is_impossible': row['is_impossible'],
                           'references': [] if row['is_impossible'] else raw['text'],
                           'raw_answers': raw})
    _, overlap = exclude_validation_overlap(candidates['train'], candidates['validation'])
    corpus = build_corpus(passages)
    documents, provenance, document_exclusions, document_lengths = [], [], [], []
    for entry in corpus:
        doc = entry.document
        n = count_bge_tokens(doc.text)
        keep = embedding_length_is_eligible(n)
        document_lengths.append({'doc_id': doc.doc_id, 'bge_tokens': n})
        provenance.append({'doc_id': doc.doc_id, 'normalized_text': entry.normalized_text,
                           'sources': [asdict(s) for s in entry.sources]})
        if keep:
            documents.append(asdict(doc))
        else:
            document_exclusions.append({'doc_id': doc.doc_id, 'bge_tokens': n,
                                        'reasons': ['bge_document_too_long']})
    doc_ids = {d['doc_id'] for d in documents}
    queries, query_exclusions, query_lengths = [], [], []
    counts = {split: {'answerable': 0, 'impossible': 0} for split in candidates}
    all_candidates = sorted(candidates['train'] + candidates['validation'], key=lambda c: c.query.query_id)
    for candidate in all_candidates:
        q = candidate.query
        n = count_bge_tokens(q.question)
        reasons = list(overlap.get(q.query_id, ()))
        if not embedding_length_is_eligible(n):
            reasons.append('bge_query_too_long')
        if q.source_doc_id not in doc_ids:
            reasons.append('source_document_excluded')
        query_lengths.append({'query_id': q.query_id, 'bge_tokens': n})
        if reasons:
            query_exclusions.append({'query_id': q.query_id, 'split': split_of[q.query_id], 'reasons': reasons})
        else:
            queries.append(asdict(q))
            counts[split_of[q.query_id]]['impossible' if candidate.is_impossible else 'answerable'] += 1
    return {'corpus': documents, 'provenance': provenance, 'queries': queries,
            'labels': sorted(labels, key=lambda row: row['query_id']),
            'document_exclusions': document_exclusions, 'query_exclusions': query_exclusions,
            'document_lengths': document_lengths, 'query_lengths': query_lengths,
            'summary': {'input_rows': {s: len(rows_by_split[s]) for s in ('train', 'validation')},
                        'unique_documents_before_length_filter': len(corpus),
                        'eligible_documents': len(documents), 'eligible_queries': counts}}


def prepare_to_directory(rows_by_split, count_bge_tokens, destination, metadata,
                         expected_counts=None):
    expected_counts = expected_counts or {'train': 17554, 'validation': 5841}
    if {s: len(rows) for s, rows in rows_by_split.items()} != expected_counts:
        raise ValueError('source_row_count_mismatch')
    prepared = prepare_records(rows_by_split, count_bge_tokens)
    summary = prepared.pop('summary')
    manifest = write_bundle(destination, prepared, {**metadata, 'summary': summary})
    reread, reread_metadata = read_bundle(destination)
    if reread != prepared or reread_metadata != manifest['metadata']:
        raise ValueError('preparation_roundtrip_mismatch')
    return manifest
