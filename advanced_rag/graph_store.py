"""Small source-pinned relation store with SQL joins and adjacency traversal."""
import argparse
from collections import defaultdict
from dataclasses import asdict
import hashlib
from itertools import islice
import json
from pathlib import Path
import re
import sqlite3
import unicodedata

from .agent import visible_chunk
from .core import parse_markdown


MAX_HOPS = 3
MAX_RESULTS = 5
MAX_PATHS = 4
PAGE = re.compile(r'\b(TC\d+) PDF (\d+)\b')
KEY = re.compile(r'[a-z][a-z0-9_]{0,60}')


def normalize(value):
    return ''.join(unicodedata.normalize('NFKC', value).casefold().split())


def source_chunks(document):
    return parse_markdown(document, lambda text: len(text.encode('utf8')) + 16, 800)


class RelationStore:
    def __init__(self, records, document, chunks):
        records = Path(records)
        document = Path(document).resolve()
        data = json.loads(records.read_text(encoding='utf8'))
        if hashlib.sha256(document.read_bytes()).hexdigest() != data['markdown_sha256']:
            raise ValueError('Relation source Markdown does not match pinned document')
        if not re.fullmatch('[a-f0-9]{64}', data['source_sha256']):
            raise ValueError('Invalid PDF source digest')
        self.source_sha256, self.edition = data['source_sha256'], data['edition']
        self.entities, self.aliases = {}, defaultdict(set)
        self.relations, self.chunks = {}, {}
        self.adjacency = defaultdict(list)
        self.predicates = set()
        if not 1 <= len(data['relations']) <= 500:
            raise ValueError('Expected a small nonempty relation inventory')
        for entity in data['entities']:
            key = entity['id']
            if not KEY.fullmatch(key) or key in self.entities:
                raise ValueError('Duplicate or invalid entity ID')
            self.entities[key] = entity
            for alias in (key, entity['label'], *entity['aliases']):
                if not normalize(alias):
                    raise ValueError('Empty alias')
                self.aliases[normalize(alias)].add(key)
        for alias, candidates in data.get('ambiguous_aliases', {}).items():
            if not normalize(alias) or not set(candidates) <= self.entities.keys() or len(set(candidates)) < 2:
                raise ValueError('Invalid unresolved alias candidates')
            self.aliases[normalize(alias)].update(candidates)

        pages = defaultdict(list)
        for chunk in chunks:
            match = PAGE.search(chunk.section)
            if (match and chunk.kind in {'text', 'table'}
                    and Path(chunk.source).resolve() == document):
                pages[match[1]].append((chunk, int(match[2])))
        for row in data['relations']:
            key, subject, predicate, obj = (row[k] for k in ('id', 'subject', 'predicate', 'object'))
            if (not KEY.fullmatch(key) or not KEY.fullmatch(predicate) or key in self.relations
                    or subject not in self.entities or obj not in self.entities
                    or row['polarity'] not in {'affirmed', 'negative'}
                    or row['method'] != 'manual' or row['review_status'] != 'source_reviewed'
                    or row['assertion'] != 'explicit' or not row['condition'].strip()):
                raise ValueError(f'Invalid reviewed relation: {key}')
            anchors = [row['anchor']] + ([row['continuation']] if row.get('continuation') else [])
            sources = []
            previous = None
            for anchor in anchors:
                matches = [(chunk, page) for chunk, page in pages[row['printed_page']]
                           if anchor.strip() and anchor in chunk.text]
                if len(matches) != 1:
                    raise ValueError(f'Unsupported or ambiguous source quote: {key}')
                chunk, page = matches[0]
                if previous and (chunk.section != previous.section or
                                 not 0 <= chunk.line_start - previous.line_end <= 3):
                    raise ValueError(f'Source spans must be adjacent within a section: {key}')
                visible = visible_chunk(chunk)
                if not visible or anchor not in visible['text']:
                    raise ValueError(f'Unsafe or unavailable source quote: {key}')
                self.chunks[chunk.id] = visible
                sources.append(dict(chunk_id=chunk.id, source=chunk.source, pdf_page=page,
                                    printed_page=row['printed_page'], quote=anchor,
                                    source_sha256=self.source_sha256, edition=self.edition))
                previous = chunk
            self.relations[key] = {k: v for k, v in row.items()
                                   if k not in ('anchor', 'continuation')}
            self.relations[key]['sources'] = sources
            self.adjacency[subject].append(key)
            self.predicates.add(predicate)
        for edges in self.adjacency.values():
            edges.sort()

    @property
    def catalog(self):
        predicate = {'type': 'string', 'enum': sorted(self.predicates)}
        return {'entities': {k: row['label'] for k, row in self.entities.items()},
                'action_schema': {
                    'type': 'object',
                    'properties': {
                        'action': {'type': 'string', 'enum': ['search_graph']},
                        'entity': {'type': 'string', 'minLength': 1, 'maxLength': 100},
                        'paths': {'type': 'array', 'minItems': 1, 'maxItems': MAX_PATHS,
                                  'items': {'type': 'array', 'minItems': 1, 'maxItems': MAX_HOPS,
                                            'items': predicate}},
                        'limit': {'type': 'integer', 'minimum': 1, 'maximum': MAX_RESULTS},
                    },
                    'required': ['action', 'entity', 'paths'], 'additionalProperties': False,
                }}

    def paths_graph(self, subject, predicates):
        def walk(node, depth):
            for key in self.adjacency[node]:
                edge = self.relations[key]
                if edge['predicate'] != predicates[depth]:
                    continue
                if depth + 1 == len(predicates):
                    yield (key,)
                else:
                    for tail in walk(edge['object'], depth + 1):
                        yield (key, *tail)
        return walk(subject, 0)

    def build_flat(self):
        db = sqlite3.connect(':memory:')
        db.execute('CREATE TABLE edges (id TEXT PRIMARY KEY, subject TEXT, predicate TEXT, object TEXT)')
        db.executemany('INSERT INTO edges VALUES (?,?,?,?)', (
            tuple(edge[k] for k in ('id', 'subject', 'predicate', 'object'))
            for edge in self.relations.values()))
        db.execute('CREATE INDEX by_subject_predicate ON edges(subject,predicate)')
        return db

    @staticmethod
    def paths_flat(db, subject, predicates, limit):
        # Only bounded numeric aliases become SQL syntax; all values are bound.
        tables = [f'r{i}' for i in range(len(predicates))]
        fields = ', '.join(f'{table}.id' for table in tables)
        joins = ''.join(f' JOIN edges {table} ON {table}.subject = {tables[i-1]}.object'
                        for i, table in enumerate(tables) if i)
        filters = ''.join(f' AND {table}.predicate = ?' for table in tables)
        return db.execute(f'SELECT {fields} FROM edges r0{joins} WHERE r0.subject = ?'
                          f'{filters} ORDER BY {fields} LIMIT ?', (subject, *predicates, limit))

    def query(self, arguments, flat=None):
        def empty(error, **details):
            return {'chunks': [], 'paths': [], 'error': error, **details}

        if (not isinstance(arguments, dict) or set(arguments) - {'entity', 'paths', 'limit'}
                or not {'entity', 'paths'} <= set(arguments)):
            return empty('invalid_graph_arguments', required=['entity', 'paths'])
        entity, paths = arguments['entity'], arguments['paths']
        limit = arguments.get('limit', MAX_RESULTS)
        if (not isinstance(entity, str) or not 1 <= len(entity.strip()) <= 100
                or not isinstance(paths, list) or not 1 <= len(paths) <= MAX_PATHS
                or type(limit) is not int or not 1 <= limit <= MAX_RESULTS
                or any(not isinstance(path, list) or not 1 <= len(path) <= MAX_HOPS
                       or any(not isinstance(pred, str) for pred in path) for path in paths)):
            return empty('invalid_graph_arguments', max_hops=MAX_HOPS, max_paths=MAX_PATHS,
                         max_results=MAX_RESULTS)
        unknown = sorted({pred for path in paths for pred in path} - self.predicates)
        if unknown:
            return empty('unknown_predicate', unknown=unknown, allowed=sorted(self.predicates))
        candidates = self.aliases.get(normalize(entity), set())
        if not candidates:
            return empty('unknown_entity', note='Coverage is limited; search the original document.')
        if len(candidates) > 1:
            return empty('ambiguous_entity', candidates=[self.entities[key] for key in sorted(candidates)])
        subject = next(iter(candidates))
        found, all_sources = [], {}
        for path in dict.fromkeys(tuple(path) for path in paths):
            if len(found) >= limit:
                break
            remaining = limit - len(found)
            matches = (self.paths_flat(flat, subject, path, remaining) if flat is not None
                       else islice(self.paths_graph(subject, path), remaining))
            for keys in matches:
                edges = []
                for key in keys:
                    edge = self.relations[key]
                    edges.append({**edge, 'subject_label': self.entities[edge['subject']]['label'],
                                  'object_label': self.entities[edge['object']]['label']})
                    for cite in edge['sources']:
                        all_sources[cite['chunk_id']] = self.chunks[cite['chunk_id']]
                found.append(edges)
        return {'paths': found, 'chunks': list(all_sources.values()),
                'error': None if found else 'no_graph_result',
                'note': 'A missing graph path does not establish absence in the manual.'}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('document', type=Path)
    parser.add_argument('records', type=Path)
    parser.add_argument('--build', type=Path, help='Export the validated provenance inventory')
    parser.add_argument('--entity')
    parser.add_argument('--path', action='append', help='Comma-separated predicate IDs; repeat for alternatives')
    parser.add_argument('--method', choices=['flat', 'graph'], default='graph')
    args = parser.parse_args()
    store = RelationStore(args.records, args.document, source_chunks(args.document))
    if args.build:
        with args.build.open('x', encoding='utf8') as stream:
            json.dump({'entities': store.entities, 'relations': store.relations}, stream,
                      ensure_ascii=False, indent=2)
    if args.entity and args.path:
        db = store.build_flat() if args.method == 'flat' else None
        try:
            result = store.query({'entity': args.entity, 'paths': [p.split(',') for p in args.path]}, db)
            print(json.dumps(result, ensure_ascii=False, indent=2))
        finally:
            if db is not None:
                db.close()
    elif not args.build:
        parser.error('Provide --build or both --entity and --path')


if __name__ == '__main__':
    main()
