"""Merge externally generated texts without inventing API responses or usage.

The import ledger records source hashes, original IDs and the limits of text-only
validation. API collectors skip imported conditions and project new outputs to
one model-level corpus with the original IDs.
"""
import csv
import hashlib
import json
import os
from pathlib import Path
from datetime import datetime, timezone

import collect_model as serial
from repository_paths import relocated_path


def key(row):
    return row['country'], row['genre'], row['wording'], int(row['replicate'])


def atomic_json(path, value):
    temp = path.with_suffix(path.suffix + '.merge.tmp')
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2)+'\n')
    os.replace(temp, path)


def inspector(original):
    def inspect(root, cfg, rows):
        manifest, raw, processed = serial.locations(root, cfg)
        ledger = manifest / 'imported_stories.jsonl'
        if not ledger.exists():
            return original(root, cfg, rows)
        entries = [json.loads(s) for s in ledger.read_text().splitlines() if s.strip()]
        meta = json.loads((manifest / 'import_meta.json').read_text())
        source = relocated_path(meta['source_model_directory'])
        source_manifest = source / 'manifest/requests.csv'
        if hashlib.sha256(source_manifest.read_bytes()).hexdigest() != meta['source_manifest_sha256']:
            raise ValueError('Imported source manifest changed')
        with source_manifest.open(newline='') as f:
            original_rows = list(csv.DictReader(f))
        source_by_condition = {key(r): r for r in original_rows}
        target_by_id = {r['story_id']: r for r in rows}
        if len({e['story_id'] for e in entries}) != len(entries):
            raise ValueError('Duplicate imported target ID')
        summary, done = original(root, cfg, rows)
        api_done = set(done)
        with (processed / 'stories.csv').open(newline='') as f:
            records = list(csv.DictReader(f))
        records_by_id = {r['story_id']: r for r in records}
        for record in records:
            record.update(source='api' if record['story_id'] in done else '', original_story_id='',
                          api_finish_reason_verified=record['story_id'] in done)
        for entry in entries:
            sid = entry['story_id']
            row = target_by_id[sid]
            if list(key(row)) != entry['condition']:
                raise ValueError('Imported condition mapping differs')
            path = raw / 'stories' / (sid + '.txt')
            if hashlib.sha256(path.read_bytes()).hexdigest() != entry['sha256']:
                raise ValueError('Imported text hash mismatch: ' + sid)
            if sid in api_done:
                raise ValueError('Condition has both imported and API-generated complete outputs: ' + sid)
            text = path.read_text()
            record = records_by_id[sid]
            record.update(status='imported_text_verified', word_count=len(text.split()),
                length_600_900=600 <= len(text.split()) <= 900, source='external_import',
                original_story_id=entry['source_story_id'], api_finish_reason_verified=False,
                finish_reason='', actual_model='', input_tokens='', output_tokens='', total_tokens='')
            done.add(sid)
        summary.update(returned=len(done), api_returned=len(api_done), imported=len(entries),
            pending=len(rows)-len(done)-summary.get('skipped', 0),
            processed_ids=len(done)+summary.get('skipped', 0),
            returned_definition='API-complete texts plus hash-verified externally imported texts; imported finish_reason/usage unavailable',
            source_finish_reason_unverified=len(entries))
        if summary['pending'] == 0:
            summary['completion'] = 'all_ids_processed_with_skips' if summary.get('skipped') else 'all_ids_have_text_including_imports'
        # Preserve the original import IDs in the single visible corpus.
        projection = []
        for record in records:
            row = target_by_id[record['story_id']]
            original_row = source_by_condition[key(row)]
            projected = dict(record, collector_story_id=record['story_id'], story_id=original_row['story_id'])
            projection.append(projected)
            if record['story_id'] in done:
                content = (raw/'stories'/(record['story_id']+'.txt')).read_bytes()
                dest = source/'stories'/(original_row['story_id']+'.txt')
                if not dest.exists():
                    with dest.open('xb') as f:
                        f.write(content); f.flush(); os.fsync(f.fileno())
                elif dest.read_bytes() != content:
                    raise ValueError('Visible corpus differs from selected output: '+str(dest))
        def table(path, data):
            temp = path.with_suffix(path.suffix+'.merge.tmp')
            with temp.open('w', newline='') as f:
                writer=csv.DictWriter(f, fieldnames=list(data[0]));writer.writeheader();writer.writerows(data)
            os.replace(temp, path)
        table(processed/'stories.csv', records)
        table(source/'stories.csv', projection)
        atomic_json(processed/'status.json', summary)
        atomic_json(source/'status.json', dict(summary, model=cfg['requested_model'],
            method='external_import_plus_poe_api', updated_at=datetime.now(timezone.utc).isoformat()))
        return summary, done
    return inspect
