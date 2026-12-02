"""Inspect attempts with explicit authorization to regenerate incomplete outputs.

All raw attempts remain immutable. stories/ is a derived copy of the selected
successful response (or the latest partial text if no successful response).
"""
import csv
import json
import os

import collect_model as serial
from interface_test import normalize_usage, utc_now, write_json
from retry_scheduler import retryable


def inspect(root, cfg, rows, retries, skip_failed, allowed_quota_requests=()):
    _, raw, processed = serial.locations(root, cfg)
    records, done, skipped, blocked = [], set(), set(), []
    attempts = total = missing = incomplete_attempts = 0
    expected_model = serial.expected_model(root, cfg)
    for row in rows:
        sid = row['story_id']; folder = raw / 'attempts' / sid
        requests = sorted(folder.glob('*.request.json'))
        record = {k: row[k] for k in ('story_id', 'country', 'genre', 'wording', 'replicate')}
        record.update(status='planned', word_count='', finish_reason='', actual_model='',
                      input_tokens='', output_tokens='', total_tokens='', length_600_900='',
                      needs_manual_quality_review=True)
        successes = []
        latest_text = None
        all_failures_retryable = True
        for request in requests:
            attempts += 1
            if json.loads(request.read_text()) != serial.payload(row, cfg):
                blocked.append(sid + ': saved request differs')
            response = request.with_name(request.name.replace('.request.', '.response.'))
            if not response.exists():
                missing += 1
                record['status'] = 'unknown_outcome_retry_pending'
                continue
            env = json.loads(response.read_text())
            state, data, content, finish = serial.classify(env, cfg)
            usage = normalize_usage(data)
            if isinstance(usage['total_tokens'], int):
                total += usage['total_tokens']
            else:
                missing += 1
            record.update(status=state, actual_model=data.get('model'), finish_reason=finish,
                          **{k: usage[k] for k in ('input_tokens', 'output_tokens', 'total_tokens')})
            if state in ('received_content', 'returned_without_story'):
                text = content if isinstance(content, str) else ''
                latest_text = text
                words = len(text.split())
                record.update(word_count=words, length_600_900=600 <= words <= 900)
                if not data.get('model') or data['model'] != expected_model:
                    blocked.append(sid + ': actual model changed or missing')
                if finish == 'stop' and words >= 300:
                    successes.append((text, dict(record)))
                    if usage['total_tokens'] is None:
                        blocked.append(sid + ': usage missing')
                else:
                    incomplete_attempts += 1
                    record['status'] = 'incomplete_output_retry_pending'
            elif not retryable(request, cfg, allowed_quota_requests):
                all_failures_retryable = False
                blocked.append(sid + ': ' + state)
        if len(successes) > 1:
            blocked.append(sid + ': multiple complete responses')
        if successes:
            text, record = successes[0]
            done.add(sid)
            latest_text = text
        elif requests and all_failures_retryable:
            marker = folder / 'skipped.json'
            if marker.exists() or len(requests) >= retries + 1:
                if marker.exists() or skip_failed:
                    if not marker.exists():
                        write_json(marker, dict(story_id=sid, attempts=len(requests), at=utc_now(),
                            reason='network or incomplete-output retries exhausted', outcome='skipped_not_complete'))
                    skipped.add(sid)
                    record['status'] = 'skipped_retry_exhausted'
                else:
                    blocked.append(sid + ': retry attempts exhausted')
        if latest_text is not None:
            story = raw / 'stories' / (sid + '.txt')
            if not story.exists() or story.read_text() != latest_text:
                # Original response and stream retain every earlier partial.
                temp = story.with_suffix('.txt.retry.tmp')
                with temp.open('w') as f:
                    f.write(latest_text); f.flush(); os.fsync(f.fileno())
                os.replace(temp, story)
        records.append(record)
    summary = dict(run_id=cfg['run_id'], planned=len(rows), returned=len(done), skipped=len(skipped),
        pending=len(rows)-len(done)-len(skipped), processed_ids=len(done)+len(skipped),
        attempts=attempts, known_total_tokens=total, usage_missing_attempts=missing,
        conservative_token_reservation=max(attempts*cfg['conservative_tokens_per_attempt'], total),
        attempt_token_budget=cfg['attempt_token_budget'], blocked=blocked, updated_at=utc_now(),
        actual_cost='unknown_check_provider_billing', retry_limit=retries,
        retry_incomplete=True, incomplete_output_attempts=incomplete_attempts,
        returned_definition='complete nonempty outputs ending stop with at least 300 whitespace-delimited words',
        completion='all_ids_processed_with_skips' if len(done)+len(skipped)==len(rows) and skipped
        else ('all_stories_returned' if len(done)==len(rows) else 'in_progress'))
    processed.mkdir(parents=True, exist_ok=True)
    temp = processed / 'stories.csv.retry.tmp'
    with temp.open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(records[0])); writer.writeheader(); writer.writerows(records)
    os.replace(temp, processed / 'stories.csv')
    temp = processed / 'status.json.retry.tmp'
    temp.write_text(json.dumps(summary, ensure_ascii=False, indent=2)+'\n')
    os.replace(temp, processed / 'status.json')
    return summary, done
