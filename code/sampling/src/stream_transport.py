"""Durable Chat Completions SSE transport; incomplete streams are never success."""
import json
import os
import urllib.error
import urllib.request
from interface_test import redact


def consume_stream(response, output, secret):
    chunks, reasoning, usage = [], [], None
    model = completion_id = finish = None
    done = False
    events = []
    with output.open('x', encoding='utf-8') as log:
        def event(lines):
            nonlocal model, completion_id, finish, usage, done
            if not lines:
                return
            raw = '\n'.join(lines)
            if raw == '[DONE]':
                done = True
                return
            data = json.loads(raw)
            if not isinstance(data, dict) or data.get('error'):
                raise ValueError('Stream returned an error or invalid event; inspect saved SSE')
            if data.get('model'):
                if model is not None and model != data['model']:
                    raise ValueError('Model changed within stream')
                model = data['model']
            completion_id = data.get('id') or completion_id
            if data.get('usage') is not None:
                usage = data['usage']
            choices = data.get('choices') or []
            if choices:
                choice = choices[0]
                delta = choice.get('delta') or {}
                if isinstance(delta.get('content'), str):
                    chunks.append(delta['content'])
                if isinstance(delta.get('reasoning_content'), str):
                    reasoning.append(delta['reasoning_content'])
                if choice.get('finish_reason'):
                    finish = choice['finish_reason']
        try:
            for line in response:
                text = line.decode('utf-8').rstrip('\r\n')
                log.write(redact(text, secret) + '\n')
                log.flush()
                if not text:
                    event(events)
                    events = []
                    if done:
                        break
                elif text.startswith('data:'):
                    events.append(text[5:].lstrip(' '))
            if events:
                event(events)
        finally:
            log.flush()
            os.fsync(log.fileno())
    if not done or not finish or not model:
        raise ValueError('Incomplete stream: missing DONE, finish_reason or model; partial SSE preserved')
    message = dict(role='assistant', content=''.join(chunks))
    if reasoning:
        message['reasoning_content'] = ''.join(reasoning)
    return dict(id=completion_id, model=model, object='chat.completion', usage=usage,
                choices=[dict(index=0, finish_reason=finish, message=message)])


def request_stream(opener, endpoint, secret, data, timeout, output):
    request = urllib.request.Request(endpoint, data=json.dumps(data).encode(),
        headers={'Authorization': 'Bearer ' + secret, 'Content-Type': 'application/json',
                 'Accept': 'text/event-stream'})
    try:
        response = opener.open(request, timeout=timeout)
    except urllib.error.HTTPError as error:
        with error:
            return dict(http_status=error.code, body=redact(error.read().decode('utf-8', errors='replace'), secret),
                        provider_request_id=redact(error.headers.get('x-request-id', ''), secret))
    with response:
        if 'text/event-stream' not in response.headers.get('Content-Type', '').lower():
            # Preserve JSON API errors even if the service ignored stream=true.
            return dict(http_status=response.code,
                body=redact(response.read().decode('utf-8', errors='replace'), secret),
                provider_request_id=redact(response.headers.get('x-request-id', ''), secret))
        result = consume_stream(response, output, secret)
        return dict(http_status=response.code, body=redact(json.dumps(result, ensure_ascii=False), secret),
                    provider_request_id=redact(response.headers.get('x-request-id', ''), secret),
                    transport='sse', stream_file=output.name)
