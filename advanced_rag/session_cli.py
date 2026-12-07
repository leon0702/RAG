"""Profile, concise output and paired evaluation for the existing ask runtime."""
import json
from pathlib import Path
import re
import time
import uuid

PROFILE = 'nb-h3203'
MODULE = Path(__file__).resolve().parent

STATUS = {
    'answered': '完整回答', 'partial_answer': '部分回答',
    'needs_clarification': '需要釐清', 'insufficient_evidence': '證據不足',
    'unsupported': '能力未支援', 'budget_exhausted': '預算耗盡',
    'execution_error': '執行錯誤',
}


def profile_defaults():
    return {
        'mode': 'full', 'embedding_tokens': 4096,
        'page_manifest': MODULE / '.runtime/m11/tc/assets.json',
        'graph_records': MODULE / 'examples/nb-h3203-relations.json',
        'vision_model': 'qwen2.5vl:3b', 'vision_format': 'schema',
        'max_steps': 4, 'max_tool_calls': 4, 'timeout': 30, 'overall_timeout': 75,
    }


def new_output(suffix):
    directory = MODULE / '.runtime/m4'
    directory.mkdir(parents=True, exist_ok=True)
    return directory / f'{uuid.uuid4().hex}{suffix}'


def categories(result):
    """Presentation only; never changes a tool result or the underlying status."""
    reason = result.get('stop_reason') or ''
    issues = set()
    if result.get('status') == 'budget_exhausted':
        issues.add('預算限制')
    if reason.startswith('evidence_review_'):
        issues.add({
            'evidence_review_timeout': '證據檢查逾時',
            'evidence_review_invalid_output': '證據檢查輸出無效',
            'evidence_review_transport_error': '證據檢查傳輸錯誤',
        }.get(reason, '證據檢查未接受'))
    if result.get('status') in {'insufficient_evidence', 'partial_answer'}:
        issues.add('答案證據不完整')
    for step in result.get('trace', []):
        error = (step.get('error') or '').split(':', 1)[0]
        error_type = step.get('error_type') or (error if not step.get('tool') else '')
        if error in {'no_results', 'no_graph_result', 'unknown_entity', 'section_not_found',
                     'missing_context'}:
            issues.add('搜尋未命中')
        elif error in {'unknown_image_id', 'ambiguous_entity', 'ambiguous_section'}:
            issues.add('定位或歧義')
        elif 'argument' in error:
            issues.add('工具參數無效')
        elif error.startswith('invalid'):
            issues.add('模型或工具輸出契約')
        elif error == 'duplicate_call':
            issues.add('重複呼叫已攔截')
        elif error == 'image_unclear':
            issues.add('圖像無法可靠判讀')
        elif 'budget' in error or 'truncated' in error:
            issues.add('預算限制')
        elif error_type in {'ValueError', 'JSONDecodeError', 'TypeError', 'KeyError', 'AttributeError'}:
            issues.add('模型輸出或引用契約')
        elif error:
            issues.add('工具或傳輸錯誤')
    if result.get('framework_error'):
        issues.add('執行環境錯誤')
    return sorted(issues)


def summarize(result, output):
    stats = result.get('stats', {})
    config = result.get('configuration', {})
    mode = config.get('mode', '')
    lines = [f"問題　{result.get('user_input', '')}",
             f"狀態　{STATUS.get(result['status'], result['status'])}",
             f"答案　{result.get('response') or '（未產生答案）'}",
             f"停止　{result.get('stop_reason') or 'final_response'}",
             f"用量　{stats.get('tool_calls', 0)} 次工具，{stats.get('seconds', 0):.2f} 秒"]
    issues = categories(result)
    if issues:
        lines.append('事件　' + '、'.join(issues))
    if mode in {'agent_m2', 'baseline'}:
        caps = config.get('capabilities', {})
        lines.append('能力　' + ', '.join(f'{name}={value}' for name, value in caps.items()))
    for event in result.get('trace', [])[:8]:
        if event.get('tool'):
            args = json.dumps(event.get('arguments'), ensure_ascii=False)
            count = len(event.get('evidence_ids', []))
            lines.append(f"  {event['tool']} {args[:220]} → {event.get('error') or f'{count} 筆證據'}")
    rows = result.get('checklist', {}).get('requirements') or [
        {**row, 'state': 'unchecked'} for row in result.get('requirements', [])]
    for row in rows:
        lines.append(f"  {row['requirement_id']} [{row['state']}] {row['item']}")
    if not rows and mode == 'baseline':
        lines.append('需求清單　baseline 未執行證據檢查')
    citations = set(result.get('citations', []))
    evidence = result.get('evidence', [])
    cited = [row for row in evidence if row['id'] in citations]
    for row in (cited or evidence[:2]):
        page = row.get('page_image') or {}
        match = re.search(r'\b(TC\d+|封面) PDF (\d+)\b', row['section'])
        location = (f"{page['printed_page']} / PDF {page['pdf_page']}" if page.get('pdf_page') else
                    f'{match[1]} / PDF {match[2]}' if match else row['section'])
        kind = row.get('source_type') or ('page_marker' if row['kind'] == 'image' else 'document_text')
        label = '引用' if row['id'] in citations else '取回樣本'
        # For tables, prefer the cited numeric row if final wording contains its value.
        quote = row['text']
        if row['kind'] == 'table':
            exact = [line for line in quote.splitlines() if any(
                cell.strip() and cell.strip() in result.get('response', '')
                for cell in line.split('|')[1:-1])]
            quote = '\n'.join(exact) if exact else quote
        lines.append(f"  {label} [{kind}] {location} {row['source']} — {' '.join(quote.split())[:180]}")
    if output:
        lines.append(f'詳細 trace　{output}')
    return '\n'.join(lines)


def evaluate(runtime, cases, output, selected=()):
    """Serialize all attempts, exposing only the question and mode to Runtime."""
    names = {case['id'] for case in cases}
    if not cases or len(names) != len(cases) or set(selected) - names:
        raise ValueError('Evaluation cases must be nonempty with unique, known IDs')
    with output.open('x', encoding='utf8') as stream:
        for i, case in enumerate(c for c in cases if not selected or c['id'] in selected):
            for mode in (('baseline', 'agent_m2') if i % 2 == 0 else ('agent_m2', 'baseline')):
                started = time.perf_counter()
                try:
                    result = runtime.run(case['question'], mode)
                except (OSError, ValueError, KeyError, RuntimeError, TypeError) as exc:
                    result = {'status': 'execution_error', 'stop_reason': 'runtime_exception',
                              'user_input': case['question'], 'response': '', 'citations': [],
                              'evidence': [], 'trace': [], 'framework_error': f'{type(exc).__name__}: {exc}',
                              'stats': {'seconds': time.perf_counter()-started, 'tool_calls': 0}}
                stream.write(json.dumps({'case': case, 'mode': mode, 'result': result,
                                         'event_categories': categories(result)}, ensure_ascii=False) + '\n')
                stream.flush()
                print(case['id'], mode, result['status'], result.get('stop_reason'), flush=True)
