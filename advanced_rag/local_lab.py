"""Local Streamlit interface for the M4.1 non-agent tools."""
import argparse
from copy import deepcopy
from hashlib import sha256
import json
import os
from pathlib import Path
import re
from time import perf_counter
from urllib.parse import urlsplit
from uuid import uuid4

import streamlit as st

from advanced_rag.ask import RerankerLoadError, Runtime, runtime_arguments
from advanced_rag.core import parse_markdown
from advanced_rag.graph_store import MAX_HOPS, RelationStore, source_chunks
from advanced_rag.local_models import ollama_json
from advanced_rag.manual_tc import TC21_POWER_HEADERS, TC21_SPEC_HEADERS
from advanced_rag.non_agent import (
    CANDIDATE_WIDTHS, DEFAULT_CANDIDATE_WIDTH, DEFAULT_HEADING_PRIORITY, direct, inspect_chunks,
    inspect_page, query_relations, retrieval, same_index_source, structured_chunks, tc21_row_chunks,
)
from advanced_rag.page_assets import PageAssets, sha
from advanced_rag.session_cli import MODULE, profile_defaults


METHODS = ('BM25', 'Dense', 'Hybrid')
LAYOUTS = {'結構分塊': structured_chunks, '現況分塊': parse_markdown}
TC21_INDEXES = {
    '修正後逐列': 'corrected-rows',
    '修正後整表': 'corrected-whole',
    'PR #15 原始整表': 'legacy-whole',
}
LEGACY_INDEX = 'legacy-whole'
BUDGET = 6500
ERRORS = (OSError, ValueError, KeyError, TypeError, RuntimeError, ImportError)
PRACTICE = {
    '自訂': (None, ''),
    '清晰箭頭': (54, 'TC12 插入電源插頭的圖中，粗黑箭頭指向頁面的左邊還是右邊？'),
    '旋鈕計數': (54, 'TC12 中央直排的圖有幾顆大型圓形旋鈕？不計下方小指示燈。'),
    '模糊插腳': (50, '只看 TC8 插頭圖的外輪廓，圖片中插腳朝畫面的哪個方向？'),
}


def config():
    parser = argparse.ArgumentParser(add_help=False)
    runtime_arguments(parser)
    parser.set_defaults(**profile_defaults(), no_checker=True, tc21_index=LEGACY_INDEX, index_source=None)
    return parser.parse_args([])


def fingerprint(path):
    return sha256(path.read_bytes()).hexdigest()


def tc21_manifest_path():
    configured = os.environ.get('RAG_TC21_MANIFEST')
    return Path(configured) if configured else MODULE / '.runtime/tc21-corrected/assets.json'


def corrected_tc21_assets(manifest_path, original):
    assets = PageAssets(manifest_path)
    if assets.source_sha256 != original.source_sha256:
        raise ValueError('TC21 corrected index must refer to the same source PDF')
    lines = set(assets.markdown.read_text(encoding='utf8').splitlines())
    for headers in (TC21_SPEC_HEADERS, TC21_POWER_HEADERS):
        if '| ' + ' | '.join(headers) + ' |' not in lines:
            raise ValueError('TC21 manifest must contain both corrected tables')
    return assets


def lab_chunk_parser(layout, tc21_index, index_source):
    parser = tc21_row_chunks if tc21_index == 'corrected-rows' else LAYOUTS[layout]
    return same_index_source(parser, index_source) if index_source else parser


def invalidate_searches():
    for key in ('search', 'compare'):
        if key in st.session_state:
            st.session_state[key]['signature'] = None


@st.cache_resource(max_entries=3)
def indexed_runtime(settings, layout, manifest_digest, document_digest, model_versions):
    args = argparse.Namespace(**dict(settings))
    assets = PageAssets(args.page_manifest)
    return Runtime(args, [assets.markdown], lab_chunk_parser(layout, args.tc21_index, args.index_source))


@st.cache_data(max_entries=4, show_spinner=False)
def document_chunks(manifest_path, manifest_digest, document_digest, layout, prompt, limit,
                    tc21_index, index_source):
    parser = lab_chunk_parser(layout, tc21_index, index_source)
    return inspect_chunks(PageAssets(manifest_path), parser, prompt, limit)


@st.cache_resource(max_entries=2)
def relation_store(records, document, document_digest, records_digest):
    return RelationStore(records, document, source_chunks(document))


def runtime_for(args, assets, layout):
    text = argparse.Namespace(**vars(args))
    text.graph_records = text.vision_model = None
    rows = ollama_json(args.endpoint, '/api/tags', args.timeout)['models']
    versions = tuple(sorted((r['name'], r['digest']) for r in rows
                            if r['name'] in {args.chat_model, args.embedding_model}))
    return indexed_runtime(tuple(sorted(vars(text).items())), layout,
                           fingerprint(args.page_manifest), fingerprint(assets.markdown), versions)


def current_search(snapshot, signature):
    return snapshot is not None and snapshot['signature'] == signature


def answer_snapshot(runtime, snapshot, signature):
    if not current_search(snapshot, signature):
        raise ValueError('需要重新搜尋')
    row = deepcopy(snapshot['row'])
    started = perf_counter()
    direct(runtime, row)
    row['answer_seconds'] = perf_counter() - started
    row['search_trace_id'] = snapshot['trace_id']
    return row


def safe_error(exc, args):
    if isinstance(exc, RerankerLoadError):
        return ('本機 BGE 無法載入或執行。請依指南確認離線快照檔案與 Python 依賴。'
                f'（{exc}）')
    if isinstance(exc, OSError):
        return '無法連線或讀取資料。請確認 Ollama 服務與 OLLAMA_HOST，或檢查本機資料檔案。'
    if isinstance(exc, ImportError):
        return '缺少 Python 依賴。請在本專案虛擬環境重新執行操作指南的安裝指令。'
    message = str(exc)
    for model in (args.chat_model, args.embedding_model, args.vision_model):
        if model and model in message and ('installed' in message or 'vision' in message):
            return f'模型 {model} 未安裝或缺少必要能力。請檢查既有 Ollama 模型。'
    return '輸入或執行設定無效。請檢查手冊 manifest、索引設定與既有模型。'


def safe_trace(value, args):
    """Keep result details while removing the configured endpoint from error payloads."""
    host = urlsplit(args.endpoint)
    endpoints = (args.endpoint, host.netloc, host.netloc.rsplit('@', 1)[-1], host.hostname)
    credentials = (host.username, host.password)
    if isinstance(value, dict):
        return {key: safe_trace(item, args) for key, item in value.items()}
    if isinstance(value, list):
        return [safe_trace(item, args) for item in value]
    if isinstance(value, str):
        for secret in filter(None, endpoints):
            value = value.replace(secret, '[Ollama endpoint]')
        for secret in filter(None, credentials):
            value = re.sub(r'(?<!\w)' + re.escape(secret) + r'(?!\w)', '[redacted]', value)
    return value


def record(kind, row, args):
    name = f'{kind}-{uuid4().hex}.json'
    path = MODULE / '.runtime' / 'lab' / name
    path.parent.mkdir(parents=True, exist_ok=True)
    clean = safe_trace(row, args)
    with path.open('x', encoding='utf8') as stream:
        json.dump(clean, stream, ensure_ascii=False, indent=2)
        stream.write('\n')
    return name


def trace_panel(name, row, args):
    clean = safe_trace(row, args)
    with st.expander('進階 trace'):
        st.caption(name)
        st.json(clean, expanded=False)
        st.download_button('下載 JSON', json.dumps(clean, ensure_ascii=False, indent=2),
                           file_name=name, mime='application/json', key=f'download-{name}')


def page_label(page):
    return f"{page['printed_page']} · PDF {page['pdf_page']}" if page else '頁碼未標示'


def excerpt(chunk, note=''):
    page = chunk.get('page_image')
    st.caption(f"{page_label(page)} · {chunk.get('section', '')} · {chunk.get('kind', '')}")
    st.caption(f"{chunk.get('source', '')}  ｜  {chunk['id']}")
    if note:
        st.caption(note)
    st.text(chunk['text'])


def evidence_view(row):
    if row['status'] in {'no_results', 'no_context'}:
        st.info('沒有候選結果。' if row['status'] == 'no_results' else '候選因預算或安全過濾未入選。')
    cols = st.columns(4)
    cols[0].metric('索引取得', f"{row['index_acquire_seconds']:.2f} s")
    cols[1].metric('排序', f"{row.get('ranking_seconds', row['retrieval_seconds']):.3f} s")
    cols[2].metric('上下文組裝', f"{row.get('assembly_seconds', 0):.3f} s")
    cols[3].metric('入選正文', f"{row['context_chars']} 字元")
    st.caption(f"索引初次準備 {row['index_setup_seconds']:.2f} s（快取重用時為歷史值）。"
               '不同方法的排名各自解讀。')
    if row.get('tc21_index'):
        mode = next(label for label, value in TC21_INDEXES.items() if value == row['tc21_index'])
        st.caption(f'TC21 索引　{mode}')
    stages = row.get('stages')
    route_ranks = {}
    if stages:
        bm25_ids, dense_ids = stages['bm25_ids'], stages['dense_ids']
        route_ranks = {name: {cid: i for i, cid in enumerate(seq, 1)} for name, seq in
                       (('BM25', bm25_ids), ('Dense', dense_ids))}
        pool = 'RRF 融合' if stages['fusion_applied'] else '單路候選'
        st.caption(f"每路上限 {stages['route_limit']} · BM25 {len(bm25_ids)} · Dense {len(dense_ids)}"
                   f" · 去重聯集 {stages['unique_candidates']} · {pool}保留 {stages['pool_count']}"
                   f" · BGE 送入 {row['reranker_input_count']} · 最終 top {row['k']}")
        st.caption(f"標題提升{'開啟' if row['heading_priority'] else '關閉'} · "
                   '候選 → BGE（選用）→ 標題提升（選用）→ 證據組裝')
    if row.get('reranking') == 'reranked':
        st.caption(f"BGE 已重排 · {row['rerank_seconds']:.3f} s · 首次載入 {row['reranker_load_seconds']:.2f} s")
    elif row.get('reranking') == 'reranker_skipped_token_limit':
        st.warning('BGE 未執行：候選包含超出模型 token 上限的配對，保留原排序規則。')
    ranked, expanded, evidence, skipped = st.tabs(['候選排名', '擴展後內容', '回答輸入', '略過內容'])
    with ranked:
        match = row.get('heading_match')
        if match and match['original_rank'] > 1:
            st.caption(f"唯一章節標題「{match['heading']}」與問題吻合，由標題提升前第 {match['original_rank']} 名提到第一。")
        for chunk in row['ranked']:
            with st.expander(f"#{chunk['rank']} · {page_label(chunk.get('page_image'))} · {chunk['text'][:45]}"):
                routes = ' · '.join(f'{name} #{ranks[chunk["id"]]}' for name, ranks in route_ranks.items()
                                    if chunk['id'] in ranks)
                if stages:
                    score = chunk['rerank_score']
                    suffix = f' · 分數 {score:.4f}' if score is not None else ''
                    st.caption(f'{routes} · 候選池 #{chunk["original_rank"]} · '
                               f'重排後 #{chunk["rerank_rank"]} · 最終 #{chunk["rank"]}{suffix}')
                excerpt(chunk)
    with expanded:
        for chunk in row['expanded']:
            excerpt(chunk)
    with evidence:
        st.caption('此區是直接回答使用的證據。模型收到相同原文與來源欄位。')
        for chunk in row['evidence'].values():
            excerpt(chunk)
    with skipped:
        omitted, quarantined = set(row['omitted_by_budget']), set(row['quarantined'])
        if not omitted and not quarantined:
            st.caption('沒有略過的上下文片段。')
        for chunk in row['expanded']:
            if chunk['id'] in omitted:
                reasons = row.get('budget_omissions', {}).get(chunk['id'], ['上下文預算'])
                excerpt(chunk, '略過原因　' + '、'.join(reasons))
            elif chunk['id'] in quarantined:
                excerpt(chunk, '略過原因　可能包含覆寫指令')


def search_page(args, assets, layout, comparison=False):
    key = 'compare' if comparison else 'search'
    question = st.text_area('問題', placeholder='規格表標示的容積是多少？', key=f'{key}-question',
                            max_chars=500).strip()
    oversized = len(question.encode('utf8')) > 1500
    if oversized:
        st.warning('問題超過 1500 UTF-8 bytes，請縮短後再搜尋。')
    cols = st.columns([2, 1, 2])
    method = 'Hybrid' if comparison else cols[0].selectbox('檢索方法', METHODS, index=2)
    k = cols[1].number_input('Top k', min_value=1, max_value=10, value=5, key=f'{key}-k')
    expand = cols[2].checkbox('相鄰擴展', key=f'{key}-expand')
    with st.expander('進階檢索設定'):
        width = st.selectbox('每路候選上限', CANDIDATE_WIDTHS, index=CANDIDATE_WIDTHS.index(DEFAULT_CANDIDATE_WIDTH),
                             key=f'{key}-width')
        heading = st.checkbox('短標題提升', value=DEFAULT_HEADING_PRIORITY and layout == '結構分塊',
                              key=f'{key}-heading-{layout}')
        rerank = st.checkbox('使用本機 BGE 重排', key=f'{key}-rerank')
    if rerank:
        configured = os.environ.get('RAG_RERANKER_PATH')
        if not configured or not Path(configured).is_dir():
            st.warning('找不到本機 BGE 快照。請設定 RAG_RERANKER_PATH 後重新啟動。')
        args.reranker_path = Path(configured) if configured else None
    valid_reranker = not rerank or bool(args.reranker_path and args.reranker_path.is_dir())

    signature = (question, method, layout, k, expand, width, heading, rerank, fingerprint(args.page_manifest),
                 fingerprint(assets.markdown), tuple(sorted(vars(args).items())), BUDGET)
    snapshot = st.session_state.get(key)
    valid = current_search(snapshot, signature)
    actions = st.columns(2)
    find = actions[0].button('比較三種檢索方法' if comparison else '只搜尋',
                             type='primary', disabled=not question or oversized or not valid_reranker, key=f'{key}-run')
    answer = (not comparison and actions[1].button('根據這批證據回答',
              disabled=not valid or not snapshot['row'].get('evidence')))
    if find:
        st.session_state.pop(key, None)
        snapshot, valid = None, False
        try:
            with st.spinner('準備索引並檢索，請稍候…'):
                started = perf_counter()
                runtime = runtime_for(args, assets, layout)
                acquire = perf_counter() - started
                rows = {}
                for name in METHODS if comparison else (method,):
                    try:
                        row = retrieval(runtime, question, name.lower(), expand, k, args.context_chars, BUDGET,
                                        heading_priority=heading, candidate_width=width)
                        rows[name] = {**row, 'layout': layout, 'index_acquire_seconds': acquire,
                                      'tc21_index': args.tc21_index, 'index_source': args.index_source}
                    except ERRORS as exc:
                        rows[name] = {'status': 'retrieval_error', 'error': safe_error(exc, args)}
                row = rows if comparison else rows[method]
                trace_id = record(key, row, args)
                st.session_state[key] = {'signature': signature, 'row': row, 'trace_id': trace_id,
                                         'runtime': runtime}
            st.rerun()
        except ERRORS as exc:
            failure = {'status': 'index_setup_error', 'error': safe_error(exc, args),
                       'question': question, 'layout': layout, 'method': method}
            st.error(failure['error'])
            try:
                trace_panel(record('search-error', failure, args), failure, args)
            except OSError:
                st.warning('無法寫入 trace。請檢查本機資料目錄的寫入權限。')
    if snapshot and not valid:
        snapshot['signature'] = None
        st.warning('舊結果已過期。重新搜尋後才能使用證據。')
        return
    if not valid:
        return
    if answer:
        with st.spinner('以已取回的證據回答，請稍候…'):
            row = answer_snapshot(snapshot['runtime'], snapshot, signature)
            snapshot['answer'] = (record('answer', row, args), row)
    if not comparison and 'answer' in snapshot:
        name, row = snapshot['answer']
        st.subheader('直接回答')
        if row.get('answer'):
            st.text(row['answer'])
        else:
            st.error(f"回答狀態　{row['status']} · {safe_trace(row.get('error', ''), args)}")
        state = {'answered': '有原文摘錄', 'partial_answer': '部分回答',
                 'insufficient_evidence': '原文不足'}.get(row['status'], row['status'])
        st.caption(f"{state} · {row['answer_seconds']:.2f} s")
        if row.get('citations'):
            st.caption('回答摘錄已核對出自送入的原文，完整性與語意支持度仍需核對。')
        with st.expander('查看引用原文'):
            for chunk in row.get('citations', []):
                excerpt(chunk)
        trace_panel(name, row, args)
    if comparison:
        choice = st.radio('查看排序結果', METHODS, horizontal=True)
        row = snapshot['row'][choice]
    else:
        row = snapshot['row']
    if row.get('error'):
        st.error(row['error'])
    else:
        evidence_view(row)
    trace_panel(snapshot['trace_id'], snapshot['row'], args)


def preview(assets, image_id):
    entry = assets.by_id.get(image_id)
    if not entry:
        return
    try:
        with assets.local_file(entry['asset']).open('rb') as stream:
            png = stream.read(4_000_001)
        if len(png) > 4_000_000 or sha(png) != entry['sha256']:
            st.warning('頁面圖片超過預覽上限或與 manifest 雜湊不符。')
            return
        st.image(png, caption=f'{page_label(entry)} · 頁面預覽', width=480)
    except OSError:
        st.warning('找不到頁面圖片。請依操作指南重新準備本機素材。')


def chunks_page(args, assets, layout):
    chunks = document_chunks(args.page_manifest, fingerprint(args.page_manifest),
                             fingerprint(assets.markdown), layout, args.document_prompt,
                             args.embedding_tokens, args.tc21_index, args.index_source)
    page = st.selectbox('頁碼', [None, *assets.by_page], format_func=lambda p:
                        page_label(assets.by_page[p]) if p else '全部頁碼')
    needle = st.text_input('章節、原文或 chunk ID').strip().casefold()
    matches = {c['id']: c for c in chunks if (not page or
               (c.get('page_image') or {}).get('pdf_page') == page) and
               any(needle in str(c[k]).casefold() for k in ('section', 'text', 'id'))}
    st.caption(f'{len(matches)} 筆分塊')
    if not matches:
        return
    chosen = st.selectbox('選擇分塊', list(matches), format_func=lambda cid:
                         f"{page_label(matches[cid].get('page_image'))} · {matches[cid]['text'][:55]}")
    chunk = matches[chosen]
    excerpt(chunk)
    st.write('父節', chunk['parent_section'])
    st.write('相鄰 ID', ', '.join(chunk['adjacent_ids']) or '無')
    for warning in chunk['warnings']:
        st.warning(warning)
    if st.checkbox('預覽原頁（僅顯示圖片）') and chunk.get('page_image'):
        preview(assets, chunk['page_image']['image_id'])


def image_page(args, assets):
    st.caption('人工選圖的工具練習。旋鈕可能算錯，模糊圖片可能被猜測；JSON 格式有效只代表可解析。')
    exercise = st.selectbox('圖片練習', list(PRACTICE))
    default_page, default_question = PRACTICE[exercise]
    ids = list(assets.by_id)
    if not ids:
        st.info('Manifest 沒有可選圖片。')
        return
    default_id = assets.by_page.get(default_page, {}).get('image_id')
    image_id = st.selectbox('Manifest 頁面', ids, index=ids.index(default_id) if default_id else 0,
                            format_func=lambda key: f'{page_label(assets.by_id[key])} · {key}',
                            key=f'image-page-{exercise}')
    preview(assets, image_id)
    question = st.text_input('要觀察什麼？', value=default_question, key=f'image-q-{exercise}',
                             max_chars=1500).strip()
    signature = (image_id, question, fingerprint(args.page_manifest))
    if st.button('送出原圖給 VLM', disabled=not question, type='primary'):
        with st.spinner('正在讀圖…'):
            try:
                row = inspect_page(args, assets, image_id, question)
            except ERRORS as exc:
                row = {'manual_selection': image_id, 'question': question,
                       'error': safe_error(exc, args), 'inference': []}
            st.session_state.image_result = (signature, record('image', row, args), row)
    saved = st.session_state.get('image_result')
    if saved and saved[0] == signature:
        _, name, row = saved
        observation = row['inference'][0] if row['inference'] else {}
        error = row.get('error') or row.get('result', {}).get('error')
        if error:
            st.warning(safe_trace(error, args))
        st.caption(f"{page_label(assets.by_id[image_id])} · {observation.get('seconds', 0):.2f} s")
        if 'raw_observation' in observation:
            st.json(observation['raw_observation'])
        trace_panel(name, row, args)


def relations_page(args, assets):
    st.caption('有限的人工編製關係。路徑由你指定，無結果不代表手冊沒有相關資訊。')
    version = fingerprint(args.graph_records)
    store = relation_store(args.graph_records, assets.markdown, fingerprint(assets.markdown), version)
    entity = st.selectbox('實體或別名', sorted({a for row in store.entities.values()
                          for a in (row['label'], *row['aliases'])} | set(store.aliases)))
    predicates = st.multiselect('依序選擇 predicate', sorted(store.predicates), max_selections=MAX_HOPS)
    mode = st.radio('查詢方式', ['平面查詢', '圖譜遍歷', '並排比較'], horizontal=True)
    signature = (entity, tuple(predicates), mode, version)
    if st.button('查詢關係', disabled=not predicates, type='primary'):
        with st.spinner('查詢關係與原文…'):
            methods = ('flat', 'graph') if mode == '並排比較' else (
                'flat' if mode == '平面查詢' else 'graph',)
            row = {}
            for method in methods:
                started = perf_counter()
                result = query_relations(store, entity, [predicates], method)
                row[method] = {**result, 'query_seconds': perf_counter() - started}
            row['input'] = {'entity': entity, 'path': predicates, 'records_sha256': version}
            st.session_state.relation_result = (signature, record('relations', row, args), row)
    saved = st.session_state.get('relation_result')
    if saved and saved[0] == signature:
        _, name, row = saved
        methods = [m for m in ('flat', 'graph') if m in row]
        for column, method in zip(st.columns(len(methods)), methods):
            with column:
                result = row[method]
                st.subheader('平面查詢' if method == 'flat' else '圖譜遍歷')
                st.caption(f"{result['query_seconds'] * 1000:.2f} ms")
                if result['error']:
                    st.info(result['error'])
                    if result.get('candidates'):
                        st.json(result['candidates'])
                for path in result['paths']:
                    for edge in path:
                        st.text(f"{edge['subject_label']} → {edge['predicate']} → {edge['object_label']}")
                        st.caption(f"{edge['condition']} · {'否定' if edge['polarity'] == 'negative' else '肯定'}")
                        for source in edge['sources']:
                            st.caption(page_label(source))
                            st.text(source['quote'])
        trace_panel(name, row, args)


def main():
    st.set_page_config(page_title='NB-H3203｜RAG 手冊實驗室', layout='wide')
    st.markdown('''<style>
      [data-testid="stAppDeployButton"] {display: none;}
      [data-testid="stSidebar"] {border-right: 1px solid rgba(128,128,128,.20);}
      [data-testid="stMainBlockContainer"] {max-width: 1150px; padding-top: 3rem;}
      [data-testid="stMetric"] {border-left: 3px solid #438c83; padding-left: .75rem;}
      [data-testid="stCaptionContainer"] {overflow-wrap: anywhere;}
      [data-testid="stText"] {white-space: pre-wrap; overflow-wrap: anywhere;}
    </style>''', unsafe_allow_html=True)
    args = config()
    pages = ['搜尋與回答', '方法比較', '文件分塊', '圖片理解', '關係查詢']
    with st.sidebar:
        st.title('手冊實驗室')
        st.caption('PANASONIC · NB-H3203')
        page = st.radio('操作', pages)
        layout = st.selectbox('分塊方式', list(LAYOUTS)) if page in pages[:3] else None
        if layout == '結構分塊':
            tc21_path = tc21_manifest_path()
            label = st.selectbox('TC21 索引', list(TC21_INDEXES),
                                 index=0 if tc21_path.is_file() else 2,
                                 on_change=invalidate_searches)
            args.tc21_index = TC21_INDEXES[label]
            if not tc21_path.is_file():
                st.caption('修正版尚未備妥。請依 TC21 操作指南產生獨立 manifest。')
        st.divider()
        st.caption('本機非 Agent RAG · 繁體中文手冊')
    st.title(page)
    try:
        assets = PageAssets(args.page_manifest)
    except ERRORS:
        st.error('手冊或圖片 manifest 不可用。請依 M41-GUIDE.zh-TW.md 準備繁中 Markdown 與 assets.json。')
        return
    if args.tc21_index != LEGACY_INDEX:
        try:
            original = assets
            assets = corrected_tc21_assets(tc21_path, original)
            args.page_manifest = tc21_path
            args.index_source = str(original.markdown)
        except ERRORS:
            st.error('修正後 TC21 資料不可用。請依 LOCAL-LAB-TC21.zh-TW.md 檢查修正版 manifest。')
            return
    try:
        if page in pages[:2]:
            search_page(args, assets, layout, page == pages[1])
        elif page == pages[2]:
            chunks_page(args, assets, layout)
        elif page == pages[3]:
            image_page(args, assets)
        else:
            relations_page(args, assets)
    except ERRORS as exc:
        st.error(safe_error(exc, args))


if __name__ == '__main__':
    main()
