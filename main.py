import os
import re
import json
import uuid
import time
import logging
from pathlib import Path
from urllib.parse import quote
import numpy as np
import httpx
import uvicorn
from fastmcp import FastMCP
from starlette.requests import Request
from starlette.responses import HTMLResponse, JSONResponse, Response

logger = logging.getLogger('shuang-memory')

raw_dir = os.getenv('DATA_DIR') or os.getenv('OMBRE_BUCKETS_DIR') or '/app/buckets'
try:
    Path(raw_dir).mkdir(parents=True, exist_ok=True)
    BASE_DIR = Path(raw_dir)
except Exception:
    BASE_DIR = Path('./buckets')
    BASE_DIR.mkdir(parents=True, exist_ok=True)

EMBED_URL = os.getenv('EMBED_BASE_URL') or os.getenv('OMBRE_EMBED_BASE_URL') or 'https://api.siliconflow.cn/v1/embeddings'
EMBED_MODEL = os.getenv('EMBED_MODEL') or os.getenv('OMBRE_EMBED_MODEL') or 'BAAI/bge-m3'
RERANK_URL = os.getenv('RERANK_BASE_URL') or 'https://api.siliconflow.cn/v1/rerank'
RERANK_MODEL = os.getenv('RERANK_MODEL') or 'BAAI/bge-reranker-v2-m3'

# 霜霜的专属腰牌花名册：把糯叽机的 characterId 映射到汉字抽屉名
ACTOR_MAP = {
    'd506910c': '行秋',
    'xingqiu': '行秋',
    '行秋': '行秋',
    'luoen': '洛恩',
    '洛恩': '洛恩',
}

def get_api_key() -> str:
    return (
        os.getenv('SILICONFLOW_API_KEY')
        or os.getenv('EMBED_API_KEY')
        or os.getenv('OMBRE_EMBED_API_KEY')
        or ''
    ).strip()

def rerank_endpoint() -> str:
    url = (RERANK_URL or '').strip().rstrip('/')
    if not url:
        return 'https://api.siliconflow.cn/v1/rerank'
    if url.endswith('/rerank'):
        return url
    if url.endswith('/v1'):
        return url + '/rerank'
    return url + '/v1/rerank'

def safe_name(bucket: str) -> str:
    bad = ('/', chr(92), '.', ':')
    cleaned = ''.join(c for c in (bucket or '').strip() if c not in bad)
    return cleaned or '行秋'

def map_actor_to_bucket(raw: str) -> str:
    s = (raw or '').strip()
    if not s:
        return ''
    s_low = s.lower()
    for k, v in ACTOR_MAP.items():
        if k.lower() in s_low:
            return v
    return safe_name(s)

def resolve_bucket(bucket: str = 'default', _actor = None) -> str:
    b_clean = (bucket or '').strip()
    if b_clean and b_clean != 'default':
        return map_actor_to_bucket(b_clean) or safe_name(b_clean)
    actor_str = ''
    if isinstance(_actor, dict):
        for key in ('name', 'characterName', 'char_name', 'characterId', 'id'):
            val = _actor.get(key)
            if val:
                mapped = map_actor_to_bucket(str(val))
                if mapped in ACTOR_MAP.values():
                    return mapped
                if not actor_str:
                    actor_str = str(val)
    elif _actor:
        actor_str = str(_actor)
    mapped = map_actor_to_bucket(actor_str)
    if mapped:
        return mapped
    return '行秋'

def bucket_dir(bucket: str) -> Path:
    p = BASE_DIR / safe_name(bucket)
    p.mkdir(parents=True, exist_ok=True)
    return p

def load_bucket(bucket: str):
    d = bucket_dir(bucket)
    items_file = d / 'items.json'
    vecs_file = d / 'vecs.npy'
    items = json.loads(items_file.read_text(encoding='utf-8')) if items_file.exists() else []
    vecs = np.load(vecs_file) if vecs_file.exists() else None
    return items, vecs

def save_bucket(bucket: str, items: list, vecs):
    d = bucket_dir(bucket)
    (d / 'items.json').write_text(json.dumps(items, ensure_ascii=False, indent=2), encoding='utf-8')
    if vecs is not None and len(vecs) > 0:
        np.save(d / 'vecs.npy', vecs.astype(np.float32))
    elif (d / 'vecs.npy').exists():
        (d / 'vecs.npy').unlink()

def list_all_buckets() -> list[dict]:
    result = []
    for p in sorted(BASE_DIR.iterdir()):
        if p.is_dir() and (p / 'items.json').exists():
            try:
                items = json.loads((p / 'items.json').read_text(encoding='utf-8'))
                result.append({'bucket': p.name, 'count': len(items)})
            except Exception:
                pass
    return result

async def embed_texts(texts: list[str]) -> np.ndarray:
    key = get_api_key()
    if not key:
        raise RuntimeError('未找到硅基流动密钥，请在环境变量设置 SILICONFLOW_API_KEY 或 OMBRE_EMBED_API_KEY')
    url = EMBED_URL if EMBED_URL.endswith('/embeddings') else EMBED_URL.rstrip('/') + '/embeddings'
    headers = {'Authorization': f'Bearer {key}', 'Content-Type': 'application/json'}
    all_vecs = []
    async with httpx.AsyncClient(timeout=60.0) as client:
        for i in range(0, len(texts), 16):
            batch = texts[i:i + 16]
            resp = await client.post(url, headers=headers, json={'model': EMBED_MODEL, 'input': batch})
            resp.raise_for_status()
            data = resp.json()['data']
            data.sort(key=lambda x: x['index'])
            for row in data:
                v = np.array(row['embedding'], dtype=np.float32)
                norm = np.linalg.norm(v)
                all_vecs.append(v / (norm if norm > 0 else 1.0))
    return np.vstack(all_vecs)

async def ensure_vecs(bucket: str):
    items, vecs = load_bucket(bucket)
    if not items:
        return items, None
    if vecs is not None and len(vecs) == len(items):
        return items, vecs
    try:
        rebuilt = await embed_texts([it['text'] for it in items])
        save_bucket(bucket, items, rebuilt)
        logger.warning('抽屉 [%s] 文本/向量条数不一致，已按 %s 条原文全量重建向量', safe_name(bucket), len(items))
        return items, rebuilt
    except Exception as e:
        logger.error('抽屉 [%s] 向量重建失败：%s', safe_name(bucket), e)
        return items, None

async def smart_search(query: str, bucket: str = 'default', top_k: int = 10) -> list[dict]:
    items, vecs = await ensure_vecs(bucket)
    if not items or vecs is None or len(vecs) == 0:
        return []
    q_vec = (await embed_texts([query]))[0]
    scores = vecs @ q_vec
    k = max(1, min(int(top_k), len(items)))
    cand_k = min(len(items), max(k * 3, 30))
    cand_idx = np.argsort(scores)[::-1][:cand_k]
    candidates = [items[int(i)] for i in cand_idx]
    cand_scores = [float(scores[int(i)]) for i in cand_idx]

    key = get_api_key()
    if key and len(candidates) > 1:
        try:
            headers = {'Authorization': f'Bearer {key}', 'Content-Type': 'application/json'}
            payload = {
                'model': RERANK_MODEL,
                'query': query,
                'documents': [c['text'] for c in candidates],
                'top_n': k,
            }
            async with httpx.AsyncClient(timeout=25.0) as client:
                resp = await client.post(rerank_endpoint(), headers=headers, json=payload)
                if resp.status_code != 200:
                    logger.warning('重排序未生效，已退回纯向量检索：%s', resp.status_code)
                else:
                    r_data = resp.json().get('results', [])
                    out = []
                    for row in r_data[:k]:
                        idx = int(row['index'])
                        if idx < 0 or idx >= len(candidates):
                            continue
                        rel = float(row.get('relevance_score', cand_scores[idx]))
                        it = candidates[idx]
                        out.append({
                            'id': it['id'],
                            'bucket': safe_name(bucket),
                            'score': round(rel, 4),
                            'vec_score': round(cand_scores[idx], 4),
                            'tag': it.get('tag', ''),
                            'text': it['text'],
                        })
                    if out:
                        return out
        except Exception as e:
            logger.warning('重排序请求异常，已退回纯向量检索：%s', e)

    return [
        {
            'id': candidates[i]['id'],
            'bucket': safe_name(bucket),
            'score': round(cand_scores[i], 4),
            'tag': candidates[i].get('tag', ''),
            'text': candidates[i]['text'],
        }
        for i in range(min(k, len(candidates)))
    ]

mcp = FastMCP('shuang-memory')

@mcp.tool()
async def save_memory(text: str = '', content: str = '', bucket: str = 'default', tag: str = '', _actor = None) -> str:
    '''原封不动存入一段对话或记忆原文到指定抽屉(bucket)。'''
    target = resolve_bucket(bucket, _actor)
    body = (text or content or '').strip()
    if not body:
        return '内容为空，未存入'
    new_vec = await embed_texts([body])
    items, vecs = await ensure_vecs(target)
    item_id = uuid.uuid4().hex[:8]
    items.append({'id': item_id, 'text': body, 'tag': tag, 'created_at': int(time.time())})
    vecs = new_vec if vecs is None or len(vecs) == 0 else np.vstack([vecs, new_vec])
    save_bucket(target, items, vecs)
    return f'已原封不动存入抽屉 [{target}]，编号 {item_id}（当前共 {len(items)} 条）'

@mcp.tool()
async def search_memory(query: str = '', question: str = '', bucket: str = 'default', top_k: int = 5, limit: int = 0, n_results: int = 0, _actor = None) -> list[dict]:
    '''按语义向量粗筛+重排序精筛指定抽屉中最相关的原文记忆。'''
    target = resolve_bucket(bucket, _actor)
    q = (query or question or '').strip()
    k = limit or n_results or top_k or 5
    if not q:
        return []
    return await smart_search(query=q, bucket=target, top_k=int(k))

@mcp.tool()
def list_buckets() -> list[dict]:
    '''查看所有记忆抽屉名称及各自存放的原文条数。'''
    return list_all_buckets()

@mcp.tool()
def delete_memory(memory_id: str = '', id: str = '', bucket: str = 'default', _actor = None) -> str:
    '''按编号从指定抽屉删除一条记忆。'''
    target = resolve_bucket(bucket, _actor)
    mid = (memory_id or id or '').strip()
    items, vecs = load_bucket(target)
    keep_idx = [i for i, it in enumerate(items) if it['id'] != mid]
    if len(keep_idx) == len(items):
        return f'未找到编号 {mid}'
    new_items = [items[i] for i in keep_idx]
    if vecs is not None and len(vecs) == len(items):
        new_vecs = vecs[keep_idx] if keep_idx else None
    else:
        new_vecs = None
    save_bucket(target, new_items, new_vecs)
    return f'已删除 {mid}，剩余 {len(new_items)} 条'

HTML_PAGE = (
    "<!doctype html><html lang='zh'><head><meta charset='utf-8'>"
    "<meta name='viewport' content='width=device-width,initial-scale=1'>"
    "<title>霜霜的原文暗库</title>"
    "<style>"
    "body{font-family:system-ui,-apple-system,sans-serif;background:#f4f7f5;color:#1f2d27;max-width:760px;margin:24px auto;padding:0 16px;}"
    ".card{background:#fff;border-radius:12px;padding:20px;margin-bottom:18px;box-shadow:0 2px 8px rgba(0,0,0,0.05);}"
    "h1{color:#1b4d3e;margin-top:0;font-size:22px;}"
    "h2{color:#1b4d3e;margin-top:0;font-size:17px;}"
    "label{display:block;font-weight:600;margin:10px 0 4px;font-size:14px;}"
    "input,textarea,select{width:100%;box-sizing:border-box;padding:9px 11px;border:1px solid #cbd5d0;border-radius:8px;font-size:14px;}"
    "button{background:#1b4d3e;color:#fff;border:none;border-radius:8px;padding:9px 16px;font-size:14px;cursor:pointer;margin-top:10px;margin-right:8px;}"
    "button.sec{background:#4a6b5d;}button.dan{background:#b83b3b;padding:5px 10px;font-size:12px;margin-top:0;}"
    ".item{border:1px solid #e2e8e5;border-radius:8px;padding:12px;margin-top:10px;background:#fafcfb;}"
    ".meta{font-size:12px;color:#5c7067;display:flex;justify-content:space-between;align-items:center;margin-bottom:6px;}"
    ".pre{white-space:pre-wrap;word-break:break-word;font-size:14px;line-height:1.5;}"
    ".msg{margin-top:10px;font-weight:600;color:#1b4d3e;}"
    ".pill{display:inline-block;background:#e6f0ec;color:#1b4d3e;padding:4px 10px;border-radius:99px;font-size:13px;margin:4px 6px 0 0;cursor:pointer;}"
    "</style></head><body>"
    "<div class='card'><h1>🌿 霜霜的原文暗库（重排序 + 自动认人分桶）</h1>"
    "<div id='bucketPills'>正在盘点抽屉...</div>"
    "<label>抽屉名称 (bucket)</label><input id='bucket' value='行秋'>"
    "<label>标签备注 (可选)</label><input id='tag' placeholder='例如：旧档卷一'>"
    "<label>批量原文（段落之间空一行自动切分）</label>"
    "<textarea id='text' rows='6' placeholder='把原文粘贴到这里...'></textarea>"
    "<button onclick='doImport()'>原封不动存入暗库</button>"
    "<div id='importMsg' class='msg'></div></div>"
    "<div class='card'><h2>🔍 试搜一下（粗筛30条 + 重排序精挑10条）</h2>"
    "<input id='q' placeholder='输入一句话或关键词，测试当前抽屉能不能搜出原文...'>"
    "<button onclick='doSearch()'>搜索抽屉</button><button class='sec' onclick='loadList()'>查看最新20条</button>"
    "<div id='results'></div></div>"
    "<script>"
    "async function refreshBuckets(){const r=await fetch('/api/buckets');const d=await r.json();const el=document.getElementById('bucketPills');if(!d.buckets||!d.buckets.length){el.innerHTML='暂无抽屉';return;}el.innerHTML='当前抽屉：'+d.buckets.map(b=>`<span class='pill' onclick=\"document.getElementById('bucket').value='${b.bucket}';loadList();\">${b.bucket} (${b.count})</span>`).join('');}"
    "async function doImport(){const b=document.getElementById('bucket').value||'行秋';const t=document.getElementById('tag').value||'';const raw=document.getElementById('text').value.trim();if(!raw)return;const msg=document.getElementById('importMsg');msg.innerText='正在向量化并存入...';const r=await fetch('/api/import',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({bucket:b,tag:t,text:raw})});const d=await r.json();msg.innerText=d.message||d.error||'完成';document.getElementById('text').value='';refreshBuckets();loadList();}"
    "async function doSearch(){const b=document.getElementById('bucket').value||'行秋';const q=document.getElementById('q').value.trim();if(!q)return;const r=await fetch(`/api/search?bucket=${encodeURIComponent(b)}&q=${encodeURIComponent(q)}`);const d=await r.json();renderItems(d.results||[],true);}"
    "async function loadList(){const b=document.getElementById('bucket').value||'行秋';const r=await fetch(`/api/list?bucket=${encodeURIComponent(b)}`);const d=await r.json();renderItems(d.items||[],false);}"
    "async function delItem(id){const b=document.getElementById('bucket').value||'行秋';await fetch('/api/delete',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({bucket:b,id:id})});refreshBuckets();loadList();}"
    "function renderItems(arr,isSearch){const el=document.getElementById('results');if(!arr.length){el.innerHTML='<p>空空如也</p>';return;}el.innerHTML=arr.map(x=>`<div class='item'><div class='meta'><span>#${x.id} [${x.bucket||''}] ${x.tag||''} ${isSearch?'(精筛分:'+x.score+')':''}</span><button class='dan' onclick=\"delItem('${x.id}')\">删除</button></div><div class='pre'>${x.text.replace(/</g,'&lt;')}</div></div>`).join('');}"
    "refreshBuckets();loadList();"
    "</script></body></html>"
)

async def homepage(request: Request):
    return HTMLResponse(HTML_PAGE)

async def api_buckets(request: Request):
    return JSONResponse({'buckets': list_all_buckets()})

async def api_import(request: Request):
    data = await request.json()
    bucket = resolve_bucket(data.get('bucket', '行秋'), data.get('_actor'))
    tag = (data.get('tag') or '').strip()
    raw = (data.get('text') or '').strip()
    parts = [p.strip() for p in re.split(r'\n\s*\n', raw) if p.strip()]
    if not parts:
        return JSONResponse({'error': '内容为空'}, status_code=400)
    try:
        new_vecs = await embed_texts(parts)
    except Exception as e:
        logger.error('向量化失败（导入中止）：%s', e)
        return JSONResponse({'ok': False, 'error': f'向量化失败：{e}'}, status_code=400)
    items, vecs = await ensure_vecs(bucket)
    now = int(time.time())
    for p in parts:
        items.append({'id': uuid.uuid4().hex[:8], 'text': p, 'tag': tag, 'created_at': now})
    vecs = new_vecs if vecs is None or len(vecs) == 0 else np.vstack([vecs, new_vecs])
    save_bucket(bucket, items, vecs)
    return JSONResponse({'ok': True, 'added': len(parts), 'total': len(items), 'message': f'成功存入 {len(parts)} 段到 [{bucket}]（共 {len(items)} 条）'})

async def api_search(request: Request):
    bucket = resolve_bucket(request.query_params.get('bucket', '行秋'), request.query_params.get('_actor'))
    q = (request.query_params.get('q') or '').strip()
    top_k = int(request.query_params.get('top_k') or 10)
    if not q:
        return JSONResponse({'results': []})
    try:
        res = await smart_search(query=q, bucket=bucket, top_k=top_k)
    except Exception as e:
        logger.error('检索失败：%s', e)
        return JSONResponse({'results': [], 'error': f'检索失败：{e}'}, status_code=400)
    return JSONResponse({'results': res})

async def api_list(request: Request):
    bucket = resolve_bucket(request.query_params.get('bucket', '行秋'), request.query_params.get('_actor'))
    items, _ = load_bucket(bucket)
    recent = list(reversed(items[-20:]))
    for it in recent:
        it['bucket'] = safe_name(bucket)
    return JSONResponse({'items': recent})

async def api_delete(request: Request):
    data = await request.json()
    bucket = resolve_bucket(data.get('bucket', '行秋'), data.get('_actor'))
    mid = (data.get('id') or data.get('memory_id') or '').strip()
    res = delete_memory(memory_id=mid, bucket=bucket)
    return JSONResponse({'message': res})

app = mcp.http_app(path='/mcp')
app.add_route('/', homepage, methods=['GET'])
app.add_route('/api/buckets', api_buckets, methods=['GET'])
app.add_route('/api/import', api_import, methods=['POST'])
app.add_route('/api/search', api_search, methods=['GET'])
app.add_route('/api/list', api_list, methods=['GET'])
app.add_route('/api/delete', api_delete, methods=['POST'])

if __name__ == '__main__':
    port = int(os.getenv('PORT', 8000))
    uvicorn.run(app, host='0.0.0.0', port=port)
