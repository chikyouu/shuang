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

def get_api_key() -> str:
    return (
        os.getenv('SILICONFLOW_API_KEY')
        or os.getenv('EMBED_API_KEY')
        or os.getenv('OMBRE_EMBED_API_KEY')
        or ''
    ).strip()

def rerank_endpoint() -> str:
    '''把 RERANK_BASE_URL 归一化成可用的 /rerank 地址。

    兼容三种填法：完整地址、只填 host、host/v1（后两种会自动补齐 /v1/rerank）。
    '''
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
    return cleaned or 'default'

def resolve_bucket(bucket: str = 'default', _actor: str = '') -> str:
    actor_clean = (_actor or '').strip()
    b_clean = (bucket or '').strip()
    if b_clean and b_clean != 'default':
        return safe_name(b_clean)
    if actor_clean:
        return safe_name(actor_clean)
    return safe_name(b_clean or 'default')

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
    '''读取抽屉，并保证「文本条数 == 向量条数」。

    条数对不上（历史崩溃、手工改过 items.json、上一版删条目时丢了 vecs.npy）时，
    按现有原文全量重算一遍向量并落盘，避免检索静默返回空结果。
    '''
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
                    logger.warning(
                        '重排序未生效，已退回纯向量检索：%s %s -> %s | %s',
                        'POST', rerank_endpoint(), resp.status_code, (resp.text or '')[:200],
                    )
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
                    logger.warning('重排序返回空结果，已退回纯向量检索')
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
async def save_memory(text: str, bucket: str = 'default', tag: str = '', _actor: str = '') -> str:
    '''原封不动存入一段对话或记忆原文到指定抽屉(bucket)，若启用注入角色身份(_actor)则自动存入对应角色抽屉。'''
    target = resolve_bucket(bucket, _actor)
    content = text.strip()
    if not content:
        return '内容为空，未存入'
    new_vec = await embed_texts([content])
    items, vecs = await ensure_vecs(target)
    item_id = uuid.uuid4().hex[:8]
    items.append({'id': item_id, 'text': content, 'tag': tag, 'created_at': int(time.time())})
    vecs = new_vec if vecs is None or len(vecs) == 0 else np.vstack([vecs, new_vec])
    save_bucket(target, items, vecs)
    return f'已原封不动存入抽屉 [{target}]，编号 {item_id}（当前共 {len(items)} 条）'

@mcp.tool()
async def search_memory(query: str, bucket: str = 'default', top_k: int = 10, _actor: str = '') -> list[dict]:
    '''按语义向量粗筛+重排序精筛指定抽屉中最相关的原文记忆。勾选注入角色身份(_actor)时自动按角色名分桶调取。'''
    target = resolve_bucket(bucket, _actor)
    return await smart_search(query=query, bucket=target, top_k=top_k)

@mcp.tool()
def list_buckets() -> list[dict]:
    '''查看所有记忆抽屉名称及各自存放的原文条数。'''
    return list_all_buckets()

@mcp.tool()
def delete_memory(memory_id: str, bucket: str = 'default', _actor: str = '') -> str:
    '''按编号从指定抽屉删除一条记忆。'''
    target = resolve_bucket(bucket, _actor)
    items, vecs = load_bucket(target)
    keep_idx = [i for i, it in enumerate(items) if it['id'] != memory_id]
    if len(keep_idx) == len(items):
        return f'未找到编号 {memory_id}'
    new_items = [items[i] for i in keep_idx]
    if vecs is not None and len(vecs) == len(items):
        new_vecs = vecs[keep_idx] if keep_idx else None
    else:
        # 条数本来就对不上时不硬凑，交给 ensure_vecs 在下次读写时整桶重建
        new_vecs = None
        logger.warning('抽屉 [%s] 文本/向量条数不一致，删除后标记为待重建', target)
    save_bucket(target, new_items, new_vecs)
    return f'已删除 {memory_id}，剩余 {len(new_items)} 条'

HTML_PAGE = (
    "\u003c!doctype html\u003e\u003chtml lang='zh'\u003e\u003chead\u003e\u003cmeta charset='utf-8'\u003e"
    "\u003cmeta name='viewport' content='width=device-width,initial-scale=1'\u003e"
    "\u003ctitle\u003e霜霜的原文暗库\u003c/title\u003e"
    "\u003cstyle\u003e"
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
    "\u003c/style\u003e\u003c/head\u003e\u003cbody\u003e"
    "\u003cdiv class='card'\u003e\u003ch1\u003e🌿 霜霜的原文暗库（重排序 + 自动认人分桶）\u003c/h1\u003e"
    "\u003cdiv id='bucketPills'\u003e正在盘点抽屉...\u003c/div\u003e"
    "\u003clabel\u003e抽屉名称 (bucket)\u003c/label\u003e\u003cinput id='bucket' value='default'\u003e"
    "\u003clabel\u003e标签备注 (可选)\u003c/label\u003e\u003cinput id='tag' placeholder='例如：旧档卷一'\u003e"
    "\u003clabel\u003e批量原文（段落之间空一行自动切分）\u003c/label\u003e"
    "\u003ctextarea id='text' rows='6' placeholder='把原文粘贴到这里...'\u003e\u003c/textarea\u003e"
    "\u003cbutton onclick='doImport()'\u003e原封不动存入暗库\u003c/button\u003e"
    "\u003cdiv id='importMsg' class='msg'\u003e\u003c/div\u003e\u003c/div\u003e"
    "\u003cdiv class='card'\u003e\u003ch2\u003e🔍 试搜一下（粗筛30条 + 重排序精挑10条）\u003c/h2\u003e"
    "\u003cinput id='q' placeholder='输入一句话或关键词，测试当前抽屉能不能搜出原文...'\u003e"
    "\u003cbutton class='sec' onclick='doSearch()'\u003e在当前抽屉里试搜\u003c/button\u003e"
    "\u003cdiv id='searchRes'\u003e\u003c/div\u003e\u003c/div\u003e"
    "\u003cdiv class='card'\u003e\u003ch2\u003e📖 掀开抽屉查账\u003c/h2\u003e"
    "\u003cbutton class='sec' onclick='loadItems()'\u003e刷新查看当前抽屉\u003c/button\u003e"
    "\u003cbutton class='sec' onclick='exportBucket()'\u003e导出当前抽屉备份\u003c/button\u003e"
    "\u003cbutton class='dan' onclick='clearBucket()'\u003e清空当前抽屉\u003c/button\u003e"
    "\u003cdiv id='listMsg' class='msg'\u003e\u003c/div\u003e"
    "\u003cdiv id='itemsList'\u003e\u003c/div\u003e\u003c/div\u003e"
    "\u003cscript\u003e"
    "function esc(s){return (s||'').replace(/&/g,'&amp;').replace(/\u003c/g,'&lt;').replace(/\u003e/g,'&gt;').replace(/'/g,'&#39;').replace(/\"/g,'&quot;');}"
    "async function loadBuckets(){const r=await fetch('/api/buckets');const d=await r.json();const el=document.getElementById('bucketPills');"
    "if(!d.buckets||!d.buckets.length){el.innerHTML='当前还没有抽屉，存入第一条后自动生成';return;}"
    "el.innerHTML='已有抽屉（点击切换）：'+d.buckets.map(b=\u003e`\u003cspan class='pill' onclick=\"selBucket('${esc(b.bucket)}')\"\u003e${esc(b.bucket)} (${b.count}条)\u003c/span\u003e`).join('');}"
    "function selBucket(name){document.getElementById('bucket').value=name;loadItems();}"
    "async function doImport(){const msg=document.getElementById('importMsg');msg.textContent='正在找硅基流动算刻度并入库...';"
    "const body={bucket:document.getElementById('bucket').value,tag:document.getElementById('tag').value,text:document.getElementById('text').value};"
    "const r=await fetch('/api/import',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(body)});"
    "const d=await r.json();msg.textContent=d.message||d.error;if(d.message){document.getElementById('text').value='';loadBuckets();loadItems();}}"
    "async function loadItems(){const b=document.getElementById('bucket').value||'default';"
    "const r=await fetch('/api/items?bucket='+encodeURIComponent(b));const d=await r.json();"
    "document.getElementById('listMsg').textContent=`抽屉 [${b}] 当前共 ${d.total} 条原文（展示最新 ${d.items.length} 条）`;"
    "document.getElementById('itemsList').innerHTML=d.items.map(it=\u003e`\u003cdiv class='item'\u003e\u003cdiv class='meta'\u003e\u003cspan\u003e编号: ${it.id} | 标签: ${esc(it.tag||'无')}\u003c/span\u003e\u003cbutton class='dan' onclick=\"delItem('${it.id}')\"\u003e删除这条\u003c/button\u003e\u003c/div\u003e\u003cdiv class='pre'\u003e${esc(it.text)}\u003c/div\u003e\u003c/div\u003e`).join('');}"
    "async function delItem(id){const b=document.getElementById('bucket').value||'default';"
    "await fetch('/api/delete',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({bucket:b,id:id})});loadBuckets();loadItems();}"
    "async function clearBucket(){const b=document.getElementById('bucket').value||'default';if(!confirm('确定要清空抽屉 ['+b+'] 里的全部原文吗？'))return;"
    "await fetch('/api/clear',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({bucket:b})});loadBuckets();loadItems();}"
    "function exportBucket(){const b=document.getElementById('bucket').value||'default';window.open('/api/export?bucket='+encodeURIComponent(b));}"
    "async function doSearch(){const b=document.getElementById('bucket').value||'default';const q=document.getElementById('q').value;"
    "const el=document.getElementById('searchRes');el.innerHTML='正在粗筛并请重排序老掌柜精挑...';"
    "const r=await fetch('/api/search',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({bucket:b,query:q,top_k:10})});"
    "const d=await r.json();if(d.error){el.innerHTML=esc(d.error);return;}"
    "el.innerHTML=(d.results||[]).map(it=\u003e`\u003cdiv class='item'\u003e\u003cdiv class='meta'\u003e\u003cspan\u003e精筛分: ${it.score}${it.vec_score!==undefined?' (粗筛:'+it.vec_score+')':''} | 编号: ${it.id} | 标签: ${esc(it.tag||'无')}\u003c/span\u003e\u003cbutton class='dan' onclick=\"delItem('${it.id}')\"\u003e删除\u003c/button\u003e\u003c/div\u003e\u003cdiv class='pre'\u003e${esc(it.text)}\u003c/div\u003e\u003c/div\u003e`).join('')||'没有搜到结果';}"
    "loadBuckets();loadItems();\u003c/script\u003e\u003c/body\u003e\u003c/html\u003e"
)

if hasattr(mcp, 'custom_route'):
    @mcp.custom_route('/', methods=['GET'])
    async def home(request: Request):
        return HTMLResponse(HTML_PAGE)

    @mcp.custom_route('/api/buckets', methods=['GET'])
    async def api_buckets(request: Request):
        return JSONResponse({'buckets': list_all_buckets()})

    @mcp.custom_route('/api/items', methods=['GET'])
    async def api_items(request: Request):
        b = request.query_params.get('bucket') or 'default'
        items, _ = load_bucket(b)
        rev = list(reversed(items))[:200]
        return JSONResponse({'total': len(items), 'items': rev})

    @mcp.custom_route('/api/import', methods=['POST'])
    async def api_import(request: Request):
        try:
            body = await request.json()
            bucket = body.get('bucket') or 'default'
            tag = body.get('tag') or ''
            raw = (body.get('text') or '').strip()
            norm = raw.replace(chr(13) + chr(10), chr(10)).replace(chr(13), chr(10))
            sep = chr(10) * 2
            chunks = [c.strip() for c in norm.split(sep) if c.strip()]
            if not chunks:
                return JSONResponse({'error': '内容为空'}, status_code=400)
            items, vecs = await ensure_vecs(bucket)
            now = int(time.time())
            for ch in chunks:
                items.append({'id': uuid.uuid4().hex[:8], 'text': ch, 'tag': tag, 'created_at': now})
            new_vecs = await embed_texts(chunks)
            vecs = new_vecs if vecs is None or len(vecs) == 0 else np.vstack([vecs, new_vecs])
            save_bucket(bucket, items, vecs)
            return JSONResponse({'message': f'成功存入 {len(chunks)} 段原文到抽屉 [{safe_name(bucket)}]，当前共 {len(items)} 条'})
        except Exception as e:
            return JSONResponse({'error': str(e)}, status_code=500)

    @mcp.custom_route('/api/search', methods=['POST'])
    async def api_search(request: Request):
        try:
            body = await request.json()
            bucket = body.get('bucket') or 'default'
            query = (body.get('query') or '').strip()
            top_k = int(body.get('top_k') or 10)
            if not query:
                return JSONResponse({'error': '请输入要检索的词或句子'}, status_code=400)
            res = await smart_search(query=query, bucket=bucket, top_k=top_k)
            return JSONResponse({'results': res})
        except Exception as e:
            return JSONResponse({'error': str(e)}, status_code=500)

    @mcp.custom_route('/api/delete', methods=['POST'])
    async def api_delete(request: Request):
        body = await request.json()
        b = body.get('bucket') or 'default'
        mid = body.get('id') or ''
        delete_memory(mid, b)
        return JSONResponse({'ok': True})

    @mcp.custom_route('/api/clear', methods=['POST'])
    async def api_clear(request: Request):
        body = await request.json()
        b = body.get('bucket') or 'default'
        save_bucket(b, [], None)
        return JSONResponse({'ok': True})

    @mcp.custom_route('/api/export', methods=['GET'])
    async def api_export(request: Request):
        b = safe_name(request.query_params.get('bucket') or 'default')
        items, _ = load_bucket(b)
        data = json.dumps(items, ensure_ascii=False, indent=2)
        raw_name = f'{b}_backup.json'
        ascii_name = re.sub(r'[^A-Za-z0-9._-]', '_', raw_name) or 'backup.json'
        utf8_name = quote(raw_name, encoding='utf-8')
        return Response(
            content=data,
            media_type='application/json; charset=utf-8',
            headers={
                'Content-Disposition': (
                    f"attachment; filename=\"{ascii_name}\"; filename*=UTF-8''{utf8_name}"
                )
            },
        )

app = mcp.http_app(path='/mcp') if hasattr(mcp, 'http_app') else mcp.sse_app()

if __name__ == '__main__':
    port = int(os.getenv('PORT', '8000'))
    uvicorn.run(app, host='0.0.0.0', port=port)
