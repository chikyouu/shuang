import os
import json
import uuid
import time
from pathlib import Path
from urllib.parse import parse_qs
import numpy as np
import httpx
import uvicorn
from fastmcp import FastMCP
from starlette.requests import Request
from starlette.responses import HTMLResponse, JSONResponse, Response

raw_dir = os.getenv('DATA_DIR') or os.getenv('OMBRE_BUCKETS_DIR') or '/app/buckets'
try:
    Path(raw_dir).mkdir(parents=True, exist_ok=True)
    BASE_DIR = Path(raw_dir)
except Exception:
    BASE_DIR = Path('./buckets')
    BASE_DIR.mkdir(parents=True, exist_ok=True)

EMBED_URL = os.getenv('EMBED_BASE_URL') or os.getenv('OMBRE_EMBED_BASE_URL') or 'https://api.siliconflow.cn/v1/embeddings'
EMBED_MODEL = os.getenv('EMBED_MODEL') or os.getenv('OMBRE_EMBED_MODEL') or 'BAAI/bge-m3'

def get_api_key() -> str:
    return (
        os.getenv('SILICONFLOW_API_KEY')
        or os.getenv('EMBED_API_KEY')
        or os.getenv('OMBRE_EMBED_API_KEY')
        or ''
    ).strip()

def safe_name(bucket: str) -> str:
    bad = ('/', chr(92), '.', ':')
    cleaned = ''.join(c for c in bucket.strip() if c not in bad)
    return cleaned or 'default'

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

mcp = FastMCP('shuang-memory')

@mcp.tool()
async def save_memory(text: str, bucket: str = 'default', tag: str = '') -> str:
    '''原封不动存入一段对话或记忆原文到指定抽屉(bucket)，绝不删改脱水。'''
    content = text.strip()
    if not content:
        return '内容为空，未存入'
    new_vec = await embed_texts([content])
    items, vecs = load_bucket(bucket)
    item_id = uuid.uuid4().hex[:8]
    items.append({'id': item_id, 'text': content, 'tag': tag, 'created_at': int(time.time())})
    vecs = new_vec if vecs is None or len(vecs) == 0 else np.vstack([vecs, new_vec])
    save_bucket(bucket, items, vecs)
    return f'已原封不动存入抽屉 [{safe_name(bucket)}]，编号 {item_id}（当前共 {len(items)} 条）'

@mcp.tool()
async def search_memory(query: str, bucket: str = 'default', top_k: int = 5) -> list[dict]:
    '''按语义向量检索指定抽屉(bucket)中最相关的原文记忆，原字原句返回。'''
    items, vecs = load_bucket(bucket)
    if not items or vecs is None or len(vecs) == 0:
        return []
    q_vec = (await embed_texts([query]))[0]
    scores = vecs @ q_vec
    k = max(1, min(int(top_k), len(items)))
    idx_list = np.argsort(scores)[::-1][:k]
    return [
        {
            'id': items[int(idx)]['id'],
            'score': round(float(scores[int(idx)]), 4),
            'tag': items[int(idx)].get('tag', ''),
            'text': items[int(idx)]['text'],
        }
        for idx in idx_list
    ]

@mcp.tool()
def list_buckets() -> list[dict]:
    '''查看所有记忆抽屉名称及各自存放的原文条数��'''
    return list_all_buckets()

@mcp.tool()
def delete_memory(memory_id: str, bucket: str = 'default') -> str:
    '''按编号从指定抽屉删除一条记忆。'''
    items, vecs = load_bucket(bucket)
    keep_idx = [i for i, it in enumerate(items) if it['id'] != memory_id]
    if len(keep_idx) == len(items):
        return f'未找到编号 {memory_id}'
    new_items = [items[i] for i in keep_idx]
    if vecs is not None and len(vecs) == len(items):
        new_vecs = vecs[keep_idx] if keep_idx else None
    else:
        new_vecs = None
    save_bucket(bucket, new_items, new_vecs)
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
    "\u003cdiv class='card'\u003e\u003ch1\u003e🌿 霜霜的原文暗库\u003c/h1\u003e"
    "\u003cdiv id='bucketPills'\u003e正在盘点抽屉...\u003c/div\u003e"
    "\u003clabel\u003e抽屉名称 (bucket)\u003c/label\u003e\u003cinput id='bucket' value='default'\u003e"
    "\u003clabel\u003e标签备注 (可选)\u003c/label\u003e\u003cinput id='tag' placeholder='例如：旧档卷一'\u003e"
    "\u003clabel\u003e批量原文（段落之间空一行自动切分）\u003c/label\u003e"
    "\u003ctextarea id='text' rows='6' placeholder='把原文粘贴到这里...'\u003e\u003c/textarea\u003e"
    "\u003cbutton onclick='doImport()'\u003e原封不动存入暗库\u003c/button\u003e"
    "\u003cdiv id='importMsg' class='msg'\u003e\u003c/div\u003e\u003c/div\u003e"
    "\u003cdiv class='card'\u003e\u003ch2\u003e🔍 试搜一下（检验硅基流动刻度）\u003c/h2\u003e"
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
    "function esc(s){return (s||'').replace(/&/g,'&amp;').replace(/\u003c/g,'&lt;').replace(/\u003e/g,'&gt;');}"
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
    "const el=document.getElementById('searchRes');el.innerHTML='正在检索...';"
    "const r=await fetch('/api/search',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({bucket:b,query:q,top_k:5})});"
    "const d=await r.json();if(d.error){el.innerHTML=esc(d.error);return;}"
    "el.innerHTML=(d.results||[]).map(it=\u003e`\u003cdiv class='item'\u003e\u003cdiv class='meta'\u003e\u003cspan\u003e契合度: ${it.score} | 编号: ${it.id} | 标签: ${esc(it.tag||'无')}\u003c/span\u003e\u003cbutton class='dan' onclick=\"delItem('${it.id}')\"\u003e删除\u003c/button\u003e\u003c/div\u003e\u003cdiv class='pre'\u003e${esc(it.text)}\u003c/div\u003e\u003c/div\u003e`).join('')||'没有搜到结果';}"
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
        bucket = request.query_params.get('bucket') or 'default'
        items, _ = load_bucket(bucket)
        rev = list(reversed(items))[:200]
        return JSONResponse({'bucket': safe_name(bucket), 'total': len(items), 'items': rev})

    @mcp.custom_route('/api/delete', methods=['POST'])
    async def api_delete(request: Request):
        body = await request.json()
        bucket = body.get('bucket') or 'default'
        mid = body.get('id') or ''
        msg = delete_memory(mid, bucket)
        return JSONResponse({'message': msg})

    @mcp.custom_route('/api/clear', methods=['POST'])
    async def api_clear(request: Request):
        body = await request.json()
        bucket = body.get('bucket') or 'default'
        save_bucket(bucket, [], None)
        return JSONResponse({'message': f'已清空抽屉 [{safe_name(bucket)}]'}) 

    @mcp.custom_route('/api/export', methods=['GET'])
    async def api_export(request: Request):
        bucket = safe_name(request.query_params.get('bucket') or 'default')
        items, _ = load_bucket(bucket)
        content = json.dumps(items, ensure_ascii=False, indent=2)
        headers = {'Content-Disposition': f'attachment; filename="{bucket}_backup.json"'}
        return Response(content=content, media_type='application/json; charset=utf-8', headers=headers)

    @mcp.custom_route('/api/search', methods=['POST'])
    async def api_search(request: Request):
        try:
            body = await request.json()
            bucket = body.get('bucket') or 'default'
            query = (body.get('query') or '').strip()
            top_k = int(body.get('top_k') or 5)
            if not query:
                return JSONResponse({'error': '请先输入要试搜的词句'}, status_code=400)
            res = await search_memory(query=query, bucket=bucket, top_k=top_k)
            return JSONResponse({'results': res})
        except Exception as e:
            return JSONResponse({'error': str(e)}, status_code=500)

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
            items, vecs = load_bucket(bucket)
            now = int(time.time())
            for ch in chunks:
                items.append({'id': uuid.uuid4().hex[:8], 'text': ch, 'tag': tag, 'created_at': now})
            new_vecs = await embed_texts(chunks)
            vecs = new_vecs if vecs is None or len(vecs) == 0 else np.vstack([vecs, new_vecs])
            save_bucket(bucket, items, vecs)
            return JSONResponse({'message': f'成功存入 {len(chunks)} 段原文到抽屉 [{safe_name(bucket)}]，当前共 {len(items)} 条'})
        except Exception as e:
            return JSONResponse({'error': str(e)}, status_code=500)

app = mcp.http_app(path='/mcp') if hasattr(mcp, 'http_app') else mcp.sse_app()

if __name__ == '__main__':
    port = int(os.getenv('PORT', '8000'))
    uvicorn.run(app, host='0.0.0.0', port=port)
