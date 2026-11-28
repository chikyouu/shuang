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
from starlette.responses import HTMLResponse, JSONResponse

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

async def embed_texts(texts: list[str]) -> np.ndarray:
    key = get_api_key()
    if not key:
        raise RuntimeError('未找到硅基流动密钥，请在环境变量设置 SILICONFLOW_API_KEY')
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
    '''查看所有记忆抽屉名称及各自存放的原文条数。'''
    result = []
    for p in sorted(BASE_DIR.iterdir()):
        if p.is_dir() and (p / 'items.json').exists():
            items = json.loads((p / 'items.json').read_text(encoding='utf-8'))
            result.append({'bucket': p.name, 'count': len(items)})
    return result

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

HTML_PAGE = '''<!doctype html>
<html lang='zh-CN'>
<head>
<meta charset='utf-8'>
<title>霜霜的原文暗库</title>
<style>
body{font-family:sans-serif;max-width:680px;margin:40px auto;padding:0 16px;background:#f4f8f6;color:#2c3e35}
.box{background:#fff;padding:24px;border-radius:12px;box-shadow:0 2px 10px rgba(0,0,0,0.06)}
input,textarea{width:100%;box-sizing:border-box;margin:8px 0 16px;padding:10px;border:1px solid #cbd5e1;border-radius:8px}
button{background:#3b7a6c;color:#fff;border:none;padding:10px 20px;border-radius:8px;cursor:pointer}
</style>
</head>
<body>
<div class='box'>
<h2>霜霜的原文暗库</h2>
<form method='post' action='/api/import_form'>
<label>抽屉名称 (bucket)</label>
<input name='bucket' value='default' required>
<label>标签备注 (可选)</label>
<input name='tag' placeholder='例如：旧档卷一'>
<label>批量原文（段落之间空一行自动切分）</label>
<textarea name='text' rows='10' placeholder='把原文粘贴到这里...' required></textarea>
<button type='submit'>原封不动存入暗库</button>
</form>
</div>
</body>
</html>'''

if hasattr(mcp, 'custom_route'):
    @mcp.custom_route('/', methods=['GET'])
    async def home(request: Request):
        return HTMLResponse(HTML_PAGE)

    @mcp.custom_route('/api/import_form', methods=['POST'])
    async def api_import_form(request: Request):
        try:
            raw_body = (await request.body()).decode('utf-8')
            form = parse_qs(raw_body)
            bucket = (form.get('bucket', ['default'])[0] or 'default').strip()
            tag = (form.get('tag', [''])[0] or '').strip()
            raw = (form.get('text', [''])[0] or '').strip()
            norm = raw.replace(chr(13) + chr(10), chr(10)).replace(chr(13), chr(10))
            sep = chr(10) * 2
            chunks = [c.strip() for c in norm.split(sep) if c.strip()]
            if not chunks:
                return HTMLResponse('<p>内容为空，<a href=/>返回重试</a></p>', status_code=400)
            items, vecs = load_bucket(bucket)
            now = int(time.time())
            for ch in chunks:
                items.append({'id': uuid.uuid4().hex[:8], 'text': ch, 'tag': tag, 'created_at': now})
            new_vecs = await embed_texts(chunks)
            vecs = new_vecs if vecs is None or len(vecs) == 0 else np.vstack([vecs, new_vecs])
            save_bucket(bucket, items, vecs)
            return HTMLResponse(f'<h3>成功存入 {len(chunks)} 段原文到抽屉 [{safe_name(bucket)}]，当前共 {len(items)} 条</h3><p><a href=/>返回继续导入</a></p>')
        except Exception as e:
            return HTMLResponse(f'<h3>导入出错：{e}</h3><p><a href=/>返回重试</a></p>', status_code=500)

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
