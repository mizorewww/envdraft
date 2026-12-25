"""Local single-client OpenAI gateway. Do not expose the native engine or control files."""
import asyncio, hashlib, json, time, secrets
from pathlib import Path
import aiohttp
from aiohttp import web
from tokenizers import Tokenizer
from router.compiler import proposals
from router.bank import MODES,views,publish

ROOT=Path('.local')
BASE='http://127.0.0.1:18381'
lock=asyncio.Lock()
tok=Tokenizer.from_file(str(ROOT/'Qwen4-35B-A3B-4bit/tokenizer.json'))

async def handle(request):
    mode=request.match_info['mode']
    tag=request.match_info['tag']
    if mode not in MODES or not tag.isascii() or not tag.replace('-','').isalnum() or len(tag)>80:
        raise web.HTTPBadRequest()
    body=await request.json()
    async with lock:
        start=time.perf_counter()
        seq=secrets.randbelow(2**31-1)+1
        body.update(model='qwen4',temperature=0,cache_salt=tag)
        banks=[]
        if mode in ('learned','longer'):
            banks=[(k,tok.encode(s,add_special_tokens=False).ids) for k,s in views(body['messages'])+list(proposals(body['messages']))]
        count=publish(ROOT/'request.bin',mode,seq,banks)
        prep=1000*(time.perf_counter()-start)
        data={'id':seq,'mode':mode,'tag':tag,'bank_n':count,'prepare_ms':round(prep,3)}
        if request.app['capture']:
            (ROOT/'requests'/f'{seq}.json').write_text(json.dumps(body))
        async with request.app['client'].post(BASE+'/v1/chat/completions',json=body) as resp:
            data['status']=resp.status
            output=web.StreamResponse(status=resp.status,headers={'Content-Type':resp.headers['Content-Type']})
            await output.prepare(request)
            for_hash=hashlib.sha256()
            async for raw in resp.content:
                await output.write(raw)
                try:
                    chunk=json.loads(raw.removeprefix(b'data: '))
                except ValueError:continue
                if not isinstance(chunk,dict):continue
                if chunk.get('timings'):data['timings']=chunk['timings']
                if chunk.get('usage'):data['usage']=chunk['usage']
                if chunk.get('metrics'):data['speculation']=chunk['metrics'].get('speculation')
                for c in chunk.get('choices',[]):
                    d=c.get('delta') or c.get('message') or {}
                    for_hash.update((d.get('content') or '').encode())
                    for tc in d.get('tool_calls') or []:
                        for_hash.update((tc.get('function',{}).get('arguments') or '').encode())
            await output.write_eof()
            data['elapsed_ms']=round(1000*(time.perf_counter()-start),2)
            data['text_args_sha256']=for_hash.hexdigest()
            with (ROOT/'requests.jsonl').open('a') as f:f.write(json.dumps(data)+'\n')
            return output

async def setup(app):
    async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=950)) as c:
        app['client']=c
        yield

if __name__=='__main__':
    import sys
    (ROOT/'requests').mkdir(exist_ok=True,mode=0o700)
    app=web.Application(client_max_size=2000000)
    app['capture']='--capture' in sys.argv
    app.cleanup_ctx.append(setup)
    app.router.add_post('/{mode}/{tag}/v1/chat/completions',handle)
    web.run_app(app,host='127.0.0.1',port=18382)
