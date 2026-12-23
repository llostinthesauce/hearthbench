import asyncio
import json
import sys
from pathlib import Path
import pytest
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))


def test_vlm_omitted_defaults_and_explicit_zero_survive_chunks():
    from mlx_vlm_server import PolicyMiddleware
    seen = []
    async def app(scope, receive, send):
        seen.append(json.loads((await receive())['body']))
    async def run():
        chunks = iter([{'type':'http.request','body':b'{"temperature":0,', 'more_body':True}, {'type':'http.request','body':b'"presence_penalty":0,"messages":[]}', 'more_body':False}])
        async def receive(): return next(chunks)
        async def send(message): pass
        await PolicyMiddleware(app, {'sampling':{'temperature':1.0,'top_k':64,'presence_penalty':1.5}})({'type':'http','method':'POST','path':'/v1/chat/completions','headers':[]}, receive, send)
    asyncio.run(run())
    seed = seen[0].pop('seed')
    assert isinstance(seed, int)
    assert seen == [{'temperature':0,'presence_penalty':0,'messages':[],'top_k':64}]


def _forwarded(body: bytes, served_model=None, policy=None):
    from mlx_vlm_server import PolicyMiddleware
    seen = []
    async def app(scope, receive, send): seen.append(json.loads((await receive())['body']))
    async def receive(): return {'type':'http.request','body':body,'more_body':False}
    async def send(message): pass
    kwargs = {'served_model': served_model} if served_model is not None else {}
    asyncio.run(PolicyMiddleware(app, policy or {'sampling':{'temperature':1.0}}, **kwargs)({'type':'http','method':'POST','path':'/v1/chat/completions','headers':[]},receive,send))
    return seen[0]


def test_vlm_enforces_stock_qwen_xhigh_on_its_generic_alias():
    from model_policy import resolve_policy

    served_model = "/local/Qwen3.8-27B-oQ4"
    result = _forwarded(
        b'{"model":"default_model","enable_thinking":false,"temperature":0,'
        b'"thinking_budget":4096,"reasoning_effort":"low",'
        b'"reasoning":{"effort":"low","summary":"auto"},'
        b'"chat_template_kwargs":{"enable_thinking":false,"reasoning_effort":"medium","other":true}}',
        served_model=served_model, policy=resolve_policy(served_model),
    )
    assert result["model"] == served_model
    assert result["temperature"] == 0
    assert "thinking_budget" not in result
    assert result["reasoning_effort"] == "xhigh"
    assert result["reasoning"] == {"effort": "xhigh", "summary": "auto"}
    assert result["enable_thinking"] is True
    assert result["chat_template_kwargs"] == {
        "enable_thinking": True, "reasoning_effort": "xhigh", "other": True,
    }


@pytest.mark.parametrize('path', [
    '/v1/chat/completions', '/chat/completions',
    '/v1/completions', '/completions', '/v1/responses', '/responses',
])
def test_vlm_default_model_alias_uses_startup_identity(path):
    from mlx_vlm_server import PolicyMiddleware
    seen = []
    body = b'{"model":"default_model","messages":[],"temperature":0,"stream":true}'
    async def app(scope, receive, send):
        event = await receive()
        assert not event['more_body']
        headers = dict(scope['headers'])
        assert int(headers[b'content-length']) == len(event['body'])
        assert headers[b'content-type'] == b'application/json'
        seen.append(json.loads(event['body']))
    async def run():
        chunks = iter([
            {'type':'http.request','body':body[:20],'more_body':True},
            {'type':'http.request','body':body[20:],'more_body':False},
        ])
        async def receive(): return next(chunks)
        async def send(message): pass
        middleware = PolicyMiddleware(app, {'sampling': {'temperature': 1.0}},
                                      served_model='/synthetic/local model')
        await middleware({'type':'http','method':'POST','path':path,
                          'headers':[(b'content-length',str(len(body)).encode()),
                                     (b'content-type',b'application/json')]}, receive, send)
    asyncio.run(run())
    assert seen[0]['model'] == '/synthetic/local model'
    assert seen[0]['temperature'] == 0
    assert seen[0]['messages'] == []
    assert seen[0]['stream'] is True


@pytest.mark.parametrize('payload', [
    {'model': '/explicit/local model'}, {'model': 'explicit/repo-id'},
    {'model': 'default_model_extra'}, {'model': None}, {},
])
def test_vlm_alias_preserves_explicit_and_omitted_model(payload):
    result = _forwarded(json.dumps(payload).encode(), served_model='/synthetic/local model')
    assert ('model' in result) == ('model' in payload)
    assert result.get('model') == payload.get('model')


def test_vlm_alias_without_startup_identity_remains_upstream_responsibility():
    assert _forwarded(b'{"model":"default_model"}')['model'] == 'default_model'


def test_vlm_requests_get_a_fresh_seed_unless_they_name_one():
    # Upstream mlx_vlm falls back to a fixed seed, so without this every
    # sampled reply repeated exactly (measured 2026-10-28).
    seeds = {_forwarded(b'{"messages":[]}')['seed'] for _ in range(6)}
    assert len(seeds) > 1
    assert _forwarded(b'{"messages":[],"seed":7}')['seed'] == 7


def test_vlm_invalid_json_preserved():
    from mlx_vlm_server import PolicyMiddleware
    seen=[]
    async def app(scope,receive,send): seen.append((await receive())['body'])
    async def receive(): return {'type':'http.request','body':b'invalid','more_body':False}
    async def send(message): pass
    asyncio.run(PolicyMiddleware(app,{'sampling':{'temperature':1.0}})({'type':'http','method':'POST','path':'/v1/chat/completions','headers':[]},receive,send))
    assert seen == [b'invalid']


def test_nested_thinking_override_selects_recipe_and_vlm_wire_flag():
    from mlx_vlm_server import PolicyMiddleware
    seen=[]
    async def app(scope,receive,send): seen.append(json.loads((await receive())['body']))
    async def receive(): return {'type':'http.request','body':b'{"chat_template_kwargs":{"enable_thinking":true}}','more_body':False}
    async def send(message): pass
    policy={'sampling':{'enable_thinking':False,'temperature':.7},'sampling_recipes':{'thinking':{'sampling':{'temperature':1.}}}}
    asyncio.run(PolicyMiddleware(app,policy)({'type':'http','method':'POST','path':'/v1/chat/completions','headers':[]},receive,send))
    assert seen[0]['enable_thinking'] is True
    assert seen[0]['temperature'] == 1.


def test_prefix_cache_defaults_are_bounded_memory_only(monkeypatch):
    from scripts.mlx_vlm_server import configure_prefix_cache
    import os
    names = ["APC_ENABLED", "APC_DISK_ENABLED", "APC_MEMORY_MAX_GB", "APC_MEMORY_RESERVE_GB"]
    for name in names:
        monkeypatch.delenv(name, raising=False)
    configure_prefix_cache()
    assert [os.environ[name] for name in names] == ["1", "0", "7", "1"]
    monkeypatch.setenv("APC_ENABLED", "0")
    monkeypatch.setenv("APC_MEMORY_MAX_GB", "1")
    configure_prefix_cache()
    assert os.environ["APC_ENABLED"] == "0"
    assert os.environ["APC_MEMORY_MAX_GB"] == "1"
