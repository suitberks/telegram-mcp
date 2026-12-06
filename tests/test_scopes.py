"""Scopes: config parsing, isolation between scopes, tools and HTTP routing."""

import json
import os

import httpx
import pytest
from mcp.server.fastmcp import FastMCP

from telegram_mcp import event_source, runtime as rt, scopes
from telegram_mcp.scopes import Scope, ScopeConfigError
from telegram_mcp.tools import accounts, events
from telegram_mcp.transport.http import ScopeRoutingMiddleware, create_streamable_http_app

PEPTIDES = Scope(
    name="peptides",
    code="pepcode123",
    description="Peptide suppliers",
    account="andrew",
    folder="Пептиды",
    chats=("-1001",),
)
WORK = Scope(
    name="work",
    code="workcode456",
    description="Work chats",
    account="second",
    chats=("-1002", "-1003:7"),
)


class _Client:
    def __init__(self, name):
        self.name = name

    async def get_me(self):
        return type("Me", (), {"first_name": self.name, "last_name": "", "phone": "1"})()


@pytest.fixture
def two_scopes(monkeypatch):
    """Two scopes on two accounts; folder chats of the peptides scope already read."""
    peptides = Scope(**{**PEPTIDES.__dict__, "folder_chat_ids": (-1004,)})
    work = Scope(**WORK.__dict__)
    monkeypatch.setattr(scopes, "SCOPES", {"peptides": peptides, "work": work})
    monkeypatch.setattr(rt, "clients", {"andrew": _Client("andrew"), "second": _Client("second")})
    monkeypatch.delenv("TELEGRAM_ALLOWED_CHAT_IDS", raising=False)
    return peptides, work


@pytest.fixture
def pinned(two_scopes):
    """A request on /pepcode123/mcp: only the peptides scope is available."""
    token = scopes._REQUEST_SCOPE.set(two_scopes[0])
    yield two_scopes[0]
    scopes._REQUEST_SCOPE.reset(token)


def _write(tmp_path, text):
    path = tmp_path / "scopes.toml"
    path.write_text(text, encoding="utf-8")
    return str(path)


# ==============================================================================
# 1. Config
# ==============================================================================


def test_load_scopes_reads_every_field(tmp_path):
    path = _write(
        tmp_path,
        """
[scopes.peptides]
code = "pepcode123"
description = " Peptide suppliers "
account = "Andrew"
folder = "Пептиды"
chats = ["-1001", -1002, "-1003:7"]
""",
    )

    loaded = scopes.load_scopes(path)["peptides"]

    assert loaded == Scope(
        name="peptides",
        code="pepcode123",
        description="Peptide suppliers",
        account="andrew",
        folder="Пептиды",
        chats=("-1001", "-1002", "-1003:7"),
    )


@pytest.mark.parametrize(
    "text, message",
    [
        ('[scopes.Bad]\ncode = "pepcode123"\naccount = "a"\nchats = ["1"]', "lowercase"),
        ('[scopes.a]\ncode = "short"\naccount = "a"\nchats = ["1"]', "code"),
        ('[scopes.a]\ncode = "pepcode123"\nchats = ["1"]', "account"),
        ('[scopes.a]\ncode = "pepcode123"\naccount = "a"', "folder, chats, or both"),
        ('[scopes.a]\ncode = "pepcode123"\naccount = "a"\nchats = ["1"]\nextra = 1', "unknown"),
        ('[scopes.a]\ncode = "pepcode123"\naccount = "a"\nfolder = " "', "folder"),
        (
            '[scopes.a]\ncode = "pepcode123"\naccount = "a"\nchats = ["1"]\n'
            '[scopes.b]\ncode = "pepcode123"\naccount = "a"\nchats = ["1"]',
            "unique",
        ),
        ('other = 1\n[scopes.a]\ncode = "pepcode123"\naccount = "a"\nchats = ["1"]', "only"),
        ("not toml [", "Cannot read"),
    ],
)
def test_load_scopes_rejects_invalid_config(tmp_path, text, message):
    with pytest.raises(ScopeConfigError, match=message):
        scopes.load_scopes(_write(tmp_path, text))


def test_allowed_chat_ids_joins_chats_and_folder_chats():
    scope = Scope(**{**PEPTIDES.__dict__, "folder_chat_ids": (-1004, 555)})

    assert scope.allowed_chat_ids() == "-1001,-1004,555"


def test_allowed_chat_ids_hides_every_chat_without_any():
    scope = Scope(**{**PEPTIDES.__dict__, "chats": (), "folder_chat_ids": None})

    assert scope.allowed_chat_ids() == scopes.DENY_ALL


# ==============================================================================
# 2. Isolation between scopes
# ==============================================================================


def test_get_client_returns_the_scope_account(two_scopes):
    assert rt.get_client("peptides").name == "andrew"
    assert rt.get_client("work").name == "second"


def test_get_client_refuses_an_account_label_that_is_not_a_scope(two_scopes):
    with pytest.raises(ValueError, match="Unknown scope"):
        rt.get_client("andrew")


def test_get_client_requires_a_scope_on_the_catalog(two_scopes):
    with pytest.raises(ValueError, match="Scope is required"):
        rt.get_client(None)


def test_pinned_request_cannot_reach_another_scope(pinned):
    assert rt.get_client(None).name == "andrew"
    with pytest.raises(ValueError, match="Unknown scope"):
        rt.get_client("work")
    assert rt.account_labels() == ["peptides"]
    assert not rt.is_multi_mode()


def test_chat_checks_follow_the_current_scope(two_scopes):
    peptides, work = two_scopes

    token = scopes._CURRENT_SCOPE.set(peptides)
    try:
        assert rt.is_chat_allowed(-1001) and rt.is_chat_allowed(-1004)
        assert not rt.is_chat_allowed(-1002)
    finally:
        scopes._CURRENT_SCOPE.reset(token)

    token = scopes._CURRENT_SCOPE.set(work)
    try:
        assert rt.is_chat_allowed(-1002)
        assert not rt.is_chat_allowed(-1001) and not rt.is_chat_allowed(-1004)
        assert rt.get_allowed_topics(-1003) == frozenset({7})
    finally:
        scopes._CURRENT_SCOPE.reset(token)


def test_catalog_without_a_scope_hides_every_chat(two_scopes, monkeypatch):
    monkeypatch.setenv("TELEGRAM_ALLOWED_CHAT_IDS", "-1001,-1002")

    assert not rt.is_chat_allowed(-1001)
    assert not rt.is_chat_allowed(-1002)


def test_pinned_request_applies_its_scope_without_a_tool_call(pinned):
    assert rt.is_chat_allowed(-1001)
    assert not rt.is_chat_allowed(-1002)


@rt.with_account(readonly=True)
async def _probe(account=None):
    scope = scopes.active_scope()
    return f"{scope.name}:{rt.get_client(account).name}:{rt.is_chat_allowed(-1001)}"


@rt.with_account(readonly=False)
async def _write_probe(account=None):
    return scopes.active_scope().name


@pytest.mark.asyncio
async def test_with_account_runs_a_named_scope_only(two_scopes):
    assert await _probe(account="work") == "work:second:False"
    assert await _probe(account="peptides") == "peptides:andrew:True"


@pytest.mark.asyncio
async def test_with_account_fans_read_tools_out_over_scopes(two_scopes):
    result = await _probe()

    assert "[peptides]" in result and "peptides:andrew:True" in result
    assert "[work]" in result and "work:second:False" in result


@pytest.mark.asyncio
async def test_with_account_requires_a_scope_for_write_tools(two_scopes):
    result = await _write_probe()

    assert "'account' is required" in result and "peptides, work" in result


@pytest.mark.asyncio
async def test_with_account_refuses_an_unknown_scope_without_echoing_it(two_scopes):
    result = await _probe(account="secret\nvalue")

    assert result.startswith("Error: Unknown scope.")
    assert "secret" not in result


@pytest.mark.asyncio
async def test_with_account_on_a_pinned_request_stays_in_its_scope(pinned):
    assert await _probe() == "peptides:andrew:True"
    assert (await _probe(account="work")).startswith("Error: Unknown scope.")


@pytest.mark.asyncio
async def test_scope_does_not_leak_after_a_tool_call(two_scopes):
    await _probe(account="work")

    assert scopes._CURRENT_SCOPE.get() is None
    assert not rt.is_chat_allowed(-1002)


# ==============================================================================
# 3. Tools
# ==============================================================================


@pytest.mark.asyncio
async def test_list_scopes_describes_every_scope_on_the_catalog(two_scopes):
    listed = json.loads(await accounts.list_scopes())

    assert [s["name"] for s in listed] == ["peptides", "work"]
    assert listed[0] == {
        "name": "peptides",
        "code": "pepcode123",
        "description": "Peptide suppliers",
        "folder": "Пептиды",
        "folder_chats": 1,
        "chats": ["-1001"],
    }


@pytest.mark.asyncio
async def test_list_scopes_on_a_pinned_request_shows_only_its_scope(pinned):
    listed = json.loads(await accounts.list_scopes())

    assert [s["name"] for s in listed] == ["peptides"]


@pytest.mark.asyncio
async def test_list_scopes_without_scopes(monkeypatch):
    monkeypatch.setattr(scopes, "SCOPES", {})

    assert await accounts.list_scopes() == "No scopes configured."


@pytest.mark.asyncio
async def test_list_accounts_lists_scopes_instead_of_accounts(pinned):
    result = await accounts.list_accounts()

    assert result.startswith("peptides: andrew")
    assert "second" not in result


def test_every_tool_with_an_account_argument_runs_through_with_account():
    """Scope binding lives in with_account; a tool outside it would see no scope.

    Only the event tools take `account` without it, and they are refused with scopes.
    """
    import ast
    import glob

    outside, refused = set(), set()
    for path in glob.glob(os.path.join(os.path.dirname(rt.__file__), "tools", "*.py")):
        with open(path, encoding="utf-8") as file:
            tree = ast.parse(file.read())
        for node in ast.walk(tree):
            if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                continue
            decorators = [ast.unparse(d) for d in node.decorator_list]
            arguments = [a.arg for a in node.args.args + node.args.kwonlyargs]
            if (
                any(d.startswith("mcp.tool") for d in decorators)
                and "account" in arguments
                and not any(d.startswith("with_account") for d in decorators)
            ):
                outside.add(node.name)
            if any(d.startswith("mcp.tool") for d in decorators) and (
                "refused_with_scopes" in decorators
            ):
                refused.add(node.name)

    assert outside == {"wait_for_events", "wait_for_new_message", "wait_for_settled_message"}
    assert outside < refused


# ==============================================================================
# 4. Events are refused with scopes
# ==============================================================================


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "tool, kwargs",
    [
        (events.wait_for_events, {"timeout": 0}),
        (events.wait_for_new_message, {"timeout": 0}),
        (events.wait_for_settled_message, {"max_wait_ms": 0}),
        (events.enable_incoming_feed, {}),
    ],
)
async def test_event_tools_are_refused_with_scopes(two_scopes, tool, kwargs):
    assert await tool(**kwargs) == rt.SCOPED_EVENTS_UNAVAILABLE


@pytest.mark.asyncio
async def test_mcp_event_subscriptions_are_refused_with_scopes(two_scopes):
    with pytest.raises(event_source.EventError, match="not available when scopes"):
        await event_source.normalize_arguments({"account": "peptides", "all_chats": True})


def test_mcp_event_records_are_never_delivered_with_scopes(two_scopes):
    args = {"account": "andrew", "all_chats": True, "include_outgoing": True}

    assert not event_source.event_allowed(args, {"account": "andrew", "chat_id": -1001})


# ==============================================================================
# 5. HTTP routing
# ==============================================================================


async def _echo(scope, receive, send):
    pinned = scopes._REQUEST_SCOPE.get()
    body = json.dumps({"path": scope["path"], "scope": pinned.name if pinned else None}).encode()
    await send({"type": "http.response.start", "status": 200, "headers": []})
    await send({"type": "http.response.body", "body": body})


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "path, status, expected",
    [
        ("/pepcode123/mcp", 200, {"path": "/mcp", "scope": "peptides"}),
        ("/workcode456/mcp/", 200, {"path": "/mcp/", "scope": "work"}),
        ("/mcp", 200, {"path": "/mcp", "scope": None}),
        ("/unknown12/mcp", 404, None),
        ("/pepcode123/other", 404, None),
        ("/", 404, None),
    ],
)
async def test_scope_routing_pins_the_scope_of_the_path(two_scopes, path, status, expected):
    app = ScopeRoutingMiddleware(_echo, "/mcp")
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://localhost"
    ) as client:
        response = await client.post(path)

    assert response.status_code == status
    if expected is not None:
        assert response.json() == expected


def _scope_app():
    server = FastMCP("scopes-test", stateless_http=True)

    @server.tool()
    async def which_scope() -> str:
        scope = scopes.active_scope()
        return scope.name if scope else "none"

    return create_streamable_http_app(server)


def _tool_text(response):
    text = response.text
    if text.startswith(("event:", "data:")):
        text = next(line[6:] for line in text.splitlines() if line.startswith("data: "))
    return json.loads(text)["result"]["content"][0]["text"]


@pytest.mark.asyncio
@pytest.mark.parametrize("path, expected", [("/pepcode123/mcp", "peptides"), ("/mcp", "none")])
async def test_a_tool_call_runs_in_the_scope_of_its_path(two_scopes, path, expected):
    app = _scope_app()
    starlette_app = app.app.app
    call = {
        "jsonrpc": "2.0",
        "id": 1,
        "method": "tools/call",
        "params": {"name": "which_scope", "arguments": {}},
    }
    async with (
        starlette_app.router.lifespan_context(starlette_app),
        httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://localhost:8765"
        ) as client,
    ):
        response = await client.post(
            path, headers={"Accept": "application/json, text/event-stream"}, json=call
        )

    assert response.status_code == 200
    assert _tool_text(response) == expected


def test_http_app_has_no_scope_routing_without_scopes(monkeypatch):
    monkeypatch.setattr(scopes, "SCOPES", {})
    os.environ.pop("TELEGRAM_MCP_HTTP_TOKEN", None)

    assert not isinstance(_scope_app(), ScopeRoutingMiddleware)
