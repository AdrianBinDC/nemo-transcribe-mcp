import pytest
from httpx import ASGITransport, AsyncClient
from mcp.server import MCPServer
from starlette.requests import Request
from starlette.responses import JSONResponse

from nemo_transcribe_mcp.cli import _bearer_app


@pytest.mark.anyio
async def test_healthz_is_open_and_mcp_needs_bearer() -> None:
    server = MCPServer(name="test")

    @server.custom_route("/healthz", methods=["GET"])
    async def healthz(_request: Request) -> JSONResponse:
        return JSONResponse({"status": "ok"})

    inner = server.streamable_http_app(streamable_http_path="/mcp")
    app = _bearer_app(inner, "secret")
    transport = ASGITransport(app=app)

    async with (
        inner.router.lifespan_context(inner),
        AsyncClient(transport=transport, base_url="http://test") as client,
    ):
        health = await client.get("/healthz")
        assert health.status_code == 200
        assert health.json() == {"status": "ok"}

        missing = await client.post("/mcp")
        assert missing.status_code == 401
        assert missing.json() == {"error": "unauthorized"}

        wrong = await client.post("/mcp", headers={"Authorization": "Bearer nope"})
        assert wrong.status_code == 401
        assert wrong.json() == {"error": "unauthorized"}

        allowed = await client.post("/mcp", headers={"Authorization": "Bearer secret"})
        assert allowed.status_code != 401


@pytest.mark.anyio
async def test_bearer_app_passes_non_http_scopes_through() -> None:
    seen: list[dict[str, object]] = []

    async def inner(scope, receive, send) -> None:
        seen.append(scope)

    app = _bearer_app(inner, "secret")
    scope = {"type": "lifespan"}
    await app(scope, None, None)

    assert seen == [scope]
