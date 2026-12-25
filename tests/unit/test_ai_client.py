"""Verifica la petición HTTP que emite el SDK contra un servidor local."""

from __future__ import annotations

import asyncio
import json

import pytest

from src.ai_auditor.client import AnthropicProvider
from src.ai_auditor.schemas import AIAuditInput, Tier

REPLY = {
    "id": "msg_1",
    "type": "message",
    "role": "assistant",
    "model": "servido",
    "content": [{"type": "text", "text": "{}"}],
    "stop_reason": "end_turn",
    "stop_sequence": None,
    "usage": {"input_tokens": 11, "output_tokens": 7},
}


@pytest.mark.parametrize("tier", ["fast", "reasoning"])
async def test_request_shape(tier: Tier, monkeypatch: pytest.MonkeyPatch) -> None:
    seen: dict[str, object] = {}

    async def handle(reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        head = (await reader.readuntil(b"\r\n\r\n")).decode().lower()
        size = int(head.split("content-length: ")[1].split("\r\n")[0])
        seen["head"], seen["body"] = head, json.loads(await reader.readexactly(size))
        body = json.dumps(REPLY).encode()
        writer.write(
            b"HTTP/1.1 200 OK\r\ncontent-type: application/json\r\nconnection: close\r\n"
            + f"content-length: {len(body)}\r\n\r\n".encode()
            + body
        )
        await writer.drain()
        writer.close()

    server = await asyncio.start_server(handle, "127.0.0.1", 0)
    port = server.sockets[0].getsockname()[1]
    monkeypatch.setenv("ANTHROPIC_BASE_URL", f"http://127.0.0.1:{port}")
    provider = AnthropicProvider("clave-de-prueba", 5, reasoning_fallback=True)
    event = AIAuditInput(
        venue="v",
        market_symbol="m",
        direction="long",
        notional_usd=1,
        optima_regime="r",
        kalman_deviation_zscore=0,
    )
    async with server:
        result = await provider.complete(
            model="modelo", tier=tier, system="s", event=event, max_tokens=100
        )
        await provider.aclose()
    body = seen["body"]
    assert isinstance(body, dict)
    assert (result.model, result.input_tokens, result.output_tokens) == ("servido", 11, 7)
    assert body["model"] == "modelo"
    schema = body["output_config"]["format"]["schema"]
    assert schema["additionalProperties"] is False
    assert len(schema["required"]) == 6
    assert "temperature" not in body and "thinking" not in body
    assert ("fallbacks" in body) == (tier == "reasoning")
    assert ("server-side-fallback" in str(seen["head"])) == (tier == "reasoning")
