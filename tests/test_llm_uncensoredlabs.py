from __future__ import annotations

import json
from pathlib import Path

import httpx
import llm
import pytest
from click.testing import CliRunner
from llm.cli import cli

import llm_uncensoredlabs as plugin


SAMPLE_MODELS_PAYLOAD = {
    "object": "list",
    "data": [
        {
            "id": "deepseek-v4.1-flash-1017-abliterated",
            "object": "model",
            "owned_by": "DeepSeek",
            "name": "DeepSeek V4.1 Flash 1017 Abliterated",
            "classification": "abliterated",
            "description": "Abliterated model weights.",
            "context_length": 1048576,
            "max_output_tokens": 131072,
            "pricing": {
                "input_nano_per_million": "120000000",
                "cached_nano_per_million": "19000000",
                "output_nano_per_million": "450000000",
            },
            "capabilities": ["text", "streaming", "tools", "images"],
            "reasoning_efforts": ["none", "low", "high", "max"],
            "status": "available",
        },
        {
            "id": "glm-5.3-abliterated",
            "object": "model",
            "owned_by": "Zhipu AI",
            "name": "GLM-5.3 Abliterated",
            "classification": "abliterated",
            "description": "Abliterated model weights.",
            "context_length": 1048576,
            "max_output_tokens": 131072,
            "pricing": {
                "input_nano_per_million": "1000000000",
                "cached_nano_per_million": "150000000",
                "output_nano_per_million": "2000000000",
            },
            "capabilities": ["text", "streaming", "tools"],
            "reasoning_efforts": ["low", "high", "max"],
            "status": "available",
        },
        {
            "id": "minimax-m3.1-flash",
            "object": "model",
            "owned_by": "MiniMax",
            "name": "MiniMax M3.1 Flash",
            "classification": "standard",
            "description": "Standard original model weights.",
            "context_length": 1048576,
            "max_output_tokens": 512000,
            "pricing": {
                "input_nano_per_million": "20000000",
                "cached_nano_per_million": "2000000",
                "output_nano_per_million": "80000000",
            },
            "capabilities": ["text", "streaming", "tools", "images"],
            "reasoning_efforts": ["low", "high", "max"],
            "status": "available",
        },
    ],
}

SAMPLE_CREDITS_PAYLOAD = {
    "object": "credits",
    "data": {
        "balance_nano": "15000000000",
        "reserved_nano": "500000000",
        "available_nano": "14500000000",
        "balance_usd": 15.0,
        "reserved_usd": 0.5,
        "available_usd": 14.5,
        "plan_id": "payg",
        "discount_bps": 500,
    },
}

SAMPLE_KEY_PAYLOAD = {
    "object": "api_key",
    "data": {
        "id": "key_test_123",
        "name": "CLI Key",
        "prefix": "ul_live_abcd",
        "created_at": 1765000000,
        "last_used_at": None,
        "balance_nano": "15000000000",
        "reserved_nano": "500000000",
        "available_nano": "14500000000",
        "balance_usd": 15.0,
        "reserved_usd": 0.5,
        "available_usd": 14.5,
        "spend_limit_nano": "50000000000",
        "spent_nano": "2500000000",
        "key_held_nano": "500000000",
        "remaining_spend_limit_nano": "47000000000",
        "spend_limit_usd": 50.0,
        "spent_usd": 2.5,
        "key_held_usd": 0.5,
        "remaining_spend_limit_usd": 47.0,
        "request_limit": None,
        "concurrency_limit": 10,
        "model_allowlist": None,
        "plan_id": "payg",
        "discount_bps": 500,
    },
}


class _FakeResponse:
    def __init__(self, status_code: int, payload: dict):
        self.status_code = status_code
        self._payload = payload
        self.text = json.dumps(payload)

    def json(self) -> dict:
        return self._payload

    def raise_for_status(self) -> None:
        if self.status_code >= 400:
            req = httpx.Request("GET", "https://uncensoredlabs.dev/v1/test")
            resp = httpx.Response(self.status_code, request=req, text=self.text)
            raise httpx.HTTPStatusError("HTTP error", request=req, response=resp)


def test_pricing_formatting():
    assert plugin.nano_to_usd("120000000") == pytest.approx(0.12)
    assert plugin.format_usd_per_million("10000000") == "$0.01/1M"
    assert plugin.format_usd_per_million("19000000") == "$0.019/1M"
    assert plugin.format_usd_per_million("2500000000") == "$2.50/1M"
    formatted = plugin.format_pricing(
        {
            "input_nano_per_million": "120000000",
            "cached_nano_per_million": "19000000",
            "output_nano_per_million": "450000000",
        }
    )
    assert formatted == "in $0.12/1M, cached $0.019/1M, out $0.45/1M"


def test_fetch_cached_models_writes_and_reads_cache(tmp_path: Path, monkeypatch):
    calls: list[str] = []

    def fake_get(url: str, **kwargs):
        calls.append(url)
        return _FakeResponse(200, SAMPLE_MODELS_PAYLOAD)

    monkeypatch.setattr(httpx, "get", fake_get)
    cache_file = tmp_path / "models.json"

    first = plugin.fetch_cached_models(cache_path=cache_file)
    assert len(first) == 3
    assert calls == ["https://uncensoredlabs.dev/v1/models"]
    assert cache_file.is_file()

    # Second call should read from cache without hitting HTTP
    second = plugin.fetch_cached_models(cache_path=cache_file)
    assert len(second) == 3
    assert len(calls) == 1

    # skip_cache=True forces a fresh HTTP call
    third = plugin.fetch_cached_models(cache_path=cache_file, skip_cache=True)
    assert len(third) == 3
    assert len(calls) == 2


def test_fetch_cached_models_falls_back_on_network_error(tmp_path: Path, monkeypatch):
    def fake_get(url: str, **kwargs):
        raise httpx.ConnectError("offline")

    monkeypatch.setattr(httpx, "get", fake_get)
    models = plugin.fetch_cached_models(cache_path=tmp_path / "missing.json")
    assert len(models) == len(plugin.FALLBACK_MODELS)
    ids = {m["id"] for m in models}
    assert "deepseek-v4.1-flash-1017-abliterated" in ids
    assert "kimi-k3.1-pro-abliterated" in ids
    assert "glm-5.3-abliterated" in ids


def test_register_models_sets_vision_and_key_metadata(tmp_path: Path, monkeypatch):
    monkeypatch.setattr(plugin, "get_cache_path", lambda: tmp_path / "models.json")
    monkeypatch.setattr(
        httpx, "get", lambda url, **kwargs: _FakeResponse(200, SAMPLE_MODELS_PAYLOAD)
    )

    registered: list[tuple] = []

    def fake_register(sync_model, async_model=None):
        registered.append((sync_model, async_model))

    plugin.register_models(fake_register)
    assert len(registered) == 3

    by_id = {sync.model_id: (sync, async_m) for sync, async_m in registered}
    ds_sync, ds_async = by_id["uncensoredlabs/deepseek-v4.1-flash-1017-abliterated"]
    assert ds_sync.model_name == "deepseek-v4.1-flash-1017-abliterated"
    assert ds_sync.api_base == "https://uncensoredlabs.dev/v1"
    assert ds_sync.needs_key == "uncensoredlabs"
    assert ds_sync.key_env_var == "UNCENSOREDLABS_API_KEY"
    assert ds_sync.vision is True
    assert "image/png" in ds_sync.attachment_types
    assert ds_async.needs_key == "uncensoredlabs"
    assert str(ds_sync) == "UncensoredLabs: uncensoredlabs/deepseek-v4.1-flash-1017-abliterated"

    # glm-5.3-abliterated does not declare "images" capability
    glm_sync, _ = by_id["uncensoredlabs/glm-5.3-abliterated"]
    assert glm_sync.vision is False
    assert "image/png" not in glm_sync.attachment_types


def test_cli_models_command(tmp_path: Path, monkeypatch):
    monkeypatch.setattr(plugin, "get_cache_path", lambda: tmp_path / "models.json")
    monkeypatch.setattr(
        httpx, "get", lambda url, **kwargs: _FakeResponse(200, SAMPLE_MODELS_PAYLOAD)
    )

    runner = CliRunner()
    result = runner.invoke(cli, ["uncensoredlabs", "models", "--refresh"])
    assert result.exit_code == 0, result.output
    assert "uncensoredlabs/deepseek-v4.1-flash-1017-abliterated" in result.output
    assert "in $0.12/1M, cached $0.019/1M, out $0.45/1M" in result.output
    assert "uncensoredlabs/minimax-m3.1-flash" in result.output

    # --abliterated filters out standard models
    ablit = runner.invoke(cli, ["uncensoredlabs", "models", "--abliterated", "--json"])
    assert ablit.exit_code == 0, ablit.output
    parsed = json.loads(ablit.output)
    assert [m["id"] for m in parsed] == [
        "deepseek-v4.1-flash-1017-abliterated",
        "glm-5.3-abliterated",
    ]


def test_cli_credits_command(monkeypatch):
    seen_urls: list[str] = []
    seen_auth: list[str] = []

    def fake_get(url: str, headers=None, **kwargs):
        seen_urls.append(url)
        seen_auth.append((headers or {}).get("Authorization", ""))
        if url.endswith("/credits"):
            return _FakeResponse(200, SAMPLE_CREDITS_PAYLOAD)
        if url.endswith("/key"):
            return _FakeResponse(200, SAMPLE_KEY_PAYLOAD)
        raise AssertionError(f"Unexpected URL: {url}")

    monkeypatch.setattr(httpx, "get", fake_get)
    monkeypatch.setenv("UNCENSOREDLABS_API_KEY", "ul_test_secret")

    runner = CliRunner()
    result = runner.invoke(cli, ["uncensoredlabs", "credits"])
    assert result.exit_code == 0, result.output
    assert seen_urls == [
        "https://uncensoredlabs.dev/v1/credits",
        "https://uncensoredlabs.dev/v1/key",
    ]
    assert seen_auth == ["Bearer ul_test_secret", "Bearer ul_test_secret"]
    assert "Available: $14.5000" in result.output
    assert "CLI Key (ul_live_abcd)" in result.output
    assert "Spend cap: $50.0000" in result.output

    json_res = runner.invoke(cli, ["uncensoredlabs", "credits", "--json"])
    assert json_res.exit_code == 0, json_res.output
    payload = json.loads(json_res.output)
    assert payload["credits"]["available_usd"] == 14.5
    assert payload["key"]["prefix"] == "ul_live_abcd"


def test_cli_credits_missing_key(monkeypatch):
    monkeypatch.delenv("UNCENSOREDLABS_API_KEY", raising=False)
    monkeypatch.setattr(llm, "get_key", lambda *args, **kwargs: None)

    runner = CliRunner()
    result = runner.invoke(cli, ["uncensoredlabs", "credits"])
    assert result.exit_code != 0
    assert "No UncensoredLabs API key found" in result.output
