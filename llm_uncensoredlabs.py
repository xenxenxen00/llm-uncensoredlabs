from __future__ import annotations

import inspect
import json
import os
import time
from pathlib import Path
from typing import Any

import click
import httpx
import llm
from llm.default_plugins.openai_models import AsyncChat, Chat

DEFAULT_API_BASE = "https://uncensoredlabs.dev/v1"
CACHE_FILENAME = "uncensoredlabs_models.json"
DEFAULT_CACHE_TTL_SECONDS = 3600
NANO_PER_USD = 1_000_000_000

# Live-verified fallback catalog from https://uncensoredlabs.dev/v1/models.
# Used automatically if the network is unavailable and no local cache exists.
FALLBACK_MODELS: list[dict[str, Any]] = [
    {
        "id": "deepseek-v4.1-flash-fast",
        "object": "model",
        "owned_by": "DeepSeek",
        "name": "DeepSeek V4.1 Flash 1017",
        "classification": "standard",
        "description": "Standard original model weights.",
        "context_length": 1048576,
        "max_output_tokens": 262144,
        "pricing": {
            "input_nano_per_million": "10000000",
            "cached_nano_per_million": "2000000",
            "output_nano_per_million": "80000000",
        },
        "capabilities": ["text", "streaming", "tools", "images"],
        "reasoning_efforts": ["none", "low", "high", "max"],
        "status": "available",
    },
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
        "id": "deepseek-v4.1-flash-abliterated-fast",
        "object": "model",
        "owned_by": "DeepSeek",
        "name": "DeepSeek V4.1 Flash 1017 Fast Abliterated",
        "classification": "abliterated",
        "description": "Abliterated model weights.",
        "context_length": 1048576,
        "max_output_tokens": 65536,
        "pricing": {
            "input_nano_per_million": "120000000",
            "cached_nano_per_million": "25000000",
            "output_nano_per_million": "450000000",
        },
        "capabilities": ["text", "streaming", "tools", "images"],
        "reasoning_efforts": ["none", "low", "high", "max"],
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
    {
        "id": "kimi-k3.1-pro",
        "object": "model",
        "owned_by": "Moonshot",
        "name": "Kimi K3.1 Pro",
        "classification": "standard",
        "description": "Standard original model weights.",
        "context_length": 1048576,
        "max_output_tokens": 131072,
        "pricing": {
            "input_nano_per_million": "250000000",
            "cached_nano_per_million": "150000000",
            "output_nano_per_million": "2500000000",
        },
        "capabilities": ["text", "streaming", "tools", "images"],
        "reasoning_efforts": ["low", "high", "max"],
        "status": "available",
    },
    {
        "id": "kimi-k3.1-pro-abliterated",
        "object": "model",
        "owned_by": "Moonshot",
        "name": "Kimi K3.1 Pro Abliterated",
        "classification": "abliterated",
        "description": "Abliterated model weights.",
        "context_length": 1048576,
        "max_output_tokens": 131072,
        "pricing": {
            "input_nano_per_million": "1500000000",
            "cached_nano_per_million": "150000000",
            "output_nano_per_million": "3000000000",
        },
        "capabilities": ["text", "streaming", "tools", "images"],
        "reasoning_efforts": ["low", "high", "max"],
        "status": "available",
    },
    {
        "id": "qwen4-35b-a3b-abliterated",
        "object": "model",
        "owned_by": "Qwen",
        "name": "Qwen4 35B A3B Abliterated",
        "classification": "abliterated",
        "description": "Abliterated model weights.",
        "context_length": 1048576,
        "max_output_tokens": 131072,
        "pricing": {
            "input_nano_per_million": "30000000",
            "cached_nano_per_million": "3000000",
            "output_nano_per_million": "120000000",
        },
        "capabilities": ["text", "streaming", "tools", "images"],
        "reasoning_efforts": ["low", "high", "max"],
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
        "id": "glm-5.3-flash-abliterated",
        "object": "model",
        "owned_by": "Zhipu AI",
        "name": "GLM-5.3 Flash Abliterated",
        "classification": "abliterated",
        "description": "Abliterated model weights.",
        "context_length": 1048576,
        "max_output_tokens": 131072,
        "pricing": {
            "input_nano_per_million": "120000000",
            "cached_nano_per_million": "25000000",
            "output_nano_per_million": "500000000",
        },
        "capabilities": ["text", "streaming", "tools", "images"],
        "reasoning_efforts": ["low", "high", "max"],
        "status": "available",
    },
]


def get_api_base() -> str:
    return os.environ.get("UNCENSOREDLABS_BASE_URL", DEFAULT_API_BASE).rstrip("/")


def get_cache_path() -> Path:
    return llm.user_dir() / CACHE_FILENAME


def nano_to_usd(nano: str | int | float | None) -> float | None:
    """Convert integer nano-USD string/number to USD float."""
    if nano is None:
        return None
    try:
        return int(nano) / NANO_PER_USD
    except (TypeError, ValueError):
        try:
            return float(nano) / NANO_PER_USD
        except (TypeError, ValueError):
            return None


def format_usd_per_million(nano: str | int | float | None) -> str:
    usd = nano_to_usd(nano)
    if usd is None:
        return "n/a"
    formatted = f"{usd:.6f}".rstrip("0").rstrip(".")
    if "." not in formatted:
        formatted += ".00"
    elif len(formatted.split(".")[1]) == 1:
        formatted += "0"
    return f"${formatted}/1M"


def format_pricing(pricing: dict[str, Any] | None) -> str:
    if not pricing:
        return "n/a"
    parts = []
    if pricing.get("input_nano_per_million") is not None:
        parts.append(f"in {format_usd_per_million(pricing['input_nano_per_million'])}")
    if pricing.get("cached_nano_per_million") is not None:
        parts.append(
            f"cached {format_usd_per_million(pricing['cached_nano_per_million'])}"
        )
    if pricing.get("output_nano_per_million") is not None:
        parts.append(f"out {format_usd_per_million(pricing['output_nano_per_million'])}")
    return ", ".join(parts) if parts else "n/a"


def fetch_cached_models(
    *,
    skip_cache: bool = False,
    cache_timeout: int = DEFAULT_CACHE_TTL_SECONDS,
    api_base: str | None = None,
    cache_path: Path | None = None,
    timeout: float = 10.0,
) -> list[dict[str, Any]]:
    """Fetch live model definitions from /v1/models with local JSON cache and fallback."""
    path = Path(cache_path) if cache_path is not None else get_cache_path()
    base = (api_base or get_api_base()).rstrip("/")

    if not skip_cache and path.is_file():
        age = time.time() - path.stat().st_mtime
        if age < cache_timeout:
            try:
                cached = json.loads(path.read_text(encoding="utf-8"))
                data = cached.get("data") if isinstance(cached, dict) else cached
                if isinstance(data, list) and data:
                    return data
            except (OSError, json.JSONDecodeError):
                pass

    try:
        response = httpx.get(
            f"{base}/models",
            follow_redirects=True,
            timeout=timeout,
            headers={"Accept": "application/json"},
        )
        response.raise_for_status()
        payload = response.json()
        data = payload.get("data") if isinstance(payload, dict) else None
        if isinstance(data, list) and data:
            try:
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
            except OSError:
                pass
            return data
    except (httpx.HTTPError, ValueError):
        pass

    # Fall back to stale cache if available
    if path.is_file():
        try:
            cached = json.loads(path.read_text(encoding="utf-8"))
            data = cached.get("data") if isinstance(cached, dict) else cached
            if isinstance(data, list) and data:
                return data
        except (OSError, json.JSONDecodeError):
            pass

    return [dict(m) for m in FALLBACK_MODELS]


class _UncensoredLabsMixin:
    needs_key = "uncensoredlabs"
    key_env_var = "UNCENSOREDLABS_API_KEY"

    def __str__(self) -> str:
        return f"UncensoredLabs: {self.model_id}"


class UncensoredLabsChat(_UncensoredLabsMixin, Chat):
    pass


class UncensoredLabsAsyncChat(_UncensoredLabsMixin, AsyncChat):
    pass


def _filter_supported_kwargs(cls: type, kwargs: dict[str, Any]) -> dict[str, Any]:
    params = inspect.signature(cls.__init__).parameters
    if any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values()):
        return kwargs
    return {k: v for k, v in kwargs.items() if k in params}


def _model_kwargs(model_def: dict[str, Any], api_base: str) -> dict[str, Any]:
    model_name = model_def["id"]
    capabilities = set(model_def.get("capabilities") or [])
    reasoning_efforts = model_def.get("reasoning_efforts") or []
    return {
        "model_id": f"uncensoredlabs/{model_name}",
        "model_name": model_name,
        "api_base": api_base,
        "can_stream": "streaming" in capabilities or True,
        "vision": "images" in capabilities,
        "reasoning": bool(reasoning_efforts),
        "supports_schema": True,
        "supports_tools": "tools" in capabilities,
    }


@llm.hookimpl
def register_models(register):
    api_base = get_api_base()
    models = fetch_cached_models(api_base=api_base)
    for model_def in models:
        if not isinstance(model_def, dict) or not model_def.get("id"):
            continue
        raw_kwargs = _model_kwargs(model_def, api_base)
        sync_model = UncensoredLabsChat(
            **_filter_supported_kwargs(UncensoredLabsChat, raw_kwargs)
        )
        async_model = UncensoredLabsAsyncChat(
            **_filter_supported_kwargs(UncensoredLabsAsyncChat, raw_kwargs)
        )
        register(sync_model, async_model)


def _format_usd(value: float | int | None) -> str:
    if value is None:
        return "unlimited"
    return f"${float(value):.6f}".rstrip("0").rstrip(".") if float(value) < 0.01 and float(value) != 0 else f"${float(value):.4f}"


def _resolve_api_key(key: str | None) -> str:
    resolved = llm.get_key(key, "uncensoredlabs", "UNCENSOREDLABS_API_KEY")
    if not resolved:
        raise click.ClickException(
            "No UncensoredLabs API key found. Set one with "
            "`llm keys set uncensoredlabs` or set UNCENSOREDLABS_API_KEY."
        )
    return resolved


@llm.hookimpl
def register_commands(cli):
    @cli.group()
    def uncensoredlabs():
        """Commands for UncensoredLabs models and prepaid credits."""

    @uncensoredlabs.command("models")
    @click.option(
        "--refresh",
        is_flag=True,
        help="Bypass the local cache and fetch live models from /v1/models.",
    )
    @click.option(
        "--abliterated",
        is_flag=True,
        help="Only show abliterated/uncensored model variants.",
    )
    @click.option(
        "as_json",
        "--json",
        is_flag=True,
        help="Output raw JSON model definitions.",
    )
    def models_cmd(refresh: bool, abliterated: bool, as_json: bool):
        """List available UncensoredLabs models, capabilities, and pricing."""
        model_list = fetch_cached_models(skip_cache=refresh)
        if abliterated:
            model_list = [
                m
                for m in model_list
                if m.get("classification") in ("abliterated", "uncensored")
            ]

        if as_json:
            click.echo(json.dumps(model_list, indent=2))
            return

        if not model_list:
            click.echo("No models found.")
            return

        for m in model_list:
            caps = ", ".join(m.get("capabilities") or [])
            efforts = ", ".join(m.get("reasoning_efforts") or [])
            ctx = m.get("context_length")
            max_out = m.get("max_output_tokens")
            lines = [
                f"- id: uncensoredlabs/{m['id']}",
                f"  name: {m.get('name', m['id'])}",
                f"  owned_by: {m.get('owned_by', 'unknown')} ({m.get('classification', 'standard')})",
                f"  context_length: {ctx:,}" if isinstance(ctx, int) else f"  context_length: {ctx}",
                f"  max_output_tokens: {max_out:,}" if isinstance(max_out, int) else f"  max_output_tokens: {max_out}",
                f"  capabilities: {caps or 'text'}",
            ]
            if efforts:
                lines.append(f"  reasoning_efforts: {efforts}")
            lines.append(f"  pricing: {format_pricing(m.get('pricing'))}")
            click.echo("\n".join(lines) + "\n")

    @uncensoredlabs.command("credits")
    @click.option("--key", default=None, help="Explicit UncensoredLabs API key.")
    @click.option(
        "--balance-only",
        is_flag=True,
        help="Query only /v1/credits instead of both /v1/key and /v1/credits.",
    )
    @click.option(
        "as_json",
        "--json",
        is_flag=True,
        help="Output raw JSON from /v1/key and /v1/credits.",
    )
    def credits_cmd(key: str | None, balance_only: bool, as_json: bool):
        """Inspect prepaid credit balance (/v1/credits) and API key limits (/v1/key)."""
        api_key = _resolve_api_key(key)
        api_base = get_api_base()
        headers = {
            "Authorization": f"Bearer {api_key}",
            "Accept": "application/json",
        }

        try:
            credits_resp = httpx.get(
                f"{api_base}/credits", headers=headers, timeout=15.0
            )
            credits_resp.raise_for_status()
            credits_payload = credits_resp.json()

            key_payload: dict[str, Any] | None = None
            if not balance_only:
                key_resp = httpx.get(f"{api_base}/key", headers=headers, timeout=15.0)
                key_resp.raise_for_status()
                key_payload = key_resp.json()
        except httpx.HTTPStatusError as exc:
            detail = exc.response.text
            try:
                err_json = exc.response.json()
                detail = err_json.get("error", {}).get("message", detail)
            except ValueError:
                pass
            raise click.ClickException(
                f"UncensoredLabs API error ({exc.response.status_code}): {detail}"
            ) from exc
        except httpx.HTTPError as exc:
            raise click.ClickException(
                f"Failed to contact UncensoredLabs API: {exc}"
            ) from exc

        credits_data = (
            credits_payload.get("data", credits_payload)
            if isinstance(credits_payload, dict)
            else {}
        )
        key_data = (
            key_payload.get("data", key_payload)
            if isinstance(key_payload, dict)
            else None
        )

        if as_json:
            out: dict[str, Any] = {"credits": credits_data}
            if key_data is not None:
                out["key"] = key_data
            click.echo(json.dumps(out, indent=2))
            return

        click.echo("Account Credits (/v1/credits):")
        click.echo(f"  Available: {_format_usd(credits_data.get('available_usd', 0))}")
        click.echo(f"  Balance:   {_format_usd(credits_data.get('balance_usd', 0))}")
        click.echo(f"  Reserved:  {_format_usd(credits_data.get('reserved_usd', 0))}")
        if credits_data.get("plan_id"):
            click.echo(f"  Plan:      {credits_data['plan_id']}")
        if credits_data.get("discount_bps"):
            pct = credits_data["discount_bps"] / 100.0
            click.echo(f"  Discount:  {pct:.2f}% ({credits_data['discount_bps']} bps)")

        if key_data is not None:
            click.echo("\nAPI Key Limits (/v1/key):")
            click.echo(
                f"  Key:       {key_data.get('name', 'unnamed')} ({key_data.get('prefix', '')})"
            )
            click.echo(f"  Spent:     {_format_usd(key_data.get('spent_usd', 0))}")
            click.echo(
                f"  Spend cap: {_format_usd(key_data.get('spend_limit_usd'))}"
            )
            if key_data.get("remaining_spend_limit_usd") is not None:
                click.echo(
                    f"  Remaining: {_format_usd(key_data.get('remaining_spend_limit_usd'))}"
                )
            allowlist = key_data.get("model_allowlist")
            click.echo(
                f"  Models:    {', '.join(allowlist) if allowlist else 'all enabled models'}"
            )
