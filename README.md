# llm-uncensoredlabs

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

Plugin for Simon Willison's [`llm`](https://llm.datasette.io/) CLI and Python library providing access to [UncensoredLabs](https://uncensoredlabs.dev) — a prepaid, zero-retention, no-KYC OpenAI-compatible API (with crypto / Monero funding) hosting abliterated and standard frontier models.

## Installation

Install directly through `llm`:

```bash
llm install llm-uncensoredlabs
```

Or with `pip`:

```bash
pip install llm-uncensoredlabs
```

## Configuration

Store your UncensoredLabs API key using `llm keys`:

```bash
llm keys set uncensoredlabs
# Paste your UncensoredLabs API key when prompted
```

Alternatively, export the `UNCENSOREDLABS_API_KEY` environment variable:

```bash
export UNCENSOREDLABS_API_KEY="your-api-key"
```

## Usage

Prompt any UncensoredLabs model using the `uncensoredlabs/` prefix:

```bash
llm -m uncensoredlabs/deepseek-v4.1-flash-1017-abliterated "Explain elliptic curve signatures concisely."
```

Pass an image attachment to vision-capable models:

```bash
llm -m uncensoredlabs/kimi-k3.1-pro-abliterated -a diagram.png "Describe this architecture."
```

Control reasoning effort on supported models:

```bash
llm -m uncensoredlabs/glm-5.3-abliterated -o reasoning_effort high "Prove the halting problem is undecidable."
```

### Plugin Commands

Inspect live models, capabilities, and per-1M token pricing (no API key required):

```bash
llm uncensoredlabs models
llm uncensoredlabs models --refresh
llm uncensoredlabs models --abliterated
llm uncensoredlabs models --json
```

Inspect your prepaid wallet credits (`/v1/credits`) and API key spend limits (`/v1/key`):

```bash
llm uncensoredlabs credits
llm uncensoredlabs credits --balance-only
llm uncensoredlabs credits --json
```

## Available Models

Live models are automatically discovered from `https://uncensoredlabs.dev/v1/models` (cached locally for 1 hour) with an offline fallback catalog:

| Model ID | Type | Context | Max Output | Vision | Pricing (Input / Cached / Output per 1M) |
| --- | --- | ---: | ---: | :---: | --- |
| `uncensoredlabs/deepseek-v4.1-flash-fast` | Standard | 1,048,576 | 262,144 | Yes | $0.01 / $0.002 / $0.08 |
| `uncensoredlabs/deepseek-v4.1-flash-1017-abliterated` | Abliterated | 1,048,576 | 131,072 | Yes | $0.12 / $0.019 / $0.45 |
| `uncensoredlabs/deepseek-v4.1-flash-abliterated-fast` | Abliterated | 1,048,576 | 65,536 | Yes | $0.12 / $0.025 / $0.45 |
| `uncensoredlabs/minimax-m3.1-flash` | Standard | 1,048,576 | 512,000 | Yes | $0.02 / $0.002 / $0.08 |
| `uncensoredlabs/kimi-k3.1-pro` | Standard | 1,048,576 | 131,072 | Yes | $0.25 / $0.15 / $2.50 |
| `uncensoredlabs/kimi-k3.1-pro-abliterated` | Abliterated | 1,048,576 | 131,072 | Yes | $1.50 / $0.15 / $3.00 |
| `uncensoredlabs/qwen4-35b-a3b-abliterated` | Abliterated | 1,048,576 | 131,072 | Yes | $0.03 / $0.003 / $0.12 |
| `uncensoredlabs/glm-5.3-abliterated` | Abliterated | 1,048,576 | 131,072 | No | $1.00 / $0.15 / $2.00 |
| `uncensoredlabs/glm-5.3-flash-abliterated` | Abliterated | 1,048,576 | 131,072 | Yes | $0.12 / $0.025 / $0.50 |

## Development

```bash
python -m venv .venv
source .venv/bin/activate  # or .venv\Scripts\activate on Windows
pip install -e ".[test]"
pytest
```

## License

MIT — see [LICENSE](LICENSE).
