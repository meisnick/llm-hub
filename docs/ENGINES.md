# Engines

All numbers here were measured on an M2 Max with 64 GB, one request at a time.

## llama.cpp (`engine: "llama.cpp"`)

Use mainline [ggml-org/llama.cpp](https://github.com/ggml-org/llama.cpp) built with Metal.
Recommended flags:

```
llama-server -m <model.gguf> --alias <id> --host 127.0.0.1 --port {port}
  -c <ctx> -ngl 999 --parallel 1 -b 2048 -ub 2048 -fa on
  --reasoning-format none --metrics
```

| Flag | Why |
|---|---|
| `--reasoning-format none` | **required.** The model emits raw think tags and the proxy is the single place reasoning is split. Letting both split produces doubled or empty reasoning. |
| `--parallel 1` | one slot gets the whole context; the hub is single-user |
| `-b 2048 -ub 2048` | large prefill batches; noticeably faster prompt processing on Apple GPUs |
| `-fa on` | flash attention; smaller KV and faster long context |
| `-ngl 999` | everything on the GPU |
| `--metrics` | Prometheus `/metrics` for external monitoring |
| `--reasoning-effort high` | optional per-model default when clients send none |

Notes:

- Some llama.cpp builds reject `response_format: json_schema` ("Failed to initialize
  samplers"). The proxy rewrites simple schemas to a GBNF grammar, so client title
  generation keeps working.
- Chat templates disagree on accepted `reasoning_effort` values. The proxy reads
  `chat_template_caps.reasoning_effort_levels` (and falls back to regex on `chat_template`)
  live from `/props`. When a template has no `enable_thinking` switch (such as Muse Glimmer
  1.5), `"none"` is clamped to the lowest supported level (`"low"`) so `llama-server` never
  silently falls back to `xhigh`.
- **DFlash-2 speculative decoding + native PEG parsers (`Muse-Glimmer-1.5-30B`)**: models
  whose chat format uses structured recipients/XML tool calls (`to=self`/`to=user` +
  `<atem:function_calls>`) instead of `<think>` tags should omit `--reasoning-format none`
  and set `"engine": "openai"` in `hub.json` so `llama-server`'s native PEG parser splits
  reasoning, parses tools, and enforces `response_format: json_schema` natively. Add a
  DFlash-2 drafter with `-md <dflash.gguf> --spec-draft-ngl 999 --spec-draft-n-max 7`. On
  Apple Silicon Metal, **`n_max=7` (verify batch 8)** hits the 8-column `mul_mv` sweet spot
  (**38.5 tok/s** code / **22.7 tok/s** prose vs 19.0 baseline); `n_max >= 8` drops off
  sharply. The proxy also surfaces `llama-server`'s `draft_n` / `draft_n_accepted` in `/stats`.
- **Hybrid Mamba/attention MoE models** (Nemotron-3.5-Lightning-30B-A3B, `NEMOTRON_H_MOE`)
  run on mainline. Only the attention layers keep a KV cache, so 128K of context costs
  far less memory than on a dense transformer. Its Q8_0 file is 33.6 GB, needs about 39 GB
  resident at 128K, and decodes at about 65–69 tok/s (3B active parameters, ~860–890 tok/s
  prefill). Thinking is on by default; `reasoning_effort: none` turns it off. NVIDIA
  recommends temperature 1.0 and top_p 0.95.

## oMLX (`engine: "openai"`)

[oMLX](https://github.com/jundot/omlx) serves MLX models with MTP/DFlash-2 speculative
decoding, prefix caching, and SSD/PLE offloading on Apple Silicon.

```
omlx serve --model-dir ~/.config/llmhub/omlx-qwen4-models --host 127.0.0.1 --port {port}
           --headless --hot-cache-max-size 8GB
```

- Point `--model-dir` at a dedicated per-model directory containing a symlink named after the
  model's hub `id` (e.g. `Qwen4-35B-A3B -> ~/models/Qwen4-35B-A3B-oQ4e-mtp`) so each launchd
  server exposes only that one model.
- Configure per-model options (`trust_remote_code`, `dflash_enabled`, `dflash_draft_model`,
  `qwen4_ple_ssd_offload`, `mtp_enabled`) in `~/.omlx/model_settings.json` and set
  `hot_cache_only: true` in `~/.omlx/settings.json` for fast RAM-only prefix cache hits with
  zero SSD writes.
- oMLX flattens `role == "tool"` multimodal lists to text, silently dropping `image_url`
  parts. `llm_proxy.py` automatically hoists tool-result images into a trailing synthetic
  `role == "user"` message so VLM tool loops still see returned images without busting the
  prefix cache.
- Measured on M2 Max 64 GB: **Qwen4-35B-A3B** (`oMLX 0.8.7` + DFlash-2 + `xgrammar`) runs
  **80–102 tok/s** (warm TTFT 0.19s at 2.2K, cold prefill ~890 tok/s); **Inkling-2-Mini**
  (`oMLX 0.8.2`, 26B-A3B MTP) runs **27–49 tok/s** across 12K–25K contexts (used here because
  `llama.cpp` Metal hung on that architecture). For dense 30B **Muse-Glimmer-1.5-30B** on
  M2 Max (pre-M5, no NAX), `llama.cpp` (`n_max=7`) beat `oMLX 0.8.7` on 8/10 workloads — see
  [MODELS_LOG.md](MODELS_LOG.md).

## mtplx (`engine: "mtplx"`)

mtplx (Homebrew `mtplx`) is an MLX engine with multi-token-prediction
(MTP) speculative decoding. It drafts several tokens ahead and verifies them in one pass.

```
mtplx serve --model <repo-or-path> --port {port} --preserve-thinking off
            --tool-prompt-mode native --no-auth
```

- **`--no-auth` is required.** mtplx enables auth by default and the proxy would get 401s.
- It emits reasoning already split (`reasoning_content`), so the proxy passes it through.
- `reasoning_effort` maps to `xhigh` natively; `none` sends `reasoning: off`.
- Structured output is enforced natively, but only with `llguidance` installed in mtplx's
  venv. A Homebrew upgrade creates a **new** venv, so reinstall it after upgrading or
  `response_format` requests return 400.
- Its `prompt_per_second` divides *total* prompt tokens by the time spent on *new* tokens,
  which gives absurd rates on cache hits. The proxy recomputes prefill speed ([STATS.md](STATS.md)).
- The server runs as a child process that can outlive its launchd job. `llm_switch.py`
  kills such strays.
- Decode is about 2× llama.cpp on the same 27B weights for prose (34 vs 17 tok/s). Prefill
  is roughly equal.
- If a turn's thinking runs past `max_tokens` the answer comes back empty. Use realistic
  budgets (16K) or `--reasoning-effort medium`.

## TensorFold (`engine: "tensorfold"`)

An MLX engine with parallel speculative drafts from a small drafter model (DFlash2).

```
tensorfold serve <mlx-repo> --drafter auto --host 127.0.0.1 --port {port}
                 --context 65536 --name <id> --no-update-check
```

- Reports `tensorfold` telemetry (decode rate, prefill seconds, TTFT) and `speculative`
  stats (acceptance rate, tokens per round). The proxy surfaces both in `/stats`.
- Structured output is native with the `tensorfold[grammar]` extra installed.
- **Version note for M1–M4 Macs:** the native (Zig) 1.2.x builds cap prompt chunks at 128
  rows on chips without the M5 tensor units, and disable multi-checkpoint prompt caching
  when a drafter is attached. In our tests that meant about 110 tok/s prefill and about
  30 s time-to-first-token on every turn of a 3.4K-token agent prompt. The Python 0.6.x
  engine uses 2,048-token chunks and caches the full prompt, so pin 0.6.x on pre-M5
  hardware.

## Generic (`engine: "openai"`)

Any OpenAI-compatible server (oMLX, `llama-server` with native PEG parsing, LM Studio,
vLLM, …). Reasoning handling passes pre-split `reasoning_content` through and routes any
stray `<think>` tags inside `content` to `reasoning_content`. `response_format` is passed
through natively without GBNF rewriting, and tool-result `image_url` parts are hoisted into a
trailing user message for VLM compatibility.

## Memory sizing (one model at a time)

| Model class | Resident (approx.) |
|---|---|
| 26B-A3B MoE oMLX 4-bit (`Inkling-2-Mini`) | ~16 GB + paged KV |
| 27B dense Q4 GGUF (`Qwen3.8-27B`) | 16–17 GB + KV |
| 30B dense INT4 QAT + DFlash-2 + BF16 mmproj (`Muse-Glimmer-1.5-30B`) | **~24.4 GiB at 256K** (13/52 global attn layers ≈ 13 KiB/tok) |
| 35B-A3B MoE oMLX 4-bit + DFlash-2 (`Qwen4-35B-A3B`) | ~33 GB + up to 8 GB RAM hot cache |
| 30B-A3B hybrid Mamba MoE Q8 (`Nemotron-3.5-Lightning`) | ~39 GB at 128K |

By default macOS lets the GPU wire only part of RAM. Raise the limit for big contexts (see
[OPERATIONS.md](OPERATIONS.md#metal-wired-memory-limit)).
