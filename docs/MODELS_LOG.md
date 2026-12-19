# Model & Engine Log

An evolving, reverse-chronological record of the models, quantizations, engine builds, and flags tested on LLM Hub — what changed, how it measured, and what was kept or retired.

All measurements are single-user on an **Apple M2 Max (64 GB unified memory, 400 GB/s bandwidth)** unless noted otherwise.

---

## Current Active Lineup (as of 2026-12-18)

| Model | Engine | Quant / Drafter | Context | Disk / RSS | Prefill | Decode | Role |
|---|---|---|---|---|---|---|---|
| **Qwen4-35B-A3B** | oMLX `0.8.6rc2` (`openai`) | `oQ4e-mtp` + DFlash-2 (`qwen4_ple_ssd_offload`, 8 GB RAM hot cache) | 128K | 33.5 GB | — (0.6–1.4s warm TTFT @ 2–3.8K) | **~73–84 tok/s** (bursts 100+) | Fast daily driver & tool-use MoE |
| **Nemotron-3.5-Lightning-30B** | llama.cpp `1.2.0-dev` | `Q8_0` (hybrid Mamba/attn MoE, 3B active) | 128K | 31 GB / ~39 GiB | **~855–888 tok/s** | **~65–69 tok/s** | High-precision fast reasoning & prefill |
| **Muse-Glimmer-1.5-30B** | llama.cpp `1.2.0-dev` (`openai`) | `UD-Q4_K_XL` (INT4 QAT) + DFlash-2 `Q4_K_M` (`n_max=7`) + `BF16` vision/video `mmproj` | 256K | 21.4 GB / 24.4 GiB | **~170 tok/s** (0.85s warm TTFT @ 2.2K) | **~38–45 tok/s** code/math/tools · **~23 tok/s** prose | Heavy agentic coding, long context, vision/video |
| **Inkling-2-Mini** | oMLX `0.8.2` (`openai`) | `oQ4e-mtp` (26B-A3B MoE + MTP) | 128K | 15.7 GB | 1.6–7s warm TTFT @ 12–25K | **~27–49 tok/s** | Compact multimodal / general MoE |
| **Qwen3.8-27B-Uncensored** | llama.cpp `1.2.0-dev` | `Q4_K_M` (dense 27B) | 128K | 16.0 GB | — | **~17 tok/s** | Uncensored dense fallback |

---

## Retired Models

| Model | Engine | Quant | Peak Decode | Retired | Reason |
|---|---|---|---|---|---|
| **K2-Horizon-7B** | llama.cpp | `Q4_K_M` (256K) | ~57 tok/s | 2026-12-18 | Superseded in both speed and quality by Qwen4-35B-A3B and Nemotron-3.5-Lightning |
| **K2-Horizon-MoVA-36B** | llama.cpp | `Q4_K_M` (128K) | ~49 tok/s | 2026-12-18 | Superseded by Qwen4-35B-A3B and Muse-Glimmer-1.5-30B |
| **Qwopus3.8-27B-Flash** | llama.cpp | `Q4_K_M` (128K) | ~17 tok/s | 2026-12-18 | Dense 27B without drafter; superseded by Muse-Glimmer-1.5-30B (2× faster + much stronger coding) |
| **MTPLX-Qwen3.8-27B** | mtplx | `FP16` (256K) | ~30–40 tok/s | 2026-12-18 | Superseded by Qwen4-35B-A3B + Muse-Glimmer-1.5; `~/.mtplx/session-bank` grew to 104 GB on disk |
| **TF-Qwen3.8-27B** | TensorFold `0.6.6` | MLX 4-bit + DFlash-2 (64K) | ~36–60 tok/s | 2026-12-18 | Superseded by native `llama.cpp` DFlash-2 + oMLX DFlash-2; no longer needed separate TensorFold venv/cache |

---

## Change & Benchmark Log

### 2026-12-18 — Muse Glimmer 1.5 30B (DFlash-2 + Vision), `llama.cpp` 1.2.0-dev, Proxy Updates, Hub Pruning

**Engine & Proxy Changes**
- Rebuilt `llama.cpp` with Metal from `5297534` (2026-11-18) → `e922afc6` (`1.2.0-dev`, +998 commits), adding Muse Glimmer 1.5 vision/video (`#35153`), DFlash-2 fixes (`#34254`, `#34431`), and Metal kernel updates. Confirmed `Nemotron-3.5-Lightning-30B` loads in 3.7s and holds ~69 tok/s decode / ~888 tok/s prefill on the new build.
- Updated `hub/llm_proxy.py`:
  - Read `chat_template_caps.reasoning_effort_levels` (and `"Expected one of:"` fallback) from `GET /props`.
  - When a template has no `enable_thinking` flag (such as Muse Glimmer 1.5), clamp `reasoning_effort: "none"` (and `response_format` thinking reduction) to the lowest valid level (`"low"`) instead of letting `llama-server` strip `"none"` and silently fall back to the template default (`xhigh`).
  - Surface `llama-server` speculative timings (`draft_n`, `draft_n_accepted`) in `/stats` under `last.speculative`.
  - Hoist `image_url` parts from `role == "tool"` messages into a trailing `role == "user"` message (`hoist_tool_images`) so vision engines like oMLX don't drop tool-returned images.

**Added: `Muse-Glimmer-1.5-30B` (`glimmer`)**
- Weights: `unsloth/Muse-Glimmer-1.5-30B-GGUF` — `UD-Q4_K_XL` (15.7 GB, 99.90% exact conversion of Meta's INT4 QAT checkpoint) + `dflash-Muse-Glimmer-1.5-30B-Q4_K_M.gguf` (1.88 GB, 99.92% exact INT4 QAT DFlash-2 drafter) + `mmproj-Muse-Glimmer-1.5-30B-BF16.gguf` (3.8 GB vision/video projector).
- Wired with `engine: "openai"` (no `--reasoning-format none`) so `llama-server`'s native Muse PEG parser splits `to=self` / `to=user` / ATEM `<atem:function_calls>` and enforces `response_format: json_schema` natively.
- Context: 256K (`-c 262144`) fits in **24.4 GiB RSS** because only 13 of 52 layers use global attention (~13 KiB/token FP16 KV; the other 39 layers use a 2,048-token sliding window).

**DFlash-2 Metal Tuning Sweep (M2 Max, `t=1.0`, `top_p=0.95`, `top_k=64`)**

Sweeping `--spec-draft-n-max` uncovered a sharp cliff between verify batch 8 and batch 9 (Metal's 8-column `mul_mv` tile vs `mul_mm` dispatch):

| Setting | Verify Batch | Context | RSS | Code Decode | Prose Decode | Acceptance (Code / Prose) |
|---|---:|---:|---:|---:|---:|---:|
| Baseline (no drafter) | 1 | 128K | 20.4 GiB | 19.0 tok/s | 19.0 tok/s | — |
| `--spec-draft-n-max 3` (default) | 4 | 128K | 22.5 GiB | 27.9 tok/s | 20.1 tok/s | 72% / 42% |
| `--spec-draft-n-max 5` | 6 | 256K | 24.4 GiB | 33.6 tok/s | 22.9 tok/s | 57% / 32% |
| `--spec-draft-n-max 6` | 7 | 256K | 24.4 GiB | 35.0 tok/s | 23.0 tok/s | 51% / 28% |
| **`--spec-draft-n-max 7` (selected)** | **8** | **256K** | **24.4 GiB** | **38.5 tok/s (2.03×)** | **22.7 tok/s (1.19×)** | **50% / 24%** |
| `--spec-draft-n-max 8` | 9 | 256K | 24.4 GiB | 28.3 tok/s | 16.2 tok/s | 46% / 21% |
| `--spec-draft-n-max 11` | 12 | 128K | 22.4 GiB | 29.1 tok/s | 15.9 tok/s | 36% / 16% |
| `--spec-draft-n-max 15` | 16 | 256K | 24.4 GiB | 29.2 tok/s | 15.9 tok/s | 28% / 12% |

**End-to-End Quality & Throughput via LLMHub (`Muse-Glimmer-1.5-30B`, `n_max=7`)**
- `tools/check_hub.py`: **6/6 PASS** (models listed, chat, streaming split, tool call, native `json_schema`, `reasoning_effort=none` clamped to `low`).
- Executable Python `TokenBucket` (`medium`): **10/10 assertions passed**, 29.4 tok/s (35% accept).
- Multi-bug Python analysis (`medium` / `high`): caught late-binding closure `[4, 4, 4]`, mutable default dict, and shared cached list; 23.4–23.8 tok/s (25–27% accept; `medium` used 1,178 tok vs `high` 2,685 tok).
- Inclusion-exclusion math (`high`): exact `401`, **43.1 tok/s** (58% accept).
- Parallel multi-tool calling (`medium`): emitted 2 typed tool calls in one turn, **45.4 tok/s** (62% accept).
- Vision via BF16 `mmproj` (`low`): accurately described synthetic RGB shapes, **29.3 tok/s**, 1.20s TTFT incl. vision encode.
- 2.2K-token prefix cache (`low`): cold prefill **170.5 tok/s** (12.92s TTFT) → warm cache hit **0.85s TTFT** (15× faster), 36.7 tok/s decode (50% accept).

**Pruned Retired Models**
- Removed `K2-Horizon-7B`, `K2-Horizon-MoVA-36B`, `Qwopus3.8-27B-Flash`, `MTPLX-Qwen3.8-27B`, and `TF-Qwen3.8-27B` from the hub and cleaned up all retired weights/caches (~249 GiB reclaimed on disk).

---

### 2026-12-04 to 2026-12-14 — Qwen4-35B-A3B on oMLX 0.8.6rc2 (DFlash-2 + RAM Hot Cache)

- Added **Qwen4-35B-A3B** (`qwen4`, 32.8 GB `oQ4e-mtp` + 754 MB `Qwen4-35B-A3B-Dflash2` drafter) running on **oMLX 0.8.6rc2** behind `engine: "openai"`.
- Configured `trust_remote_code`, DFlash-2 drafting, and `qwen4_ple_ssd_offload` in `~/.omlx/model_settings.json`, plus RAM-only prefix caching (`hot_cache_only=true`, `--hot-cache-max-size 8GB`) for fast prefix cache hits with zero SSD writes.
- Measured in live multi-turn traffic (2.2K–3.8K prompts): **73–84 tok/s** sustained decode (bursts >100 tok/s) with **0.63–1.39s** warm TTFT.
- Added `hoist_tool_images()` to `hub/llm_proxy.py` so vision tool results (which oMLX otherwise strips from `role == "tool"` messages) reach the VLM cleanly while keeping prefix caching intact.

---

### 2026-11-21 — Inkling-2-Mini on oMLX 0.8.2 & OpenAI Engine Passthrough

- Added **Inkling-2-Mini** (`inkling`, `26B-A3B`, 15.7 GB `oQ4e-mtp`) on **oMLX 0.8.2** (`engine: "openai"`) after `llama.cpp` Metal hung on that architecture.
- Measured in live agent turns: **27–49 tok/s** decode across 12K–25K token contexts (warm TTFT 1.6–7s with prefix cache).
- Updated `hub/llm_proxy.py` (`09c51dd`) to pass through pre-split reasoning and native `response_format` for `engine: "openai"`, and fixed `hub/install_launchd.py` (`eb719b1`) to wait for `launchctl bootout` before re-bootstrapping.

---

### 2026-11-20 — Initial Public Release

- Published LLM Hub (`534738c`) with router, per-model adapter proxy, launchd installer/switcher, live dashboard, unit tests, and initial 7-model reference lineup (`Nemotron-3.5-Lightning-30B`, `K2-Horizon-7B`, `K2-Horizon-MoVA-36B`, `TF-Qwen3.8-27B`, `MTPLX-Qwen3.8-27B`, `Qwen3.8-27B-Uncensored`, `Qwopus3.8-27B-Flash`).
