# Model & Engine Log

An evolving, reverse-chronological record of the models, quantizations, engine builds, and flags tested on LLM Hub — what changed, how it measured, and what was kept or retired.

All measurements are single-user on an **Apple M2 Max (64 GB unified memory, 400 GB/s bandwidth)** unless noted otherwise.

---

## Current Active Lineup (as of 2026-12-24)

| Model | Engine | Quant / Drafter | Context | Disk / RSS | Prefill | Decode | Role |
|---|---|---|---|---|---|---|---|
| **Qwen4-35B-A3B** | oMLX `0.8.7` (`openai`) | `oQ4e-mtp` + DFlash-2 (`qwen4_ple_ssd_offload`, 8 GB RAM hot cache, `xgrammar`) | 512K | 33.5 GB / ~24 GB phys | **~807–890 tok/s** (2.5–3.3s cold / **0.19s** warm TTFT) | **~84–172 tok/s** (`144` code, `84` prose, `172` math) | Fast daily driver & tool-use MoE |
| **Qwen4-35B-A3B-Uncensored** | oMLX `0.8.7` (`openai`) | `dsif2012` `oQ4e-mtp` + DFlash-2 (`qwen4_ple_ssd_offload`, 8 GB RAM hot cache, `xgrammar`) | 512K | 32.8 GB / ~23 GB phys | **~831 tok/s** (3.22s cold @ 2.68K) | **~80–171 tok/s** (`138` code, `80` prose, `171` math) | Fast uncensored VLM/MoE |
| **Nemotron-3.5-Lightning-30B** | llama.cpp `1.2.0-dev` (`6a72ead8`) | `Q8_0` (hybrid Mamba/attn MoE, 3B active) | 128K | 31 GB / ~39 GiB | **~855–888 tok/s** | **~65–69 tok/s** | High-precision fast reasoning & prefill |
| **Muse-Glimmer-1.5-30B** | llama.cpp `1.2.0-dev` (`6a72ead8`, `openai`) | `UD-Q4_K_XL` (INT4 QAT) + DFlash-2 `Q4_K_M` (`n_max=7`) + `BF16` vision/video `mmproj` | 256K | 21.4 GB / 25.0 GiB | **~172 tok/s** (0.63s warm TTFT @ 2.2K) | **~35–42 tok/s** code/math/tools/vision · **~23 tok/s** prose | Heavy agentic coding, long context, vision/video |
| **Inkling-2-Mini** | oMLX `0.8.2` (`openai`) | `oQ4e-mtp` (26B-A3B MoE + MTP) | 128K | 15.7 GB | 1.6–7s warm TTFT @ 12–25K | **~27–49 tok/s** | Compact multimodal / general MoE |
| **Qwen3.8-27B-Uncensored** | llama.cpp `1.2.0-dev` (`6a72ead8`) | `Q4_K_M` (dense 27B) | 128K | 16.0 GB | — | **~17 tok/s** | Uncensored dense fallback |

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

### 2026-12-24 — Added `Qwen4-35B-A3B-Uncensored` (`oQ4e-mtp` + DFlash-2) & `/v1/models` Context Advertising

**Router `/v1/models` Context Window Discovery**
- Updated `hub/hubconfig.py` and `hub/llm_router.py` so `GET /v1/models` advertises `context_length` and `max_model_len` per model (explicit `context_length` in `hub.json`, else auto-inferred from `-c` / `--ctx-size` / `--context` / `--max-model-len` CLI flags). Clients such as Hermes now pick up the real context window automatically without per-client overrides (`524,288` for Qwen4 models, `262,144` for Muse Glimmer 1.5, `131,072` for Nemotron / Inkling / Qwen3.8).

**Added: `Qwen4-35B-A3B-Uncensored` (`qwen4-uncensored`)**
- Weights: `dsif2012/Qwen4-35B-A3B-Uncensored-oQ4e-mtp` (32.8 GiB, ~4.96 bpw mixed-precision MLX `oQ4e` of `OpenUncensored/Qwen4-35B-A3B-Uncensored` with MTP head preserved) served on `oMLX 0.8.7` (`xgrammar 0.2.9`, `trust_remote_code: true`, `qwen4_ple_ssd_offload: true`, RAM-only 8 GB hot cache) paired with the shared `Qwen4-35B-A3B-Dflash2` drafter (target-verified, preserving exact uncensored target tokens).
- `tools/check_hub.py`: **6/6 PASS** (`stream split` 0.6s, `tool call` 0.9s, `json_schema` 0.6s, `reasoning none` 0.2s).
- Measured on M2 Max 64 GB (`phys_footprint: 23 GB`, `rss: 12.7 GiB`):
  - Greedy coding (`t=0`, `none`): **138.0 tok/s** (0.26s TTFT)
  - Sampled coding (`t=0.7`, `none`): **129.0 tok/s** (0.24s TTFT)
  - Greedy prose (`t=0`, `none`): **80.1 tok/s** (0.24s TTFT)
  - Math reasoning (`low`, `401`): **171.4 tok/s** (0.25s TTFT, PASS)
  - 2.68K cold prefill: **~831 tok/s** (3.22s TTFT, 113–145 tok/s decode)
  - Parallel 2-tool call: **2/2 PASS** (1.14s) · `json_schema`: **PASS (`xgrammar`)** (0.21s) · Vision (`128×128` PNG): **0.38s TTFT** (PASS)

---

### 2026-12-23 — `erfanzar/inferrax` (`0.1.0`, Metal 4.0) vs `oMLX 0.8.7` Head-to-Head on `Qwen4-35B-A3B`

Tested [erfanzar/inferrax](https://github.com/erfanzar/inferrax) (Rust + Metal 4.0/4.1 native SafeTensors engine, built cleanly on macOS 26.6.2 / SDK 26.5) head-to-head against our active `oMLX 0.8.7` (`mlx 0.32.5` + `xgrammar 0.2.9`) setup on our existing `Qwen4-35B-A3B-oQ4e-mtp` + `Qwen4-35B-A3B-Dflash2` weights (M2 Max 64 GB, single-user):

| Workload (`Qwen4-35B-A3B-oQ4e-mtp`) | `oMLX 0.8.7` (+ DFlash-2) | `inferrax` (warm, no draft) | `inferrax` (warm, DFlash-2 `int4`) | `inferrax` (warm, `--quant mxfp4`) |
|---|---:|---:|---:|---:|
| Greedy coding (`t=0`, `none`, 487–512 tok) | **144.3 tok/s** (0.26s TTFT) | 44.7 tok/s (0.31s) | 44.4 tok/s (0.34s) | 47.1 tok/s (0.35s) |
| Sampled coding (`t=0.7`, 768 tok) | **141.4 tok/s** (0.23s TTFT) | — | 17.8 tok/s *(cold pass 1)* | — |
| Greedy prose (`t=0`, 400 tok) | **83.9 tok/s** (0.24s TTFT) | 43.9 tok/s (0.26s) | 19.5 tok/s (0.29s) | 47.7 tok/s (0.28s) |
| Math reasoning (`low`, `401`) | **172.1 tok/s** (0.25s) · PASS | 44.6 tok/s (0.35s) · PASS | 48.0 tok/s (0.37s) · PASS | 47.3 tok/s (0.39s) · PASS |
| 2.68K cold prefill | **~807 tok/s** (3.32s TTFT, 99.2 dec) | ~638 tok/s (4.20s, 36.9 dec) | ~616 tok/s (4.35s, 38.4 dec) | ~404 tok/s (6.63s, 38.9 dec) |
| 2.67K warm prefix cache (`[sys, user2]`) | 3.09s *(missed; 138.3 dec)* | **0.20s** *(2646 cached; 37.3 dec)* | **0.24s** *(2646 cached; 45.7 dec)* | **0.22s** *(2646 cached; 39.1 dec)* |
| Parallel 2-tool call | **103.2 tok/s** (0.53s) · 2/2 | — | 26.6 tok/s *(pass 1)* · 2/2 | — |
| `json_schema` | **PASS (`xgrammar` enforced)** · 0.21s | — | PASS *(prompt-only, no grammar)* · 0.73s | — |
| Vision (`128×128` PNG) | **0.38s TTFT** · PASS | — | 1.12s TTFT · PASS | — |
| Peak physical footprint | 24 GB | **21 GB** | 22 GB | **20 GB** |

- **Root cause & takeaway:** `inferrax`'s GPU single-command-buffer fast path in `src/checkpoint.rs` requires `group_size == 64` (`4-bit`/`8-bit`), and explicitly excludes Qwen4's `.shared_expert.` projections from `--quant mxfp4` on-load requantization. Because `oQ4e-mtp` stores all 120 `mlp.shared_expert.{gate,up,down}_proj` tensors as `8-bit / group_size 128` (plus 128 `4-bit / g32` n-gram shards), every layer falls back to host syncs (`31,115` waits over `127` tokens ≈ 245 waits/tok), capping decode at ~44–48 tok/s (and hurting DFlash-2 prose to 19.5 tok/s). Additionally, `inferrax` needs a standalone `tokenizer.json` (absent in `oQ4e-mtp`), relies on prompt injection rather than constrained grammar for `json_schema`, and its headline 180–275 tok/s Qwen4 numbers depend on M5 NAX + uniform `4-bit g64` MLX checkpoints.
- **Decision:** Kept `Qwen4-35B-A3B` on **`oMLX 0.8.7` + DFlash-2 + `xgrammar`** (3–3.8× faster decode, faster prefill, hard schema enforcement) and removed `inferrax` and the temporary Rust toolchain. *(Worth revisiting later specifically if we decide to host a 95B-class MoE like **Mistral Large 5 95B-A7B** in ~23 GiB via bounded SLRU expert slabs.)*

---

### 2026-12-20 — `llama.cpp` (`6a72ead8`) vs `oMLX 0.8.7` Head-to-Head on Muse Glimmer 1.5; Qwen4 Upgraded to `oMLX 0.8.7`

**`llama.cpp` Update (`e922afc6` → `6a72ead8`, +60 commits)**
- Picked up BF16 accumulation in the `muse-glimmer` vision graph (`#35195`), Transformers-matching Glimmer video frame sampling (`#35170`), DFlash device feature-buffer checks (`#35226`), and Metal BF16/tiled-transpose updates (`#33989`, `#34426`).

**Head-to-Head on M2 Max 64 GB: `llama.cpp` (`6a72ead8`) vs `oMLX 0.8.7` on `Muse-Glimmer-1.5-30B`**
- Tested `seudonym/Muse-Glimmer-1.5-30B-QAD-INT4-MLX-4bit` (17.4 GB lossless QAD repack) + `seudonym/Muse-Glimmer-1.5-30B-QAT-INT4-DFlash2-MLX-4bit` (1.87 GB) on `oMLX 0.8.7` (`mlx 0.32.5`, `mlx-vlm 0.8.1`, adaptive DFlash-2) directly against our `llama.cpp` (`UD-Q4_K_XL` + DFlash-2 `n_max=7` + BF16 `mmproj`) setup:

| Workload (`t=1.0, top_p=0.95, top_k=64`) | `llama.cpp` (`6a72ead8`, `n_max=7`) | `oMLX 0.8.7` (`QAD-INT4` + DFlash-2) | Winner |
|---|---:|---:|---|
| Startup + ready | **16.3 s** | 37.2 s | **llama.cpp** |
| Resident RSS | 25.0 GiB (256K ctx + BF16 `mmproj`) | **19.1 GiB** | **oMLX (-5.9 GiB)** |
| Sampled coding (`TokenBucket`, `medium`) | **34.6 tok/s** · 10/10 PASS | 33.7 tok/s · 10/10 PASS | **llama.cpp** |
| Greedy coding (LRU, `low`, `t=0`) | **38.5 tok/s** (50% accept) | 30.7–32.6 tok/s *(swept `b=4,6,7,8,auto`)* | **llama.cpp (+18–25%)** |
| Sampled prose (`low`) | **23.2 tok/s** | 22.1–23.4 tok/s | Tie |
| Math (`high`, `401`) | **38.5 tok/s** · PASS | 34.3 tok/s · PASS | **llama.cpp (+12%)** |
| Parallel multi-tool (`medium`) | 37.8 tok/s · PASS (2/2) | **46.3–49.1 tok/s** · PASS (2/2) | **oMLX (+22–30%)** |
| `json_schema` (`low`) | **27.0 tok/s** · PASS (native PEG enforced) | 30.0 tok/s *(unenforced without `xgrammar`; `xgrammar` hits `omlx#6739`)* | **llama.cpp** |
| Vision — square / rect PNG (`low`) | **41.6 / 37.9 tok/s** · TTFT **1.06–1.10 s** | 27.8 / 30.4 tok/s · TTFT 2.15–2.56 s | **llama.cpp (+25–50%, 2× TTFT)** |
| 2.2K cold prefill → warm cache hit | **172.3 tok/s** (12.67s → **0.63s** TTFT) | 129.1 tok/s (16.73s → 0.80s TTFT) | **llama.cpp (+33% PP)** |

- **Takeaway (M2 Max vs M5 Max):** M5 Max's 70–90+ tok/s oMLX numbers rely on M5 Neural Accelerators (NAX) for `gs=64` Q4 verify batches and prefill. On pre-M5 silicon (M2 Max, no NAX), `llama.cpp`'s 8-column Metal `mul_mv` Q4_K kernel (`n_max=7`) wins on decode, prefill, vision, and schema enforcement. Kept `Muse-Glimmer-1.5-30B` on `llama.cpp` and purged the MLX test weights.

**Upgraded: `Qwen4-35B-A3B` (`qwen4`) to `oMLX 0.8.7` (+ `xgrammar 0.2.9`)**
- Moved `qwen4` from `oMLX 0.8.6rc2` → `oMLX 0.8.7` (`mlx 0.32.5`, `mlx-vlm 0.8.1`, `xgrammar 0.2.9`), keeping DFlash-2 + `qwen4_ple_ssd_offload` + 8 GB RAM hot cache; removed old `~/omlx086`.
- `tools/check_hub.py`: **6/6 PASS** (`stream split` 0.7s, `tool call` 1.0s, `json_schema` 1.4s, `reasoning none` 0.2s).
- Measured via live hub (`oMLX 0.8.7`): **102.4 tok/s** coding (0.29s TTFT), **92.0 tok/s** prose (0.22s TTFT), **~890 tok/s** 2.2K cold prefill (2.53s TTFT → **0.19s** warm cache hit, 80.1 tok/s decode).

---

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
