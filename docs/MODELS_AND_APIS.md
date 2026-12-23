# Models and API Tiers

## Local primary models

### Qwen3-8B
`Qwen/Qwen3-8B`

Pinned bootstrap revision: `b968826d9c46dd6066d109eabc6255188de91218`.

Use as a primary local model. Detect whether BF16, 8-bit, 4-bit, or another serving format is stable on the actual workstation before freezing deployment.

### Mistral-7B-Instruct-v0.3
`mistralai/Mistral-7B-Instruct-v0.3`

Pinned bootstrap revision: `c170c708c41dac9275d15a8fff4eca08d52bab71`.

Use as a primary local model. Keep the official tokenizer/chat template and record the exact serving stack.

### Gemma 3 12B IT
`google/gemma-3-12b-it`

Pinned revision: `96b6f1eccf38110c56df3a15bffe176da04bfd80`.

Use as the larger local robustness model under the accepted Gemma usage license. Serve the
verified local snapshot with bitsandbytes NF4 double quantization and BF16 compute, matching
the other primary local models' serving policy.

## Secondary API reference tier

The API tier exists to test whether conclusions transfer to stronger/different provider families without multiplying the entire experiment cost.

- OpenAI `gpt-5.6-terra`
- Anthropic `claude-sonnet-5`
- DeepSeek `deepseek-flash` (documented served identity: `DeepSeek-V4.1-Flash`; compatibility
  accessed 2026-09-20 under `rq5-api-deepseek-canonical-endpoint-v1`)
- Google `gemini-3.7-flash`

Use the frozen 912-cell secondary protocol only after explicit MAIN authorization and TEST opening.
Record provider model ID, date, request ID where available, reasoning/effort mode, sampling
parameters, context window, input/output tokens, latency, retries, and pricing snapshot. Legacy
DeepSeek alias records are historical evidence and are never rewritten.

## Fairness rule

The central cross-model analysis may use only uncertainty features observable for all compared models. Logit-dependent or hidden-state-dependent features belong in explicitly labeled white-box secondary analyses.

## Hardware note

Two 15.92 GiB-class GPUs do not automatically behave like one 31.84 GiB GPU. Model parallelism, quantization, KV cache, context length, and serving backend must be empirically validated. Preflight owns the final deployment decision.
