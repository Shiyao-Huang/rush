# Rush Live wire protocol (GPT-Live compatible + `rush.*` extensions)

Rush Live serves the Rush family (`rush-0.3b`, `rush-0.3b-edge`, `rush-0.8b`; MLX, one process, one GPU) as a
full-duplex realtime voice session. The wire format follows
OpenAI GPT-Live (`gpt-live-1`, event reference: Microsoft Foundry "GPT-Live event API reference"):
one WebSocket, JSON events, base64 PCM16 audio, a strict `session.start`, no `response.done`.
Everything Rush-specific lives under the `rush` namespace so a plain GPT-Live client can ignore it.

## Endpoints

| Method | Path | Purpose |
|---|---|---|
| WS | `/v1/live/sessions` | Primary session socket. First client event must be `session.start`. |
| WS | `/v1/live/sessions/{session_id}/attach` | Sideband: receives every server event of that session; may send commands. |
| GET | `/v1/models` | Every model id with `state` (`loaded` / `loading` / `unloaded`), `sessions` using it, and its stack (full when loaded: adapters, quantization, `weights_mb`, `load_s`); `runtime.mem_mb` = MLX GPU memory in use. |
| POST | `/v1/models/{id}/load` | `{"quant"?: "fp16"\|"w8"\|"w4"}` — load (no-op if already loaded at that quantization). Returns `/v1/models`. |
| POST | `/v1/models/{id}/unload` | `{"force"?: bool}` — free the model's memory. `409 model_in_use` while live sessions use it unless `force` (those sessions get `session.closed` reason `model_unloaded`). |
| GET | `/v1/voices` | Volcengine Doubao cloud voices (`volc:*`, when a key is configured) + on-device AVSpeech voices with quality (`premium`/`enhanced`/`default`); what `auto` / `auto:local` resolve to per language; cloud availability and last TTFB. |
| POST | `/v1/engine` | `{"quant": "fp16"\|"w8"\|"w4", "model"?: id}` — reload one model (or all) at another quantization. `409 busy` while any reply is in flight; live sessions on that model switch to the new engine. |
| GET | `/health` | Liveness + engine summary. |
| GET | `/` | The demo app (static files from `web/`). |
| GET | `/samples/{name}.wav` | Bundled probe utterances (16 kHz) for the demo's simulated microphone. |

Default bind: `127.0.0.1:7870`.

## Audio

- Input and output: raw, headerless, mono, signed 16-bit little-endian PCM, base64 in JSON.
- Rate: `24000` Hz by default (GPT-Live). `session.audio.format.rate` may also be `16000` (the model's native rate; avoids resampling).
- Timeline: `*_ms` fields are milliseconds on the **session timeline** = input audio received so far
  (`samples_received / rate * 1000`). Clients must keep streaming audio (silence included) while connected; when
  muted, keep streaming — the server treats muted input as silence.
- Output audio is paced by the server at real time with a small lead (≈160 ms). Gaps between
  `[start_ms, end_ms)` ranges are silence. There is no output-audio-done event (same as GPT-Live).

## Session start (strict)

```json
{
  "type": "session.start",
  "event_id": "evt_1",
  "session": {
    "model": "rush-0.3b",
    "audio": { "format": { "type": "audio/pcm", "rate": 24000 }, "output": { "voice": "auto" } },
    "delegation": { "type": "client" },
    "rush": {
      "telemetry": true,
      "endpointing": { "eou_threshold": 0.85, "max_silence_ms": 960 },
      "barge_in": { "min_ms": 640 }
    }
  }
}
```

Allowed `session` keys: `model` (required), `instructions`, `audio`, `delegation`, `rush`. Unknown keys → `error`
(`invalid_request_error` / `unknown_parameter`, `param` = dotted path). Rules:

- `model`: one of `GET /v1/models` ids: `rush-0.3b` (MNN-Pocket-0.3B + P1-DAPO turn head + DualFFN-MoE answer
  experts), `rush-0.3b-edge` (6-layer pruned encoder; silence-only endpointing), `rush-0.8b` (Qwen3.5-0.8B + P1-DAPO
  turn head + LS-MOPD answer adapter).
- `instructions`: must be omitted or `null`. Rush models were trained with a fixed prompt; custom instructions would be
  out of distribution → `error` code `unsupported_parameter`.
- `audio.output.voice`: `"auto"` (a Doubao cloud voice when the Volcengine key is configured — bilingual, streamed;
  otherwise the best on-device voice per reply language) · `"auto:local"` (on-device only, lowest latency) · a voice
  `id` from `/v1/voices` (`volc:…` or an AVSpeech identifier). A cloud error falls back to the on-device voice for
  that segment.
- `delegation`: only `{ "type": "client" }` (or omitted/null). `responses` delegation → `unsupported_parameter`.
- `rush` (all optional): `telemetry` (bool, default `false`; enables `rush.tick` / `rush.metrics`),
  `endpointing.eou_threshold` (0.5–0.99, default 0.88), `endpointing.max_silence_ms` (320–3000, default 1280),
  `barge_in.min_ms` (160–1600, default 800; a 0.4 s 「嗯」 must stay a backchannel),
  `vad.threshold_db` (6–30, default 14: a 20 ms frame counts as speech only if it is this far above the adaptive room
  noise floor AND voiced — pitch periodicity with steady level and pitch; breath, fans, typing and clicks are not),
  `tools.web_search` (bool, default true: see `rush.tool`). `session.started.session.rush.tools_available.web_search`
  says whether the server found a GLM Coding Plan key.
- A `session.start` for a model that is not loaded loads it first (seconds); the demo loads it visibly beforehand.

Server replies:

```json
{
  "type": "session.started",
  "session": {
    "id": "sess_ab12cd34", "expires_at": 1795000000, "model": "rush-0.3b", "instructions": null,
    "audio": { "format": { "type": "audio/pcm", "rate": 24000 }, "output": { "voice": "auto" } },
    "delegation": { "type": "client" },
    "rush": { "telemetry": true, "endpointing": {...effective...}, "barge_in": {...}, "stack": { ...see /v1/models... } }
  }
}
```

## Client events

| Event | Fields | Notes |
|---|---|---|
| `session.start` | `session` | See above. Only once. |
| `session.input_audio.append` | `audio` (base64 PCM16) | Not acknowledged. Empty or odd byte count → `error` `invalid_audio`. |
| `session.input_audio.mute` / `session.input_audio.unmute` | — | → `session.input_audio.muted` / `unmuted`. |
| `session.commentary.append` | `content` (string ≤ 500 chars), `delegation_id` (null) | Rush speaks `content` verbatim as assistant output. → `session.commentary.appended`. |
| `session.instructions.append` / `session.thinking.append` | `content`, `delegation_id` | Not supported by Rush models → `error` `unsupported_command`. |
| `session.update` | `session` | Only `session.rush.endpointing` / `session.rush.barge_in` / `session.audio.output.voice` may change → `session.updated`. |
| `session.close` | — | → `session.closed` then the socket closes. |
| `rush.text.append` | `text` | Typed user turn. Answered by the frozen base on the pure-text path (audio FFN bypassed). |
| `rush.response.cancel` | — | Stop the current reply now (same effect as a barge-in, `kind: "cancel"`). |

Every client event may carry `event_id`; errors caused by it echo it as `error.client_event_id`.

## Server events — GPT-Live core

| Event | Fields |
|---|---|
| `session.started` | `session` |
| `session.updated` | `session` |
| `session.output_audio.delta` | `delta` (base64 PCM16 at session rate), `start_ms`, `end_ms`, `response_id` (Rush addition) |
| `session.output_transcript.delta` | `delta`, `start_ms`, `end_ms`, `response_id` — text of what Rush says, emitted when that audio is scheduled |
| `session.input_transcript.delta` | `delta`, `start_ms`, `end_ms`, `turn_id` — user speech transcript. **Chinese only** (Rush P1 ASR head); absent for other languages |
| `session.input_audio.muted` / `.unmuted` | — |
| `session.commentary.appended` | `content` |
| `session.usage.updated` | `usage.seconds`, `context_window.usage_ratio` (≈ every 10 s) |
| `session.closed` | `reason` (`close_requested`, `expired`, `connection_lost`, `error`, `model_unloaded`), `usage.seconds` |
| `error` | `error.type`, `error.code`, `error.message`, `error.param?`, `error.client_event_id?` |

## Server events — `rush.*` extensions

`rush.state`, `rush.turn`, `rush.response`, `rush.interrupt` are always sent. `rush.tick` and `rush.metrics` only when
`session.rush.telemetry` is true.

### `rush.state` — duplex state machine

```json
{ "type": "rush.state", "state": "speaking", "prev": "thinking", "at_ms": 5120, "cause": "first_audio" }
```

States: `listening` (nobody speaking) · `user_speaking` · `endpointing` (user paused; deciding) · `thinking`
(turn ended; decoding) · `speaking` (Rush audio playing) · `closed`.

### `rush.turn` — user turn boundaries

```json
{ "type": "rush.turn", "phase": "start", "turn_id": "turn_3", "at_ms": 3200 }
{ "type": "rush.turn", "phase": "end", "turn_id": "turn_3", "at_ms": 5040,
  "cause": "semantic", "p_speak": 0.97, "silence_ms": 160, "utterance_ms": 1840, "decide_ms": 31.2 }
{ "type": "rush.turn", "phase": "abandoned", "turn_id": "turn_4", "at_ms": 7000, "cause": "too_short" }
{ "type": "rush.turn", "phase": "start", "turn_id": "turn_5", "at_ms": 9120, "merged_from": "turn_4" }
```

`cause` (end): `semantic` (≥ 4 silent ticks = 640 ms and the Rush turn head's P(<|speak|>) ≥ `eou_threshold`) ·
`silence` (fallback after `max_silence_ms`). Per model (`/v1/models` → `stack`): `rush-0.8b` may also end at the first
silent tick when P(speak) ≥ 0.90 (its calibrated true ends sit ≥ 0.87 there); `rush-0.3b-edge` has no usable turn head
and ends on silence only. The turn head and the answer see at most the last 12 s (the longest training clip): longer
speech slides that window instead of forcing a turn end (no `max_length` end any more).
`cause` (abandoned): `too_short` (< 2 speech ticks) · `echo_rejected` (the turn overlapped Rush's playback and the
dual-channel turn head never exceeded P(speak) 0.1 — treated as residual echo; carries `p_max`) · `stop_command`
(a turn that interrupted Rush is first transcribed by the turn adapter; a Chinese stop command such as 等一下 / 停 /
别说了 means "be quiet", so no reply; carries `transcript`).
`merged_from`: the user kept talking right after Rush started (≤ 1.5 s) and the joined turn still fits in 12 s: the new
turn continues the previous one. While merged, a stop command is checked on the new speech only.

### `rush.response` — assistant reply lifecycle

```json
{ "type": "rush.response", "phase": "started", "response_id": "resp_5", "turn_id": "turn_3", "at_ms": 5041, "source": "speech" }
{ "type": "rush.response", "phase": "first_token", "response_id": "resp_5", "at_ms": 5090, "latency_ms": 0.0,
  "speculative": true, "spec_lead_ms": 131.2 }
{ "type": "rush.response", "phase": "routed", "response_id": "resp_5", "at_ms": 5041, "expert": "zh", "p_en": 0.0 }
{ "type": "rush.response", "phase": "first_audio", "response_id": "resp_5", "at_ms": 5150, "latency_ms": 409.4,
  "voice": "爽快思思 (Doubao)", "tts": { "engine": "volc", "ttfb_ms": 396.0 } }
{ "type": "rush.response", "phase": "done", "response_id": "resp_5", "at_ms": 7900, "text": "北京是中国的首都。",
  "tokens": 9, "decode_tps": 205.3, "audio_ms": 1870, "stop": "eot" }
{ "type": "rush.response", "phase": "interrupted", "response_id": "resp_5", "at_ms": 6400,
  "spoken_text": "北京是中", "unspoken_text": "国的首都。" }
```

`source`: `speech` | `text` (from `rush.text.append`) | `commentary` | `tool` (see `rush.tool`). `latency_ms` is measured from the turn end
(`rush.turn` phase `end`). `speculative: true` means the reply was already being decoded from the first silent tick
(audio held until the turn end was confirmed); `spec_lead_ms` is that head start. `stop`: `eot` · `max_tokens` ·
`max_sentences` · `concise` (speech-length budget) · `repetition` · `cancelled`. `first_audio`, `interrupted` and `done`
carry `voice` (the TTS voice actually used); `first_audio.tts` = `{engine: "volc"|"local", transport: "ws"|"http"|null, ttfb_ms}` (time from
the TTS request to its first PCM chunk; cloud audio is streamed into the output pacer as it arrives). `routed` is sent
only by models with a DualFFN-MoE router (`rush-0.3b`): the utterance-level acoustic language router picks the `en`
(P1) or `zh` (P2) answer expert; `p_en` is its probability. `started.decode` records the decoding
config (greedy, repetition penalty, no-repeat n-gram, length budgets).

### `rush.interrupt` — overlap while Rush is speaking

```json
{ "type": "rush.interrupt", "kind": "barge_in", "at_ms": 6400, "onset_ms": 6080, "reaction_ms": 358, "response_id": "resp_5",
  "merge": false, "coherence": 0.17 }
{ "type": "rush.interrupt", "kind": "backchannel", "at_ms": 6300, "onset_ms": 6080, "duration_ms": 220, "response_id": "resp_5" }
```

`kind`: `barge_in` (user speech overlapping Rush for ≥ `barge_in.min_ms`) · `backchannel` (shorter overlap; Rush keeps
talking) · `resume` (user kept talking ≥ 480 ms before Rush made a sound: the pending reply is dropped, same turn continues) ·
`cancel` (`rush.response.cancel` or a typed turn). `coherence` = max normalized cross-correlation between the mic and
Rush's own delayed playback over the decision window: echo scores ≈ 0.85–1.0 and is never treated as an interruption
(threshold 0.6). On `barge_in`/`cancel`/`resume` a Rush-aware client must flush its playback buffer immediately; the
server has already stopped sending audio for that response.

### `rush.tick` — 160 ms perception tick (telemetry)

```json
{ "type": "rush.tick", "t_ms": 5120, "mic_db": -31.5, "speech": true, "ai_speaking": false,
  "p_speak": 0.42, "reflex": { "eou": 0.12, "barge_in": 0.01, "estop": 0.0, "echo_or_silence": 0.2 },
  "enc_ms": 6.1, "lm_ms": 9.8, "tick_ms": 17.3 }
```

`p_speak` is `null` when the turn head did not run on that tick (no active utterance). `reflex` is `null` when
not computed. Timings are measured inside the engine for that tick.

### `rush.metrics` — ~1 Hz engine snapshot (telemetry)

```json
{ "type": "rush.metrics", "t_ms": 6000, "rtf": 0.11, "mem_mb": 612.4, "peak_mem_mb": 790.2,
  "tick_p50_ms": 16.2, "tick_p95_ms": 31.0, "quant": "w8", "kv_tokens": { "turn": 88, "answer": 0 } }
```

`rtf` = engine compute time / audio time over the last ~5 s.

### `rush.tool` — tools (web search)

```json
{ "type": "rush.tool", "phase": "started", "name": "web_search", "response_id": "resp_7", "turn_id": "turn_4",
  "query": "今天上海天气怎么样", "at_ms": 3022 }
{ "type": "rush.tool", "phase": "done", "name": "web_search", "response_id": "resp_7", "turn_id": "turn_4", "at_ms": 8010,
  "search_query": "今天上海天气怎么样", "search_ms": 2203, "answer_ms": 1247, "model": "glm-5.3-flash", "error": null,
  "sources": [{ "title": "上海天气预报", "url": "https://www.weather.com.cn/…", "site": "" }] }
```

With `rush.tools.web_search` on, the turn adapter transcribes the utterance while the reply is still a speculative
draft. If the (Chinese) transcript asks for fresh facts (天气 / 新闻 / 热搜 / 股价 / 汇率 / 比分 / 查一下 / 搜一下 …),
the draft is dropped unheard and a `tool` response speaks 「我帮你查一下。」 at once, searches through Zhipu's GLM Coding
Plan MCP server (`web_search_prime`), has GLM (`glm-5.3-flash`, thinking off) phrase one or two spoken sentences, and
speaks them (「稍等一下，马上就好。」 if the search is still running after 3 s). If the transcript is not ready at the
turn end, the draft's audio is held for at most 1.5 s. Only the transcribed question is sent to Zhipu. Errors (e.g.
Zhipu's content filter, code 1301) are retried once with plain keywords, then answered with 「抱歉，这个我暂时没查到…」.

## Typical exchange

```text
C  session.start
S  session.started
C  session.input_audio.append × N   (every 40 ms)
S  rush.state listening→user_speaking ; rush.turn start
S  rush.tick … (p_speak rising)
S  rush.turn end (cause=semantic) ; rush.state →thinking ; rush.response started ; rush.response routed (rush-0.3b)
S  session.input_transcript.delta "北京是中国的首都吗"        (zh only)
S  rush.response first_token ; session.output_transcript.delta "北京是中国的首都。"
S  session.output_audio.delta × M ; rush.response first_audio ; rush.state →speaking
C  (user talks over Rush for ≥ 640 ms)
S  rush.interrupt barge_in ; rush.response interrupted ; rush.state →user_speaking
```
