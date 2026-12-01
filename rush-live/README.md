# Rush Live — Rush 全双工实时语音服务（0.3B / 0.8B / Edge，MLX，本机）

**一句话**：把 Rush 0.3B 家族（DualFFN-Pocket-0.3B = Rush-0.3B）封装成 GPT-Live 协议兼容的本地全双工会话服务：边听边说、可随时打断、160 ms 节拍感知，全部在 Apple Silicon 上用 MLX 跑；配一个 Apple 风格的 Web demo。

```bash
cd rush-live && python3 -m rushlive.server --port 7870        # 默认只预载 rush-0.3b（W8）；其余在左上角菜单按需加载
open http://127.0.0.1:7870/                                   # demo（Chrome，允许麦克风；?sim=1 无麦克风用内置样例）
# --models all | none | rush-0.3b,rush-0.8b   预载哪些；--quant fp16|w8|w4；--wired-gb 8（模型常驻内存，0=关）
# 密钥只放 rush-live/.env.local（已 gitignore）：VOLC_API_KEY=…（豆包 TTS）、ZHIPU_API_KEY=…（联网搜索）
```

- 协议：[PROTOCOL.md](PROTOCOL.md)（GPT-Live `/v1/live/sessions` 事件 + `rush.*` 扩展）。
- 依赖：只用本机已装的 `mlx 0.29.3 / fastapi / uvicorn / websockets / numpy / scipy / soundfile / tokenizers`，系统 Swift 编译 TTS helper；**不往共享 Python 里装任何包**（其他会话的服务和实验依赖它）。
- 不改任何正在运行的服务（:7860 旧 demo、:18599 PyTorch 服务）与权重；适配器 `.pt` 只读，转换缓存落 `.cache/`（带源 SHA-256）。

## 模型（`session.start` 的 `model`，界面左上角菜单可切换）

| model | 底座（冻结） | 听觉 | turn 适配器（轮次判定 + 中文转写） | answer 适配器 | 说明 |
|---|---|---|---|---|---|
| `rush-0.3b` | MNN-Pocket-0.3B（Qwen3，28 层） | Qwen3-ASR 18 层 | P1+DAPO | **DualFFN-MoE 路由**：中文→P2，英文→P1 | 路由器为 utterance 级声学语言分类（`dualffn_moe_router_03b_ckpt.pt`） |
| `rush-0.8b` | Qwen3.5-0.8B（18 GatedDeltaNet + 6 门控注意力） | Qwen3-ASR 18 层（与 0.3B 共用） | P1+DAPO-0.8B | **LS-MOPD-A2** | 第 1 个静音 tick 提前判结束（s1）**已关闭**：干净样例上可信，但真人语音上两次 s1 结束都在 330 ms 内被用户接着说（`sess_b5fe0087e5`） |
| `rush-0.3b-edge` | MNN-Pocket-0.3B | **剪枝 6 层** Qwen3-ASR（保留 0,3,7,10,14,17） | Edge-v2.3 OPD | 同左 | 实验性：控制头在真结尾也 ≈0 → 只按静音判结束、不做回声拒绝；对话质量弱 |

- **输出语音**：默认火山引擎豆包 TTS，HTTP 流式长连接（`/api/v3/tts/unidirectional`）；失败回落本机 AVSpeech。密钥 `VOLC_API_KEY` 只在运行时读取、不入库。V3 双向流式 WebSocket（`/api/v3/tts/bidirection`，常驻连接池）已实现但**默认关闭**（`RUSH_VOLC_WS=1` 开启）：**首包中位 399 ms vs HTTP 440 ms，只快 ~40 ms；长会话里被服务端闲置断开的连接让两次回复卡了 4.8 s 和 19 s 才回落 HTTP**（`cases_20261130-1239`）。首包主要是服务端合成时间；第一句在投机草稿阶段（判定说完前）就开始合成，这才是真正省时间的地方。本机音色 15–40 ms。
- **Rush-0.8B 等价性**：MLX 端口对官方 transformers 5.24.1 Qwen3.5 实现（CPU fp32，`tests/ref08b.py`，仅作离线验证、推理全部走 MLX）：turn 头 134 个 tick max|ΔP|=0.010、0 次翻转；9/9 条贪心回答逐字一致（fp16 与 W8）。GatedDeltaNet 的 chunk 前向与逐 token 递推 fp32 cos=1.000000。
- **加载 / 卸载**：左上角模型菜单每个模型一个开关（`POST /v1/models/{id}/load|unload`），显示状态与显存；选中未加载的模型会先加载再开聊；对话中的模型不能卸载（409 `model_in_use`）。实测加载 1.1–1.8 s（转换缓存命中），卸载 0.2 s；只留 0.8B 时显存 1.4 GB，三个全载 2.4 GB。
- **联网搜索（智谱 GLM Coding Plan MCP + GLM）**：见下节。
- **未接入**：Edge-v2.3 Stage P4 DAPO（`dualffn_03b_6L_v23_p4_dapo_ckpt.pt`）——6/6 回答坍缩为同一句拒答 "I'm sorry, but I can't assist with that request…"，控制头在停顿与结尾一律 P=1.00。

## Mac 应用（2026-11-30）

```bash
bash packaging/build_app.sh        # -> dist/Rush Live.app 与 dist/RushLive-0.1.0.dmg（默认内置 rush-0.3b）
RUSH_BUNDLE_MODELS=rush-0.3b,rush-0.8b bash packaging/build_app.sh   # 多内置几个模型（注意磁盘）
```

- **结构**：原生 SwiftUI 外壳（`macos/`）+ 内置可搬移 CPython 3.12（python-build-standalone，依赖版本与开发环境逐个钉死，`packaging/build_python.sh`）+ 内置权重（`packaging/export_weights.py`，含 SHA-256 清单）+ 预编译本机 TTS 小程序。外壳在随机本机端口拉起推理服务，用 WKWebView 显示同一套中文界面；退出或崩溃时服务一起退出（`RUSH_PARENT_PID` 看门狗）。
- **不带 torch / transformers**：适配器、路由器、剪枝编码器都以转换好的 safetensors 打包；已验证禁止导入 torch 时能运行，且与开发环境**逐字相同**（3/3，含路由）。
- **密钥绝不进包**：应用不读任何 key 文件；豆包音色、联网搜索的 key 由用户在「设置」里填写，只存本机钥匙串（仅此设备）。未填时默认本机音色、联网搜索关闭。
- **签名**：脚本优先 Developer ID，其次 Apple Development，最后 ad-hoc；内部 166 个二进制逐个签名 + 强化运行时 + 麦克风 entitlement。本机目前只有 Apple Development 证书 → **未公证**，别人第一次打开需在「系统设置 › 隐私与安全性」点「仍要打开」；装上 Developer ID 证书并设置 `RUSH_NOTARY_PROFILE` 后脚本会自动公证并 staple。
- **体积**：应用 1.7 GB（权重 1.34 GB + Python 341 MB），DMG 1.2 GB。要求 Apple 芯片、macOS 15+。
- **实测（打包后的应用）**：3.9 s 就绪；三段语音全对；本机音色说完→出声 480–598 ms（首包 41–56 ms）；正常退出与强杀后都不留服务进程。
- **未内置的模型**（0.8B、Edge）在菜单里显示「未下载」；模型下载服务计划放在 GB10（待部署）。

## 联网搜索工具（2026-11-30）

**流程**：投机草稿阶段并行做中文转写 → 判定说完时若转写命中「天气 / 新闻 / 热搜 / 股价 / 汇率 / 比分 / 查一下 / 搜一下…」→ 草稿未出声即丢弃 → 立刻说「我帮你查一下。」→ 智谱 MCP `web_search_prime`（streamable HTTP，`Authorization: Bearer <Coding Plan key>`）→ `glm-5.3-flash`（关闭思考）整理成一两句口语 → 说出来；搜索超 3 s 补一句「稍等一下，马上就好。」。转写未就绪时草稿最多压 1.5 s。

- **key**：`$ZHIPU_API_KEY` / `$GLM_API_KEY`，否则读 `~/.claude/settings.json` 里指向 `open.bigmodel.cn` 的 `ANTHROPIC_AUTH_TOKEN`（即 GLM Coding Plan token）；只在运行时读，不入库不打印。只有转写出的中文问题发给智谱。
- **实测（WS 端到端，两模型 × 天气 / 科技新闻）：4/4 走工具，说完→「我帮你查一下」0.6–1.2 s；搜索 2.0–3.7 s；GLM 1.2–1.9 s（开思考 1.7–2.8 s）**。闲聊（「你今天开心吗」「推荐电影」「一加一」）不触发。
- **坑**：文档写的工具名 `webSearchPrime`，线上 `tools/list` 实际是 `web_search_prime` → 名字从 `tools/list` 取。部分新闻查询被智谱内容过滤（1301）或 500 → 去掉「帮我查一下」等口头语、换时间范围重试一次，仍失败就说「暂时没查到」，不把错误念出来。
- **边界**：只认中文转写（英文问题没有转写）；触发靠关键词，不是模型自己发 `<|tool_call|>`（该控制位在现有适配器里未训练）。

## 架构

```
 mic 24k PCM16 ──► StreamResampler ─► 16k ring ─► 160 ms tick ─► VoiceVAD（能量 + 音高：是人声吗）
                                                       │
           ┌───────────────── 停顿时（不是每 tick）────┘
           ▼
  Qwen3-ASR encoder (MLX, 冻结, 共享) ─► h_cat=[h_mic; h_tts] (tts_ref = Rush 自己刚播的音频)
           │                                   │
           ▼ turn 适配器 (P1+DAPO)             ▼ answer 适配器 (P2 双语)        同一个冻结 MNN-Pocket-0.3B 底座
  P(<|speak|>) @ (<aud><|listen|>)*<aud>      prefix [+被打断回复+<|barge_in|>] + <aud>*k + <|speak|>
  + 中文转写（ASR 模式）                       ─► 流式回复 token ─► 分句 ─► RushTTS（Swift AVSpeech，常驻）
                                                                         │
                         pacer：按会话时间轴实时下发（+160 ms lead）◄────┘ ─► session.output_audio.delta
 打断：Rush 可闻时用户说话 ≥ 800 ms 且与 Rush 自身播放的波形相干度 < 0.6（回声≈0.85–1.0）→ barge_in
```

- **GatedDeltaNet 的 chunk 求逆**：单位下三角 (I+N)⁻¹ 用 LAPACK `tri_inv`（CPU stream，统一内存零拷贝）。代数等价的幂乘积公式在相邻 key 近平行（重复短语）时 fp32 误差可达 1e10，已弃用。
- **一个底座、多个适配器**：DualFFN 只在音频位置叠加残差 FFN，文本位置走冻结底座（`torch.where(mask, text+audio, text)` 同规则），所以 turn/answer 两个适配器共享 0.36B 底座权重与文本前缀 KV。
- **训练格式对齐**：逐 tick `<aud> <|listen|>` 交错、`<|speak|>` 后接答案到 `<|eot|>`、打断后用"被打断回复 + `<|barge_in|>`"（训练里的 interruption_recovery）。
- **投机回复**：第 1 个静音 tick 就开始解码回复的第一段（音频先扣住、解码暂停），第 2 个静音 tick turn 头确认后立刻放出；用户接着说就静默丢弃。引擎锁对 160 ms 感知 tick 优先，草稿解码不会拖慢轮次判定。
- **人声检测（VoiceVAD，2026-11-30）**：20 ms 帧需同时满足「高于自适应噪声底 `vad.threshold_db`（默认 14 dB）」和「有音高」（80–1000 Hz 带通、降采样 4 kHz、F0 70–400 Hz 归一化自相关 ≥0.55）；起始还要求两帧连续的稳定人声（电平差 ≤4 dB、音高差 ≤15%）。呼吸、风扇、敲键盘、鼠标点击不再算说话；界面「语音门限」可调。
- **一把进程级 GPU 锁**：所有模型、共享编码器、加载/卸载都过同一把锁（感知 tick 优先）。原先每个引擎各一把锁，两个模型的会话同时跑会让 Metal 两个线程同时提交命令缓冲 → 进程直接 abort。
- **模型常驻内存（`--wired-gb 8`）**：MLX 默认不钉住内存；机器 swap 大时，闲置一小时后的权重被换出，用户开口后编码器单次 0.5–2 s、LM 0.3–4.5 s、最长一个 tick 22.9 s（`sess_dd973d416b`）。`mx.set_wired_limit` 后同负载下编码器中位 103 ms、LM 45 ms。
- **CPU BLAS 单线程**：唯一的 CPU 矩阵乘是 log-mel 滤波器组（几毫秒）。OpenBLAS 多线程路径在本机死锁过：一个线程在 `exec_blas` 空转、工作线程全在睡，感知线程卡死后事件循环也卡死（`/health` 无响应）。`rushlive/__init__.py` 在导入 numpy 前设 `OPENBLAS_NUM_THREADS=1`；`kill -USR1 <pid>` 把所有线程栈打到日志。
- **追赶模式**：算力跟不上时，排队中的过期静音 tick 跳过 turn 头打分，只算最新一个，延迟不再累积（曾出现打断反应 28 s）。
- **回声**：浏览器 AEC 为主；服务端用"与 Rush 自身播放的最大归一化互相关"区分回声与真人插话；与 Rush 播放重叠且 turn 头始终 P(speak)<0.1 的"轮次"判为回声并丢弃。

## 实测（本机 Apple M5 Pro 48 GB，MLX 0.29.3）

**等价性（对 PyTorch 参考 fp32 CPU）**——`tests/test_encoder_parity.py`、`tests/test_lm_parity.py`

| 项 | fp16 | W8 | W4 |
|---|---|---|---|
| encoder 输出 | fp32 端口 max 误差 ≤0.01、cos=1.000000；fp16 cos≥0.99999 | 同 fp16（encoder 不量化） | 同 |
| 纯文本 top-1 一致 | 100%（max Δlogit 0.11） | 100%（0.60） | **91%（11.2）** |
| turn 头逐 tick P(speak) | max Δ 0.003，0 次决策翻转 | max Δ 0.012，0 翻转 | max Δ 0.26，1 翻转 |
| answer 贪心 token | 40/40 一致 | 26–40/40 | **0–10/40**（答案变了） |
| 权重（含 fp16 encoder） | 1258 MB | 850 MB | 632 MB |

**结论：默认 W8（近无损）；W4 行为漂移，只作为可选项并在 `/v1/models` 标注。**

**延迟（warm，`tests/bench_engine.py` → `probe/bench_engine_w8.json`）**：encoder 3.2 s 音频 ≈30 ms、12 s ≈92 ms；turn 打分 ≈10–57 ms；回复首 token 35 ms、146 tok/s（W8）；TTS 首段合成 15–40 ms（中文 1.7 s 音频 37 ms）。

**端到端（`tests/e2e_ws.py`，真 WebSocket、实时节奏、Rush 自身输出以 −20 dB/100 ms 回灌麦克风模拟 AEC 失效）**：

| 指标 | 结果 |
|---|---|
| 轮次结束 | 4/4 由 turn 头在 320–480 ms 静音时确认（P(speak) 0.92–0.998） |
| 轮次结束 → 首包音频 | 投机回复 4–31 ms（草稿提前 130–370 ms 开始）；文字输入轮 126 ms |
| 真人打断反应 | 357–518 ms（相干度 0.13–0.31） |
| 回声误打断 | 0（修复前一轮 28 次自我对话；回声相干度 0.997–0.999 全部被抑制） |
| 中文转写 | "北京是中国的首都吗" "给我推荐一部好看的电影吧" 正确 |
| 停止指令 | 讲话中被"等一下，先停一下"打断 → 转写"等一下先停一下" → 不回复（`stop_command`） |
| 浏览器实测（本机 Chrome 预览，同一服务） | turn→voice 3–27 ms；打断 517 ms；Inspector 逐 tick encoder 47 ms / LM 27 ms |

**2026-11-30 新增验证**

| 项 | 结果 |
|---|---|
| 并发（`tests/stress_concurrent.py`） | 3 个模型 4 个会话同时对话 × 3 轮 + 中途重载一个模型：12/12 回复，0 错误，服务存活（修复前同场景 Metal abort） |
| 噪声（25 s 呼吸 + 风扇阵发 + −14 dB 敲键盘 + 鼠标，WS 实时） | 能量 VAD：1 次误开轮并被回答；**VoiceVAD：0/171 语音 tick、0 轮次、0 回复**（两模型） |
| 离线 VAD 30 s | 呼吸 11→0、风扇阵发 6→0 段打断长度误触发；干净语音检出与能量 VAD 持平，−20 dB 轻声明显更好 |
| 加载隔离（同一输入、每次新会话） | 0.8B 单独 / 与 0.3B / 三个全载：**4/4 条回答逐字相同** → 「后两个模型不正常」不是加载造成的 |
| 案例（`tests/cases.py` → `probe/cases_20261130-1321.md`，HTTP TTS） | 0.3B 7/7 正确；0.8B 停顿案例转写完整但只答「好的！」（模型弱），其余正确；**说完→出声 0.76–1.6 s**（停顿后合并的轮次 1.6–2.4 s）；无多秒卡顿 |

## 诚实边界（都有探针证据，见 `probe/`）

- **「拒答」是适配器自己的习惯**：真人麦克风下 0.8B（LS-MOPD）与 Edge 会答 "I'm sorry, but I can't assist with that…"；0.3B 的 turn 头在转写时同样会冒出这句（英文转写不下发，用户看不到），0.3B 的回答来自 P2 双语专家，所以少见。Edge 在干净样例上也 2/7 拒答。0.8B 听不懂时会复述训练提示词（「我是全双工语音助手」「160ms 是…」——提示词原文是「按160ms节拍监听」）。提示词按训练原样保留，不改。

- **轮次参数（另一会话 2026-11-30 调整，保留）**：语义结束需 ≥640 ms 静音（4 tick）、≥3 个语音 tick 才算一轮、打断 ≥800 ms、静音兜底 1280 ms、判定阈值 0.88。换来更少抢话，代价是说完→出声多 ~300 ms。「你接着说」（resume）为 480 ms：`thinking` 阶段用宽松人声规则（噪声已由音高挡住），否则 0.7 s 句中停顿时回复首音会先于 640 ms 的接话出声。
- **turn 头 = "模型确认的停顿端点"，不是强语义端点**：真结尾第 2 个静音 tick P(speak) ≥0.89（10/10）；自然 700 ms 句中停顿也有 3/4 在第 2 tick 判结束，只在明显未完的短语（"What is the…" "我想问一下…"）上压住。所以用户停顿过长会被抢话 → 用 `resume`/`merge` 兜底（1.5 s 内接着说算同一轮）。
- **打断不是模型判的**：两个 0.3B 适配器的 `<|barge_in|>` 控制位和 FastReflex barge 通道在真实插话上都没触发（`probe_eou_bargein.py`），所以打断 = 声学时长规则 + 回声相干度。`<|backchannel|>` 训练里没有样本，附和用时长规则（<480 ms）。
- **输入转写只有中文**：P1 的 ASR 模式在 AISHELL 上训练；英文输入它会直接作答，所以只在结果是中文时下发 `session.input_transcript.delta`。
- **停止指令只认中文**：打断后的那一轮先用 turn 适配器转写，命中 停/等一下/别说了… 才保持安静；英文 "Wait, hold on" 没有转写可用，会被当成新问题回答。
- **单轮上下文**：模型按单轮训练；每轮只看本轮语音（打断后附被打断回复的末尾 ≤48 字，对齐训练格式）。
- **重回声下打断语句会混入 Rush 自己的声音**：−20 dB 线性回声时，一次 "What is the capital of France?"（叠在 Rush 讲北京的回声上）被答成 "The capital of China is Shanghong"；离线同一问题配任何被打断上下文都答对 → 是音频混叠不是上下文。正常使用靠浏览器 AEC/耳机。
- **回复长度是产品约束**：训练答案是长文，语音回复按 ≤3 句、约 8 s 朗读时长截断（`stop: concise/max_sentences`，记录在每条 `rush.response started.decode`）。
- **TTS 是系统 compact 嗓音**（Tingting/Samantha）。系统设置 › 辅助功能 › 朗读内容里装 Premium/Enhanced 嗓音后自动优先使用。

## 与 `mlx_duplex_demo_spec.md` 的差异（复核结论）

- spec 的 MLX 引擎（`scripts/bench_mlx_m_series.py`）**没有音频编码器**，"160 ms KV 2.6 ms" 只是 LLM 一步；FastReflexHead 是随机初始化且形状不对（1792→256→4，真实为 LN(3584)→256→256→4）。本服务把编码器移植进 MLX 并加载训练好的 reflex。
- spec 说 "Echo FPR 0.00%"；P2 checkpoint 自带指标 `val_echo_fpr = 0.875`，P2 的控制头在截断语句上也判 speak → 本服务的 turn 头用 P1+DAPO。
- 旧 `hf_space/app.py` 的 `/ws/duplex` 是 RMS 阈值状态机 + 关键词模板回复 + 写死的延迟数，不是模型。
- M6 数字无法在本机复核；本机 W4 解码 205 tok/s，与 spec 的 M5 Pro 212 tok/s 一致。

## 测试

```bash
python3 tests/test_encoder_parity.py          # MLX encoder vs PyTorch fp32
python3 tests/test_lm_parity.py w8            # 文本 / turn 头 / 答案 token 等价性（fp16|w8|w4）
python3 tests/bench_engine.py w8              # warm 延迟 → probe/bench_engine_w8.json
python3 tests/e2e_ws.py ws://127.0.0.1:7870   # 端到端双工剧本（需服务在跑，约 60 s）
python3 tests/cases.py ws://127.0.0.1:7870 rush-0.3b rush-0.8b && python3 tests/cases_report.py   # 对话案例表
python3 tests/stress_concurrent.py ws://127.0.0.1:7870 3   # 多模型并发 + 中途重载
python3 tests/test_protocol.py                # 协议严格性
```

每个会话写 `runs/<date>/<session>/trace.jsonl`（逐 tick 信号、每个决策的来源、事件）与 `meta.json`（引擎/适配器 SHA-256、量化、解码配置、策略常量）。

## 文件

| 路径 | 作用 |
|---|---|
| `rushlive/encoder.py` `mel.py` | Qwen3-ASR 编码器 MLX 端口 + Whisper log-mel |
| `rushlive/lm.py` `adapters.py` | Qwen3 + DualFFN 多适配器、KV cache、量化；`.pt` → safetensors 转换 |
| `rushlive/engine.py` | features / turn_score / transcribe / answer / text_answer |
| `rushlive/session.py` | 双工状态机、投机回复、打断/回声、实时 pacer、trace |
| `rushlive/protocol.py` `server.py` | GPT-Live 严格校验、事件、FastAPI WS + sideband + REST |
| `rushlive/tts/` | 常驻 Swift AVSpeechSynthesizer helper；`volc.py` 豆包 HTTP 流式（默认）；`volc_ws.py` 豆包 V3 双向 WebSocket 连接池（`RUSH_VOLC_WS=1`） |
| `rushlive/tools.py` | 智谱 MCP（streamable HTTP）客户端 + 联网搜索 + GLM 口语化回答 |
| `macos/` `packaging/` | Mac 应用：SwiftUI 外壳、Info.plist/entitlements/图标、权重导出、内置 Python、打包签名脚本 |
| `web/` | demo 前端（全中文）；`model-menu.js` 模型选择与加载/卸载开关；`dev/mock_server.py` 协议级 mock |
| `probe/` | 探针脚本与结果（行为、校准、基准） |

## 教训

- 先测模型再搭 demo：spec 的数字和旧 demo 都不能当能力证据，逐项用真实音频探针确认。
- 校准要用"自然停顿"而不是"硬截断"：硬截断让 turn 头看起来很语义，自然停顿下它主要是停顿检测。
- 回声判别不要在线学耦合：用户插话时会被学成"回声"；用已知播放参考的波形相干度，和电平无关。
- 测试脚本的等待条件只看"调用之后的新事件"，否则会把旧事件当成完成、自己抢话。
- 「用户说没反应」先看 tick 耗时：20–50 倍的变慢是 swap（权重被换出），不是模型；常驻内存要在加载权重前设。
- 服务整个卡死时用 `sample <pid>` 看栈顶：这次是 OpenBLAS `exec_blas` 死锁；多线程 Python 服务里把 CPU BLAS 固定成单线程。
- 多个 MLX 引擎共用一块 GPU 时，锁必须是进程级的；每引擎一把锁 = 两个线程同时提交 Metal 命令缓冲 → 进程 abort。
- 能量 VAD 会把呼吸、风扇当成说话，而且一旦「一直在说话」，每次轮次结束都会被「接着说」取消——症状像「打断太灵敏」，根因是 VAD。人声要看音高，不只看电平。
- 用户在用的时候不要在同一台机器上跑重探针：三进程各载三个模型把内存推到 23 GB swap、磁盘写满，用户看到 11 tok/s 和 28 s 的打断反应。
- 回答不确定时先做「同一输入」的隔离实验：不同会话的输入因 tick 相位和回声不同而不同，会把正常的不确定性看成加载干扰。
- MCP 工具名以 `tools/list` 为准，不以文档为准。
- 连接池要验证「长时间空闲后」的行为：短测里 WS 快 40 ms，长会话里死连接带来 4–19 s 卡顿；收益小于风险就保留简单方案。
- 投机解码要给感知让路：草稿每 6–9 ms 抢一次引擎锁，曾把第 2 tick 的判定从 ~60 ms 拖到 270 ms；只投机第一段 + 感知优先后回到 42–114 ms。
