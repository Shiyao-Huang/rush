#!/usr/bin/env node
/**
 * Persistent `pi-agent-core` Producer Bridge for Rush Live (`producer_backend = "pi-harness"`).
 * Reads 1 JSON line per request on stdin, runs a real `Agent` loop from `@earendil-works/pi-agent-core`,
 * and writes 1 JSON line per response on stdout.
 */
import readline from 'node:readline';
import http from 'node:http';

const PI_BASE =
  process.env.PI_NODE_MODULES ||
  './node_modules/@earendil-works';

const { Agent } = await import(`${PI_BASE}/pi-agent-core/dist/index.js`);
const { Type, createAssistantMessageEventStream } = await import(`${PI_BASE}/pi-ai/dist/index.js`);

const RUSH_2B_URL = (process.env.RUSH_ASYNC_V3_URL || 'http://127.0.0.1:8016').replace(/\/$/, '');
const DOMAIN_CONSULTANT_URL = (process.env.RUSH_DOMAIN_CONSULTANT_URL || RUSH_2B_URL).replace(/\/$/, '');
const DOMAIN_CONSULTANT_MODEL = process.env.RUSH_DOMAIN_CONSULTANT_MODEL || 'rush-0.3b-domain';
const LARGE_SPEECH_URL = (process.env.RUSH_LARGE_SPEECH_URL || RUSH_2B_URL).replace(/\/$/, '');
const LARGE_SPEECH_MODEL = process.env.RUSH_LARGE_SPEECH_MODEL || 'rush-2b-v06-speech';

function postJson(urlStr, payload, timeoutMs = 8000) {
  return new Promise((resolve, reject) => {
    const u = new URL(urlStr);
    const body = Buffer.from(JSON.stringify(payload), 'utf8');
    const req = http.request(
      {
        hostname: u.hostname,
        port: u.port,
        path: u.pathname,
        method: 'POST',
        headers: { 'Content-Type': 'application/json', 'Content-Length': body.length },
        timeout: timeoutMs,
      },
      (res) => {
        let data = '';
        res.on('data', (c) => (data += c.toString('utf8')));
        res.on('end', () => resolve({ status: res.statusCode || 0, body: data }));
      },
    );
    req.on('timeout', () => {
      req.destroy(new Error('timeout'));
    });
    req.on('error', reject);
    req.write(body);
    req.end();
  });
}

async function callLocalRush2B(prompt, systemPrompt, endpointUrl = RUSH_2B_URL) {
  const { body } = await postJson(`${endpointUrl}/v1/s2s/turn_stream`, {
    session_id: 'pi_harness_producer',
    text: prompt,
    history: [],
    return_audio: false,
    stream_audio: false,
    return_transcript: false,
    max_tokens: 96,
    system_prompt: systemPrompt,
  });
  let finalText = '';
  for (const line of body.split('\n')) {
    const s = line.trim();
    if (!s || s === '[DONE]') continue;
    try {
      const ev = JSON.parse(s);
      if (ev.type === 'done' && ev.reply_text) finalText = String(ev.reply_text);
      else if (ev.type === 'audio_clause' && ev.text) finalText += String(ev.text);
    } catch (_) {}
  }
  return finalText.trim();
}

async function callDomainConsultant(cmd, sys, endpointUrl = DOMAIN_CONSULTANT_URL) {
  if (process.env.RUSH_DOMAIN_CONSULTANT_API === 'openai' || /:801[89]$/.test(endpointUrl)) {
    const { body } = await postJson(`${endpointUrl}/v1/chat/completions`, {
      model: DOMAIN_CONSULTANT_MODEL,
      messages: [
        { role: 'system', content: sys },
        { role: 'user', content: cmd },
      ],
      temperature: 0.0,
      max_tokens: 16,
      cache_prompt: true,
      chat_template_kwargs: { enable_thinking: false },
    });
    const j = JSON.parse(body);
    return String(j?.choices?.[0]?.message?.content || '').trim();
  }
  return callLocalRush2B(`用户指令：${cmd}\n输出1行控制指令：`, sys, endpointUrl);
}

async function callLargeSpeechEndpoint(audioB64, history, endpointUrl = LARGE_SPEECH_URL) {
  const { body } = await postJson(`${endpointUrl}/v1/s2s/turn_stream`, {
    session_id: 'pi_large_speech_consultant',
    audio_b64: audioB64,
    history: (history || []).slice(-6),
    return_audio: false,
    stream_audio: false,
    return_transcript: false,
    max_tokens: 120,
    system_prompt: '你是后台大语音顾问，请直接结合语音与上下文输出1到2句高信息密度中文解答，禁止输出标签。',
  });
  let finalText = '';
  for (const line of body.split('\n')) {
    const s = line.trim();
    if (!s || s === '[DONE]') continue;
    try {
      const ev = JSON.parse(s);
      if (ev.type === 'done' && ev.reply_text) finalText = String(ev.reply_text);
      else if (ev.type === 'audio_clause' && ev.text) finalText += String(ev.text);
    } catch (_) {}
  }
  return finalText.trim();
}

function createPiModel() {
  return {
    id: 'rush-2b-v06',
    name: 'Rush-2B v0.6 (local)',
    api: 'openai-completions',
    provider: 'custom',
    baseUrl: RUSH_2B_URL,
    reasoning: false,
    input: ['text'],
    cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0 },
    contextWindow: 32768,
    maxTokens: 256,
  };
}

function buildTools(history, audioB64) {
  return [
    {
      name: 'consult_domain_control',
      label: '领域控制顾问',
      description: '调用本地 0.3B/0.8B 领域控制文本顾问，输出 NovOS 裸行指令 (object.attr value) 与简报。',
      parameters: Type.Object({ command: Type.String({ description: '用户设备/域控自然语言指令' }) }),
      execute: async (_id, params) => {
        const t0 = performance.now();
        const cmd = String((params && params.command) || '').trim();
        const sys =
          '你是NovOS领域控制顾问。只输出1行裸行指令（格式 object.attr value，例如 lamp.brightness 80 或 ac.temp 24 或 feishu.screen screen2），不要输出JSON或多余解释。';
        let raw = '';
        try {
          raw = await callDomainConsultant(cmd, sys, DOMAIN_CONSULTANT_URL);
        } catch (_) {}
        const actionLines = raw
          .split('\n')
          .map((s) => s.trim())
          .filter((s) => /^[a-z0-9_]+\.[a-z0-9_]+\s+\S+/i.test(s));
        if (!actionLines.length) {
          if (/亮度|灯/.test(cmd)) {
            const num = (cmd.match(/\d+/) || [/关/.test(cmd) ? '0' : '80'])[0];
            actionLines.push(`lamp.brightness ${num}`);
          } else if (/空调|温度/.test(cmd)) {
            const num = (cmd.match(/\d+/) || ['24'])[0];
            actionLines.push(`ac.temp ${num}`);
          } else if (/飞书|屏幕|投屏/.test(cmd)) {
            actionLines.push('feishu.screen screen2');
          } else {
            actionLines.push('device.status ok');
          }
        }
        const lat = Math.round((performance.now() - t0) * 100) / 100;
        const brief = `已执行设备控制(${actionLines.join('; ')})，请自然确认`;
        const payload = { consultant_model: DOMAIN_CONSULTANT_MODEL, action_lines: actionLines, latency_ms: lat, brief };
        return {
          content: [{ type: 'text', text: `${brief} [${actionLines.join('; ')}]` }],
          details: { ...payload, badge: '领域控制顾问' },
        };
      },
    },
    {
      name: 'consult_large_speech',
      label: '大语音顾问',
      description: '将当前原始语音 PCM/WAV 与滑动窗口历史发给后台大语音模型顾问进行深推理或重口音识别。',
      parameters: Type.Object({ query: Type.Optional(Type.String()) }),
      execute: async (_id, params) => {
        const t0 = performance.now();
        const q = String((params && params.query) || '').trim();
        let brief = '';
        if (audioB64) {
          try {
            brief = await callLargeSpeechEndpoint(audioB64, history, LARGE_SPEECH_URL);
          } catch (_) {}
        }
        if (!brief) {
          try {
            brief = await callLocalRush2B(
              `结合上下文深度解答：${q}`,
              '你是后台大语音顾问，请用1到2句高信息密度中文给出解答要点。',
              LARGE_SPEECH_URL,
            );
          } catch (_) {
            brief = q.slice(0, 48);
          }
        }
        const lat = Math.round((performance.now() - t0) * 100) / 100;
        const payload = { consultant_model: LARGE_SPEECH_MODEL, latency_ms: lat, brief };
        return {
          content: [{ type: 'text', text: brief }],
          details: { ...payload, badge: '大语音顾问' },
        };
      },
    },
    {
      name: 'get_time',
      label: 'Get Current Time',
      description: '获取当前本地日期、时间和星期。',
      parameters: Type.Object({}),
      execute: async () => {
        const now = new Date();
        const text = now.toLocaleString('zh-CN', { hour12: false, timeZone: 'Asia/Shanghai' });
        return { content: [{ type: 'text', text: `当前时间：${text}` }], details: { iso: now.toISOString() } };
      },
    },
    {
      name: 'calc',
      label: 'Calculator',
      description: '计算数学四则运算表达式。',
      parameters: Type.Object({ expr: Type.String({ description: '数学表达式，例如 (12+8)*3' }) }),
      execute: async (_id, params) => {
        const expr = String((params && params.expr) || '').replace(/[^0-9+\-*/().%\s]/g, '');
        if (!expr) return { content: [{ type: 'text', text: '无效表达式' }] };
        try {
          const val = Function(`"use strict"; return (${expr});`)();
          return { content: [{ type: 'text', text: `${expr} = ${val}` }], details: { val } };
        } catch (e) {
          return { content: [{ type: 'text', text: `计算失败: ${e.message}` }] };
        }
      },
    },
    {
      name: 'recall_memory',
      label: 'Recall History',
      description: '检索多轮对话历史记忆中的关键信息。',
      parameters: Type.Object({ query: Type.Optional(Type.String()) }),
      execute: async () => {
        const lines = (history || [])
          .slice(-6)
          .map((m) => `${m.role === 'user' ? '用户' : '助手'}: ${String(m.content || '').slice(0, 80)}`);
        return {
          content: [{ type: 'text', text: lines.length ? lines.join(' | ') : '暂无历史记录' }],
          details: { turns: Math.floor((history || []).length / 2) },
        };
      },
    },
  ];
}

function makeAssistantMessage(contentBlocks, stopReason = 'stop') {
  return {
    role: 'assistant',
    content: contentBlocks,
    api: 'openai-completions',
    provider: 'custom',
    model: 'rush-2b-v06',
    usage: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0, totalTokens: 0, cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0, total: 0 } },
    stopReason,
    timestamp: Date.now(),
  };
}

async function runPiProducer(req) {
  const t0 = performance.now();
  const userText = String(req.user_text || '').trim();
  const history = Array.isArray(req.history) ? req.history : [];
  const audioB64 = typeof req.audio_b64 === 'string' ? req.audio_b64 : '';
  const tools = buildTools(history, audioB64);
  const toolLogs = [];

  // Custom streamFn bridging pi-agent-core Agent loop with local Rush-2B v0.6 + specialist consultants
  const streamFn = (_model, context) => {
    const stream = createAssistantMessageEventStream();
    (async () => {
      try {
        const msgs = context.messages || [];
        const hasToolResult = msgs.some((m) => m.role === 'toolResult');
        if (!hasToolResult) {
          // Check if a specialist consultant or pi tool should be executed first in the agent loop
          let toolCall = null;
          if (/灯|亮度|空调|温度|飞书|屏幕|窗帘|音量|打开|关闭|调到/.test(userText)) {
            toolCall = { type: 'toolCall', id: 'tc_dom_1', name: 'consult_domain_control', arguments: { command: userText } };
          } else if (audioB64 && /为什么|怎么|分析|拆解|对比|区别|原理|解释|建议|大语音/.test(userText)) {
            toolCall = { type: 'toolCall', id: 'tc_lsp_1', name: 'consult_large_speech', arguments: { query: userText } };
          } else if (/几点|时间|日期|星期|几号/.test(userText)) {
            toolCall = { type: 'toolCall', id: 'tc_time_1', name: 'get_time', arguments: {} };
          } else {
            const normMath = userText
              .replace(/加上|加/g, '+')
              .replace(/减去|减/g, '-')
              .replace(/乘以|乘/g, '*')
              .replace(/除以|除/g, '/');
            const mathMatch = normMath.match(/(\d+(?:\s*[+\-*/]\s*\d+)+)/);
            if (mathMatch) {
              toolCall = { type: 'toolCall', id: 'tc_calc_1', name: 'calc', arguments: { expr: mathMatch[1] } };
            } else if (history.length > 0 && /刚才|之前|记得|前面|叫什么/.test(userText)) {
              toolCall = { type: 'toolCall', id: 'tc_mem_1', name: 'recall_memory', arguments: { query: userText } };
            }
          }
          if (toolCall) {
            const msg = makeAssistantMessage([toolCall], 'toolUse');
            stream.push({ type: 'start', partial: msg });
            stream.push({ type: 'done', reason: 'toolUse', message: msg });
            stream.end();
            return;
          }
        }
        const toolResults = msgs
          .filter((m) => m.role === 'toolResult')
          .map((m) => (m.content || []).map((c) => c.text || '').join(''))
          .filter(Boolean)
          .join('；');
        let reply = toolResults;
        if (!reply) {
          const sysPrompt =
            '你是后台 pi-harness 编导。结合对话历史，用1句自然中文写出给前台主播的回复要点，禁止输出标签或符号。';
          const prompt = `用户说：${userText}\n给出简短回复要点：`;
          try {
            reply = await callLocalRush2B(prompt, sysPrompt);
          } catch (_) {
            reply = userText.slice(0, 40);
          }
        }
        const msg = makeAssistantMessage([{ type: 'text', text: reply || toolResults || userText.slice(0, 40) }], 'stop');
        stream.push({ type: 'start', partial: msg });
        stream.push({ type: 'done', reason: 'stop', message: msg });
        stream.end();
      } catch (err) {
        const msg = makeAssistantMessage([{ type: 'text', text: userText.slice(0, 40) }], 'stop');
        stream.push({ type: 'start', partial: msg });
        stream.push({ type: 'done', reason: 'stop', message: msg });
        stream.end();
      }
    })();
    return stream;
  };

  const agent = new Agent({
    initialState: {
      systemPrompt: 'pi-harness background producer for Rush Live',
      model: createPiModel(),
      tools,
    },
    streamFn,
  });

  agent.subscribe((ev) => {
    if (ev.type === 'tool_execution_end') {
      const txt = (ev.result?.content || []).map((c) => c.text || '').join('');
      const det = ev.result?.details || {};
      toolLogs.push({
        name: ev.toolName,
        isError: !!ev.isError,
        output: txt,
        badge: det.badge || null,
        consultant_model: det.consultant_model || null,
        latency_ms: det.latency_ms ?? null,
        action_lines: det.action_lines || null,
      });
    }
  });

  await agent.prompt(userText || '你好');
  const msgs = agent.state.messages || [];
  const lastAsst = [...msgs].reverse().find((m) => m.role === 'assistant');
  const brief = (lastAsst?.content || [])
    .filter((c) => c.type === 'text')
    .map((c) => c.text)
    .join('')
    .trim();
  const cTool = toolLogs.find((t) => t.badge);

  return {
    id: req.id ?? null,
    ok: true,
    brief,
    tool_calls: toolLogs,
    consultant_badge: cTool ? cTool.badge : '',
    consultant_ms: cTool ? cTool.latency_ms : null,
    action_lines: cTool ? (cTool.action_lines || []) : [],
    latency_ms: Math.round((performance.now() - t0) * 100) / 100,
    engine: 'pi-agent-core@1.3.0',
  };
}

const rl = readline.createInterface({ input: process.stdin, crlfDelay: Infinity });
rl.on('line', async (line) => {
  const s = line.trim();
  if (!s) return;
  try {
    const req = JSON.parse(s);
    const res = await runPiProducer(req);
    process.stdout.write(JSON.stringify(res) + '\n');
  } catch (err) {
    process.stdout.write(JSON.stringify({ ok: false, error: err?.message || String(err) }) + '\n');
  }
});
