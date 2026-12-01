// Rush Live — the orb. A WebGL fragment shader (Canvas2D fallback) whose palette and
// motion follow the duplex state and live audio levels, interpolated every frame.

const DARK = {
  idle:          { c1: '#4E5F86', c2: '#9DB2DA', c3: '#6F67B8', radius: 0.262, amp: 0.018, speed: 0.26, glow: 0.24 },
  listening:     { c1: '#3F68C4', c2: '#9CC4FF', c3: '#6A5FD8', radius: 0.270, amp: 0.026, speed: 0.38, glow: 0.36 },
  user_speaking: { c1: '#1484E8', c2: '#3FD0FF', c3: '#7B8CFF', radius: 0.278, amp: 0.046, speed: 0.90, glow: 0.58 },
  endpointing:   { c1: '#3B57E8', c2: '#8D6CFF', c3: '#3CB8F6', radius: 0.266, amp: 0.034, speed: 0.66, glow: 0.48 },
  thinking:      { c1: '#4B44E0', c2: '#C25BF5', c3: '#FF6AA8', radius: 0.255, amp: 0.040, speed: 1.20, glow: 0.56 },
  speaking:      { c1: '#E9572F', c2: '#FFA14A', c3: '#F0467E', radius: 0.278, amp: 0.040, speed: 0.90, glow: 0.64 },
};

const LIGHT = {
  idle:          { c1: '#6B7DA6', c2: '#B9C9E8', c3: '#8A80CC', radius: 0.262, amp: 0.018, speed: 0.26, glow: 0.18 },
  listening:     { c1: '#3A66CC', c2: '#8FBBFF', c3: '#6C5FE0', radius: 0.270, amp: 0.026, speed: 0.38, glow: 0.26 },
  user_speaking: { c1: '#0F7FE6', c2: '#36C6FA', c3: '#6E7DFF', radius: 0.278, amp: 0.046, speed: 0.90, glow: 0.38 },
  endpointing:   { c1: '#3552E6', c2: '#8463FA', c3: '#33AEEF', radius: 0.266, amp: 0.034, speed: 0.66, glow: 0.34 },
  thinking:      { c1: '#463FDA', c2: '#B652EE', c3: '#F35C9C', radius: 0.255, amp: 0.040, speed: 1.20, glow: 0.38 },
  speaking:      { c1: '#E24E28', c2: '#FF9A3E', c3: '#E83F75', radius: 0.278, amp: 0.040, speed: 0.90, glow: 0.42 },
};

const VERT = `
attribute vec2 aPos;
void main() { gl_Position = vec4(aPos, 0.0, 1.0); }
`;

// 3D simplex noise: Ashima Arts / Stefan Gustavson (MIT).
const FRAG = `
precision highp float;
uniform vec2 uRes;
uniform float uPhase;
uniform vec3 uC1;
uniform vec3 uC2;
uniform vec3 uC3;
uniform float uRadius;
uniform float uAmp;
uniform float uGlow;
uniform float uLevel;
uniform float uRing;
uniform float uSquash;
uniform float uLight;

vec3 mod289(vec3 x) { return x - floor(x * (1.0 / 289.0)) * 289.0; }
vec4 mod289(vec4 x) { return x - floor(x * (1.0 / 289.0)) * 289.0; }
vec4 permute(vec4 x) { return mod289(((x * 34.0) + 1.0) * x); }
vec4 taylorInvSqrt(vec4 r) { return 1.79284291400159 - 0.85373472095314 * r; }
float snoise(vec3 v) {
  const vec2 C = vec2(1.0 / 6.0, 1.0 / 3.0);
  const vec4 D = vec4(0.0, 0.5, 1.0, 2.0);
  vec3 i = floor(v + dot(v, C.yyy));
  vec3 x0 = v - i + dot(i, C.xxx);
  vec3 g = step(x0.yzx, x0.xyz);
  vec3 l = 1.0 - g;
  vec3 i1 = min(g.xyz, l.zxy);
  vec3 i2 = max(g.xyz, l.zxy);
  vec3 x1 = x0 - i1 + C.xxx;
  vec3 x2 = x0 - i2 + C.yyy;
  vec3 x3 = x0 - D.yyy;
  i = mod289(i);
  vec4 p = permute(permute(permute(i.z + vec4(0.0, i1.z, i2.z, 1.0)) + i.y + vec4(0.0, i1.y, i2.y, 1.0)) + i.x + vec4(0.0, i1.x, i2.x, 1.0));
  float n_ = 0.142857142857;
  vec3 ns = n_ * D.wyz - D.xzx;
  vec4 j = p - 49.0 * floor(p * ns.z * ns.z);
  vec4 x_ = floor(j * ns.z);
  vec4 y_ = floor(j - 7.0 * x_);
  vec4 x = x_ * ns.x + ns.yyyy;
  vec4 y = y_ * ns.x + ns.yyyy;
  vec4 h = 1.0 - abs(x) - abs(y);
  vec4 b0 = vec4(x.xy, y.xy);
  vec4 b1 = vec4(x.zw, y.zw);
  vec4 s0 = floor(b0) * 2.0 + 1.0;
  vec4 s1 = floor(b1) * 2.0 + 1.0;
  vec4 sh = -step(h, vec4(0.0));
  vec4 a0 = b0.xzyw + s0.xzyw * sh.xxyy;
  vec4 a1 = b1.xzyw + s1.xzyw * sh.zzww;
  vec3 p0 = vec3(a0.xy, h.x);
  vec3 p1 = vec3(a0.zw, h.y);
  vec3 p2 = vec3(a1.xy, h.z);
  vec3 p3 = vec3(a1.zw, h.w);
  vec4 norm = taylorInvSqrt(vec4(dot(p0, p0), dot(p1, p1), dot(p2, p2), dot(p3, p3)));
  p0 *= norm.x; p1 *= norm.y; p2 *= norm.z; p3 *= norm.w;
  vec4 m = max(0.6 - vec4(dot(x0, x0), dot(x1, x1), dot(x2, x2), dot(x3, x3)), 0.0);
  m = m * m;
  return 42.0 * dot(m * m, vec4(dot(p0, x0), dot(p1, x1), dot(p2, x2), dot(p3, x3)));
}

void main() {
  float s = min(uRes.x, uRes.y);
  vec2 uv = (gl_FragCoord.xy - 0.5 * uRes) / s;
  uv.x /= (1.0 + 0.20 * uSquash);
  uv.y /= (1.0 - 0.16 * uSquash);
  float r = length(uv);
  float a = atan(uv.y, uv.x);
  float t = uPhase;

  // Gently breathing silhouette: low-frequency noise around the rim.
  vec2 dir = vec2(cos(a), sin(a));
  float n = snoise(vec3(dir * 0.8, t * 0.30)) * 0.7 + snoise(vec3(dir * 1.6 + 4.0, t * 0.47)) * 0.3;
  float R = uRadius * (1.0 + uAmp * n);
  float aa = 1.5 / s;
  float body = 1.0 - smoothstep(R - aa, R + aa, r);

  // Inside: three soft light pools drifting through a slowly warped disk.
  vec2 q = uv / R;
  float qq = clamp(dot(q, q), 0.0, 1.0);
  float z = sqrt(1.0 - qq);
  vec2 warp = vec2(snoise(vec3(q * 0.75, t * 0.18)), snoise(vec3(q * 0.75 + 7.3, t * 0.18)));
  vec2 qw = q + 0.22 * warp;
  vec2 b1 = 0.50 * vec2(cos(t * 0.62), sin(t * 0.81));
  vec2 b2 = 0.52 * vec2(cos(t * 0.47 + 2.1), sin(t * 0.55 + 1.3));
  vec2 b3 = 0.42 * vec2(cos(t * 0.36 + 4.2), sin(t * 0.69 + 3.7));
  float f1 = exp(-dot(qw - b1, qw - b1) * 2.0);
  float f2 = exp(-dot(qw - b2, qw - b2) * 2.4);
  float f3 = exp(-dot(qw - b3, qw - b3) * 3.2);
  vec3 col = uC1;
  col = mix(col, uC2, smoothstep(0.05, 0.95, f1));
  col = mix(col, uC3, smoothstep(0.05, 0.95, f2) * 0.85);
  col = mix(col, mix(uC2, uC3, 0.5), f3 * 0.55);

  // Light: luminous core, soft top-left sheen, a fine bright rim.
  col *= mix(0.78 + 0.36 * pow(z, 0.7), 0.93 + 0.12 * pow(z, 0.7), uLight);
  float sheen = exp(-dot(q - vec2(-0.34, 0.40), q - vec2(-0.34, 0.40)) * 5.5);
  col += vec3(1.0) * sheen * 0.16;
  float edgeR = sqrt(qq);
  float rim = smoothstep(0.76, 1.0, edgeR);
  col = mix(col, mix(uC2, vec3(1.0), 0.45), rim * 0.42);
  col *= 1.0 + uLevel * 0.18;

  // Halo, faded to zero well inside the canvas so no square edge shows.
  float d = max(0.0, r - R);
  float vignette = 1.0 - smoothstep(0.30, 0.49, r);
  float halo = exp(-d * mix(13.0, 8.5, uLevel)) * uGlow * (1.0 - body) * vignette;
  vec3 haloCol = mix(mix(uC1, uC2, 0.5 + 0.5 * sin(a + t * 0.4)), uC3, 0.3);
  haloCol = mix(haloCol, vec3(1.0), 0.3 * uLight);
  float haloA = mix(0.85, 0.5, uLight);

  float ringR = R * (1.0 + 0.6 * uRing);
  float ringA = smoothstep(0.0, 0.18, uRing) * (1.0 - uRing) * vignette;
  float ring = exp(-pow((r - ringR) / (0.008 + 0.02 * uRing), 2.0)) * ringA;

  vec3 c = col * body + haloCol * halo + vec3(1.0) * ring * 0.85;
  float alpha = clamp(body + halo * haloA + ring * 0.85, 0.0, 1.0);
  gl_FragColor = vec4(c, alpha);
}
`;

function hexToRgb(hex) {
  const v = parseInt(hex.slice(1), 16);
  return [((v >> 16) & 255) / 255, ((v >> 8) & 255) / 255, (v & 255) / 255];
}

function approach(cur, target, dt, k) {
  return cur + (target - cur) * (1 - Math.exp(-dt * k));
}

export class Orb {
  constructor(canvas) {
    this.canvas = canvas;
    this.state = 'idle';
    this.light = matchMedia('(prefers-color-scheme: light)');
    this.reduced = matchMedia('(prefers-reduced-motion: reduce)');
    this.cur = this._target('idle');
    this.phase = Math.random() * 100;
    this.inLevel = 0;
    this.outLevel = 0;
    this.level = 0;
    this.ringT = -1;
    this.squashT = -1;
    this.rippleT = -1;
    this.last = performance.now();
    this.gl = null;
    try {
      this._initGL();
    } catch (err) {
      console.warn('Rush Live orb: WebGL unavailable, using 2D fallback.', err);
      this.gl = null;
    }
    if (!this.gl) {
      // A canvas that already handed out a WebGL context cannot give a 2D one.
      const fresh = canvas.cloneNode(false);
      canvas.replaceWith(fresh);
      this.canvas = fresh;
      this.ctx2d = fresh.getContext('2d');
    }
    this._resize();
    this._ro = new ResizeObserver(() => this._resize());
    this._ro.observe(this.canvas);
    this._frame = this._frame.bind(this);
    requestAnimationFrame(this._frame);
  }

  get renderer() {
    return this.gl ? 'webgl' : '2d';
  }

  _palette() {
    return this.light.matches ? LIGHT : DARK;
  }

  _target(state) {
    const p = this._palette()[state] || this._palette().idle;
    return { c1: hexToRgb(p.c1), c2: hexToRgb(p.c2), c3: hexToRgb(p.c3), radius: p.radius, amp: p.amp, speed: p.speed, glow: p.glow };
  }

  setState(state) {
    this.state = state;
  }

  setLevels(inLevel, outLevel) {
    this.inLevel = inLevel;
    this.outLevel = outLevel;
  }

  pulse() {
    const now = performance.now();
    this.ringT = now;
    this.squashT = now;
  }

  ripple() {
    this.rippleT = performance.now();
  }

  _initGL() {
    const gl = this.canvas.getContext('webgl', { premultipliedAlpha: true, alpha: true, antialias: false });
    if (!gl) return;
    const compile = (type, src) => {
      const sh = gl.createShader(type);
      gl.shaderSource(sh, src);
      gl.compileShader(sh);
      if (!gl.getShaderParameter(sh, gl.COMPILE_STATUS)) throw new Error(gl.getShaderInfoLog(sh) || 'shader');
      return sh;
    };
    const prog = gl.createProgram();
    gl.attachShader(prog, compile(gl.VERTEX_SHADER, VERT));
    gl.attachShader(prog, compile(gl.FRAGMENT_SHADER, FRAG));
    gl.linkProgram(prog);
    if (!gl.getProgramParameter(prog, gl.LINK_STATUS)) throw new Error(gl.getProgramInfoLog(prog) || 'link');
    gl.useProgram(prog);
    const buf = gl.createBuffer();
    gl.bindBuffer(gl.ARRAY_BUFFER, buf);
    gl.bufferData(gl.ARRAY_BUFFER, new Float32Array([-1, -1, 1, -1, -1, 1, -1, 1, 1, -1, 1, 1]), gl.STATIC_DRAW);
    const loc = gl.getAttribLocation(prog, 'aPos');
    gl.enableVertexAttribArray(loc);
    gl.vertexAttribPointer(loc, 2, gl.FLOAT, false, 0, 0);
    this.u = {};
    for (const name of ['uRes', 'uPhase', 'uC1', 'uC2', 'uC3', 'uRadius', 'uAmp', 'uGlow', 'uLevel', 'uRing', 'uSquash', 'uLight']) {
      this.u[name] = gl.getUniformLocation(prog, name);
    }
    gl.clearColor(0, 0, 0, 0);
    this.gl = gl;
  }

  _resize() {
    const dpr = Math.min(2, window.devicePixelRatio || 1);
    const rect = this.canvas.getBoundingClientRect();
    const w = Math.max(1, Math.round(rect.width * dpr));
    const h = Math.max(1, Math.round(rect.height * dpr));
    if (this.canvas.width !== w || this.canvas.height !== h) {
      this.canvas.width = w;
      this.canvas.height = h;
    }
  }

  _frame(now) {
    requestAnimationFrame(this._frame);
    if (document.hidden) {
      this.last = now;
      return;
    }
    const dt = Math.min(0.05, (now - this.last) / 1000);
    this.last = now;
    const reduced = this.reduced.matches;
    const tgt = this._target(this.state);

    // Levels: fast attack, slower release.
    const want = this.state === 'speaking' ? this.outLevel : (this.state === 'user_speaking' || this.state === 'listening' || this.state === 'endpointing') ? this.inLevel : 0;
    this.level = approach(this.level, want, dt, want > this.level ? 22 : 6);

    const c = this.cur;
    for (const key of ['c1', 'c2', 'c3']) {
      for (let i = 0; i < 3; i++) c[key][i] = approach(c[key][i], tgt[key][i], dt, 3.2);
    }
    const breath = (this.state === 'idle' || this.state === 'listening') && !reduced ? Math.sin(now / 1000 * 1.6) * 0.006 : 0;
    const levelBoost = this.state === 'user_speaking' ? 0.034 : this.state === 'speaking' ? 0.03 : 0.012;
    c.radius = approach(c.radius, tgt.radius + breath + this.level * levelBoost, dt, 9);
    c.amp = approach(c.amp, tgt.amp + this.level * 0.045, dt, 7);
    c.speed = approach(c.speed, tgt.speed * (reduced ? 0.35 : 1), dt, 2.5);
    c.glow = approach(c.glow, tgt.glow + this.level * 0.18, dt, 5);
    this.phase += dt * c.speed;

    let ring = 0;
    if (this.ringT >= 0) {
      const k = (now - this.ringT) / 700;
      if (k >= 1) this.ringT = -1; else ring = Math.max(0.001, k);
    }
    let squash = 0;
    if (this.squashT >= 0) {
      const k = (now - this.squashT) / 460;
      if (k >= 1) this.squashT = -1; else squash = Math.sin(Math.PI * k) * (1 - k) * (reduced ? 0.25 : 1);
    }
    if (this.rippleT >= 0) {
      const k = (now - this.rippleT) / 520;
      if (k >= 1) this.rippleT = -1; else c.amp += Math.sin(Math.PI * k) * 0.035;
    }

    if (this.gl) this._drawGL(ring, squash);
    else this._draw2D(ring, squash);
  }

  _drawGL(ring, squash) {
    const gl = this.gl;
    const c = this.cur;
    gl.viewport(0, 0, this.canvas.width, this.canvas.height);
    gl.clear(gl.COLOR_BUFFER_BIT);
    gl.uniform2f(this.u.uRes, this.canvas.width, this.canvas.height);
    gl.uniform1f(this.u.uPhase, this.phase);
    gl.uniform3fv(this.u.uC1, c.c1);
    gl.uniform3fv(this.u.uC2, c.c2);
    gl.uniform3fv(this.u.uC3, c.c3);
    gl.uniform1f(this.u.uRadius, c.radius);
    gl.uniform1f(this.u.uAmp, c.amp);
    gl.uniform1f(this.u.uGlow, c.glow);
    gl.uniform1f(this.u.uLevel, this.level);
    gl.uniform1f(this.u.uRing, ring);
    gl.uniform1f(this.u.uSquash, squash);
    gl.uniform1f(this.u.uLight, this.light.matches ? 1 : 0);
    gl.drawArrays(gl.TRIANGLES, 0, 6);
  }

  _draw2D(ring, squash) {
    const ctx = this.ctx2d;
    if (!ctx) return;
    const { width: w, height: h } = this.canvas;
    const c = this.cur;
    const s = Math.min(w, h);
    const R = c.radius * s * (1 + Math.sin(this.phase * 2.1) * c.amp);
    const rgb = (v, a = 1) => `rgba(${Math.round(v[0] * 255)},${Math.round(v[1] * 255)},${Math.round(v[2] * 255)},${a})`;
    ctx.clearRect(0, 0, w, h);
    ctx.save();
    ctx.translate(w / 2, h / 2);
    ctx.scale(1 + 0.2 * squash, 1 - 0.16 * squash);
    const halo = ctx.createRadialGradient(0, 0, R * 0.9, 0, 0, R * 1.9);
    halo.addColorStop(0, rgb(c.c2, 0.35 * c.glow + 0.1));
    halo.addColorStop(1, rgb(c.c3, 0));
    ctx.fillStyle = halo;
    ctx.beginPath();
    ctx.arc(0, 0, R * 1.9, 0, Math.PI * 2);
    ctx.fill();
    const ox = Math.cos(this.phase) * R * 0.25;
    const oy = Math.sin(this.phase * 0.8) * R * 0.25;
    const body = ctx.createRadialGradient(ox - R * 0.3, oy - R * 0.35, R * 0.05, 0, 0, R);
    body.addColorStop(0, rgb([1, 1, 1], 0.95));
    body.addColorStop(0.25, rgb(c.c2));
    body.addColorStop(0.7, rgb(c.c1));
    body.addColorStop(1, rgb(c.c3));
    ctx.fillStyle = body;
    ctx.beginPath();
    ctx.arc(0, 0, R, 0, Math.PI * 2);
    ctx.fill();
    if (ring > 0) {
      ctx.strokeStyle = `rgba(255,255,255,${(1 - ring) * 0.85})`;
      ctx.lineWidth = 2 * (window.devicePixelRatio || 1);
      ctx.beginPath();
      ctx.arc(0, 0, R * (1 + 0.6 * ring), 0, Math.PI * 2);
      ctx.stroke();
    }
    ctx.restore();
  }
}
