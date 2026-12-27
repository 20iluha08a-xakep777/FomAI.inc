class MorphFMW1 {
  constructor() {
    this.weights = {};
    this.kvCache = [];
  }

  static f16ToF32(h) {
    const s = (h & 0x8000) >> 15, e = (h & 0x7C00) >> 10, f = h & 0x03FF;
    if (e === 0) return (s ? -1 : 1) * Math.pow(2, -14) * (f / 1024);
    if (e === 31) return f ? NaN : (s ? -Infinity : Infinity);
    return (s ? -1 : 1) * Math.pow(2, e - 15) * (1 + f / 1024);
  }

  loadBuffer(buf) {
    const dv = new DataView(buf), u8 = new Uint8Array(buf), dec = new TextDecoder('utf-8');
    const magic = dec.decode(u8.subarray(0, 4));
    if (magic !== 'FMW1' && magic !== 'FMW2') throw new Error('Неверный формат FMW1');

    let off = 4;
    const tokLen = dv.getUint32(off, true); off += 4;
    const nTensors = dv.getUint32(off, true); off += 4;
    const tokData = JSON.parse(dec.decode(u8.subarray(off, off + tokLen)));
    off += tokLen;
    this._initTokenizer(tokData);

    for (let t = 0; t < nTensors; t++) {
      const nameLen = dv.getUint32(off, true); off += 4;
      const name = dec.decode(u8.subarray(off, off + nameLen)); off += nameLen;
      const ndim = dv.getUint32(off, true); off += 4;
      const shape = [];
      for (let d = 0; d < ndim; d++) { shape.push(dv.getUint32(off, true)); off += 4; }
      if (magic === 'FMW2' && ndim === 1) {   // нормы во float32
        this.weights[name] = { shape, data: new Float32Array(buf.slice(off, off + shape[0] * 4)) };
        off += shape[0] * 4;
        continue;
      }
      const nBlocks = dv.getUint32(off, true); off += 4;
      const scalesOff = off; off += nBlocks * 2;
      const packedOff = off; off += nBlocks * 16;

      // распаковываем Q4 один раз; slice() убирает ошибку выравнивания
      const sc = new Uint16Array(buf.slice(scalesOff, scalesOff + nBlocks * 2));
      const data = new Float32Array(nBlocks * 32);
      for (let i = 0; i < data.length; i++) {
        const byte = u8[packedOff + (i >> 1)];
        if ((i & 31) === 0) var scale = MorphFMW1.f16ToF32(sc[i >> 5]);
        data[i] = (((i & 1) ? (byte >> 4) : (byte & 0x0F)) - 8) * scale;
      }
      this.weights[name] = { shape, data };
    }
    this.dim = this.weights['tok_emb.weight'].shape[1];
    this.nLayers = Object.keys(this.weights).filter(k => k.endsWith('.norm1.weight')).length;
    this.hiddenDim = this.weights['layers.0.ffn.w1.weight'].shape[0];
    this.nHeads = 7;
    this.headDim = this.dim / this.nHeads;
  }

  _initTokenizer(tokData) {
    this.vocab = tokData.model.vocab;
    this.idToTok = [];
    for (const [k, v] of Object.entries(this.vocab)) this.idToTok[v] = k;
    this.merges = new Map();
    tokData.model.merges.forEach((m, idx) => this.merges.set(Array.isArray(m) ? m.join(' ') : m, idx));

    const bs = [];
    for (let i = 33; i <= 126; i++) bs.push(i);
    for (let i = 161; i <= 172; i++) bs.push(i);
    for (let i = 174; i <= 255; i++) bs.push(i);
    const cs = [...bs]; let n = 0;
    for (let b = 0; b < 256; b++) if (!bs.includes(b)) { bs.push(b); cs.push(256 + n++); }
    this.b2u = new Map(); this.u2b = new Map();
    bs.forEach((b, i) => {
      const ch = String.fromCharCode(cs[i]);
      this.b2u.set(b, ch); this.u2b.set(ch, b);
    });
  }

  encode(text) {
    const re = /'s|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+/gu;
    return (text.match(re) || []).flatMap(w => this._bpe(w));
  }

  _bpe(word) {
    const bytes = new TextEncoder().encode(word);
    let syms = Array.from(bytes, b => this.b2u.get(b));
    while (syms.length > 1) {
      let bestIdx = -1, bestRank = Infinity;
      for (let i = 0; i < syms.length - 1; i++) {
        const rank = this.merges.get(syms[i] + ' ' + syms[i + 1]);
        if (rank !== undefined && rank < bestRank) { bestRank = rank; bestIdx = i; }
      }
      if (bestIdx === -1) break;
      syms.splice(bestIdx, 2, syms[bestIdx] + syms[bestIdx + 1]);
    }
    return syms.map(s => this.vocab[s] ?? 3);
  }

  decode(ids) {
    const str = ids.map(id => this.idToTok[id] || '').join('');
    const bytes = new Uint8Array(Array.from(str, ch => this.u2b.get(ch) ?? 32));
    return new TextDecoder('utf-8', { fatal: false }).decode(bytes);
  }
  _getVector(name, row = 0) {
    const w = this.weights[name];
    const cols = w.shape.length > 1 ? w.shape[1] : w.shape[0];
    return w.data.slice(row * cols, (row + 1) * cols);
  }

  _matVecQ4(name, x) {
    const { shape: [rows, cols], data } = this.weights[name], out = new Float32Array(rows);
    for (let r = 0, i = 0; r < rows; r++) {
      let sum = 0;
      for (let c = 0; c < cols; c++, i++) sum += data[i] * x[c];
      out[r] = sum;
    }
    return out;
  }

  _rmsNorm(x, wName) {
    const w = this._getVector(wName);
    let ss = 0;
    for (let i = 0; i < x.length; i++) ss += x[i] * x[i];
    const inv = 1 / Math.sqrt(ss / x.length + 1e-6), out = new Float32Array(x.length);
    for (let i = 0; i < x.length; i++) out[i] = x[i] * inv * w[i];
    return out;
  }

  _applyRope(vec, pos) {
    for (let h = 0; h < this.nHeads; h++) {
      const off = h * this.headDim;
      for (let i = 0; i < this.headDim; i += 2) {
        const freq = pos / Math.pow(10000, i / this.headDim);
        const c = Math.cos(freq), s = Math.sin(freq);
        const v0 = vec[off + i], v1 = vec[off + i + 1];
        vec[off + i] = v0 * c - v1 * s;
        vec[off + i + 1] = v0 * s + v1 * c;
      }
    }
  }

  forwardToken(tokenId, pos) {
    let x = this._getVector('tok_emb.weight', tokenId);
    for (let l = 0; l < this.nLayers; l++) {
      const p = `layers.${l}`, xn = this._rmsNorm(x, `${p}.norm1.weight`);
      const q = this._matVecQ4(`${p}.attn.wq.weight`, xn);
      const k = this._matVecQ4(`${p}.attn.wk.weight`, xn);
      const v = this._matVecQ4(`${p}.attn.wv.weight`, xn);
      this._applyRope(q, pos); this._applyRope(k, pos);

      if (!this.kvCache[l]) this.kvCache[l] = { k: [], v: [] };
      this.kvCache[l].k[pos] = k; this.kvCache[l].v[pos] = v;

      const attnOut = new Float32Array(this.dim), scale = 1 / Math.sqrt(this.headDim);
      for (let h = 0; h < this.nHeads; h++) {
        const hOff = h * this.headDim, scores = new Float32Array(pos + 1);
        let maxS = -Infinity;
        for (let t = 0; t <= pos; t++) {
          let dot = 0, kt = this.kvCache[l].k[t];
          for (let d = 0; d < this.headDim; d++) dot += q[hOff + d] * kt[hOff + d];
          scores[t] = dot * scale;
          if (scores[t] > maxS) maxS = scores[t];
        }
        let sumExp = 0;
        for (let t = 0; t <= pos; t++) { scores[t] = Math.exp(scores[t] - maxS); sumExp += scores[t]; }
        for (let t = 0; t <= pos; t++) {
          const prob = scores[t] / sumExp, vt = this.kvCache[l].v[t];
          for (let d = 0; d < this.headDim; d++) attnOut[hOff + d] += prob * vt[hOff + d];
        }
      }
      const wo = this._matVecQ4(`${p}.attn.wo.weight`, attnOut);
      for (let i = 0; i < this.dim; i++) x[i] += wo[i];

      const xf = this._rmsNorm(x, `${p}.norm2.weight`);
      const w1 = this._matVecQ4(`${p}.ffn.w1.weight`, xf);
      const w3 = this._matVecQ4(`${p}.ffn.w3.weight`, xf);
      const act = new Float32Array(this.hiddenDim);
      for (let i = 0; i < this.hiddenDim; i++) act[i] = (w1[i] / (1 + Math.exp(-w1[i]))) * w3[i];
      const w2 = this._matVecQ4(`${p}.ffn.w2.weight`, act);
      for (let i = 0; i < this.dim; i++) x[i] += w2[i];
    }
    return this._matVecQ4('tok_emb.weight', this._rmsNorm(x, 'norm.weight'));
  }

  async *generateStream(prompt, { maxNew = 96, temp = 0.5 } = {}) {
    this.kvCache = [];
    const ids = (Array.isArray(prompt) ? prompt : this.encode(prompt)).slice(-450);
    let logits;
    for (let pos = 0; pos < ids.length; pos++) logits = this.forwardToken(ids[pos], pos);

    const outIds = [];
    for (let step = 0; step < maxNew; step++) {
      let maxL = -Infinity;
      for (let i = 0; i < logits.length; i++) if (logits[i] > maxL) maxL = logits[i];
      const probs = new Float32Array(logits.length); let sum = 0;
      for (let i = 0; i < logits.length; i++) {
        probs[i] = Math.exp((logits[i] - maxL) / Math.max(temp, 0.05)); sum += probs[i];
      }
      let r = Math.random() * sum, nextId = 0;
      for (let i = 0; i < probs.length; i++) { r -= probs[i]; if (r <= 0) { nextId = i; break; } }

      if (nextId === 2) break;   // <eos>
      outIds.push(nextId);
      const textChunk = this.decode(outIds);
      if (textChunk.includes('Пользователь:')) break;
      yield textChunk.replace(/\n?Польз(о(в(а(т(е(л(ь)?)?)?)?)?)?)?$/, '');
      await new Promise(res => setTimeout(res, 0));
      logits = this.forwardToken(nextId, ids.length + step);
    }
  }
}
const MorphDB = {
  async open() {
    return new Promise((res, rej) => {
      const req = indexedDB.open('FomAI_Morph_DB', 1);
      req.onupgradeneeded = () => req.result.createObjectStore('weights');
      req.onsuccess = () => res(req.result); req.onerror = () => rej(req.error);
    });
  },
  async save(buf, meta = {}) {
    const db = await this.open();
    return new Promise((res) => {
      const tx = db.transaction('weights', 'readwrite');
      tx.objectStore('weights').put({ buf, meta }, 'active_fmw');
      tx.oncomplete = () => res(true);
    });
  },
  async load() {
    const db = await this.open();
    return new Promise((res) => {
      const req = db.transaction('weights', 'readonly').objectStore('weights').get('active_fmw');
      req.onsuccess = () => res(req.result || null); req.onerror = () => res(null);
    });
  }
};

// Безопасный калькулятор без eval
function morphCalc(src) {
  const t = src.replace(/\s+/g, '');
  if (!/^[\d.+\-*/()]+$/.test(t)) return null;
  let i = 0;
  const atom = () => {
    if (t[i] === '-') { i++; return -atom(); }
    if (t[i] === '(') { i++; const v = sum(); if (t[i++] !== ')') throw 0; return v; }
    const m = /^\d+(\.\d+)?/.exec(t.slice(i));
    if (!m) throw 0;
    i += m[0].length; return +m[0];
  };
  const prod = () => { let v = atom(); while (t[i] === '*' || t[i] === '/') { const o = t[i++], b = atom(); v = o === '*' ? v * b : v / b; } return v; };
  const sum = () => { let v = prod(); while (t[i] === '+' || t[i] === '-') { const o = t[i++], b = prod(); v = o === '+' ? v + b : v - b; } return v; };
  try { const v = sum(); return i === t.length && Number.isFinite(v) ? +v.toFixed(10) : null; } catch (_) { return null; }
}

window.MorphSystem = {
  engine: new MorphFMW1(),
  ready: false,
  cfg: Object.assign({
 githubUrl: 'https://raw.githubusercontent.com/20iluha08a-xakep777/FomAI.inc/main/1.Morph-messlite.fmw',
    persona: 'partner', customPrompt: '', temp: 0.45,
    uncertaintyThreshold: 0, webSearch: false, wakeWord: false, autoTts: false
  }, JSON.parse(localStorage.getItem('morph_cfg_v1') || '{}')),
  saveCfg() { localStorage.setItem('morph_cfg_v1', JSON.stringify(this.cfg)); },

  async initFromCache() {
    const cached = await MorphDB.load();
    if (cached?.buf) { this.engine.loadBuffer(cached.buf); this.ready = true; }
  },
  async downloadFromGitHub(url, onProgress) {
    const target = (url || this.cfg.githubUrl).trim();
    if (!target) throw new Error('Укажите ссылку на 1.Morph-messlite.fmw');
    this.cfg.githubUrl = target; this.saveCfg();
    const res = await fetch(target);
    if (!res.ok) throw new Error(`HTTP ${res.status}`);
    const total = +(res.headers.get('content-length') || 0), reader = res.body.getReader();
    const chunks = []; let loaded = 0;
    while (true) {
      const { done, value } = await reader.read();
      if (done) break;
      chunks.push(value); loaded += value.byteLength;
      if (onProgress) onProgress(loaded, total);
    }
    const buf = new Uint8Array(loaded); let off = 0;
    for (const c of chunks) { buf.set(c, off); off += c.byteLength; }
    this.engine.loadBuffer(buf.buffer);
    await MorphDB.save(buf.buffer, { source: target, size: loaded });
    this.ready = true; return loaded;
  },
  async importLocalFile(file) {
    const buf = await file.arrayBuffer();
    this.engine.loadBuffer(buf);
    await MorphDB.save(buf, { source: file.name, size: buf.byteLength });
    this.ready = true;
  },
  async searchWeb(q) {
    const out = [];
    try {
      const wUrl = 'https://ru.wikipedia.org/w/api.php?action=query&list=search&srsearch=' + encodeURIComponent(q) + '&utf8=&format=json&origin=*&srlimit=2';
      const w = await fetch(wUrl).then(r => r.json());
      for (const s of (w?.query?.search || [])) out.push(`[Wiki] ${s.title}: ${s.snippet.replace(/<[^>]+>/g, '')}`);
    } catch (_) {}
    try {
      const dUrl = 'https://api.duckduckgo.com/?q=' + encodeURIComponent(q) + '&format=json&no_html=1&skip_disambig=1';
      const d = await fetch(dUrl).then(r => r.json());
      if (d?.AbstractText) out.push(`[DDG] ${d.AbstractText}`);
    } catch (_) {}
    return out.join('\n');
  },

  async *ask(userText, { context = '', mode = 'chat', chatId = '' } = {}) {
    // память своя у каждого чата: чужая переписка не должна попадать в ответ
    if (chatId !== this.chatId) { this.reset(); this.chatId = chatId; }
    if (/^\s*(\/new|новый диалог)\s*$/i.test(userText)) { this.reset(); yield 'Начали новый диалог.'; return; }
    // знаки, которых модель не видела при обучении
    userText = userText.replace(/(\d)\s*[×✕⋅xх]\s*(?=\d)/g, '$1*').replace(/(\d)\s*÷\s*(?=\d)/g, '$1/').replace(/(\d)\s*−\s*(?=\d)/g, '$1-');
    if (!this.ready) { yield '⚠️ Загрузите 1.Morph-messlite.fmw в Настройках → Морф.'; return; }
    if (/^запомни[:\s]+/i.test(userText)) {
      const f = userText.replace(/^запомни[:\s]+/i, '').trim();
      const m = JSON.parse(localStorage.getItem('morph_mem_v1') || '[]');
      m.push(f); localStorage.setItem('morph_mem_v1', JSON.stringify(m.slice(-50)));
      yield `Запомнил: «${f}».`; return;
    }
    const personas = {
      partner: 'Ты 1.Morph-messlite — дружелюбный офлайн-напарник. Отвечай по делу, без канцелярита.',
      strict: 'Ты 1.Morph-messlite — строгий технарь. Отвечай точно и структурно.',
      brief: 'Ты 1.Morph-messlite. Отвечай кратко, 1-2 предложения.',
      friendly: 'Ты 1.Morph-messlite — живой и отзывчивый собеседник.'
    };
    const needWeb = this.cfg.webSearch && (mode === 'search' || /(погод|новост|курс|кто такой|что такое|когда выш|сколько стоит|в 202[5-9]|в 203\d|найди|поищи)/i.test(userText));
    const webCtx = needWeb ? await this.searchWeb(userText) : '';
    const sys = this.cfg.persona === 'custom' && this.cfg.customPrompt ? this.cfg.customPrompt : personas[this.cfg.persona];

    // Память диалога: тот же формат, что и при обучении (реплики разделены <eos>)
    const E = this.engine, head = [sys, context && `Контекст:\n${context}`, webCtx && `Поиск:\n${webCtx}`].filter(Boolean).join('\n');
    const build = () => {
      const ids = head ? E.encode(head + '\n') : [];
      // самостоятельной просьбе прошлые реплики только мешают
      const alone = /^\s*(переведи|translate|напиши|объясни|составь|ответь)/i.test(userText);
      for (const t of (alone ? [] : this.history)) ids.push(...E.encode(`Пользователь: ${t.q}\nМорф:`), ...E.encode(' ' + t.a), 2);
      ids.push(...E.encode(`Пользователь: ${userText}\nМорф:`));
      return ids;
    };
    let ids = build();
    while (ids.length > 400 && this.history.length) { this.history.shift(); ids = build(); }

    let prev = '', raw = '';
    for await (const full of E.generateStream(ids, { maxNew: 200, temp: Math.min(this.cfg.temp, 0.15) })) {
      raw = full;
      const t = full.trimStart();
      if (!t || t.startsWith('[')) continue;      // вызов инструмента пользователю не печатаем
      const delta = full.slice(prev.length); prev = full;
      if (delta) yield delta;
    }
    raw = raw.trim();
    this.history.push({ q: userText, a: raw });
    this.history = this.history.slice(-3);
    if (raw.startsWith('[')) {
      const calls = [...raw.matchAll(/\[\[(\w+)(?::\s*([^\]]*))?\]\]/g)];
      if (!calls.length) { yield raw; return; }
      for (const [, name, arg] of calls) yield (await this.runTool(name, (arg || '').trim())) + '\n';
    }
  },

  history: [],
  chatId: '',
  reset() { this.history = []; },

  // Инструменты: модель выбирает, а выполняет обычный код
  async runTool(name, arg) {
    const notes = () => JSON.parse(localStorage.getItem('morph_notes_v1') || '[]');
    if (name === 'calc') {
      const r = morphCalc(arg);
      return r === null ? `Не смог посчитать: ${arg}` : `${arg} = ${r}`;
    }
    if (name === 'time') return 'Сейчас ' + new Date().toLocaleTimeString('ru-RU', { hour: '2-digit', minute: '2-digit' });
    if (name === 'date') return 'Сегодня ' + new Date().toLocaleDateString('ru-RU', { weekday: 'long', day: 'numeric', month: 'long', year: 'numeric' });
    if (name === 'note') {
      localStorage.setItem('morph_notes_v1', JSON.stringify([...notes(), arg].slice(-100)));
      return `Записал: «${arg}»`;
    }
    if (name === 'notes') return notes().map((n, i) => `${i + 1}. ${n}`).join('\n') || 'Заметок пока нет.';
    if (name === 'remind') {
      const [when, text] = arg.split('|').map(x => (x || '').trim());
      const rel = /^\+(\d+)m$/.exec(when), abs = /^([01]?\d|2[0-3]):([0-5]\d)$/.exec(when);
      if (!text || (!rel && !abs)) return 'Не понял, когда напомнить.';
      const at = new Date();
      if (rel) at.setMinutes(at.getMinutes() + +rel[1]);
      else { at.setHours(+abs[1], +abs[2], 0, 0); if (at <= new Date()) at.setDate(at.getDate() + 1); }
      setTimeout(() => window.dispatchEvent(new CustomEvent('morph-remind', { detail: text })), at - Date.now());
      return `Напомню в ${at.toLocaleTimeString('ru-RU', { hour: '2-digit', minute: '2-digit' })}: «${text}» (пока страница открыта)`;
    }
    if (name === 'search') {
      if (!this.cfg.webSearch) return 'Поиск в интернете выключен в настройках.';
      return (await this.searchWeb(arg)) || 'Ничего не нашёл.';
    }
    return `Неизвестный инструмент: ${name}`;
  }
};
window.addEventListener('morph-remind', e => alert('⏰ ' + e.detail));
window.MorphSystem.initFromCache();
