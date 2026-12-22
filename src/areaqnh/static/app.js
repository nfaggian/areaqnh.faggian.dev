// Area QNH solver page. Theme toggle and Rule 110 strip follow faggian.dev/blog (blog.js).
(() => {
  const $ = (s) => document.querySelector(s);
  const root = document.documentElement;
  const mq = matchMedia('(prefers-color-scheme: light)');
  const css = (n) => getComputedStyle(root).getPropertyValue(n).trim();
  const esc = (s) => String(s).replace(/[&<>"']/g, (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]));

  // ---- chrome: Rule 110 dots (as on the blog), theme toggle -------------
  const dots = (cv, Q, alpha, seed) => {
    const cx = cv && cv.getContext('2d'); if (!cx) return;
    const r = cv.getBoundingClientRect(), d = Math.min(devicePixelRatio || 1, 2); if (!r.width || !r.height) return;
    cv.width = r.width * d; cv.height = r.height * d;
    const w = Math.ceil(r.width / Q), h = Math.ceil(r.height / Q);
    let row = new Uint8Array(w);
    if (seed) { let s = seed; for (let i = 0; i < w; i++) { s = (s * 1103515245 + 12345) >>> 0; row[i] = (s >>> 16) & 1; } } else row[w - 1] = 1;
    cx.fillStyle = `rgba(${css('--cell')},${alpha})`;
    for (let y = 0; y < h; y++) {
      for (let i = 0; i < w; i++) if (row[i]) { cx.beginPath(); cx.arc((i * Q + Q / 2) * d, (y * Q + Q / 2) * d, Q * .2 * d + .5 * d, 0, 6.283); cx.fill(); }
      const nx = new Uint8Array(w);
      for (let i = 0; i < w; i++) { const v = (row[(i - 1 + w) % w] << 2) | (row[i] << 1) | row[(i + 1) % w]; nx[i] = (110 >> v) & 1; }
      row = nx;
    }
  };
  const drawChrome = () => { dots($('#strip'), 4, .7, 0); dots($('#field'), 9, .38, 1013); };
  const current = () => root.dataset.theme || (mq.matches ? 'light' : 'dark');
  const meta = document.querySelector('meta[name=theme-color]');
  const tb = $('#theme');
  const sync = () => { tb.setAttribute('aria-pressed', String(current() === 'dark')); if (meta) meta.content = current() === 'dark' ? '#0b0d0e' : '#f7f8f7'; };
  tb.addEventListener('click', () => {
    const t = current() === 'dark' ? 'light' : 'dark'; root.dataset.theme = t;
    try { localStorage.setItem('theme', t); } catch (e) {}
    drawChrome(); sync(); setTiles(); redraw();
  });
  mq.addEventListener('change', () => { if (!root.dataset.theme) { drawChrome(); sync(); setTiles(); redraw(); } });
  addEventListener('resize', drawChrome);
  $('#y').textContent = new Date().getFullYear();
  drawChrome(); sync();

  // ---- map --------------------------------------------------------------
  const map = L.map('map', { zoomSnap: 0.25, attributionControl: true }).setView([-35, 146], 6);
  let tiles = null;
  function setTiles() {
    const style = current() === 'dark' ? 'dark_nolabels' : 'light_nolabels';
    if (tiles) map.removeLayer(tiles);
    tiles = L.tileLayer(`https://{s}.basemaps.cartocdn.com/${style}/{z}/{x}/{y}{r}.png`, {
      subdomains: 'abcd', maxZoom: 12,
      attribution: '© <a href="https://www.openstreetmap.org/copyright">OpenStreetMap</a> contributors © <a href="https://carto.com/attributions">CARTO</a>',
    }).addTo(map);
    tiles.bringToBack();
  }
  setTiles();
  const layers = { bands: L.layerGroup().addTo(map), labels: L.layerGroup().addTo(map), isobars: L.layerGroup().addTo(map), areas: L.layerGroup().addTo(map), obs: L.layerGroup().addTo(map) };

  // ---- state ------------------------------------------------------------
  let source = 'front';
  let data = null;
  let slot = 0; // hour index within the window
  let fitted = '';
  const files = {};

  const status = (msg, err = false) => { const el = $('#status'); el.textContent = msg; el.classList.toggle('err', err); };

  const readFile = (input, asB64) => new Promise((resolve, reject) => {
    const f = input.files && input.files[0]; if (!f) return resolve(null);
    const r = new FileReader();
    r.onload = () => resolve(asB64 ? String(r.result).split(',')[1] : r.result);
    r.onerror = () => reject(r.error);
    asB64 ? r.readAsDataURL(f) : r.readAsText(f);
  });

  async function solve(opts = {}) {
    const body = { margin: Number($('#margin').value), amendment: $('#amd').checked };
    const win = $('#window').value; if (win && !opts.newSource) body.window = win;
    if (source === 'upload') {
      Object.assign(body, files);
      if (!body.field_npz_b64 || !body.areas_geojson) { status('Add a field (.npz) and areas (.geojson), then press Solve.'); return; }
    } else if (source === 'live') {
      body.source = 'live';
      if (files.areas_geojson) body.areas_geojson = files.areas_geojson;
      if (opts.refreshObs) body.refresh_obs = true;
    } else body.scenario = source;
    status(source === 'live' ? 'Fetching the forecast and solving…' : 'Solving…');
    try {
      const res = await fetch('/api/solve', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(body) });
      const json = await res.json();
      if (!res.ok) { status(json.error || 'Something went wrong.', true); return; }
      data = json; slot = 0;
      renderWindows(); renderSlots(); redraw(); renderResults();
      const fails = json.conflicts.length;
      status((json.obs_note ? json.obs_note + ' ' : '') + (fails ? `${fails} issue${fails > 1 ? 's' : ''}; see below the map.` : `Solved ${json.window.slice(11, 16)} UTC window.`), fails > 0);
    } catch (e) { status('Could not reach the solver: ' + e.message, true); }
  }

  // ---- controls ---------------------------------------------------------
  const notes = {
    calm: 'Synthetic areas S1–S4 and a made-up pressure field. Not real PCA areas or weather.',
    front: 'Synthetic areas S1–S4 and a made-up pressure field. Not real PCA areas or weather.',
    'deepening-low': 'Synthetic areas S1–S4 and a made-up pressure field. Not real PCA areas or weather.',
    upload: 'Your own forecast field and areas, solved on this machine.',
    live: 'Forecast: ECMWF IFS 0.25° open data (CC BY 4.0), 3-hourly steps interpolated to hourly. Observations: BoM anonymous FTP, kept on this machine for personal, non-commercial use. Areas are synthetic unless you add your own.',
  };
  document.querySelectorAll('#sources button').forEach((b) => b.addEventListener('click', () => {
    source = b.dataset.src;
    document.querySelectorAll('#sources button').forEach((x) => x.setAttribute('aria-pressed', String(x === b)));
    $('#src-note').textContent = notes[source];
    $('#uploads').hidden = !(source === 'upload' || source === 'live');
    document.querySelectorAll('[data-for=upload]').forEach((el) => { el.hidden = source !== 'upload'; });
    $('#live-actions').hidden = source !== 'live';
    $('#run-upload').hidden = source !== 'upload';
    fitted = '';
    if (source !== 'upload') solve({ newSource: true, refreshObs: source === 'live' });
  }));
  $('#f-field').addEventListener('change', async (e) => { files.field_npz_b64 = await readFile(e.target, true); });
  $('#f-areas').addEventListener('change', async (e) => { files.areas_geojson = await readFile(e.target, false); fitted = ''; if (source === 'live') solve(); });
  $('#f-obs').addEventListener('change', async (e) => { files.obs_csv = await readFile(e.target, false); });
  $('#f-gaz').addEventListener('change', async (e) => { files.gazetteer_csv = await readFile(e.target, false); });
  $('#run-upload').addEventListener('click', () => { fitted = ''; solve({ newSource: true }); });
  $('#refresh-obs').addEventListener('click', () => solve({ refreshObs: true }));
  $('#window').addEventListener('change', () => solve());
  $('#margin').addEventListener('input', () => { $('#margin-out').textContent = `${$('#margin').value} hPa`; });
  $('#margin').addEventListener('change', () => solve());
  $('#amd').addEventListener('change', () => solve());
  $('#copy').addEventListener('click', async () => {
    try { await navigator.clipboard.writeText($('#messages').textContent); $('#copy').textContent = 'Copied'; setTimeout(() => { $('#copy').textContent = 'Copy'; }, 1500); } catch (e) {}
  });

  function renderWindows() {
    const sel = $('#window'); sel.innerHTML = '';
    for (const w of data.windows) {
      const s = new Date(w), e = new Date(s.getTime() + 3 * 3600e3);
      const hh = (d) => String(d.getUTCHours()).padStart(2, '0');
      const o = document.createElement('option');
      o.value = w; o.textContent = `${w.slice(0, 10)}  ${hh(s)}/${hh(e) === '00' ? '24' : hh(e)} UTC`;
      if (w === data.window) o.selected = true;
      sel.append(o);
    }
  }

  function renderSlots() {
    const box = $('#slots'); box.innerHTML = '';
    const start = new Date(data.window);
    for (let i = 0; i < 3; i++) {
      const a = new Date(start.getTime() + i * 3600e3), b = new Date(a.getTime() + 3600e3);
      const hh = (d) => String(d.getUTCHours()).padStart(2, '0');
      const btn = document.createElement('button');
      btn.type = 'button'; btn.textContent = `${hh(a)}–${hh(b) === '00' ? '24' : hh(b)}Z`;
      btn.setAttribute('aria-pressed', String(i === slot));
      btn.addEventListener('click', () => { slot = i; renderSlots(); redraw(); });
      box.append(btn);
    }
  }

  // ---- drawing ----------------------------------------------------------
  // Sequential, one hue (the site accent): lighter fill = lower QNH.
  const fillFor = (v, lo, hi) => {
    const t = hi > lo ? (v - lo) / (hi - lo) : 0.5;
    return { color: `rgb(${css('--cell')})`, alpha: 0.1 + 0.5 * t };
  };
  const slotRange = () => {
    const s = new Date(data.window).getTime() + slot * 3600e3;
    return [s, s + 3600e3];
  };

  function redraw() {
    if (!data) return;
    Object.values(layers).forEach((l) => l.clearLayers());
    const [s0, s1] = slotRange();
    const feats = data.solution.features.filter((f) => new Date(f.properties.start).getTime() <= s0 && new Date(f.properties.end).getTime() >= s1);
    const vals = data.solution.features.map((f) => f.properties.value);
    const lo = Math.min(...vals), hi = Math.max(...vals);
    const bg = css('--bg'), text = css('--text'), muted = css('--muted');

    // isobars (forecast, window mean), behind the bands' outlines
    L.geoJSON(data.isobars, {
      style: { color: muted, weight: 1, opacity: 0.55, dashArray: '3 4', interactive: false },
    }).addTo(layers.isobars);

    for (const f of feats) {
      const p = f.properties, { color, alpha } = fillFor(p.value, lo, hi);
      const layer = L.geoJSON(f, { style: { color: bg, weight: 2, fillColor: color, fillOpacity: alpha } });
      layer.bindTooltip(`<b>Area ${esc(p.area_id)} · ${esc(p.period)}</b><br>${p.value} hPa · worst error ${p.max_error_hpa} hPa<br>Every point accepts ${p.accepts[0]}–${p.accepts[1]}`, { sticky: true });
      layer.on('mouseover', (e) => e.target.setStyle({ weight: 3, color: text }));
      layer.on('mouseout', (e) => e.target.setStyle({ weight: 2, color: bg }));
      layer.addTo(layers.bands);
      if (p.label_at) {
        L.marker([p.label_at[1], p.label_at[0]], { interactive: false, icon: L.divIcon({ className: 'band-label', html: String(p.value), iconSize: null }) }).addTo(layers.labels);
      }
    }
    L.geoJSON(data.areas, {
      style: { color: text, weight: 1.25, opacity: 0.7, fill: false, interactive: false },
      onEachFeature: (f, layer) => {
        const c = layer.getBounds().getNorthWest();
        L.marker(c, { interactive: false, icon: L.divIcon({ className: 'area-label', html: 'AREA ' + esc(f.properties.id), iconSize: null, iconAnchor: [-6, -6] }) }).addTo(layers.labels);
      },
    }).addTo(layers.areas);

    // observations in this hour: ring = within tolerance, cross = miss
    const good = css('--accent'), bad = css('--bad');
    for (const o of data.observations) {
      const t = new Date(o.time).getTime();
      const inSlot = t >= s0 && (t < s1 || (slot === 2 && t <= s1));
      if (!inSlot) continue;
      const html = o.hit
        ? `<svg width="14" height="14" viewBox="0 0 14 14"><circle cx="7" cy="7" r="5" fill="${good}" stroke="${bg}" stroke-width="2"/></svg>`
        : `<svg width="16" height="16" viewBox="0 0 16 16"><path d="M3 3l10 10M13 3L3 13" stroke="${bg}" stroke-width="5" stroke-linecap="round"/><path d="M3 3l10 10M13 3L3 13" stroke="${bad}" stroke-width="2.5" stroke-linecap="round"/></svg>`;
      L.marker([o.lat, o.lon], { icon: L.divIcon({ className: '', html, iconSize: [16, 16], iconAnchor: [8, 8] }), keyboard: false })
        .bindTooltip(`<b>${esc(o.station || 'Station')}</b><br>${o.time.slice(11, 16)}Z · observed ${o.qnh} hPa<br>${o.hit ? 'Within tolerance' : '<span class="tag-miss">✕ Outside tolerance</span>'}`)
        .addTo(layers.obs);
    }

    const key = JSON.stringify(data.bbox) + source;
    if (fitted !== key) { map.fitBounds([[data.bbox[1], data.bbox[0]], [data.bbox[3], data.bbox[2]]]); fitted = key; }
    renderLegend(lo, hi);
  }

  function renderLegend(lo, hi) {
    const cell = css('--cell'), bg = css('--bg'), good = css('--accent'), bad = css('--bad');
    $('#legend').innerHTML = `
      <div class="ramp"><span>${lo}</span><i style="background:linear-gradient(90deg,rgba(${cell},.1),rgba(${cell},.6))"></i><span>${hi} hPa</span></div>
      <div class="keys">
        <span><svg width="22" height="8"><path d="M1 4h20" stroke="${css('--muted')}" stroke-dasharray="3 4"/></svg>Forecast isobar, 2 hPa</span>
        ${data.observations.length ? `<span><svg width="12" height="12"><circle cx="6" cy="6" r="4.5" fill="${good}" stroke="${bg}" stroke-width="1.5"/></svg>Obs within ±${data.tolerance_hpa}</span>
        <span><svg width="12" height="12"><path d="M2 2l8 8M10 2L2 10" stroke="${bad}" stroke-width="2.2" stroke-linecap="round"/></svg>Obs outside</span>` : ''}
      </div>`;
  }

  function renderResults() {
    $('#messages').textContent = data.messages;
    const flags = [];
    for (const c of data.conflicts) flags.push(`<p class="flag bad">${esc(c)}</p>`);
    for (const n of data.notes) flags.push(`<p class="flag">${esc(n)}</p>`);
    for (const a of data.attribution || []) flags.push(`<p class="hint">${esc(a)}</p>`);
    $('#flags').innerHTML = flags.join('');

    $('#pieces tbody').innerHTML = data.pieces.map((p) => `<tr><td>${esc(p.area_id)}</td><td class="num">${esc(p.period)}</td><td class="num">${p.values.join(', ') || '—'}</td><td class="num">${p.max_error_hpa.toFixed(2)} hPa</td></tr>`).join('');

    const v = data.verification;
    const note = $('#verify-note');
    if (!v || !v.overall || !v.overall.n) {
      $('#bigs').innerHTML = '';
      $('#byarea tbody').innerHTML = '';
      $('#misses').innerHTML = '';
      note.textContent = source === 'live'
        ? 'No BoM observations for this window on this machine yet. Use “Fetch latest BoM obs” during the window to collect them.'
        : 'No observations for this window.';
      return;
    }
    note.textContent = data.synthetic
      ? 'Synthetic stations: the forecast plus a made-up forecast error, so misses show what forecast error does to the ±5 hPa budget.'
      : 'Issued values against observed QNH at stations below 1,000 ft.';
    const o = v.overall, tol = data.tolerance_hpa;
    const pct = (x) => `${(x * 100).toFixed(1)}%`;
    $('#bigs').innerHTML = `
      <div class="big ${o.hit_rate === 1 ? 'acc' : 'bad'}"><small>Within ±5 hPa</small><b>${pct(o.hit_rate)}</b></div>
      <div class="big"><small>Observations</small><b>${o.n}</b></div>
      <div class="big"><small>Bias</small><b>${o.bias_hpa > 0 ? '+' : ''}${o.bias_hpa}</b></div>
      <div class="big"><small>MAE</small><b>${o.mae_hpa}</b></div>
      <div class="big ${Math.abs(o.worst_hpa) > 5 ? 'bad' : ''}"><small>Worst</small><b>${o.worst_hpa > 0 ? '+' : ''}${o.worst_hpa}</b></div>`;
    $('#byarea tbody').innerHTML = Object.entries(v.by_area).map(([a, s]) => `<tr><td>${esc(a)}</td><td class="num">${s.n}</td><td class="num">${pct(s.hit_rate)}</td><td class="num">${s.bias_hpa}</td><td class="num">${s.mae_hpa}</td><td class="num">${s.worst_hpa}</td></tr>`).join('');
    $('#misses').innerHTML = v.misses.length
      ? `<div class="misses"><h3>Outside ±5 hPa</h3><div class="tablewrap"><table><thead><tr><th>Station</th><th>Time</th><th>Area</th><th>Issued</th><th>Observed</th><th>Error</th></tr></thead><tbody>${v.misses.map((m) => `<tr><td>${esc(m.station)}</td><td class="num">${esc(m.time.slice(11, 16))}Z</td><td>${esc(m.area)} ${esc(m.period)}</td><td class="num">${m.issued}</td><td class="num">${m.observed}</td><td class="num"><span class="tag-miss">✕ ${m.error_hpa}</span></td></tr>`).join('')}</tbody></table></div></div>`
      : '';
    void tol;
  }

  solve({ newSource: true });
})();
