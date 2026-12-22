// Area QNH page: full-screen map with floating panels and a timeline.
// Theme toggle and Rule 110 strip follow faggian.dev/blog (blog.js).
(() => {
  const $ = (s) => document.querySelector(s);
  const $$ = (s) => [...document.querySelectorAll(s)];
  const root = document.documentElement;
  const mq = matchMedia('(prefers-color-scheme: light)');
  const css = (n) => getComputedStyle(root).getPropertyValue(n).trim();
  const esc = (s) => String(s).replace(/[&<>"']/g, (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]));
  const hh = (d) => String(d.getUTCHours()).padStart(2, '0');
  const hh24 = (d) => (hh(d) === '00' ? '24' : hh(d));

  // ---- chrome ----------------------------------------------------------------
  const strip = () => {
    const cv = $('#strip'), cx = cv.getContext('2d'); if (!cx) return;
    const r = cv.getBoundingClientRect(), d = Math.min(devicePixelRatio || 1, 2), Q = 4;
    cv.width = r.width * d; cv.height = r.height * d;
    const w = Math.ceil(r.width / Q), h = Math.ceil(r.height / Q);
    let row = new Uint8Array(w); row[w - 1] = 1;
    cx.fillStyle = `rgba(${css('--cell')},.7)`;
    for (let y = 0; y < h; y++) {
      for (let i = 0; i < w; i++) if (row[i]) { cx.beginPath(); cx.arc((i * Q + Q / 2) * d, (y * Q + Q / 2) * d, Q * .2 * d + .5 * d, 0, 6.283); cx.fill(); }
      const nx = new Uint8Array(w);
      for (let i = 0; i < w; i++) { const v = (row[(i - 1 + w) % w] << 2) | (row[i] << 1) | row[(i + 1) % w]; nx[i] = (110 >> v) & 1; }
      row = nx;
    }
  };
  const current = () => root.dataset.theme || (mq.matches ? 'light' : 'dark');
  const meta = document.querySelector('meta[name=theme-color]');
  const sync = () => { $('#theme').setAttribute('aria-pressed', String(current() === 'dark')); if (meta) meta.content = current() === 'dark' ? '#0b0d0e' : '#f7f8f7'; };
  $('#theme').addEventListener('click', () => {
    const t = current() === 'dark' ? 'light' : 'dark'; root.dataset.theme = t;
    try { localStorage.setItem('theme', t); } catch (e) {}
    sync(); strip(); setTiles(); drawBase(); redraw();
  });
  mq.addEventListener('change', () => { if (!root.dataset.theme) { sync(); strip(); setTiles(); drawBase(); redraw(); } });
  addEventListener('resize', strip);
  sync(); strip();

  // panels
  $$('.collapse').forEach((b) => b.addEventListener('click', () => {
    const p = document.getElementById(b.dataset.target);
    const collapsed = p.classList.toggle('collapsed');
    b.setAttribute('aria-expanded', String(!collapsed));
    if (p.id === 'results') document.body.classList.toggle('results-collapsed', collapsed);
  }));
  $$('.tabs button').forEach((b) => b.addEventListener('click', () => {
    $$('.tabs button').forEach((x) => x.setAttribute('aria-selected', String(x === b)));
    $$('.tab').forEach((t) => { t.hidden = t.id !== 'tab-' + b.dataset.tab; });
  }));

  // ---- map --------------------------------------------------------------------
  const map = L.map('map', { zoomSnap: 0.25, zoomControl: false, worldCopyJump: false, minZoom: 3, preferCanvas: false })
    .setView([-27, 134], 4.5);
  L.control.zoom({ position: 'topright' }).addTo(map);
  const canvas = L.canvas({ padding: 0.3 });
  map.createPane('base'); map.getPane('base').style.zIndex = 250;
  map.createPane('baselines'); map.getPane('baselines').style.zIndex = 420; map.getPane('baselines').style.pointerEvents = 'none';
  map.createPane('error'); map.getPane('error').style.zIndex = 380; map.getPane('error').style.pointerEvents = 'none';
  map.attributionControl.addAttribution('Coastline and borders: <a href="https://www.naturalearthdata.com">Natural Earth</a>');
  const layers = {
    bands: L.layerGroup(), labels: L.layerGroup(), isobars: L.layerGroup(),
    zones: L.layerGroup(), obs: L.layerGroup(), points: L.layerGroup(), error: L.layerGroup(),
    land: L.layerGroup(), borders: L.layerGroup(), states: L.layerGroup(), tiles: null,
  };
  const shown = { error: false, bands: true, isobars: true, zones: true, obs: true, points: false, land: true, borders: true, states: true, tiles: true };
  const applyLayers = () => {
    for (const [k, l] of Object.entries(layers)) {
      if (!l) continue;
      const on = k === 'labels' ? shown.bands : shown[k];
      if (on && !map.hasLayer(l)) l.addTo(map); else if (!on && map.hasLayer(l)) map.removeLayer(l);
    }
    if (layers.tiles && map.hasLayer(layers.tiles)) layers.tiles.bringToBack();
  };
  function setTiles() {
    const style = current() === 'dark' ? 'dark_nolabels' : 'light_nolabels';
    if (layers.tiles && map.hasLayer(layers.tiles)) map.removeLayer(layers.tiles);
    layers.tiles = L.tileLayer(`https://{s}.basemaps.cartocdn.com/${style}/{z}/{x}/{y}{r}.png`, {
      subdomains: 'abcd', maxZoom: 12,
      attribution: '© <a href="https://www.openstreetmap.org/copyright">OpenStreetMap</a> © <a href="https://carto.com/attributions">CARTO</a>',
    });
    applyLayers();
  }
  $$('#layers input, #baselayers input').forEach((cb) => cb.addEventListener('change', () => { shown[cb.dataset.layer] = cb.checked; applyLayers(); if (cb.dataset.layer === 'error' && data) redraw(); }));
  setTiles();

  // Bundled base map (Natural Earth), drawn locally so it shows without tiles.
  let basemap = null;
  function drawBase() {
    if (!basemap) return;
    ['land', 'borders', 'states'].forEach((k) => layers[k].clearLayers());
    L.geoJSON(basemap.countries, {
      pane: 'base', interactive: false,
      style: (f) => ({ stroke: false, fill: true, fillColor: f.properties.iso === 'AUS' ? css('--raise') : css('--surface'), fillOpacity: 1 }),
    }).addTo(layers.land);
    L.geoJSON(basemap.countries, {
      pane: 'baselines', interactive: false,
      style: { color: css('--muted'), weight: 1, opacity: 0.9, fill: false },
    }).addTo(layers.borders);
    L.geoJSON(basemap.states, {
      pane: 'baselines', interactive: false,
      style: { color: css('--faint'), weight: 0.8, opacity: 0.8, dashArray: '4 3', fill: false },
    }).addTo(layers.states);
    applyLayers();
  }
  fetch('/basemap.json').then((r) => r.json()).then((j) => { basemap = j; drawBase(); }).catch(() => {});

  // ---- state ------------------------------------------------------------------
  let source = 'live';
  let data = null;
  let hour = 0; // 0..2 within the window
  let fitted = false;
  let playing = null;
  const files = {};
  const zoneLayers = {};

  const status = (msg, err = false) => { const el = $('#status'); el.textContent = msg; el.classList.toggle('err', err); };
  const notes = {
    live: 'ECMWF IFS 0.25° open-data forecast for Australia (CC BY 4.0), 3-hourly steps filled in hourly. Stations: BoM station QNH via anonymous FTP, kept on this machine for personal, non-commercial use.',
    front: 'Example: a made-up pressure field with a cold front, a high and a heat low.',
    'deepening-low': 'Example: a made-up east coast low deepening fast, so Area 24 splits in time.',
    calm: 'Example: a made-up slack pressure pattern.',
    upload: 'Your own forecast field and areas, solved on this machine.',
  };

  const readFile = (input, asB64) => new Promise((resolve, reject) => {
    const f = input.files && input.files[0]; if (!f) return resolve(null);
    const r = new FileReader();
    r.onload = () => resolve(asB64 ? String(r.result).split(',')[1] : r.result);
    r.onerror = () => reject(r.error);
    asB64 ? r.readAsDataURL(f) : r.readAsText(f);
  });

  async function solve(opts = {}) {
    const body = { margin: Number($('#margin').value), amendment: $('#amd').checked };
    if (opts.window) body.window = opts.window;
    else if (data && !opts.newSource) body.window = data.window;
    if (source === 'upload') {
      Object.assign(body, files);
      if (!body.field_npz_b64) { status('Add a forecast field (.npz), then press Solve.'); return; }
    } else if (source === 'live') {
      body.source = 'live';
      if (files.areas_geojson) body.areas_geojson = files.areas_geojson;
      if (opts.refreshObs) body.refresh_obs = true;
    } else body.scenario = source;
    if (!opts.keepStatus) status(source === 'live' ? 'Fetching the ECMWF forecast and solving…' : 'Solving…');
    document.body.classList.add('busy');
    try {
      const res = await fetch('/api/solve', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(body) });
      const json = await res.json();
      if (!res.ok) {
        status(json.error || 'Something went wrong.', true);
        return;
      }
      data = json;
      if (opts.hour != null) hour = opts.hour; else if (opts.newSource) hour = 0;
      renderAll();
      const fails = json.conflicts.length;
      if (!opts.keepStatus) {
        status((json.obs_note ? json.obs_note + ' ' : '') + (fails ? `${fails} issue${fails > 1 ? 's' : ''}: see the Message tab.` : `Solved the ${json.window.slice(11, 13)}Z window.`), fails > 0);
      }
    } catch (e) { status('Could not reach the solver: ' + e.message, true); }
    finally { document.body.classList.remove('busy'); }
  }

  function pick(src, run = true) {
    source = src;
    $$('#sources button').forEach((x) => x.setAttribute('aria-pressed', String(x.dataset.src === src)));
    $('#src-note').textContent = notes[src];
    $('#uploads').hidden = !(src === 'upload' || src === 'live');
    $$('[data-for=upload]').forEach((el) => { el.hidden = src !== 'upload'; });
    $('#live-actions').hidden = src !== 'live';
    $('#run-upload').hidden = src !== 'upload';
    if (run && src !== 'upload') solve({ newSource: true, refreshObs: src === 'live' });
  }
  $$('#sources button').forEach((b) => b.addEventListener('click', () => { stop(); pick(b.dataset.src); }));
  $('#f-field').addEventListener('change', async (e) => { files.field_npz_b64 = await readFile(e.target, true); });
  $('#f-areas').addEventListener('change', async (e) => { files.areas_geojson = await readFile(e.target, false); fitted = false; if (source === 'live') solve(); });
  $('#f-obs').addEventListener('change', async (e) => { files.obs_csv = await readFile(e.target, false); });
  $('#f-gaz').addEventListener('change', async (e) => { files.gazetteer_csv = await readFile(e.target, false); });
  $('#run-upload').addEventListener('click', () => { fitted = false; solve({ newSource: true }); });
  $('#refresh-obs').addEventListener('click', () => solve({ refreshObs: true }));
  $('#margin').addEventListener('input', () => { $('#margin-out').textContent = `${$('#margin').value} hPa`; });
  $('#margin').addEventListener('change', () => solve());
  $('#amd').addEventListener('change', () => solve());
  $('#copy').addEventListener('click', async () => {
    try { await navigator.clipboard.writeText($('#messages').textContent); $('#copy').textContent = 'Copied'; setTimeout(() => { $('#copy').textContent = 'Copy'; }, 1500); } catch (e) {}
  });

  // ---- timeline ---------------------------------------------------------------
  function renderTimeline() {
    const track = $('#track'); track.innerHTML = '';
    for (const w of data.windows) {
      const s = new Date(w), e = new Date(s.getTime() + 3 * 3600e3);
      const on = w === data.window;
      const box = document.createElement('div');
      box.className = 'win' + (on ? ' on' : '');
      const day = s.toLocaleDateString('en-AU', { weekday: 'short', day: 'numeric', month: 'short', timeZone: 'UTC' });
      box.innerHTML = `<span class="lbl">${esc(day)} · ${hh(s)}/${hh24(e)}Z</span><div class="hours"></div>`;
      for (let i = 0; i < 3; i++) {
        const a = new Date(s.getTime() + i * 3600e3);
        const b = document.createElement('button');
        b.type = 'button'; b.textContent = `${hh(a)}Z`;
        b.setAttribute('aria-pressed', String(on && i === hour));
        b.setAttribute('aria-label', `${day} ${hh(a)}:00 UTC`);
        b.addEventListener('click', () => {
          stop();
          if (on) { hour = i; renderTimeline(); redraw(); } else solve({ window: w, hour: i });
        });
        box.querySelector('.hours').append(b);
      }
      track.append(box);
    }
    const s = new Date(data.window), e = new Date(s.getTime() + 3 * 3600e3);
    $('#title-window').textContent = `${hh(s)}/${hh24(e)}Z · ${s.toISOString().slice(0, 10)}`;
  }
  const stop = () => { if (playing) { clearInterval(playing); playing = null; $('#play').setAttribute('aria-pressed', 'false'); } };
  $('#play').addEventListener('click', () => {
    if (playing) { stop(); return; }
    $('#play').setAttribute('aria-pressed', 'true');
    playing = setInterval(() => {
      if (!data) return;
      if (hour < 2) { hour += 1; renderTimeline(); redraw(); return; }
      const i = data.windows.indexOf(data.window);
      if (i >= 0 && i < data.windows.length - 1) solve({ window: data.windows[i + 1], hour: 0 });
      else stop();
    }, 1600);
  });

  // ---- drawing ----------------------------------------------------------------
  const slotRange = () => { const s = new Date(data.window).getTime() + hour * 3600e3; return [s, s + 3600e3]; };
  const featsNow = () => {
    const [s0, s1] = slotRange();
    return data.solution.features.filter((f) => new Date(f.properties.start).getTime() <= s0 && new Date(f.properties.end).getTime() >= s1);
  };

  function zonePopup(zid) {
    const rows = data.pieces.filter((p) => p.area_id === zid);
    return `<b>Area ${esc(zid)}</b>` + rows.map((p) => `<div class="mono">${esc(p.period)}: ${p.values.join(', ') || '—'} hPa · worst ${p.max_error_hpa.toFixed(1)}</div>`).join('');
  }

  const DATA_LAYERS = ['bands', 'labels', 'isobars', 'zones', 'obs', 'points', 'error'];

  // ---- forecast error: issued Area QNH minus forecast QNH --------------------
  // Diverging blue <-> red with a neutral grey midpoint (validated palette).
  const hex = (h) => [1, 3, 5].map((i) => parseInt(h.slice(i, i + 2), 16));
  const ERR_MAX = 5;
  const errColors = () => current() === 'dark'
    ? { neg: hex('#338ced'), mid: hex('#383838'), pos: hex('#eb6263') }
    : { neg: hex('#257de0'), mid: hex('#efefef'), pos: hex('#ec4647') };
  const errRgb = (e, c) => {
    const t = Math.min(Math.abs(e) / ERR_MAX, 1), pole = e < 0 ? c.neg : c.pos;
    return c.mid.map((m, i) => Math.round(m + (pole[i] - m) * t));
  };
  const merc = (lat) => Math.log(Math.tan(Math.PI / 4 + (lat * Math.PI) / 360));
  const imerc = (y) => (360 / Math.PI) * Math.atan(Math.exp(y)) - 90;
  const errDecoded = {};
  function errValues(h) {
    const g = data.error_grid; if (!g || !g.hours[h]) return null;
    const key = data.window + h;
    if (!errDecoded[key]) {
      const bin = atob(g.hours[h]), a = new Int8Array(bin.length);
      for (let i = 0; i < bin.length; i++) a[i] = (bin.charCodeAt(i) << 24) >> 24;
      errDecoded[key] = a;
    }
    return errDecoded[key];
  }
  function errAt(latlng) {
    const g = data && data.error_grid, a = g && errValues(hour);
    if (!a) return null;
    const dx = (g.lon[1] - g.lon[0]) / (g.nx - 1), dy = (g.lat[1] - g.lat[0]) / (g.ny - 1);
    const i = Math.round((latlng.lng - g.lon[0]) / dx), j = Math.round((latlng.lat - g.lat[0]) / dy);
    if (i < 0 || j < 0 || i >= g.nx || j >= g.ny) return null;
    const v = a[j * g.nx + i];
    return v === -128 ? null : v === -127 ? 'high' : v / g.scale;
  }
  function drawError() {
    const g = data.error_grid, a = errValues(hour);
    if (!a) return;
    const dx = (g.lon[1] - g.lon[0]) / (g.nx - 1), dy = (g.lat[1] - g.lat[0]) / (g.ny - 1);
    const south = Math.min(g.lat[0], g.lat[1]) - Math.abs(dy) / 2, north = Math.max(g.lat[0], g.lat[1]) + Math.abs(dy) / 2;
    const west = Math.min(g.lon[0], g.lon[1]) - Math.abs(dx) / 2, east = Math.max(g.lon[0], g.lon[1]) + Math.abs(dx) / 2;
    // Rows are laid out in Mercator so the picture lines up with the map.
    // Ground above 1,000 ft (outside the rule) gets a thin diagonal hatch.
    const S = 4, W = g.nx * S, H = g.ny * S, yN = merc(north), yS = merc(south), c = errColors();
    const hatch = hex(current() === 'dark' ? '#8a8a8a' : '#9a9a9a');
    const cv = document.createElement('canvas'); cv.width = W; cv.height = H;
    const ctx = cv.getContext('2d'), img = ctx.createImageData(W, H);
    for (let r = 0; r < H; r++) {
      const lat = imerc(yN + ((r + 0.5) / H) * (yS - yN));
      const j = Math.round((lat - g.lat[0]) / dy);
      if (j < 0 || j >= g.ny) continue;
      for (let x = 0; x < W; x++) {
        const v = a[j * g.nx + Math.floor(x / S)]; if (v === -128) continue;
        const o = (r * W + x) * 4;
        if (v === -127) {
          if ((x + r) % 7 !== 0) continue;
          img.data[o] = hatch[0]; img.data[o + 1] = hatch[1]; img.data[o + 2] = hatch[2]; img.data[o + 3] = 200;
          continue;
        }
        const [R, G, B] = errRgb(v / g.scale, c);
        img.data[o] = R; img.data[o + 1] = G; img.data[o + 2] = B; img.data[o + 3] = 225;
      }
    }
    ctx.putImageData(img, 0, 0);
    L.imageOverlay(cv.toDataURL(), [[south, west], [north, east]], { pane: 'error', className: 'err-img', interactive: false }).addTo(layers.error);
  }
  const errTip = L.tooltip({ direction: 'top', offset: [0, -8], className: 'err-tip' });
  map.on('mousemove', (e) => {
    const v = shown.error && data ? errAt(e.latlng) : null;
    if (v == null) { if (map.hasLayer(errTip)) map.removeLayer(errTip); return; }
    errTip.setLatLng(e.latlng).setContent(v === 'high' ? 'Ground above 1,000 ft: not scored'
      : `Issued − forecast <b>${v > 0 ? '+' : ''}${v.toFixed(1)} hPa</b>`);
    if (!map.hasLayer(errTip)) errTip.addTo(map);
  });
  map.on('mouseout', () => { if (map.hasLayer(errTip)) map.removeLayer(errTip); });

  function redraw() {
    if (!data) return;
    DATA_LAYERS.forEach((k) => layers[k].clearLayers());
    for (const k in zoneLayers) delete zoneLayers[k];
    const vals = data.solution.features.map((f) => f.properties.value);
    const lo = Math.min(...vals), hi = Math.max(...vals);
    const bg = css('--bg'), text = css('--text'), muted = css('--muted'), cell = css('--cell');

    if (data.error_grid) drawError();

    // isobars for this hour (falls back to the window mean)
    const iso = (data.isobars_hourly && data.isobars_hourly[hour]) || data.isobars;
    L.geoJSON(iso, {
      style: { color: muted, weight: 1, opacity: 0.6, dashArray: '3 4', interactive: false },
      onEachFeature: (f, layer) => {
        const ll = layer.getLatLngs(); const line = Array.isArray(ll[0]) ? ll[0] : ll;
        if (line.length > 20 && f.properties.level % 4 === 0) {
          const mid = line[Math.floor(line.length / 2)];
          L.marker(mid, { interactive: false, icon: L.divIcon({ className: 'pt-label', html: String(f.properties.level), iconSize: null }) }).addTo(layers.isobars);
        }
      },
    }).addTo(layers.isobars);

    for (const f of featsNow()) {
      const p = f.properties, t = hi > lo ? (p.value - lo) / (hi - lo) : 0.5;
      const layer = L.geoJSON(f, { style: { color: bg, weight: 1.5, fillColor: `rgb(${cell})`, fillOpacity: 0.08 + 0.52 * t } });
      layer.bindTooltip(`<b>Area ${esc(p.area_id)} · ${esc(p.period)}</b><br>${p.value} hPa · worst error ${p.max_error_hpa} hPa<br>Every point accepts ${p.accepts[0]}–${p.accepts[1]}`, { sticky: true });
      layer.on('mouseover', (e) => e.target.setStyle({ weight: 2.5, color: text }));
      layer.on('mouseout', (e) => e.target.setStyle({ weight: 1.5, color: bg }));
      layer.on('click', (e) => L.popup().setLatLng(e.latlng).setContent(zonePopup(p.area_id)).openOn(map));
      layer.addTo(layers.bands);
      if (p.label_at) L.marker([p.label_at[1], p.label_at[0]], { interactive: false, icon: L.divIcon({ className: 'band-label', html: String(p.value), iconSize: null }) }).addTo(layers.labels);
    }

    L.geoJSON(data.areas, {
      style: { color: text, weight: 1.1, opacity: 0.55, fill: false, interactive: false },
      onEachFeature: (f, layer) => {
        zoneLayers[f.properties.id] = layer;
        const c = layer.getBounds().getCenter();
        L.marker(c, { interactive: false, icon: L.divIcon({ className: 'zone-label', html: esc(f.properties.id), iconSize: null, iconAnchor: [8, -10] }) }).addTo(layers.zones);
      },
    }).addTo(layers.zones);

    for (const [name, lon, lat, kind] of data.points || []) {
      L.circleMarker([lat, lon], { renderer: canvas, radius: kind === 'aerodrome' ? 2 : 2.5, weight: 0, fillColor: kind === 'aerodrome' ? muted : css('--warn'), fillOpacity: 0.8 })
        .bindTooltip(`<b>${esc(name)}</b> · ${esc(kind)}`).addTo(layers.points);
    }

    const good = css('--accent'), bad = css('--bad');
    const [s0, s1] = slotRange();
    for (const o of data.observations) {
      const t = new Date(o.time).getTime();
      if (!(t >= s0 && (t < s1 || (hour === 2 && t <= s1)))) continue;
      const html = o.hit
        ? `<svg width="14" height="14" viewBox="0 0 14 14"><circle cx="7" cy="7" r="5" fill="${good}" stroke="${bg}" stroke-width="2"/></svg>`
        : `<svg width="16" height="16" viewBox="0 0 16 16"><path d="M3 3l10 10M13 3L3 13" stroke="${bg}" stroke-width="5" stroke-linecap="round"/><path d="M3 3l10 10M13 3L3 13" stroke="${bad}" stroke-width="2.5" stroke-linecap="round"/></svg>`;
      L.marker([o.lat, o.lon], { icon: L.divIcon({ className: '', html, iconSize: [16, 16], iconAnchor: [8, 8] }), keyboard: false })
        .bindTooltip(`<b>${esc(o.station || 'Station')}</b><br>${o.time.slice(11, 16)}Z · observed ${o.qnh} hPa<br>${o.hit ? 'Within tolerance' : '<span class="tag-miss">✕ Outside tolerance</span>'}`)
        .addTo(layers.obs);
    }
    applyLayers();
    if (!fitted) { map.fitBounds([[data.bbox[1], data.bbox[0]], [data.bbox[3], data.bbox[2]]], { paddingTopLeft: [330, 80], paddingBottomRight: [410, 90] }); fitted = true; }
    renderLegend(lo, hi);
  }

  function fitPanel() {
    const h = $('#legend').offsetHeight;
    $('#settings').style.bottom = (h ? Math.max(96, h + 32) : 96) + 'px';
  }

  function renderLegend(lo, hi) {
    const cell = css('--cell'), bg = css('--bg'), good = css('--accent'), bad = css('--bad');
    $('#legend').innerHTML = `
      <div class="ramp"><span>${lo}</span><i style="background:linear-gradient(90deg,rgba(${cell},.08),rgba(${cell},.6))"></i><span>${hi} hPa</span></div>
      <div class="keys">
        <span><svg width="22" height="8"><path d="M1 4h20" stroke="${css('--muted')}" stroke-dasharray="3 4"/></svg>Isobar, 2 hPa</span>
        ${data.observations.length ? `<span><svg width="12" height="12"><circle cx="6" cy="6" r="4.5" fill="${good}" stroke="${bg}" stroke-width="1.5"/></svg>Within ±5</span>
        <span><svg width="12" height="12"><path d="M2 2l8 8M10 2L2 10" stroke="${bad}" stroke-width="2.2" stroke-linecap="round"/></svg>Outside</span>` : ''}
      </div>${shown.error && data.error_grid ? errLegend() : ''}`;
    fitPanel();
  }

  function errLegend() {
    const c = errColors(), rgb = (e) => `rgb(${errRgb(e, c).join(',')})`;
    return `<div class="err-legend"><small class="k">Issued − forecast QNH, this hour</small>
      <div class="ramp"><span>−5</span><i style="background:linear-gradient(90deg,${rgb(-5)},${rgb(0)},${rgb(5)})"></i><span>+5 hPa</span></div>
      <small class="hint">Blue: issued below the forecast. Red: above. Hatched: ground above 1,000 ft, not scored. Worst this window: ${data.error_grid.max_abs_hpa.toFixed(1)} hPa.</small></div>`;
  }

  function renderResults() {
    $('#messages').textContent = data.messages;
    const flags = [];
    for (const c of data.conflicts) flags.push(`<p class="flag bad">${esc(c)}</p>`);
    for (const n of data.notes) flags.push(`<p class="flag">${esc(n)}</p>`);
    if (data.provenance) flags.push(`<p class="hint">${esc(data.provenance)}</p>`);
    for (const a of data.attribution || []) flags.push(`<p class="hint">${esc(a)}</p>`);
    $('#flags').innerHTML = flags.join('');

    const body = $('#pieces tbody');
    body.innerHTML = data.pieces.map((p, i) => `<tr data-i="${i}" tabindex="0"><td>${esc(p.area_id)}</td><td class="num">${esc(p.period)}</td><td class="num">${p.values.join(', ') || '—'}</td><td class="num">${p.max_error_hpa.toFixed(1)}</td></tr>`).join('');
    body.querySelectorAll('tr').forEach((tr) => {
      const go = () => {
        const p = data.pieces[Number(tr.dataset.i)], layer = zoneLayers[p.area_id];
        if (!layer) return;
        map.fitBounds(layer.getBounds(), { paddingTopLeft: [330, 80], paddingBottomRight: [410, 90], maxZoom: 7 });
        L.popup().setLatLng(layer.getBounds().getCenter()).setContent(zonePopup(p.area_id)).openOn(map);
      };
      tr.addEventListener('click', go);
      tr.addEventListener('keydown', (e) => { if (e.key === 'Enter') go(); });
    });

    const v = data.verification, note = $('#verify-note');
    if (!v || !v.overall || !v.overall.n) {
      $('#bigs').innerHTML = ''; $('#byarea tbody').innerHTML = ''; $('#misses').innerHTML = '';
      note.textContent = source === 'live'
        ? 'No BoM observations for this window on this machine yet. Press “Fetch latest BoM obs” during the window to collect them.'
        : 'No observations for this window.';
      return;
    }
    note.textContent = data.synthetic
      ? 'Made-up stations: the forecast plus a made-up forecast error, to show what forecast error does to the ±5 hPa budget.'
      : 'Issued values against observed QNH at stations below 1,000 ft.';
    const o = v.overall, pct = (x) => `${(x * 100).toFixed(1)}%`;
    $('#bigs').innerHTML = `
      <div class="big ${o.hit_rate === 1 ? 'acc' : 'bad'}"><small>Within ±5 hPa</small><b>${pct(o.hit_rate)}</b></div>
      <div class="big"><small>Obs</small><b>${o.n}</b></div>
      <div class="big"><small>Bias</small><b>${o.bias_hpa > 0 ? '+' : ''}${o.bias_hpa}</b></div>
      <div class="big"><small>MAE</small><b>${o.mae_hpa}</b></div>
      <div class="big ${Math.abs(o.worst_hpa) > 5 ? 'bad' : ''}"><small>Worst</small><b>${o.worst_hpa > 0 ? '+' : ''}${o.worst_hpa}</b></div>`;
    $('#byarea tbody').innerHTML = Object.entries(v.by_area).map(([a, s]) => `<tr><td>${esc(a)}</td><td class="num">${s.n}</td><td class="num">${pct(s.hit_rate)}</td><td class="num">${s.bias_hpa}</td><td class="num">${s.mae_hpa}</td><td class="num">${s.worst_hpa}</td></tr>`).join('');
    $('#misses').innerHTML = v.misses.length
      ? `<div class="misses"><h3>Outside ±5 hPa</h3><div class="tablewrap"><table><thead><tr><th>Station</th><th>Time</th><th>Zone</th><th>Issued</th><th>Obs</th><th>Error</th></tr></thead><tbody>${v.misses.map((m) => `<tr><td>${esc(m.station)}</td><td class="num">${esc(m.time.slice(11, 16))}Z</td><td>${esc(m.area)}</td><td class="num">${m.issued}</td><td class="num">${m.observed}</td><td class="num"><span class="tag-miss">✕ ${m.error_hpa}</span></td></tr>`).join('')}</tbody></table></div></div>`
      : '';
  }

  function renderAll() { renderTimeline(); redraw(); renderResults(); }

  // The page uses the real ECMWF forecast. Made-up examples are for testing
  // only and load with ?example=front (or calm, deepening-low).
  const example = new URLSearchParams(location.search).get('example');
  if (example && ['front', 'calm', 'deepening-low'].includes(example)) {
    source = example;
    $('#src-note').textContent = 'Test mode: ' + notes[example];
    $$('#sources button').forEach((x) => x.setAttribute('aria-pressed', 'false'));
    solve({ newSource: true });
  } else {
    pick('live', false);
    solve({ newSource: true, refreshObs: true });
  }
})();
