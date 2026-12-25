// Area QNH page: a full-screen map with floating panels and a timeline.
(() => {
  const $ = (s) => document.querySelector(s);
  const $$ = (s) => [...document.querySelectorAll(s)];
  const root = document.documentElement;
  const mq = matchMedia('(prefers-color-scheme: light)');
  const css = (n) => getComputedStyle(root).getPropertyValue(n).trim();
  const esc = (s) =>
    String(s).replace(/[&<>"']/g, (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' })[c]);
  const hh = (d) => String(d.getUTCHours()).padStart(2, '0');
  const hh24 = (d) => (hh(d) === '00' ? '24' : hh(d));

  // ---- Page: theme, panels and tabs ----
  const strip = () => {
    const cv = $('#strip'),
      cx = cv.getContext('2d');
    if (!cx) return;
    const r = cv.getBoundingClientRect(),
      d = Math.min(devicePixelRatio || 1, 2),
      Q = 4;
    cv.width = r.width * d;
    cv.height = r.height * d;
    const w = Math.ceil(r.width / Q),
      h = Math.ceil(r.height / Q);
    let row = new Uint8Array(w);
    row[w - 1] = 1;
    cx.fillStyle = `rgba(${css('--cell')},.7)`;
    for (let y = 0; y < h; y++) {
      for (let i = 0; i < w; i++)
        if (row[i]) {
          cx.beginPath();
          cx.arc((i * Q + Q / 2) * d, (y * Q + Q / 2) * d, Q * 0.2 * d + 0.5 * d, 0, 6.283);
          cx.fill();
        }
      const nx = new Uint8Array(w);
      for (let i = 0; i < w; i++) {
        const v = (row[(i - 1 + w) % w] << 2) | (row[i] << 1) | row[(i + 1) % w];
        nx[i] = (110 >> v) & 1;
      }
      row = nx;
    }
  };
  const current = () => root.dataset.theme || (mq.matches ? 'light' : 'dark');
  const meta = document.querySelector('meta[name=theme-color]');
  const sync = () => {
    $('#theme').setAttribute('aria-pressed', String(current() === 'dark'));
    if (meta) meta.content = current() === 'dark' ? '#0b0d0e' : '#f4f6f5';
  };
  $('#theme').addEventListener('click', () => {
    const t = current() === 'dark' ? 'light' : 'dark';
    root.dataset.theme = t;
    try {
      localStorage.setItem('theme', t);
    } catch (e) {}
    sync();
    strip();
    setTiles();
    drawBase();
    redraw();
  });
  mq.addEventListener('change', () => {
    if (!root.dataset.theme) {
      sync();
      strip();
      setTiles();
      drawBase();
      redraw();
    }
  });
  addEventListener('resize', strip);
  sync();
  strip();

  $$('.collapse').forEach((b) =>
    b.addEventListener('click', () => {
      const p = document.getElementById(b.dataset.target);
      const collapsed = p.classList.toggle('collapsed');
      b.setAttribute('aria-expanded', String(!collapsed));
      if (p.id === 'results') document.body.classList.toggle('results-collapsed', collapsed);
    }),
  );
  // Phone: one bottom sheet at a time, picked with the bar above the timeline.
  const sheet = (name) => {
    document.body.classList.toggle('sheet-results', name === 'results');
    document.body.classList.toggle('sheet-settings', name === 'settings');
    $$('#sheets button').forEach((x) => x.setAttribute('aria-pressed', String(x.dataset.sheet === name)));
  };
  $$('#sheets button').forEach((b) =>
    b.addEventListener('click', () => {
      sheet(b.dataset.sheet);
      fitPanel();
    }),
  );
  sheet('results');
  const phone = () => matchMedia('(max-width:760px)').matches;
  // Room the panels take up, so fitting the map keeps Australia in the clear.
  const pads = () => {
    if (!phone()) return { paddingTopLeft: [330, 80], paddingBottomRight: [410, 90] };
    const top = $('.topbar').getBoundingClientRect().bottom + 8;
    const under = $$('.panel, #sheets')
      .map((el) => el.getBoundingClientRect())
      .filter((r) => r.height)
      .map((r) => r.top);
    return {
      paddingTopLeft: [8, top],
      paddingBottomRight: [8, innerHeight - Math.min(innerHeight - 140, ...under) + 8],
    };
  };
  $$('.tabs button').forEach((b) =>
    b.addEventListener('click', () => {
      $$('.tabs button').forEach((x) => x.setAttribute('aria-selected', String(x === b)));
      $$('.tab').forEach((t) => {
        t.hidden = t.id !== 'tab-' + b.dataset.tab;
      });
      svShow(b.dataset.tab === 'solver');
    }),
  );

  // ---- Map: panes, layers, tiles and the bundled base map ----
  const map = L.map('map', {
    zoomSnap: 0.25,
    zoomControl: false,
    worldCopyJump: false,
    minZoom: 3,
    preferCanvas: false,
  }).setView([-27, 134], 4.5);
  L.control.zoom({ position: 'topright' }).addTo(map);
  const canvas = L.canvas({ padding: 0.3 });
  map.createPane('base');
  map.getPane('base').style.zIndex = 250;
  map.createPane('baselines');
  map.getPane('baselines').style.zIndex = 420;
  map.getPane('baselines').style.pointerEvents = 'none';
  map.createPane('error');
  map.getPane('error').style.zIndex = 380;
  map.getPane('error').style.pointerEvents = 'none';
  // The coloured forecast QNH sits under the error layer, the zones and the labels.
  map.createPane('qnh');
  map.getPane('qnh').style.zIndex = 370;
  map.getPane('qnh').style.pointerEvents = 'none';
  // Labels sit above the station markers but let the mouse through to the bands.
  map.createPane('leaders');
  map.getPane('leaders').style.zIndex = 630;
  map.getPane('leaders').style.pointerEvents = 'none';
  map.createPane('labels');
  map.getPane('labels').style.zIndex = 640;
  map.getPane('labels').style.pointerEvents = 'none';
  // Regions filling in while a solve runs, and the Solver tab's marks: above
  // the bands and stations, below the labels.
  map.createPane('progress');
  map.getPane('progress').style.zIndex = 615;
  map.getPane('progress').style.pointerEvents = 'none';
  map.createPane('solver');
  map.getPane('solver').style.zIndex = 620;
  map.getPane('solver').style.pointerEvents = 'none';
  const leaderRenderer = L.svg({ pane: 'leaders', padding: 0.3 });
  map.attributionControl.addAttribution(
    'Coastline and borders: <a href="https://www.naturalearthdata.com">Natural Earth</a>',
  );
  const layers = {
    bands: L.layerGroup(),
    labels: L.layerGroup(),
    isobars: L.layerGroup(),
    zones: L.layerGroup(),
    obs: L.layerGroup(),
    points: L.layerGroup(),
    error: L.layerGroup(),
    qnh: L.layerGroup(),
    land: L.layerGroup(),
    borders: L.layerGroup(),
    states: L.layerGroup(),
    tiles: null,
    solver: L.layerGroup(),
  };
  const shown = {
    error: false,
    qnh: false,
    bands: true,
    isobars: true,
    zones: true,
    obs: true,
    points: false,
    land: true,
    borders: true,
    states: true,
    tiles: true,
    solver: false,
  };
  const applyLayers = () => {
    for (const [k, l] of Object.entries(layers)) {
      if (!l) continue;
      const on = k === 'labels' ? shown.bands : shown[k];
      if (on && !map.hasLayer(l)) l.addTo(map);
      else if (!on && map.hasLayer(l)) map.removeLayer(l);
    }
  };
  // Map tiles: OpenFreeMap's vector tiles (no API key), drawn by MapLibre
  // inside Leaflet. MapLibre is bundled but only loaded once tiles are switched
  // on, and place names are dropped so they don't clash with the QNH labels.
  const TILE_STYLES = {
    dark: 'https://tiles.openfreemap.org/styles/dark',
    light: 'https://tiles.openfreemap.org/styles/positron',
  };
  const TILE_CREDIT =
    '<a href="https://openfreemap.org">OpenFreeMap</a> © <a href="https://www.openmaptiles.org/">OpenMapTiles</a> Data from <a href="https://www.openstreetmap.org/copyright">OpenStreetMap</a>';
  const tileNote = $('#tiles-note'),
    tileMsg = $('#tiles-msg');
  const tilesFailed = (why) => {
    if (tileNote) {
      tileNote.textContent = "didn't load";
      tileNote.classList.add('err');
    }
    if (tileMsg) {
      tileMsg.textContent = `${why} The map shows the bundled coastline and borders instead.`;
      tileMsg.hidden = false;
    }
  };
  const tilesOk = () => {
    if (tileNote) {
      tileNote.textContent = 'needs internet';
      tileNote.classList.remove('err');
    }
    if (tileMsg) tileMsg.hidden = true;
  };
  const script = (src) =>
    new Promise((ok, fail) => {
      const s = document.createElement('script');
      s.src = src;
      s.onload = ok;
      s.onerror = () => fail(new Error(src));
      document.head.appendChild(s);
    });
  let glReady = null;
  const loadGL = () =>
    glReady ||
    (glReady = (async () => {
      const link = document.createElement('link');
      link.rel = 'stylesheet';
      link.href = '/maplibre-gl.css';
      document.head.appendChild(link);
      await script('/maplibre-gl.js');
      await script('/leaflet-maplibre-gl.js');
    })());
  const webgl = () => {
    try {
      const c = document.createElement('canvas');
      return !!(c.getContext('webgl2') || c.getContext('webgl'));
    } catch (e) {
      return false;
    }
  };
  const styles = {};
  const tileStyle = (theme) =>
    styles[theme] ||
    (styles[theme] = fetch(TILE_STYLES[theme])
      .then((r) => {
        if (!r.ok) throw new Error(`HTTP ${r.status}`);
        return r.json();
      })
      .then((st) => ({ ...st, layers: st.layers.filter((l) => l.type !== 'symbol') }))
      .catch((e) => {
        delete styles[theme];
        throw e;
      }));
  let tileTurn = 0;
  async function setTiles() {
    if (!shown.tiles) return;
    const turn = ++tileTurn,
      theme = current();
    if (!webgl()) {
      tilesFailed("This browser can't draw map tiles (no WebGL).");
      return;
    }
    let st;
    try {
      await loadGL();
      st = await tileStyle(theme);
    } catch (e) {
      if (turn === tileTurn) tilesFailed("The map tile server couldn't be reached.");
      return;
    }
    if (turn !== tileTurn) return;
    const gl = layers.tiles && layers.tiles.getMaplibreMap && layers.tiles.getMaplibreMap();
    if (gl) {
      gl.setStyle(st);
      return;
    }
    const layer = L.maplibreGL({
      style: st,
      interactive: false,
      attributionControl: { customAttribution: TILE_CREDIT },
    });
    layer.on('add', () => {
      const m = layer.getMaplibreMap();
      if (!m) return;
      m.on('error', () => tilesFailed('Some map tiles failed to load.'));
      m.on('idle', () => {
        if (m.areTilesLoaded()) tilesOk();
      });
    });
    layers.tiles = layer;
    applyLayers();
  }
  $$('#layers input, #baselayers input').forEach((cb) =>
    cb.addEventListener('change', () => {
      shown[cb.dataset.layer] = cb.checked;
      applyLayers();
      if (cb.dataset.layer === 'tiles') {
        if (cb.checked) setTiles();
        else tilesOk();
      }
      if ((cb.dataset.layer === 'error' || cb.dataset.layer === 'qnh') && data) redraw();
      else if (data) layoutLabels();
    }),
  );
  setTiles();

  // Bundled base map (Natural Earth), drawn locally so it shows without tiles.
  let basemap = null;
  function drawBase() {
    if (!basemap) return;
    ['land', 'borders', 'states'].forEach((k) => layers[k].clearLayers());
    L.geoJSON(basemap.countries, {
      pane: 'base',
      interactive: false,
      style: (f) => ({
        stroke: false,
        fill: true,
        fillColor: f.properties.iso === 'AUS' ? css('--raise') : css('--surface'),
        fillOpacity: 1,
      }),
    }).addTo(layers.land);
    L.geoJSON(basemap.countries, {
      pane: 'baselines',
      interactive: false,
      style: { color: css('--muted'), weight: 1, opacity: 0.9, fill: false },
    }).addTo(layers.borders);
    L.geoJSON(basemap.states, {
      pane: 'baselines',
      interactive: false,
      style: { color: css('--faint'), weight: 0.8, opacity: 0.8, dashArray: '4 3', fill: false },
    }).addTo(layers.states);
    applyLayers();
  }
  fetch('/basemap.json')
    .then((r) => r.json())
    .then((j) => {
      basemap = j;
      drawBase();
    })
    .catch(() => {});

  // ---- State ----
  let source = 'live';
  let exampleName = null;
  let catalogue = [];
  let data = null;
  let hour = 0; // 0 to 2 within the window
  let fitted = false;
  let playing = null;
  const zoneLayers = {};

  const status = (msg, err = false) => {
    const el = $('#status');
    el.textContent = msg;
    el.classList.toggle('err', err);
  };
  // The pill in the top bar sums up the last solve.
  const pill = (kind, text) => {
    const el = $('#pill');
    el.hidden = false;
    el.className = 'pill ' + kind;
    $('#pill-text').textContent = text;
  };
  const notes = {
    live: 'ECMWF IFS open-data forecast for Australia (CC BY 4.0), 3-hourly steps filled in hourly. Stations: BoM station QNH via anonymous FTP, kept on this machine for personal, non-commercial use.',
    front: 'Example: a made-up pressure field with a cold front, a high and a heat low.',
    'deepening-low': 'Example: a made-up east coast low deepening fast, so Area 24 splits in time.',
    calm: 'Example: a made-up slack pressure pattern.',
    example:
      'Past events, not the live forecast: the ECMWF forecast a forecaster had at the time (CC BY 4.0, © ECMWF), saved with the page.',
  };

  // ---- Progress of the solve under way, and solving ----
  // Every mark here comes from an event the server sent (areaqnh/progress.py).
  const STAGES = {
    forecast: { label: 'Forecast', say: 'Getting the forecast', short: 'Forecast' },
    values: { label: 'Values for each region', say: 'Finding values for each region', short: 'Values' },
    lines: { label: 'Split lines and neighbours', say: 'Drawing split lines and checking neighbours', short: 'Lines' },
    checks: { label: 'Final checks', say: 'Checking every region', short: 'Checks' },
    page: { label: 'Map and verification', say: 'Preparing the map', short: 'Drawing' },
  };
  const LEVEL = { values: 1, lines: 2, strips: 2, checks: 3 };
  const secs = (ms) =>
    ms < 9950
      ? `${(ms / 1000).toFixed(1)} s`
      : ms < 60e3
        ? `${Math.round(ms / 1000)} s`
        : `${Math.floor(ms / 60e3)} min ${Math.round((ms % 60e3) / 1000)} s`;
  const mb = (n) => (n / 1e6).toFixed(1);
  const announce = (t) => {
    $('#announce').textContent = t;
  };
  let job = null; // the solve under way: its request, what it has reported and how to stop it
  let progLayer = null,
    progPaths = {};

  const newJob = (opts) => ({
    opts,
    abort: new AbortController(),
    t0: performance.now(),
    stage: null,
    stages: [],
    regions: new Map(),
    bytes: null,
    shown: false,
    dirty: false,
  });
  const stageNow = (j) => j.stages[j.stages.length - 1];
  const count = (j, name) => [...j.regions.values()].filter((r) => r.level >= LEVEL[name]).length;
  const working = (j) => [...j.regions].filter(([, r]) => r.on.size);

  function onEvent(j, e) {
    if (j !== job) return; // the last lines of a solve that was stopped
    const st = stageNow(j),
      now = performance.now();
    if (e.event === 'stage') {
      if (st) {
        st.ms = now - st.t0;
        st.detail = '';
      }
      // Leaving a stage finishes it: a region whose lines needed no redrawing has no event of its own.
      if (st && LEVEL[st.name])
        j.regions.forEach((r) => {
          r.level = Math.max(r.level, LEVEL[st.name]);
          r.on.clear();
        });
      const seen = j.stages.findIndex((x) => x.name === e.stage);
      if (seen >= 0) {
        // Solving again from the start: a coarse solve that was out on the full grid.
        j.stages.length = seen;
        j.regions.forEach((r) => {
          r.level = Math.min(r.level, (LEVEL[e.stage] || 1) - 1);
        });
      }
      j.stages.push({ name: e.stage, t0: now, ms: null, detail: '', notes: [], bytes: null });
      announce(STAGES[e.stage] ? STAGES[e.stage].say : e.stage);
    } else if (e.event === 'regions') {
      for (const f of e.areas.features) j.regions.set(String(f.properties.id), { level: 0, on: new Map() });
      j.areas = e.areas;
    } else if (e.event === 'region') {
      const r = j.regions.get(String(e.id));
      if (!r) return;
      const n = (r.on.get(e.step) || 0) + (e.state === 'start' ? 1 : -1);
      if (n > 0) r.on.set(e.step, n);
      else r.on.delete(e.step);
      if (e.state === 'done') r.level = Math.max(r.level, LEVEL[e.step] || 0);
    } else if (st && e.event === 'detail') st.detail = e.text;
    else if (st && e.event === 'note') st.notes.push(e.text);
    else if (st && e.event === 'bytes') st.bytes = e;
    j.dirty = true;
  }

  // What the current stage is doing, in words.
  function detailOf(j, st) {
    if (LEVEL[st.name]) {
      const on = working(j),
        strips = on.filter(([, r]) => r.on.has('strips')).map(([id]) => id);
      if (strips.length) return `Area ${strips.join(', ')}: trying strips between parallel lines or circles`;
      if (on.length) return `Working on ${on.map(([id]) => id).join(', ')}`;
      return st.name === 'lines' ? 'Holding neighbours within 5 hPa' : '';
    }
    return st.detail;
  }
  function amountOf(j, st) {
    if (st.name === 'forecast' && st.bytes) {
      const { done, total } = st.bytes;
      return total == null || done >= total ? `${mb(done)} MB` : `${mb(done)} of ${mb(total)} MB`;
    }
    return LEVEL[st.name] ? `${count(j, st.name)} of ${j.regions.size}` : '';
  }

  function drawProgress(j) {
    const st = stageNow(j),
      now = performance.now();
    $('#prog-time').textContent = secs(j.ms == null ? now - j.t0 : j.ms);
    if (!j.dirty) return;
    j.dirty = false;
    // Stages still to come are listed too, so it is clear how much is left.
    const has = new Set(j.stages.map((x) => x.name));
    const later = j.ms != null && !j.failed ? [] : Object.keys(STAGES).filter((k) => !has.has(k));
    // Rows stay in place and only their text changes, so the spinner turns smoothly.
    const list = $('#prog-steps'),
      want = [...j.stages.map((x) => x.name), ...later];
    if (list.dataset.rows !== want.join()) {
      list.dataset.rows = want.join();
      list.innerHTML = want
        .map(
          (k) =>
            `<li><i aria-hidden="true"></i><span class="t">${esc((STAGES[k] || { label: k }).label)}<span class="sr-only"></span></span><span class="n"></span><div class="x"></div></li>`,
        )
        .join('');
    }
    const row = (i, cls, amount, extra) => {
      const li = list.children[i],
        set = (el, k, v) => {
          if (el[k] !== v) el[k] = v;
        };
      set(li, 'className', cls);
      set(
        li.querySelector('.sr-only'),
        'textContent',
        { now: ', under way', done: ', done', bad: ', failed' }[cls] || ', to do',
      );
      set(li.querySelector('.n'), 'textContent', amount);
      if (li.dataset.x !== extra) {
        li.dataset.x = extra;
        li.querySelector('.x').innerHTML = extra;
      }
    };
    j.stages.forEach((x, i) => {
      const cur = x === st && j.ms == null,
        bad = x === st && !!j.failed;
      const b = x.bytes,
        detail = bad ? j.failed : cur ? detailOf(j, x) : '';
      const keep = j.ms != null ? 12 : cur ? 3 : 1,
        more = x.notes.length - keep;
      const extra =
        (cur && b && b.total
          ? `<span class="meter"><i style="width:${((b.done / b.total) * 100).toFixed(1)}%"></i></span>`
          : '') +
        (detail || cur ? `<span class="d${bad ? ' err' : ''}">${esc(detail)}</span>` : '') +
        (more > 0 && (cur || j.ms != null)
          ? `<span class="d note">${more} earlier note${more > 1 ? 's' : ''}</span>`
          : '') +
        x.notes
          .slice(-keep)
          .map((t) => `<span class="d note">${esc(t)}</span>`)
          .join('');
      row(
        i,
        bad ? 'bad' : cur ? 'now' : 'done',
        [amountOf(j, x), x.ms != null ? secs(x.ms) : ''].filter(Boolean).join(' · '),
        extra,
      );
    });
    later.forEach((k, i) => row(j.stages.length + i, 'todo', '', ''));
    const tiles = $('#prog-regions');
    if (tiles.childElementCount !== j.regions.size || tiles.dataset.job !== String(j.t0)) {
      tiles.dataset.job = String(j.t0);
      tiles.innerHTML = [...j.regions.keys()].map((id) => `<span>${esc(id)}</span>`).join('');
    }
    [...j.regions.values()].forEach((r, i) => {
      tiles.children[i].className = `l${r.level}${r.on.size && j.ms == null ? ' on' : ''}`;
    });
    // Once every region is done, or when none was started, the tiles say nothing.
    tiles.hidden = j.ms != null && (!j.failed || !count(j, 'values'));
    $('#prog-key').hidden = tiles.hidden || !j.regions.size;
    if (j.ms == null) {
      pill('busy', pillText(j, st));
      if (j.shown) {
        const kept = keepsLast(j);
        document.body.classList.toggle('solving', !kept);
        $('#prog-title').textContent = kept ? 'Getting the forecast · last result shown' : 'Solving';
        if (!kept) drawRegions(j);
      }
    }
  }
  function pillText(j, st) {
    if (!st) return 'Solving';
    const s = (STAGES[st.name] || { short: 'Solving' }).short;
    if (st.name === 'forecast' && st.bytes) return `Downloading ${amountOf(j, st)}`;
    return LEVEL[st.name] ? `${s} ${count(j, st.name)}/${j.regions.size}` : s;
  }

  // The regions fill in on the map as they get their values, lines and check.
  function drawRegions(j) {
    if (!j.areas) return;
    if (!progLayer) {
      progPaths = {};
      progLayer = L.geoJSON(j.areas, {
        pane: 'progress',
        interactive: false,
        style: { weight: 1 },
        onEachFeature: (f, l) => {
          progPaths[f.properties.id] = l;
        },
      }).addTo(map);
      if (!data) {
        const b = progLayer.getBounds();
        if (b.isValid()) map.fitBounds(b, { ...pads(), animate: false });
      }
    }
    const acc = css('--accent'),
      muted = css('--muted');
    j.regions.forEach((r, id) => {
      const l = progPaths[id];
      if (!l) return;
      const key = `${r.level}${r.on.size ? 'on' : ''}${acc}`;
      if (l._key === key) return;
      l._key = key;
      l.setStyle({
        color: r.on.size || r.level ? acc : muted,
        weight: r.on.size ? 2.5 : 1,
        opacity: r.on.size ? 1 : 0.6,
        fillColor: acc,
        fillOpacity: [0.02, 0.12, 0.26, 0.42][r.level],
      });
      if (r.on.size) l.bringToFront();
    });
  }
  function clearRegions() {
    if (progLayer) {
      map.removeLayer(progLayer);
      progLayer = null;
      progPaths = {};
    }
  }

  // While the forecast is fetched, the last result stays up and in use. It
  // steps back once the solver starts.
  const keepsLast = (j) => {
    const st = stageNow(j);
    return !!data && (!st || st.name === 'forecast');
  };

  // Shown at once when there is nothing else to look at, and after a moment
  // when there is, so a quick solve doesn't flash past.
  function showProgress(j) {
    if (j !== job || j.ms != null) return;
    j.shown = true;
    j.dirty = true;
    $('#prog').hidden = false;
    $('#prog').open = true;
    $('#prog').classList.remove('bad');
    drawProgress(j);
  }
  function endProgress(j, failed = null) {
    const st = stageNow(j);
    j.ms = performance.now() - j.t0;
    if (st) st.ms = j.ms + j.t0 - st.t0;
    if (failed) {
      j.failed = failed;
      j.regions.forEach((r) => r.on.clear());
    } else
      j.regions.forEach((r) => {
        r.level = 3;
        r.on.clear();
      });
    clearInterval(j.timer);
    clearTimeout(j.wait);
    document.body.classList.remove('busy', 'solving');
    clearRegions();
    $('#prog').hidden = false;
    $('#prog').open = !!failed;
    $('#prog').classList.toggle('bad', !!failed);
    $('#prog-title').textContent = failed
      ? `Stopped${st && STAGES[st.name] ? ` at “${STAGES[st.name].label}”` : ''}`
      : 'How this solve went';
    j.dirty = true;
    drawProgress(j);
  }

  // Reads the reply line by line; gives the result or throws what went wrong.
  async function readSolve(res, j) {
    if (!(res.headers.get('Content-Type') || '').includes('ndjson')) {
      const json = await res.json();
      if (!res.ok) throw new Error(json.error || 'Something went wrong.');
      return json;
    }
    const reader = res.body.getReader(),
      dec = new TextDecoder();
    let parts = [],
      out = null;
    const line = (text) => {
      if (!text.trim()) return;
      const e = JSON.parse(text);
      if (e.event === 'result') out = e.data;
      else if (e.event === 'error') throw new Error(e.error);
      else onEvent(j, e);
    };
    for (;;) {
      const { done, value } = await reader.read();
      if (done) break;
      const got = dec.decode(value, { stream: true }).split('\n');
      parts.push(got[0]);
      for (const next of got.slice(1)) {
        line(parts.join(''));
        parts = [next];
      }
    }
    if (!out) throw new Error('The connection to the solver closed before it finished.');
    return out;
  }

  async function solve(opts = {}) {
    const wasShown = !!job && job.shown;
    if (job) {
      // Asked for something else meanwhile: stop that solve, but keep what it
      // was asked for.
      if (!opts.newSource) opts = { ...job.opts, ...opts };
      job.abort.abort();
      clearInterval(job.timer);
      clearTimeout(job.wait);
      clearRegions();
    }
    const body = { margin: Number($('#margin').value), amendment: $('#amd').checked };
    if (opts.window) body.window = opts.window;
    else if (data && !opts.newSource) body.window = data.window;
    if (source === 'live') body.source = 'live';
    else if (source === 'example') body.example = exampleName;
    else body.scenario = source;
    const j = (job = newJob(opts));
    status('Solving…');
    document.body.classList.add('busy');
    pill('busy', 'Solving');
    if (!data || wasShown) showProgress(j);
    else j.wait = setTimeout(() => showProgress(j), 300);
    j.timer = setInterval(() => drawProgress(j), 80);
    try {
      const res = await fetch('/api/solve', {
        method: 'POST',
        signal: j.abort.signal,
        body: JSON.stringify(body),
        headers: { 'Content-Type': 'application/json', Accept: 'application/x-ndjson' },
      }).catch((e) => {
        throw j.abort.signal.aborted
          ? e
          : Object.assign(new Error('Could not reach the solver: ' + e.message), { offline: true });
      });
      const json = await readSolve(res, j);
      if (job !== j) return;
      data = json;
      if (opts.hour != null) hour = opts.hour;
      else if (opts.newSource) hour = 0;
      renderAll(); // drawing the map is the last step, so its time counts too
      job = null;
      endProgress(j);
      const fails = json.conflicts.length;
      const sum = fails ? `${fails} area${fails > 1 ? 's' : ''} flagged` : 'All areas issued';
      pill(fails ? 'warn' : 'ok', sum);
      announce(sum);
      status(
        fails
          ? `${fails} issue${fails > 1 ? 's' : ''}: see the Message tab.`
          : `Solved the ${json.window.slice(11, 13)}Z window.`,
        fails > 0,
      );
    } catch (e) {
      if (job !== j) return; // stopped for a newer solve
      job = null;
      endProgress(j, e.message);
      status(e.message, true);
      announce('Not solved. ' + e.message);
      pill('bad', e.offline ? 'Offline' : 'Not solved');
    }
    if (scoreLater) scoreStations();
  }

  // ---- Station observations ----
  // They only check a forecast, so they download apart from the solve, and
  // what is on screen is scored again once they are here.
  let fetchingStations = false;
  let scoreLater = false; // they came during a solve, which may have missed them
  const stationsNote = (msg) => {
    $('#obs-msg').hidden = false;
    $('#obs-msg').textContent = msg;
  };
  async function ask(path, body) {
    const res = await fetch(path, {
      method: 'POST',
      body: JSON.stringify(body),
      headers: { 'Content-Type': 'application/json' },
    });
    const json = await res.json();
    if (!res.ok) throw new Error(json.error || 'Something went wrong.');
    return json;
  }
  async function fetchStations() {
    if (fetchingStations) return;
    fetchingStations = true;
    $('#refresh-obs').disabled = true;
    stationsNote('Fetching the latest observations. You can carry on meanwhile.');
    try {
      stationsNote((await ask('/api/observations', {})).note);
    } catch (e) {
      stationsNote('Could not fetch the observations: ' + e.message);
    }
    fetchingStations = false;
    $('#refresh-obs').disabled = false;
    scoreStations();
  }
  async function scoreStations() {
    scoreLater = !!job;
    if (job || !data || data.source !== 'live') return;
    const scored = data;
    try {
      const score = await ask('/api/verify', { window: scored.window, solution: scored.solution });
      if (data !== scored) return; // a newer solve has the new observations already
      const drawn = scored.observations.length || score.observations.length;
      Object.assign(scored, score);
      if (drawn) redraw();
      renderResults();
    } catch (e) {
      stationsNote('Could not check the forecast against the observations: ' + e.message);
    }
  }

  function pick(src) {
    source = src;
    $$('#sources button').forEach((x) => x.setAttribute('aria-pressed', String(x.dataset.src === src)));
    $('#src-note').textContent = notes[src];
    $('#live-actions').hidden = src !== 'live';
    $('#examples').hidden = src !== 'example';
    if (src === 'example') {
      if (!exampleName && catalogue.length) exampleName = catalogue[0].name;
      showExample();
      fitted = false;
    }
    solve({ newSource: true });
    if (src === 'live') fetchStations();
  }
  $$('#sources button').forEach((b) =>
    b.addEventListener('click', () => {
      stop();
      pick(b.dataset.src);
    }),
  );
  function showExample() {
    const ex = catalogue.find((e) => e.name === exampleName);
    $('#example-pick').value = exampleName || '';
    $('#example-card').innerHTML = ex
      ? `<b>${esc(ex.when)}.</b> ${esc(ex.summary)} Issued from the ECMWF ${esc(ex.forecast_run.slice(11, 13))}Z run of ${esc(ex.forecast_run.slice(0, 10))}.`
      : '';
  }
  $('#example-pick').addEventListener('change', (e) => {
    stop();
    exampleName = e.target.value;
    showExample();
    fitted = false;
    solve({ newSource: true });
    try {
      const u = new URL(location.href);
      u.searchParams.set('example', exampleName);
      history.replaceState(null, '', u);
    } catch (err) {}
  });
  $('#refresh-obs').addEventListener('click', fetchStations);
  $('#margin').addEventListener('input', () => {
    $('#margin-out').textContent = `${$('#margin').value} hPa`;
  });
  $('#margin').addEventListener('change', () => solve());
  $('#amd').addEventListener('change', () => solve());
  $('#copy').addEventListener('click', async () => {
    if (!data) return;
    try {
      await navigator.clipboard.writeText(data.messages);
      $('#copy-text').textContent = 'Copied';
      setTimeout(() => {
        $('#copy-text').textContent = 'Copy';
      }, 1500);
    } catch (e) {}
  });

  // ---- Timeline ----
  function renderTimeline() {
    const track = $('#track');
    track.innerHTML = '';
    for (const w of data.windows) {
      const s = new Date(w),
        e = new Date(s.getTime() + 3 * 3600e3);
      const on = w === data.window;
      const box = document.createElement('div');
      box.className = 'win' + (on ? ' on' : '');
      const day = s.toLocaleDateString('en-AU', { weekday: 'short', day: 'numeric', month: 'short', timeZone: 'UTC' });
      box.innerHTML = `<span class="win-lbl">${esc(day)} · ${hh(s)}/${hh24(e)}Z</span><div class="hours"></div>`;
      for (let i = 0; i < 3; i++) {
        const a = new Date(s.getTime() + i * 3600e3);
        const b = document.createElement('button');
        b.type = 'button';
        b.textContent = `${hh(a)}Z`;
        b.setAttribute('aria-pressed', String(on && i === hour));
        b.setAttribute('aria-label', `${day} ${hh(a)}:00 UTC`);
        b.addEventListener('click', () => {
          stop();
          if (on) {
            hour = i;
            renderTimeline();
            redraw();
          } else solve({ window: w, hour: i });
        });
        box.querySelector('.hours').append(b);
      }
      track.append(box);
    }
    const s = new Date(data.window),
      e = new Date(s.getTime() + 3 * 3600e3);
    const when = `${hh(s)}/${hh24(e)}Z · ${s.toISOString().slice(0, 10)}`;
    if (data.example)
      $('#title-window').innerHTML = `<span class="ex-tag">Example</span>${esc(data.example.title)} · ${esc(when)}`;
    else $('#title-window').textContent = when;
  }
  const stop = () => {
    if (playing) {
      clearInterval(playing);
      playing = null;
      $('#play').setAttribute('aria-pressed', 'false');
    }
  };
  $('#play').addEventListener('click', () => {
    if (playing) {
      stop();
      return;
    }
    $('#play').setAttribute('aria-pressed', 'true');
    playing = setInterval(() => {
      if (!data || job) return; // wait for the next window's solve
      if (hour < 2) {
        hour += 1;
        renderTimeline();
        redraw();
        return;
      }
      const i = data.windows.indexOf(data.window);
      if (i >= 0 && i < data.windows.length - 1) solve({ window: data.windows[i + 1], hour: 0 });
      else stop();
    }, 1600);
  });

  // ---- Drawing: helpers ----
  const slotRange = () => {
    const s = new Date(data.window).getTime() + hour * 3600e3;
    return [s, s + 3600e3];
  };
  const featsNow = () => {
    const [s0, s1] = slotRange();
    return data.solution.features.filter(
      (f) => new Date(f.properties.start).getTime() <= s0 && new Date(f.properties.end).getTime() >= s1,
    );
  };

  function zonePopup(zid, latlng) {
    const rows = data.pieces.filter((p) => p.area_id === zid);
    return (
      `<b>Area ${esc(zid)}</b>` +
      rows
        .map(
          (p) =>
            `<div class="mono">${esc(p.period)}: ${p.values.join(', ') || '—'} hPa · worst ${p.max_error_hpa.toFixed(1)}</div>`,
        )
        .join('') +
      (latlng ? fieldHtml(latlng) : '')
    );
  }

  const DATA_LAYERS = ['bands', 'labels', 'isobars', 'zones', 'obs', 'points', 'error', 'qnh'];
  // ---- Labels ----
  // Every band piece gets its issued value inside it; the main piece of each
  // band gets a leader line when the value cannot fit inside. Area numbers and
  // isobar levels come after, in their own styles, and give way to values.
  let labelItems = [],
    bandLayers = [],
    stationPts = [],
    hiddenValues = 0;
  const LEADER_MIN_ZOOM = 3.75;
  const LABEL_LAYER = { value: 'labels', area: 'zones', iso: 'isobars' };
  const LABEL_STYLE = {
    value: { font: '600 12px "Geist Mono", ui-monospace, monospace', padX: 5, h: 18, cls: 'lbl lbl-val' },
    area: { font: '500 10px "Geist Mono", ui-monospace, monospace', padX: 4, h: 15, cls: 'lbl lbl-area' },
    iso: { font: 'italic 400 9.5px "Geist Mono", ui-monospace, monospace', padX: 2, h: 12, cls: 'lbl lbl-iso' },
  };
  const measureCtx = document.createElement('canvas').getContext('2d');
  const textWidth = (t, font) => {
    measureCtx.font = font;
    return measureCtx.measureText(t).width;
  };

  // A GeoJSON (Multi)Polygon as a list of parts, each a list of rings of [lat, lng].
  const partsOf = (g) => {
    const polys = g.type === 'Polygon' ? [g.coordinates] : g.type === 'MultiPolygon' ? g.coordinates : [];
    return polys.map((rings) => rings.map((ring) => ring.map(([x, y]) => [y, x])));
  };

  const inRings = (x, y, rings) => {
    let inside = false;
    for (const r of rings) {
      for (let i = 0, j = r.length - 1; i < r.length; j = i++) {
        const [xi, yi] = r[i],
          [xj, yj] = r[j];
        if (yi > y !== yj > y && x < ((xj - xi) * (y - yi)) / (yj - yi) + xi) inside = !inside;
      }
    }
    return inside;
  };
  // Whether segment a-b touches box = [x0, y0, x1, y1] (Liang-Barsky clipping).
  const segHitsBox = (ax, ay, bx, by, box) => {
    let t0 = 0,
      t1 = 1;
    const dx = bx - ax,
      dy = by - ay;
    for (const [p, q] of [
      [-dx, ax - box[0]],
      [dx, box[2] - ax],
      [-dy, ay - box[1]],
      [dy, box[3] - ay],
    ]) {
      if (p === 0) {
        if (q < 0) return false;
        continue;
      }
      const t = q / p;
      if (p < 0) {
        if (t > t1) return false;
        if (t > t0) t0 = t;
      } else {
        if (t < t0) return false;
        if (t < t1) t1 = t;
      }
    }
    return true;
  };
  const boxInside = (box, rings) => {
    const [x0, y0, x1, y1] = box;
    if (
      ![
        [x0, y0],
        [x1, y0],
        [x0, y1],
        [x1, y1],
      ].every(([x, y]) => inRings(x, y, rings))
    )
      return false;
    for (const r of rings)
      for (let i = 0, j = r.length - 1; i < r.length; j = i++) {
        if (segHitsBox(r[j][0], r[j][1], r[i][0], r[i][1], box)) return false;
      }
    return true;
  };
  const overlaps = (a, b, gap = 2) => a[0] < b[2] + gap && b[0] < a[2] + gap && a[1] < b[3] + gap && b[1] < a[3] + gap;

  function layoutLabels() {
    if (!data) return;
    ['labels', 'zones', 'isobars'].forEach((k) => {
      const stale = [];
      layers[k].eachLayer((l) => {
        if (l.options && l.options.isLabel) stale.push(l);
      });
      stale.forEach((l) => layers[k].removeLayer(l));
    });
    hiddenValues = 0;
    const size = map.getSize(),
      pt = (ll) => map.latLngToContainerPoint(ll);
    const placed = [];
    const stations = shown.obs
      ? stationPts.map((ll) => {
          const q = pt(ll);
          return [q.x - 8, q.y - 8, q.x + 8, q.y + 8];
        })
      : [];
    const free = (box, soft) =>
      !placed.some((b) => overlaps(box, b)) && !(soft && stations.some((b) => overlaps(box, b, 0)));
    const ringsPx = (it) =>
      it.px ||
      (it.px = it.rings.map((r) =>
        r.map((ll) => {
          const q = pt(ll);
          return [q.x, q.y];
        }),
      ));
    const add = (it, cx, cy, w, h, extra = {}) => {
      const st = LABEL_STYLE[it.kind],
        html = `<span class="${st.cls}${extra.leader ? ' lbl-leader' : ''}" data-key="${esc(it.key || '')}" data-area="${esc(it.area || '')}"${extra.angle ? ` style="transform:rotate(${extra.angle}deg)"` : ''}>${esc(it.text)}</span>`;
      L.marker(map.containerPointToLatLng([cx, cy]), {
        pane: 'labels',
        interactive: false,
        keyboard: false,
        isLabel: true,
        icon: L.divIcon({ className: 'lbl-wrap', html, iconSize: [w, h], iconAnchor: [w / 2, h / 2] }),
      }).addTo(layers[LABEL_LAYER[it.kind]]);
    };

    const rank = { value: 0, area: 2, iso: 3 };
    const items = labelItems.filter((it) => map.hasLayer(layers[LABEL_LAYER[it.kind]]));
    items.forEach((it) => {
      it.px = null;
    });
    items.sort(
      (a, b) =>
        rank[a.kind] +
          (a.kind === 'value' && !a.main ? 1 : 0) -
          (rank[b.kind] + (b.kind === 'value' && !b.main ? 1 : 0)) || (b.r || 0) - (a.r || 0),
    );

    for (const it of items) {
      const st = LABEL_STYLE[it.kind],
        w = Math.ceil(textWidth(it.text, st.font)) + 2 * st.padX + 2,
        h = st.h;
      if (it.kind === 'iso') {
        // Along the isobar, turned to follow it, at the middle or quarter points.
        let done = false;
        for (const f of [0.5, 0.3, 0.7]) {
          const i = Math.min(it.line.length - 2, Math.floor(f * (it.line.length - 1)));
          const a = pt(it.line[Math.max(0, i - 2)]),
            b = pt(it.line[Math.min(it.line.length - 1, i + 3)]),
            c = pt(it.line[i]);
          let ang = (Math.atan2(b.y - a.y, b.x - a.x) * 180) / Math.PI;
          if (ang > 90) ang -= 180;
          if (ang < -90) ang += 180;
          const rad = (Math.abs(ang) * Math.PI) / 180,
            bw = w * Math.cos(rad) + h * Math.sin(rad),
            bh = w * Math.sin(rad) + h * Math.cos(rad);
          const box = [c.x - bw / 2, c.y - bh / 2, c.x + bw / 2, c.y + bh / 2];
          if (box[2] < 0 || box[0] > size.x || box[3] < 0 || box[1] > size.y) continue;
          if (free(box, true)) {
            placed.push(box);
            add(it, c.x, c.y, w, h, { angle: ang });
            done = true;
            break;
          }
        }
        continue;
      }
      const rings = ringsPx(it);
      const pole = pt([it.cands[0][1], it.cands[0][0]]);
      let spot = null;
      for (const soft of [true, false]) {
        for (const [lon, lat] of it.cands) {
          const c = pt([lat, lon]);
          for (const [ox, oy] of [
            [0, 0],
            [0, -h * 0.75],
            [0, h * 0.75],
            [-w * 0.5, 0],
            [w * 0.5, 0],
          ]) {
            const box = [c.x + ox - w / 2, c.y + oy - h / 2, c.x + ox + w / 2, c.y + oy + h / 2];
            if (boxInside([box[0] - 1, box[1] - 1, box[2] + 1, box[3] + 1], rings) && free(box, soft)) {
              spot = { box, x: c.x + ox, y: c.y + oy };
              break;
            }
          }
          if (spot) break;
        }
        if (spot) break;
      }
      if (spot) {
        placed.push(spot.box);
        add(it, spot.x, spot.y, w, h);
        continue;
      }
      const inView = pole.x >= 0 && pole.y >= 0 && pole.x <= size.x && pole.y <= size.y;
      // Leader lines only while the map is big enough for them to read; far
      // out they would tangle, so those values wait for a zoom in.
      if (it.kind !== 'value' || !it.main || map.getZoom() < LEADER_MIN_ZOOM) {
        if (it.kind === 'value' && inView) hiddenValues += 1;
        continue;
      }
      // Too small to hold its value: put it just outside with a line to a dot
      // at the piece's middle, so there is no doubt where it belongs.
      const dot = [pole.x - 4, pole.y - 4, pole.x + 4, pole.y + 4];
      let lead = null;
      outer: for (const d of [16, 30, 46]) {
        for (let k = 0; k < 8; k++) {
          const a = (k * Math.PI) / 4 - Math.PI / 4,
            dx = Math.cos(a),
            dy = Math.sin(a);
          const cx = pole.x + dx * (d + w / 2),
            cy = pole.y + dy * (d + h / 2);
          const box = [cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2];
          if (overlaps(box, dot, 3) || !free(box, true)) continue;
          lead = { box, cx, cy, ex: cx - dx * (w / 2), ey: cy - dy * (h / 2) };
          break outer;
        }
      }
      if (!lead) {
        if (inView) hiddenValues += 1;
        continue;
      }
      placed.push(lead.box, dot);
      const col = css('--text'),
        ends = [map.containerPointToLatLng([pole.x, pole.y]), map.containerPointToLatLng([lead.ex, lead.ey])];
      L.polyline(ends, {
        renderer: leaderRenderer,
        pane: 'leaders',
        color: col,
        weight: 1.2,
        opacity: 0.85,
        interactive: false,
        isLabel: true,
      }).addTo(layers.labels);
      L.circleMarker(ends[0], {
        renderer: leaderRenderer,
        pane: 'leaders',
        radius: 2.6,
        color: css('--bg'),
        weight: 1.5,
        fillColor: col,
        fillOpacity: 1,
        interactive: false,
        isLabel: true,
      }).addTo(layers.labels);
      add(it, lead.cx, lead.cy, w, h, { leader: true });
    }
    const note = $('#hidden-note');
    if (note) {
      note.hidden = !hiddenValues;
      note.textContent = `Zoom in to see ${hiddenValues} more value${hiddenValues > 1 ? 's' : ''}.`;
    }
  }
  map.on('zoomend', () => {
    if (data) layoutLabels();
  });
  map.on('resize', () => {
    if (data) layoutLabels();
  });
  if (document.fonts)
    document.fonts.ready.then(() => {
      if (data) layoutLabels();
    });

  // Hovering a band, a message line or a zone row lights up the same area
  // everywhere: its outline, its value labels and its line in the message.
  function highlight(area, key) {
    $$('.lbl.hi').forEach((el) => el.classList.remove('hi'));
    $$('#messages .ln.hi, #pieces tr.hi').forEach((el) => el.classList.remove('hi'));
    for (const z of Object.values(zoneLayers)) z.setStyle({ weight: 1.1, opacity: 0.55 });
    if (area == null) return;
    const sel = key ? `.lbl-val[data-key="${CSS.escape(key)}"]` : `.lbl[data-area="${CSS.escape(area)}"]`;
    $$(sel).forEach((el) => el.classList.add('hi'));
    $$(`#messages .ln[data-area="${CSS.escape(area)}"], #pieces tr[data-area="${CSS.escape(area)}"]`).forEach((el) =>
      el.classList.add('hi'),
    );
    if (zoneLayers[area]) zoneLayers[area].setStyle({ weight: 2.6, opacity: 1 }).bringToFront();
  }

  // ---- Forecast error: issued Area QNH minus forecast QNH ----
  // Blue below the forecast, red above, neutral grey where they agree.
  const hex = (h) => [1, 3, 5].map((i) => parseInt(h.slice(i, i + 2), 16));
  const ERR_MAX = 5;
  const errColors = () =>
    current() === 'dark'
      ? { neg: hex('#338ced'), mid: hex('#383838'), pos: hex('#eb6263') }
      : { neg: hex('#257de0'), mid: hex('#efefef'), pos: hex('#ec4647') };
  const errRgb = (e, c) => {
    const t = Math.min(Math.abs(e) / ERR_MAX, 1),
      pole = e < 0 ? c.neg : c.pos;
    return c.mid.map((m, i) => Math.round(m + (pole[i] - m) * t));
  };
  const merc = (lat) => Math.log(Math.tan(Math.PI / 4 + (lat * Math.PI) / 360));
  const imerc = (y) => (360 / Math.PI) * Math.atan(Math.exp(y)) - 90;
  const errDecoded = {};
  function errValues(h) {
    const g = data.error_grid;
    if (!g || !g.hours[h]) return null;
    const key = data.window + h;
    if (!errDecoded[key]) {
      const bin = atob(g.hours[h]),
        a = new Int8Array(bin.length);
      for (let i = 0; i < bin.length; i++) a[i] = (bin.charCodeAt(i) << 24) >> 24;
      errDecoded[key] = a;
    }
    return errDecoded[key];
  }
  function errAt(latlng) {
    const g = data && data.error_grid,
      a = g && errValues(hour);
    if (!a) return null;
    const dx = (g.lon[1] - g.lon[0]) / (g.nx - 1),
      dy = (g.lat[1] - g.lat[0]) / (g.ny - 1);
    const i = Math.round((latlng.lng - g.lon[0]) / dx),
      j = Math.round((latlng.lat - g.lat[0]) / dy);
    if (i < 0 || j < 0 || i >= g.nx || j >= g.ny) return null;
    const v = a[j * g.nx + i];
    return v === -128 ? null : v === -127 ? 'high' : v / g.scale;
  }
  function drawError() {
    const g = data.error_grid,
      a = errValues(hour);
    if (!a) return;
    const dx = (g.lon[1] - g.lon[0]) / (g.nx - 1),
      dy = (g.lat[1] - g.lat[0]) / (g.ny - 1);
    const south = Math.min(g.lat[0], g.lat[1]) - Math.abs(dy) / 2,
      north = Math.max(g.lat[0], g.lat[1]) + Math.abs(dy) / 2;
    const west = Math.min(g.lon[0], g.lon[1]) - Math.abs(dx) / 2,
      east = Math.max(g.lon[0], g.lon[1]) + Math.abs(dx) / 2;
    // Rows are laid out in Mercator so the picture lines up with the map.
    // Ground above 1,000 ft (outside the rule) gets a thin diagonal hatch.
    const S = 4,
      W = g.nx * S,
      H = g.ny * S,
      yN = merc(north),
      yS = merc(south),
      c = errColors();
    const hatch = hex(current() === 'dark' ? '#8a8a8a' : '#9a9a9a');
    const cv = document.createElement('canvas');
    cv.width = W;
    cv.height = H;
    const ctx = cv.getContext('2d'),
      img = ctx.createImageData(W, H);
    for (let r = 0; r < H; r++) {
      const lat = imerc(yN + ((r + 0.5) / H) * (yS - yN));
      const j = Math.round((lat - g.lat[0]) / dy);
      if (j < 0 || j >= g.ny) continue;
      for (let x = 0; x < W; x++) {
        const v = a[j * g.nx + Math.floor(x / S)];
        if (v === -128) continue;
        const o = (r * W + x) * 4;
        if (v === -127) {
          if ((x + r) % 7 !== 0) continue;
          img.data[o] = hatch[0];
          img.data[o + 1] = hatch[1];
          img.data[o + 2] = hatch[2];
          img.data[o + 3] = 200;
          continue;
        }
        const [R, G, B] = errRgb(v / g.scale, c);
        img.data[o] = R;
        img.data[o + 1] = G;
        img.data[o + 2] = B;
        img.data[o + 3] = 225;
      }
    }
    ctx.putImageData(img, 0, 0);
    L.imageOverlay(
      cv.toDataURL(),
      [
        [south, west],
        [north, east],
      ],
      { pane: 'error', className: 'err-img', interactive: false },
    ).addTo(layers.error);
  }
  // Forecast QNH and error at a point, for whichever layers are on.
  const fieldLines = (latlng) => {
    const v = shown.error && data ? errAt(latlng) : null;
    const q = shown.qnh && data ? qnhAt(latlng) : null;
    const lines = [];
    if (q != null) lines.push(`Forecast QNH <b>${q.toFixed(1)} hPa</b>`);
    if (v != null)
      lines.push(
        v === 'high'
          ? 'Ground above 1,000 ft: not scored'
          : `Issued − forecast <b>${v > 0 ? '+' : ''}${v.toFixed(1)} hPa</b>`,
      );
    return lines;
  };
  const fieldHtml = (latlng) => {
    const l = fieldLines(latlng);
    return l.length ? `<div class="tip-field">${l.join('<br>')}</div>` : '';
  };
  // Only one tooltip at a time: over a zone, station or navaid its own
  // tooltip shows (a zone's carries the field values), and the field
  // tooltip below shows only where nothing else has one.
  const errTip = L.tooltip({ direction: 'top', offset: [0, -8], className: 'err-tip' });
  const otherTips = new Set();
  map.on('tooltipopen', (e) => {
    if (e.tooltip !== errTip) {
      otherTips.add(e.tooltip);
      if (map.hasLayer(errTip)) map.removeLayer(errTip);
    }
  });
  map.on('tooltipclose', (e) => {
    otherTips.delete(e.tooltip);
  });
  map.on('mousemove', (e) => {
    const lines = otherTips.size ? [] : fieldLines(e.latlng);
    if (!lines.length) {
      if (map.hasLayer(errTip)) map.removeLayer(errTip);
      return;
    }
    errTip.setLatLng(e.latlng).setContent(lines.join('<br>'));
    if (!map.hasLayer(errTip)) errTip.addTo(map);
  });
  map.on('mouseout', () => {
    if (map.hasLayer(errTip)) map.removeLayer(errTip);
  });

  // ---- Forecast QNH, coloured ----
  // Low pressure is yellow and high pressure green, clear of the error layer's
  // blue and red. Each ramp moves away from its theme's background, so higher
  // pressure stands out more. Colours step every whole hPa (every 2 hPa when
  // the spread is wide), so the 2 hPa isobars sit on step edges. One scale
  // serves the whole window. It runs from the 2nd to the 98th percentile, so a
  // deep low over the sea doesn't flatten the colours over the areas; values
  // past either end take the end colour.
  const QNH_RAMP = {
    light: ['#fdf9ba', '#dbe977', '#93cb60', '#519d55', '#296a3b'],
    dark: ['#6a5a00', '#7e7800', '#859b26', '#87be53', '#8fe47d'],
  };
  const qnhRamp = () => QNH_RAMP[current()].map(hex);
  const qnhRgb = (t, ramp) => {
    const x = Math.min(Math.max(t, 0), 1) * (ramp.length - 1),
      i = Math.min(Math.floor(x), ramp.length - 2),
      f = x - i;
    return ramp[i].map((a, k) => Math.round(a + (ramp[i + 1][k] - a) * f));
  };
  // Ends and step (hPa) of the colour scale.
  const qnhRange = (g) => {
    const a = g.p02_hpa ?? g.min_hpa,
      b = g.p98_hpa ?? g.max_hpa,
      step = b - a > 24 ? 2 : 1;
    const lo = Math.floor(a / step) * step;
    return [lo, Math.max(Math.ceil(b / step) * step, lo + step), step];
  };
  // Kept between visits.
  let qnhOpacity = 0.85;
  try {
    const o = Number(localStorage.getItem('qnhOpacity'));
    if (o >= 0.2 && o <= 1) qnhOpacity = o;
  } catch (e) {}
  const setQnhOpacity = (o) => {
    qnhOpacity = o;
    map.getPane('qnh').style.opacity = String(o);
    $('#qnh-opacity').value = String(Math.round(o * 100));
    $('#qnh-opacity-out').textContent = `${Math.round(o * 100)}%`;
  };
  setQnhOpacity(qnhOpacity);
  $('#qnh-opacity').addEventListener('input', (e) => {
    setQnhOpacity(Number(e.target.value) / 100);
    try {
      localStorage.setItem('qnhOpacity', String(qnhOpacity));
    } catch (err) {}
  });
  const qnhOpts = () => {
    $('#qnh-opts').hidden = !shown.qnh;
  };
  $('input[data-layer=qnh]').addEventListener('change', qnhOpts);
  const qnhDecoded = {};
  function qnhValues(h) {
    const g = data.qnh_grid;
    if (!g || !g.hours[h]) return null;
    const key = data.window + h;
    if (!qnhDecoded[key]) {
      const bin = atob(g.hours[h]),
        a = new Float32Array(bin.length);
      for (let i = 0; i < bin.length; i++) {
        const c = bin.charCodeAt(i);
        a[i] = c === 255 ? NaN : g.base + c * g.step;
      }
      qnhDecoded[key] = a;
    }
    return qnhDecoded[key];
  }
  function qnhAt(latlng) {
    const g = data && data.qnh_grid,
      a = g && qnhValues(hour);
    if (!a) return null;
    const dx = (g.lon[1] - g.lon[0]) / (g.nx - 1),
      dy = (g.lat[1] - g.lat[0]) / (g.ny - 1);
    const i = Math.round((latlng.lng - g.lon[0]) / dx),
      j = Math.round((latlng.lat - g.lat[0]) / dy);
    if (i < 0 || j < 0 || i >= g.nx || j >= g.ny) return null;
    const v = a[j * g.nx + i];
    return Number.isNaN(v) ? null : v;
  }
  function drawQnh() {
    const g = data.qnh_grid,
      a = qnhValues(hour);
    if (!a) return;
    const dx = (g.lon[1] - g.lon[0]) / (g.nx - 1),
      dy = (g.lat[1] - g.lat[0]) / (g.ny - 1);
    const south = Math.min(g.lat[0], g.lat[1]) - Math.abs(dy) / 2,
      north = Math.max(g.lat[0], g.lat[1]) + Math.abs(dy) / 2;
    const west = Math.min(g.lon[0], g.lon[1]) - Math.abs(dx) / 2,
      east = Math.max(g.lon[0], g.lon[1]) + Math.abs(dx) / 2;
    // Smooth the field between grid points (bilinear), then step it to whole
    // hPa. Rows are laid out in Mercator so the picture lines up with the map.
    const S = Math.max(1, Math.min(8, Math.floor(2400 / g.nx)));
    const W = g.nx * S,
      H = g.ny * S,
      yN = merc(north),
      yS = merc(south),
      ramp = qnhRamp();
    const [lo, hi, step] = qnhRange(g),
      n = (hi - lo) / step,
      lut = [];
    for (let k = 0; k < n; k++) lut.push(qnhRgb((k + 0.5) / n, ramp));
    const cv = document.createElement('canvas');
    cv.width = W;
    cv.height = H;
    const ctx = cv.getContext('2d'),
      img = ctx.createImageData(W, H);
    const at = (i, j) => a[j * g.nx + i];
    // First the step of every pixel (-1 where there is no value), then the
    // colours, with a thin darker edge where the step changes, so each 1 hPa
    // step reads as its own band.
    const idx = new Int16Array(W * H).fill(-1);
    for (let r = 0; r < H; r++) {
      const lat = imerc(yN + ((r + 0.5) / H) * (yS - yN));
      const fj = Math.min(Math.max((lat - g.lat[0]) / dy, 0), g.ny - 1),
        j0 = Math.min(Math.floor(fj), g.ny - 2),
        tj = fj - j0;
      for (let x = 0; x < W; x++) {
        const fi = Math.min(Math.max((x + 0.5) / S - 0.5, 0), g.nx - 1),
          i0 = Math.min(Math.floor(fi), g.nx - 2),
          ti = fi - i0;
        const v =
          (at(i0, j0) * (1 - ti) + at(i0 + 1, j0) * ti) * (1 - tj) +
          (at(i0, j0 + 1) * (1 - ti) + at(i0 + 1, j0 + 1) * ti) * tj;
        if (!Number.isNaN(v)) idx[r * W + x] = Math.min(Math.max(Math.floor((v - lo) / step), 0), n - 1);
      }
    }
    const edge = current() === 'dark' ? 0.72 : 0.84;
    for (let p = 0; p < W * H; p++) {
      const k = idx[p];
      if (k < 0) continue;
      const x = p % W,
        right = x < W - 1 ? idx[p + 1] : k,
        down = p + W < W * H ? idx[p + W] : k;
      const c = lut[k],
        f = (right >= 0 && right !== k) || (down >= 0 && down !== k) ? edge : 1,
        o = p * 4;
      img.data[o] = c[0] * f;
      img.data[o + 1] = c[1] * f;
      img.data[o + 2] = c[2] * f;
      img.data[o + 3] = 255;
    }
    ctx.putImageData(img, 0, 0);
    L.imageOverlay(
      cv.toDataURL(),
      [
        [south, west],
        [north, east],
      ],
      { pane: 'qnh', className: 'qnh-img', interactive: false },
    ).addTo(layers.qnh);
  }

  function redraw() {
    if (!data) return;
    DATA_LAYERS.forEach((k) => layers[k].clearLayers());
    for (const k in zoneLayers) delete zoneLayers[k];
    labelItems = [];
    bandLayers = [];
    stationPts = [];
    const vals = data.solution.features.map((f) => f.properties.value);
    const lo = Math.min(...vals),
      hi = Math.max(...vals);
    const bg = css('--bg'),
      text = css('--text'),
      muted = css('--muted'),
      cell = css('--cell');

    if (shown.error && data.error_grid) drawError();
    if (shown.qnh && data.qnh_grid) drawQnh();

    const iso = (data.isobars_hourly && data.isobars_hourly[hour]) || data.isobars;
    L.geoJSON(iso, {
      style: { color: muted, weight: 1, opacity: 0.6, dashArray: '3 4', interactive: false },
      onEachFeature: (f, layer) => {
        const ll = layer.getLatLngs();
        const lines = Array.isArray(ll[0]) ? ll : [ll];
        for (const line of lines)
          if (line.length > 8 && f.properties.level % 4 === 0)
            labelItems.push({ kind: 'iso', text: String(f.properties.level), line });
      },
    }).addTo(layers.isobars);

    for (const f of featsNow()) {
      const p = f.properties,
        t = hi > lo ? (p.value - lo) / (hi - lo) : 0.5;
      // With the forecast QNH coloured underneath, the issued values keep their
      // outlines and labels but only a light tint, so the colours show through.
      const fade = shown.qnh && data.qnh_grid ? 0.25 : 1;
      const layer = L.geoJSON(f, {
        style: { color: bg, weight: 1.5, fillColor: `rgb(${cell})`, fillOpacity: (0.08 + 0.52 * t) * fade },
      });
      const tip = `<b>Area ${esc(p.area_id)} · ${esc(p.period)}</b><br>${p.value} hPa · worst error ${p.max_error_hpa} hPa<br>Every point accepts ${p.accepts[0]}–${p.accepts[1]}`;
      layer.bindTooltip(tip, { sticky: true });
      // The forecast QNH and error under the pointer go in this tooltip.
      const tipAt = (e) => layer.setTooltipContent(tip + fieldHtml(e.latlng));
      layer.on('mousemove', tipAt);
      const key = `${p.area_id}/${p.band}`;
      layer.on('mouseover', (e) => {
        tipAt(e);
        e.target.setStyle({ weight: 2.5, color: text });
        highlight(p.area_id, key);
      });
      layer.on('mouseout', (e) => {
        e.target.setStyle({ weight: 1.5, color: bg });
        highlight(null);
      });
      layer.on('click', (e) => {
        layer.closeTooltip();
        if (svOn()) {
          svPick(String(p.area_id), false);
          return;
        }
        L.popup().setLatLng(e.latlng).setContent(zonePopup(p.area_id, e.latlng)).openOn(map);
      });
      layer.addTo(layers.bands);
      bandLayers.push({ area: p.area_id, layer });
      const rings = partsOf(f.geometry);
      (p.labels || []).forEach((lp, i) =>
        labelItems.push({
          kind: 'value',
          text: String(p.value),
          area: p.area_id,
          key,
          main: i === 0,
          r: lp.r,
          cands: [lp.at, ...lp.alt],
          rings: rings[lp.part] || rings[0],
        }),
      );
    }

    L.geoJSON(data.areas, {
      style: { color: text, weight: 1.1, opacity: 0.55, fill: false, interactive: false },
      onEachFeature: (f, layer) => {
        zoneLayers[f.properties.id] = layer;
        const rings = partsOf(f.geometry);
        (f.properties.labels || []).slice(0, 1).forEach((lp) =>
          labelItems.push({
            kind: 'area',
            text: String(f.properties.id),
            area: f.properties.id,
            r: lp.r,
            cands: [lp.at, ...lp.alt],
            rings: rings[lp.part] || rings[0],
          }),
        );
      },
    }).addTo(layers.zones);

    for (const [name, lon, lat, kind] of data.points || []) {
      L.circleMarker([lat, lon], {
        renderer: canvas,
        radius: kind === 'aerodrome' ? 2 : 2.5,
        weight: 0,
        fillColor: kind === 'aerodrome' ? muted : css('--warn'),
        fillOpacity: 0.8,
      })
        .bindTooltip(`<b>${esc(name)}</b> · ${esc(kind)}`)
        .addTo(layers.points);
    }

    const good = css('--accent'),
      bad = css('--bad');
    const [s0, s1] = slotRange();
    for (const o of data.observations) {
      const t = new Date(o.time).getTime();
      if (!(t >= s0 && (t < s1 || (hour === 2 && t <= s1)))) continue;
      const html = o.hit
        ? `<svg width="14" height="14" viewBox="0 0 14 14"><circle cx="7" cy="7" r="5" fill="${good}" stroke="${bg}" stroke-width="2"/></svg>`
        : `<svg width="16" height="16" viewBox="0 0 16 16"><path d="M3 3l10 10M13 3L3 13" stroke="${bg}" stroke-width="5" stroke-linecap="round"/><path d="M3 3l10 10M13 3L3 13" stroke="${bad}" stroke-width="2.5" stroke-linecap="round"/></svg>`;
      stationPts.push([o.lat, o.lon]);
      L.marker([o.lat, o.lon], {
        icon: L.divIcon({ className: '', html, iconSize: [16, 16], iconAnchor: [8, 8] }),
        keyboard: false,
      })
        .bindTooltip(
          `<b>${esc(o.station || 'Station')}</b><br>${o.time.slice(11, 16)}Z · observed ${o.qnh} hPa<br>${o.hit ? 'Within tolerance' : '<span class="tag-miss">✕ Outside tolerance</span>'}`,
        )
        .addTo(layers.obs);
    }
    applyLayers();
    if (!fitted) {
      const b = data.example ? data.example.focus : data.bbox;
      map.fitBounds(
        [
          [b[1], b[0]],
          [b[3], b[2]],
        ],
        pads(),
      );
      fitted = true;
    }
    layoutLabels();
    renderLegend(lo, hi);
    if (svOn() && data.solver) {
      const a = svData();
      if (a) {
        sv.piece = svPieceFor(a);
        renderSolver();
      }
    }
  }

  // Keep the settings panel clear of the legend under it (the phone sheet sits on its own).
  function fitPanel() {
    const lg = $('#legend'),
      set = $('#settings');
    if (phone() || !lg.offsetHeight) {
      set.style.bottom = '';
      return;
    }
    set.style.bottom = Math.max(innerHeight - lg.getBoundingClientRect().top + 12, 92) + 'px';
  }
  addEventListener('resize', () => fitPanel());

  function renderLegend(lo, hi) {
    const cell = css('--cell'),
      bg = css('--bg'),
      good = css('--accent'),
      bad = css('--bad');
    $('#legend').innerHTML = `
      <div class="ramp"><span>${lo}</span><i style="background:linear-gradient(90deg,rgba(${cell},.08),rgba(${cell},.6))"></i><span>${hi} hPa</span></div>
      <div class="keys lbl-keys">
        <span><span class="lbl lbl-val">1013</span>Issued QNH</span>
        <span><span class="lbl lbl-area">30</span>Area</span>
        <span><span class="lbl lbl-iso">1012</span>Isobar</span>
      </div>
      <div class="keys">
        <span><svg width="22" height="8"><path d="M1 4h20" stroke="${css('--muted')}" stroke-dasharray="3 4"/></svg>Isobar, 2 hPa</span>
        ${
          data.observations.length
            ? `<span><svg width="12" height="12"><circle cx="6" cy="6" r="4.5" fill="${good}" stroke="${bg}" stroke-width="1.5"/></svg>Within ±5</span>
        <span><svg width="12" height="12"><path d="M2 2l8 8M10 2L2 10" stroke="${bad}" stroke-width="2.2" stroke-linecap="round"/></svg>Outside</span>`
            : ''
        }
      </div><small class="hint" id="hidden-note"${hiddenValues ? '' : ' hidden'}>Zoom in to see ${hiddenValues} more value${hiddenValues === 1 ? '' : 's'}.</small>${shown.qnh && data.qnh_grid ? qnhLegend() : ''}${shown.error && data.error_grid ? errLegend() : ''}`;
    fitPanel();
  }

  function qnhLegend() {
    const g = data.qnh_grid,
      [lo, hi, step] = qnhRange(g),
      ramp = qnhRamp(),
      n = (hi - lo) / step;
    // Hard stops, one per step, so the key shows the same steps as the map.
    const stops = [];
    for (let k = 0; k < n; k++) {
      const c = `rgb(${qnhRgb((k + 0.5) / n, ramp).join(',')})`;
      stops.push(`${c} ${((k / n) * 100).toFixed(2)}%`, `${c} ${(((k + 1) / n) * 100).toFixed(2)}%`);
    }
    return `<div class="err-legend qnh-legend"><small class="k">Forecast QNH, this hour</small>
      <div class="ramp"><span>${g.min_hpa < lo ? '≤' : ''}${lo}</span><i style="background:linear-gradient(90deg,${stops.join(',')})"></i><span>${g.max_hpa > hi ? '≥' : ''}${hi} hPa</span></div>
      <small class="hint">Steps of ${step} hPa, one scale for the whole window. Range ${g.min_hpa.toFixed(1)} to ${g.max_hpa.toFixed(1)} hPa.</small></div>`;
  }

  function errLegend() {
    const c = errColors(),
      rgb = (e) => `rgb(${errRgb(e, c).join(',')})`;
    return `<div class="err-legend"><small class="k">Issued − forecast QNH, this hour</small>
      <div class="ramp"><span>−5</span><i style="background:linear-gradient(90deg,${rgb(-5)},${rgb(0)},${rgb(5)})"></i><span>+5 hPa</span></div>
      <small class="hint">Blue: issued below the forecast. Red: above. Hatched: ground above 1,000 ft, not scored. Worst this window: ${data.error_grid.max_abs_hpa.toFixed(1)} hPa.</small></div>`;
  }

  function renderResults() {
    // One block per line, so long lines wrap with a hanging indent and
    // hovering an AREA line lights up that area on the map. Copy uses
    // data.messages, so the copied text is exactly what the solver wrote.
    $('#messages').innerHTML = data.messages
      .split('\n')
      .filter((ln) => ln.trim())
      .map((ln) => {
        const m = /^(AREA (\S+):)(.*)$/.exec(ln);
        return m
          ? `<span class="ln" data-area="${esc(m[2])}"><span class="ln-k">${esc(m[1])}</span>${esc(m[3])}</span>`
          : `<span class="ln ln-head">${esc(ln)}</span>`;
      })
      .join('');
    $$('#messages .ln').forEach((el) => {
      el.addEventListener('mouseenter', () => highlight(el.dataset.area));
      el.addEventListener('mouseleave', () => highlight(null));
    });
    const flags = [];
    for (const c of data.conflicts) flags.push(`<p class="flag bad">${esc(c)}</p>`);
    for (const n of data.notes) flags.push(`<p class="flag">${esc(n)}</p>`);
    if (data.provenance) flags.push(`<p class="hint">${esc(data.provenance)}</p>`);
    for (const a of data.attribution || []) flags.push(`<p class="hint">${esc(a)}</p>`);
    $('#flags').innerHTML = flags.join('');

    const body = $('#pieces tbody');
    body.innerHTML = data.pieces
      .map(
        (p, i) =>
          `<tr data-i="${i}" data-area="${esc(p.area_id)}" tabindex="0"><td>${esc(p.area_id)}</td><td class="num">${esc(p.period)}</td><td class="num">${p.values.join(', ') || '—'}</td><td class="num r">${p.max_error_hpa.toFixed(1)}</td></tr>`,
      )
      .join('');
    body.querySelectorAll('tr').forEach((tr) => {
      const go = () => {
        const p = data.pieces[Number(tr.dataset.i)],
          layer = zoneLayers[p.area_id];
        if (!layer) return;
        map.fitBounds(layer.getBounds(), { ...pads(), maxZoom: 7 });
        L.popup().setLatLng(layer.getBounds().getCenter()).setContent(zonePopup(p.area_id)).openOn(map);
      };
      tr.addEventListener('click', go);
      tr.addEventListener('mouseenter', () => highlight(tr.dataset.area));
      tr.addEventListener('mouseleave', () => highlight(null));
      tr.addEventListener('keydown', (e) => {
        if (e.key === 'Enter') go();
      });
    });

    const v = data.verification,
      note = $('#verify-note');
    if (!v || !v.overall || !v.overall.n) {
      $('#bigs').innerHTML = '';
      $('#byarea tbody').innerHTML = '';
      $('#misses').innerHTML = '';
      note.textContent =
        source !== 'live'
          ? 'No observations for this window.'
          : fetchingStations
            ? 'Fetching the latest BoM observations. The check appears here once they arrive.'
            : 'No BoM observations for this window on this machine yet. Press “Fetch latest BoM obs” during the window to collect them.';
      return;
    }
    note.textContent = data.example
      ? `Aerodromes below 1,000 ft scored against ECMWF's later ${data.example.check_run.slice(11, 13)}Z run, standing in for observations, which are not openly archived for past events.`
      : data.synthetic
        ? 'Made-up stations: the forecast plus a made-up forecast error, to show what forecast error does to the ±5 hPa budget.'
        : 'Issued values against observed QNH at stations below 1,000 ft.';
    const o = v.overall,
      pct = (x) => `${(x * 100).toFixed(1)}%`;
    $('#bigs').innerHTML = `
      <div class="big ${o.hit_rate === 1 ? 'acc' : 'bad'}"><small>Within ±5 hPa</small><b>${pct(o.hit_rate)}</b></div>
      <div class="big"><small>Obs</small><b>${o.n}</b></div>
      <div class="big"><small>Bias</small><b>${o.bias_hpa > 0 ? '+' : ''}${o.bias_hpa}</b></div>
      <div class="big"><small>MAE</small><b>${o.mae_hpa}</b></div>
      <div class="big ${Math.abs(o.worst_hpa) > 5 ? 'bad' : ''}"><small>Worst</small><b>${o.worst_hpa > 0 ? '+' : ''}${o.worst_hpa}</b></div>`;
    $('#byarea tbody').innerHTML = Object.entries(v.by_area)
      .map(
        ([a, s]) =>
          `<tr><td>${esc(a)}</td><td class="num r">${s.n}</td><td class="num r">${pct(s.hit_rate)}</td><td class="num r">${s.bias_hpa}</td><td class="num r">${s.mae_hpa}</td><td class="num r">${s.worst_hpa}</td></tr>`,
      )
      .join('');
    $('#misses').innerHTML = v.misses.length
      ? `<div class="misses"><h3>Outside ±5 hPa</h3><div class="tablewrap"><table><thead><tr><th>Station</th><th>Time</th><th>Zone</th><th>Issued</th><th>Obs</th><th>Error</th></tr></thead><tbody>${v.misses.map((m) => `<tr><td>${esc(m.station)}</td><td class="num">${esc(m.time.slice(11, 16))}Z</td><td>${esc(m.area)}</td><td class="num">${m.issued}</td><td class="num">${m.observed}</td><td class="num"><span class="tag-miss">✕ ${m.error_hpa}</span></td></tr>`).join('')}</tbody></table></div></div>`
      : '';
  }

  // ---- Solver tab: how the solver reached one zone's forecast ----
  // Shows data.solver, built from a record of the solve (areaqnh/explain.py).
  const sv = { area: null, step: 0, piece: 0 };
  const svOn = () => !$('#tab-solver').hidden;
  const svData = () => (data && data.solver && sv.area != null ? data.solver[sv.area] : null);
  const fmt = (x, d = 1) => (x == null ? '—' : Number(x).toFixed(d));
  const OUTCOME = {
    held: 'held every rule, scored higher',
    'scored no better': 'scored no better, not checked further',
    'accuracy or neighbour rule': 'broke ±5 or the neighbour rule',
    'accuracy rule between grid points': 'broke ±5 between grid points',
    'message could not describe it': "message couldn't describe it",
  };
  const ll = (line) => line.map(([x, y]) => [y, x]);
  const svTip = (layer, text, cls = '') =>
    layer.bindTooltip(text, { permanent: true, direction: 'top', className: 'sv-tip ' + cls, offset: [0, -6] });
  // The piece (period) the later steps show: the one covering the hour on the timeline.
  const svPieceFor = (a) => {
    const t = new Date(data.window).getTime() + hour * 3600e3;
    const i = a.pieces.findIndex((p) => new Date(p.start).getTime() <= t && t < new Date(p.end).getTime());
    return i < 0 ? 0 : i;
  };
  const svSummary = (a) => {
    const n = Math.max(...a.pieces.map((p) => p.bands.length), 0);
    if (a.checks.flagged) return 'flagged';
    if (a.pieces.some((p) => p.strips)) return 'strips';
    if (a.split_high) return 'high ground split';
    if (a.pieces.length > 1) return `${a.pieces.length} periods`;
    return n > 1 ? `${n} bands` : 'one value';
  };
  function svOptions() {
    const ids = Object.keys(data.solver || {}).sort((x, y) => Number(x) - Number(y) || x.localeCompare(y));
    if (!ids.length) {
      $('#sv-area').innerHTML = '';
      return;
    }
    if (!ids.includes(sv.area)) {
      // Open on the first zone the solver had to work at: a split or a clash.
      sv.area = ids.find((id) => svSummary(data.solver[id]) !== 'one value') || ids[0];
      sv.step = 0;
    }
    $('#sv-area').innerHTML = ids
      .map(
        (id) =>
          `<option value="${esc(id)}"${id === sv.area ? ' selected' : ''}>Area ${esc(id)} · ${esc(svSummary(data.solver[id]))}</option>`,
      )
      .join('');
  }

  const STEPS = [
    { key: 'points', short: 'Points', title: 'Points below 1,000 ft' },
    { key: 'one', short: 'One?', title: 'Can one value do?' },
    { key: 'time', short: 'Time', title: 'Splitting the window in time' },
    { key: 'bands', short: 'Bands', title: 'Bands and their values' },
    { key: 'lines', short: 'Lines', title: 'Drawing the split lines' },
    { key: 'nbrs', short: 'Nbrs', title: 'Neighbouring areas' },
    { key: 'issued', short: 'Issued', title: 'What was issued' },
  ];

  // A number line: values the highest point allows (at or above `lower`) and
  // the lowest point allows (at or below `upper`). Where they overlap, one value does.
  function svScale(one) {
    const a = Math.min(one.lower, one.upper) - 4,
      b = Math.max(one.lower, one.upper) + 4,
      W = 320,
      x = (v) => 10 + ((v - a) / (b - a)) * (W - 20);
    const good = css('--accent'),
      bad = css('--bad'),
      muted = css('--muted'),
      line = css('--line2');
    const mid = one.fits
      ? `<rect x="${x(one.lower)}" y="20" width="${Math.max(x(one.upper) - x(one.lower), 3)}" height="18" fill="${good}" opacity=".35"/>`
      : `<rect x="${x(one.upper)}" y="20" width="${x(one.lower) - x(one.upper)}" height="18" fill="${bad}" opacity=".3"/>`;
    return `<svg class="sv-scale" viewBox="0 0 ${W} 62" role="img" aria-label="Values the highest and lowest points accept">
      <line x1="10" y1="29" x2="${W - 10}" y2="29" stroke="${line}"/>
      ${mid}
      <rect x="${x(one.lower)}" y="16" width="${W - 10 - x(one.lower)}" height="5" rx="2" fill="${muted}"/>
      <rect x="10" y="37" width="${x(one.upper) - 10}" height="5" rx="2" fill="${muted}"/>
      <text x="${x(one.lower)}" y="11" text-anchor="middle">≥${one.lower}</text>
      <text x="${x(one.upper)}" y="56" text-anchor="middle">≤${one.upper}</text>
    </svg>`;
  }

  const svPeriodTabs = (a) =>
    a.pieces.length < 2
      ? ''
      : `<div class="seg sv-periods" role="group" aria-label="Period">${a.pieces.map((p, i) => `<button type="button" data-piece="${i}" aria-pressed="${i === sv.piece}">${esc(p.period)}Z</button>`).join('')}</div>`;

  function svBody(a) {
    const st = STEPS[sv.step].key,
      tol = a.tolerance,
      P = a.points,
      one = a.one_value,
      pc = a.pieces[sv.piece] || a.pieces[0];
    let h = `<h3>${sv.step + 1}. ${esc(STEPS[sv.step].title)}</h3>`;
    if (st === 'points') {
      if (!P.n) return h + '<p>This area has no grid points.</p>';
      if (P.no_low_ground)
        return (
          h +
          `<p>No ground below 1,000 ft, so the ±5 hPa rule has no points to hold at. The solver uses all ${P.n.toLocaleString()} points to set a value that suits the neighbours.</p>`
        );
      h += `<p>The rule holds at every point below 1,000 ft. The solver samples the forecast at <b>${P.n.toLocaleString()}</b> points in Area ${esc(a.area)}, ${data.window.slice(11, 13)}Z to ${hh24(new Date(new Date(data.window).getTime() + 3 * 3600e3))}Z.</p>`;
      h += `<p>Over the window the forecast runs from <b>${fmt(P.qnh_min)}</b> to <b>${fmt(P.qnh_max)} hPa</b>. The most any one point moves is ${fmt(P.swing_max)} hPa.</p>`;
      h +=
        '<p class="hint">On the map: points coloured by the middle of their QNH range over the window (yellow low, green high), with the highest and lowest forecast marked.</p>';
      return h;
    }
    if (st === 'one') {
      if (!P.n || P.no_low_ground)
        return h + '<p>With no points for the rule to hold at, any value within reach of the neighbours will do.</p>';
      h += `<p>A value is good at a point if it is within ±${tol} of that point's highest and lowest forecast. The highest forecast, <b>${fmt(P.highest[2])}</b>, needs <b>${one.lower}</b> or more. The lowest, <b>${fmt(P.lowest[2])}</b>, needs <b>${one.upper}</b> or less.</p>`;
      h += svScale(one);
      h += one.fits
        ? `<p class="sv-verdict good">Every point accepts ${one.lower === one.upper ? one.lower : `${one.lower} to ${one.upper}`}, so one value would do for the whole area.</p>`
        : `<p class="sv-verdict bad">No single value fits: the area spans ${fmt(one.spread)} hPa, ${one.gap} hPa more than one value can cover. The solver has to split it.</p>`;
      return h;
    }
    if (st === 'time') {
      const rows = a.time_splits;
      if (!rows)
        return (
          h +
          `<p>${a.split_high ? 'The high ground was split off as a band of its own, so the banding of the low ground decided the value.' : 'Nothing to split: there was one way to issue this area.'}</p>`
        );
      if (rows.length === 1)
        return (
          h +
          `<p>One value meets the rule for the whole window, so the solver keeps the window whole (${esc(rows[0].periods[0])}Z) and doesn't try time splits.</p>`
        );
      h +=
        '<p>The solver tries every way of splitting the window on the hour. Each period gets its fewest bands, and the split with the lowest score wins: fewer periods and bands first, then mean error, bias and worst error.</p>';
      h += `<div class="tablewrap"><table><thead><tr><th>Periods</th><th>Bands</th><th class="r">Score</th></tr></thead><tbody>${rows.map((r) => `<tr class="${r.chosen ? 'won' : ''}"><td class="num">${r.periods.map(esc).join(' + ')}${r.chosen ? ' ✓' : ''}</td><td class="num">${r.detail.map((d) => (d.bands == null ? '✕' : d.bands)).join(' + ')}</td><td class="num r">${r.score == null ? 'no fit' : fmt(r.score, 2)}</td></tr>`).join('')}</tbody></table></div>`;
      if (a.tighten > 0)
        h += `<p class="hint">Banded ${a.tighten} hPa stricter than ±${tol} to meet the neighbour rule (step 6).</p>`;
      return h;
    }
    if (st === 'bands') {
      h += svPeriodTabs(a);
      if (!pc.bands.length)
        return h + `<p class="sv-verdict bad">No forecast for ${esc(pc.period)}Z: ${esc(pc.warnings.join('; '))}</p>`;
      h +=
        pc.bands.length === 1
          ? `<p>One band for ${esc(pc.period)}Z. Its points accept ${pc.bands[0].accepts[0]} to ${pc.bands[0].accepts[1]}; the solver picks the value with the least error.</p>`
          : `<p>${pc.bands.length} bands for ${esc(pc.period)}Z. Each takes the points whose forecast is closest to its value, so every point gets the value with the smallest error there.</p>`;
      h += `<div class="tablewrap"><table><thead><tr><th>Value</th><th>Accepts</th><th>Forecast</th><th class="r">Worst</th></tr></thead><tbody>${pc.bands.map((b) => `<tr><td class="num"><b>${b.value}</b></td><td class="num">${b.accepts[0]}–${b.accepts[1]}</td><td class="num">${fmt(b.range[0])}–${fmt(b.range[1])}</td><td class="num r">${fmt(b.worst, 2)}</td></tr>`).join('')}</tbody></table></div>`;
      h +=
        '<p class="hint">Accepts: whole-hPa values within the rule at every point of the band. Worst: the issued value against the forecast, at the points the rule holds at.</p>';
      return h;
    }
    if (st === 'lines') {
      h += svPeriodTabs(a);
      if (pc.bands.length < 2) return h + '<p>One band, so no split line is needed.</p>';
      if (pc.high_ground_split)
        return (
          h +
          '<p>The split is round the high ground: it has no points below 1,000 ft, so its value follows the neighbouring areas.</p>'
        );
      if (pc.strips)
        return (
          h +
          `<p>No straight split line held every rule, so the area is drawn as strips: ${pc.bands.length} bands between parallel straight lines or circles round the low (green on the map), as many as the ±${tol} rule needs. Each strip is held within ${a.max_diff} hPa of the bands it touches.</p>`
        );
      const s = pc.split;
      if (!s || s.won == null) return h + '<p>No record of how this split was drawn.</p>';
      const at = s.attempts[s.won],
        c = at.counts,
        n = (k) => c[k] || 0;
      h += `<p>The solver starts from the ${at.guide === 'middle' ? 'line half way between the points that need each value' : 'isobars between the values'} (dashed on the map) and redraws each as a straight line of at most three points, or a circle round a point, then checks every rule again.</p>`;
      if (s.won > 0)
        h += `<p class="hint">Along the isobars nothing held, so it tried again from the middle of the room the rule leaves.</p>`;
      const broke = n('accuracy or neighbour rule') + n('accuracy rule between grid points'),
        unwritten = n('message could not describe it'),
        worse = n('scored no better');
      const parts = [`${n('held')} held every rule`];
      if (worse)
        parts.push(
          `${worse} scored no better than one already found, so ${worse === 1 ? 'it was' : 'they were'} not checked to the end`,
        );
      if (broke) parts.push(`${broke} broke ±${tol} or the neighbour rule`);
      if (unwritten) parts.push(`${unwritten} couldn't be written in the message`);
      h += `<p>It tried <b>${at.tried}</b> drawing${at.tried === 1 ? '' : 's'}: ${parts.join('; ')}. The lowest score won: fewer bands and corners, named points over coordinates, then mean error, bias and worst error.</p>`;
      const item = (t, cls, i) =>
        `<li class="${cls}" data-cand="${i}"><i></i><span class="t">${t.text.map(esc).join('<br>')}</span><span class="s">${t.score != null ? fmt(t.score, 2) : ''}</span>${cls === 'won' ? '' : `<span></span><span class="hint">${esc(OUTCOME[t.outcome] || t.outcome)}${t.offered > t.text.length ? `, ${t.offered - t.text.length} line${t.offered - t.text.length > 1 ? 's' : ''} cut off nothing` : ''}</span>`}</li>`;
      const list = [[at.chosen, 'won'], ...at.runners_up.map((t) => [t, '']), ...at.dropped.map((t) => [t, 'drop'])];
      h += `<ul class="sv-cands">${list.map(([t, cls], i) => item(t, cls, i)).join('')}</ul>`;
      h +=
        '<p class="hint">Green: the line issued. Grey: held but scored higher. Red: dropped. Score: lower is better.</p>';
      return h;
    }
    if (st === 'nbrs') {
      const mine = a.neighbours.filter((n) => n.period === pc.period);
      h += svPeriodTabs(a);
      h += `<p>Bands that touch across an area boundary may differ by at most ${a.max_diff} hPa.</p>`;
      h += mine.length
        ? `<div class="tablewrap"><table><thead><tr><th>This band</th><th>Touches</th><th class="r">Apart</th></tr></thead><tbody>${mine.map((n) => `<tr><td class="num">${n.value}</td><td class="num">Area ${esc(n.other_area)}${n.other_period !== n.period ? ` (${esc(n.other_period)}Z)` : ''}: ${n.other_value}</td><td class="num r ${n.ok ? 'ok' : 'no'}">${n.diff} ${n.ok ? '✓' : '✕'}</td></tr>`).join('')}</tbody></table></div>`
        : '<p class="hint">No touching bands in other areas.</p>';
      if (a.events.length)
        h += `<p class="k">What the neighbour rule changed:</p><ul class="sv-events">${a.events.map((e) => `<li>${esc(e.text)}</li>`).join('')}</ul>`;
      else h += '<p class="hint">The neighbour rule held as banded: nothing had to change.</p>';
      return h;
    }
    const line = (data.messages.split('\n').find((l) => l.startsWith(`AREA ${a.area}:`)) || '').trim();
    h += line
      ? `<div class="msg"><span class="ln"><span class="ln-k">AREA ${esc(a.area)}:</span>${esc(line.slice(`AREA ${a.area}:`.length))}</span></div>`
      : '';
    const ck = a.checks;
    h += `<ul class="sv-checks">
      <li class="${ck.accuracy ? '' : 'no'}">${P.no_low_ground ? 'No points below 1,000 ft: the ±5 rule has nothing to hold at' : `Within ±${tol} at every point below 1,000 ft (worst ${fmt(ck.worst, 2)} hPa)`}</li>
      <li class="${ck.neighbours ? '' : 'no'}">Within ${a.max_diff} hPa of every touching band in other areas</li>
      <li class="${ck.issued ? '' : 'no'}">${ck.issued ? 'A value for every hour of the window' : 'Not issued for some of the window'}</li>
      <li class="${ck.flagged ? 'no' : ''}">${ck.flagged ? 'Flagged for a forecaster (see the Message tab)' : 'Nothing flagged for a forecaster'}</li>
    </ul>`;
    return h;
  }

  function svDraw(a) {
    const g = layers.solver;
    g.clearLayers();
    const st = STEPS[sv.step].key,
      pc = a.pieces[sv.piece] || a.pieces[0],
      P = a.points;
    const good = css('--accent'),
      bad = css('--bad'),
      muted = css('--muted'),
      text = css('--text'),
      bg = css('--bg');
    const zone = data.areas.features.find((f) => String(f.properties.id) === a.area);
    if (zone)
      L.geoJSON(zone, {
        pane: 'solver',
        interactive: false,
        style: { color: good, weight: 2.4, fill: false, opacity: 0.95 },
      }).addTo(g);
    const ramp = qnhRamp(),
      end = (k) => `rgb(${ramp[k].join(',')})`;
    const mark = (pt, label, cls) =>
      svTip(
        L.circleMarker([pt[1], pt[0]], {
          pane: 'solver',
          radius: 5.5,
          color: text,
          weight: 2,
          fillColor: cls === 'lo' ? end(0) : end(ramp.length - 1),
          fillOpacity: 1,
          interactive: false,
        }).addTo(g),
        label,
      );
    if (st === 'points' && P.n) {
      const vals = P.dots.map((d) => d[2]),
        lo = Math.min(...vals),
        hi = Math.max(...vals);
      for (const [x, y, q] of P.dots) {
        const c = qnhRgb(hi > lo ? (q - lo) / (hi - lo) : 0.5, ramp);
        L.circleMarker([y, x], {
          pane: 'solver',
          renderer: canvas,
          radius: 2.6,
          weight: 0,
          fillColor: `rgb(${c.join(',')})`,
          fillOpacity: 0.95,
          interactive: false,
        }).addTo(g);
      }
    }
    if ((st === 'points' || st === 'one') && P.n && !P.no_low_ground) {
      mark(
        P.highest,
        st === 'one' ? `${fmt(P.highest[2])} · needs ≥${a.one_value.lower}` : `highest ${fmt(P.highest[2])}`,
        'hi',
      );
      mark(
        P.lowest,
        st === 'one' ? `${fmt(P.lowest[2])} · needs ≤${a.one_value.upper}` : `lowest ${fmt(P.lowest[2])}`,
        'lo',
      );
    }
    const bandsOf = (aid, period) =>
      data.solution.features.filter((f) => f.properties.area_id === aid && f.properties.period === period);
    if (st === 'bands' || st === 'issued') {
      for (const f of bandsOf(a.area, pc.period)) {
        const lyr = L.geoJSON(f, {
          pane: 'solver',
          interactive: false,
          style: { color: text, weight: 1.6, fill: false, opacity: 0.9 },
        }).addTo(g);
        if (st === 'bands') {
          const c = lyr.getBounds().getCenter();
          svTip(
            L.circleMarker(c, { pane: 'solver', radius: 0, opacity: 0, interactive: false }).addTo(g),
            String(f.properties.value),
          );
        }
      }
    }
    if (st === 'lines' && pc.split && pc.split.won != null) {
      const at = pc.split.attempts[pc.split.won];
      for (const ln of at.guide_lines)
        L.polyline(ll(ln), {
          pane: 'solver',
          color: text,
          weight: 1.6,
          dashArray: '5 5',
          opacity: 0.8,
          interactive: false,
        }).addTo(g);
      const list = [[at.chosen, 'won'], ...at.runners_up.map((t) => [t, '']), ...at.dropped.map((t) => [t, 'drop'])];
      sv.lines = list.map(([t, cls]) =>
        t.lines
          .filter((l) => l.length)
          .map((l) =>
            L.polyline(ll(l), {
              pane: 'solver',
              interactive: false,
              color: cls === 'won' ? good : cls === 'drop' ? bad : muted,
              weight: cls === 'won' ? 4 : 2,
              opacity: cls === 'won' ? 1 : 0.75,
              dashArray: cls === 'drop' ? '2 5' : null,
            }),
          ),
      );
      // Drawn last, so the winner is on top.
      sv.lines
        .slice(1)
        .reverse()
        .forEach((ls) => ls.forEach((l) => l.addTo(g)));
      sv.lines[0].forEach((l) => l.addTo(g));
    } else {
      sv.lines = [];
      // Strips or a high-ground split: the lines as issued.
      if (st === 'lines')
        for (const ln of pc.issued_lines || [])
          L.polyline(ll(ln), { pane: 'solver', color: good, weight: 3, opacity: 0.95, interactive: false }).addTo(g);
    }
    if (st === 'nbrs') {
      for (const n of a.neighbours.filter((x) => x.period === pc.period)) {
        for (const f of bandsOf(n.other_area, n.other_period).filter((f) => f.properties.value === n.other_value)) {
          const lyr = L.geoJSON(f, {
            pane: 'solver',
            interactive: false,
            style: { color: n.ok ? muted : bad, weight: n.ok ? 1.6 : 2.6, fill: false, dashArray: n.ok ? '4 3' : null },
          }).addTo(g);
          const c = lyr.getBounds().getCenter();
          svTip(
            L.circleMarker(c, { pane: 'solver', radius: 0, opacity: 0, interactive: false }).addTo(g),
            `${n.other_value} · ${n.diff} apart`,
            n.ok ? '' : 'bad',
          );
        }
      }
    }
  }

  function renderSolver(fit = false) {
    if (!data || !data.solver) return;
    svOptions();
    const a = svData();
    if (!a) {
      $('#sv-body').innerHTML = '<p class="hint">No zones in this solve.</p>';
      return;
    }
    if (sv.piece >= a.pieces.length) sv.piece = 0;
    $('#sv-steps').innerHTML = STEPS.map(
      (s, i) =>
        `<button type="button" data-step="${i}" aria-pressed="${i === sv.step}" class="${i < sv.step ? 'done' : ''}" title="${esc(s.title)}"><b>${i + 1}</b><span>${esc(s.short)}</span></button>`,
    ).join('');
    $('#sv-body').innerHTML = svBody(a);
    $('#sv-count').textContent = `Step ${sv.step + 1} of ${STEPS.length}`;
    $('#sv-prev').disabled = sv.step === 0;
    $('#sv-next').disabled = sv.step === STEPS.length - 1;
    $$('#sv-steps button').forEach((b) =>
      b.addEventListener('click', () => {
        sv.step = Number(b.dataset.step);
        renderSolver();
      }),
    );
    $$('#sv-body [data-piece]').forEach((b) =>
      b.addEventListener('click', () => {
        sv.piece = Number(b.dataset.piece);
        renderSolver();
      }),
    );
    $$('#sv-body [data-cand]').forEach((li) => {
      const ls = () => (sv.lines || [])[Number(li.dataset.cand)] || [];
      li.addEventListener('mouseenter', () =>
        ls().forEach((l) => {
          l._w = l.options.weight;
          l.setStyle({ weight: l._w + 3, opacity: 1 }).bringToFront();
        }),
      );
      li.addEventListener('mouseleave', () =>
        ls().forEach((l) => l.setStyle({ weight: l._w, opacity: l.options.color === css('--accent') ? 1 : 0.75 })),
      );
    });
    svDraw(a);
    if (fit && zoneLayers[a.area]) map.fitBounds(zoneLayers[a.area].getBounds(), { ...pads(), maxZoom: 7 });
  }
  const svPick = (id, fit = true) => {
    if (id !== sv.area) {
      sv.area = id;
      sv.step = 0;
    }
    const a = svData();
    if (a) sv.piece = svPieceFor(a);
    renderSolver(fit);
  };
  $('#sv-area').addEventListener('change', (e) => svPick(e.target.value));
  $('#sv-prev').addEventListener('click', () => {
    if (sv.step > 0) {
      sv.step -= 1;
      renderSolver();
    }
  });
  $('#sv-next').addEventListener('click', () => {
    if (sv.step < STEPS.length - 1) {
      sv.step += 1;
      renderSolver();
    }
  });
  const svShow = (on) => {
    shown.solver = on;
    applyLayers();
    if (on) {
      const a = svData();
      if (a) sv.piece = svPieceFor(a);
      renderSolver(true);
    } else layers.solver.clearLayers();
  };

  function renderAll() {
    renderTimeline();
    redraw();
    renderResults();
  }

  // The page opens on the live forecast. ?example=tc-zelia opens a past event,
  // and ?example=front (or calm, deepening-low) a made-up scenario, which the
  // page doesn't list.
  async function start() {
    try {
      const r = await fetch('/api/examples');
      catalogue = (await r.json()).examples || [];
    } catch (e) {
      catalogue = [];
    }
    $('#example-pick').innerHTML = catalogue
      .map((e) => `<option value="${esc(e.name)}">${esc(e.title)} · ${esc(e.when)}</option>`)
      .join('');
    const example = new URLSearchParams(location.search).get('example');
    if (example && catalogue.some((e) => e.name === example)) {
      exampleName = example;
      pick('example');
    } else if (example && ['front', 'calm', 'deepening-low'].includes(example)) {
      source = example;
      $('#src-note').textContent = 'Test mode: ' + notes[example];
      $$('#sources button').forEach((x) => x.setAttribute('aria-pressed', 'false'));
      solve({ newSource: true });
    } else pick('live');
  }
  start();
})();
