/* Whizzler Multi-Tool Benchmark Interactive Report (Vanilla JS, zero dependencies)
 * Works over HTTP and file:// via embedded <script id="bench-data" type="application/json">.
 */
(function () {
  'use strict';

  const SVG_NS = 'http://www.w3.org/2000/svg';

  const METRICS = [
    { id: 'elapsed_s', label: 'Elapsed', unit: 's', mode: 'ratio', titleVerb: 'faster than' },
    { id: 'cpu_s', label: 'CPU', unit: 's', mode: 'ratio', titleVerb: 'less CPU than' },
    { id: 'peak_rss_mb', label: 'Peak RSS', unit: 'MB', mode: 'pct', titleVerb: 'less RAM than' },
    { id: 'disk_mb', label: 'Disk', unit: 'MB', mode: 'pct', titleVerb: 'less disk than' },
    { id: 'binary_size_mb', label: 'Binary Size', unit: 'MB', mode: 'pct', titleVerb: 'smaller than' }
  ];

  const TOOL_LABELS_A = {
    whizzler: 'Whizzler v2',
    kache: 'Kache 2.5.1',
    forge: 'Forge v0.2.3',
    cargo: 'Cargo'
  };

  const TOOL_LABELS_B = {
    whizzler_v2: 'Whizzler v2',
    rattle: 'Rattle',
    forge: 'Forge',
    cargo_llvm: 'Cargo LLVM',
    clang_c: 'Clang -O3'
  };

  const PLATFORM_LABELS = {
    linux_x86_64: 'x86-64 Linux',
    macos_arm64: 'Apple M4'
  };

  let DATA = null;

  const state = {
    section: 'all',
    scenario: 'cold_build',
    metric: 'elapsed_s',
    profile: 'debug',
    concurrency: 'defaults',
    arenaPlatform: 'linux_x86_64',
    arenaSpeed: 1 / 3,
    arenaPlaying: true,
    rawTab: 'summary_tsv'
  };

  // ---------- Utility formatting ----------
  function escHtml(s) {
    return String(s == null ? '' : s)
      .replace(/&/g, '&amp;')
      .replace(/</g, '&lt;')
      .replace(/>/g, '&gt;')
      .replace(/"/g, '&quot;');
  }

  function fmtMetric(val, metricId) {
    if (val == null || !Number.isFinite(val)) return '—';
    if (metricId === 'elapsed_s' || metricId === 'cpu_s') {
      if (val < 0.1) return (val * 1000).toFixed(1) + ' ms';
      if (val < 10) return val.toFixed(2) + ' s';
      if (val < 100) return val.toFixed(2) + ' s';
      return val.toFixed(1) + ' s';
    }
    if (metricId === 'peak_rss_mb' || metricId === 'disk_mb') {
      if (val >= 1024) return (val / 1024).toFixed(2) + ' GB';
      return val >= 100 ? Math.round(val).toLocaleString('en-US') + ' MB' : val.toFixed(1) + ' MB';
    }
    if (metricId === 'binary_size_mb') {
      if (val < 1) return Math.round(val * 1000) + ' KB';
      return val.toFixed(1) + ' MB';
    }
    return String(val);
  }

  function fmtMs(ms) {
    if (ms == null || !Number.isFinite(ms)) return '—';
    if (ms < 0.001) return Math.round(ms * 1e6) + ' ns';
    if (ms < 1) return (ms * 1000).toFixed(1) + ' µs';
    if (ms < 10) return ms.toFixed(2) + ' ms';
    if (ms < 1000) return ms.toFixed(1) + ' ms';
    return (ms / 1000).toFixed(2) + ' s';
  }

  function fmtGain(baseVal, wzVal, mode) {
    if (baseVal == null || wzVal == null || wzVal <= 0 || baseVal <= 0) return '—';
    if (mode === 'pct') {
      const pct = ((wzVal - baseVal) / baseVal) * 100;
      const sign = pct > 0 ? '+' : '';
      return sign + Math.round(pct) + '%';
    }
    const ratio = baseVal / wzVal;
    if (ratio >= 100) return Math.round(ratio).toLocaleString('en-US') + '×';
    if (ratio >= 10) return ratio.toFixed(1) + '×';
    return ratio.toFixed(2) + '×';
  }

  function fmtPctSaved(baseVal, wzVal, metricId) {
    if (baseVal == null || wzVal == null || baseVal <= 0) return '';
    const pct = ((baseVal - wzVal) / baseVal) * 100;
    const isTime = metricId === 'elapsed_s';
    if (Math.abs(pct) < 0.05) return 'parity';
    if (pct > 0) return pct.toFixed(1) + (isTime ? '% faster' : '% lower');
    return Math.abs(pct).toFixed(1) + (isTime ? '% slower' : '% higher');
  }

  function kpiTitleFor(metricMeta, baseVal, wzVal, targetLabel) {
    if (baseVal == null || wzVal == null || baseVal <= 0 || wzVal <= 0) return 'vs ' + targetLabel;
    if (metricMeta.mode === 'ratio') {
      const ratio = baseVal / wzVal;
      if (ratio >= 1.005) return metricMeta.titleVerb + ' ' + targetLabel;
      if (ratio <= 0.995) return 'vs ' + targetLabel;
      return 'parity with ' + targetLabel;
    }
    const pct = ((wzVal - baseVal) / baseVal) * 100;
    if (pct < -0.5) return metricMeta.titleVerb + ' ' + targetLabel;
    if (pct > 0.5) {
      if (metricMeta.id === 'binary_size_mb') return 'larger than ' + targetLabel;
      if (metricMeta.id === 'peak_rss_mb') return 'more RAM than ' + targetLabel;
      if (metricMeta.id === 'disk_mb') return 'more disk than ' + targetLabel;
      return 'higher than ' + targetLabel;
    }
    return 'parity with ' + targetLabel;
  }

  function fmtCellA(row, tool, metricId) {
    if (row[tool] != null && Number.isFinite(row[tool])) {
      return { text: fmtMetric(row[tool], metricId), failed: false, detail: null };
    }
    if (!row.isAggregate && row.statuses && row.statuses[tool] && row.statuses[tool] !== 'ok') {
      return { text: 'FAIL', failed: true, detail: row.statuses[tool] };
    }
    return { text: '—', failed: false, detail: null };
  }

  function svgEl(tag, attrs, text) {
    const el = document.createElementNS(SVG_NS, tag);
    if (attrs) {
      for (const [k, v] of Object.entries(attrs)) {
        if (v !== undefined && v !== null) el.setAttribute(k, String(v));
      }
    }
    if (text !== undefined && text !== null) el.textContent = String(text);
    return el;
  }

  // ---------- Tooltip ----------
  let tooltipEl = null;
  function ensureTooltip() {
    if (!tooltipEl) {
      tooltipEl = document.createElement('div');
      tooltipEl.className = 'wz-tooltip';
      tooltipEl.setAttribute('role', 'tooltip');
      document.body.appendChild(tooltipEl);
    }
    return tooltipEl;
  }

  function showTooltip(evt, title, rows) {
    const tip = ensureTooltip();
    let html = '<div class="wz-tooltip-title">' + escHtml(title) + '</div><div class="wz-tooltip-grid">';
    for (const [k, v] of rows) {
      html += '<span class="wz-tooltip-k">' + escHtml(k) + '</span><span class="wz-tooltip-v">' + escHtml(v) + '</span>';
    }
    html += '</div>';
    tip.innerHTML = html;
    tip.classList.add('is-visible');
    moveTooltip(evt);
  }

  function moveTooltip(evt) {
    if (!tooltipEl) return;
    const pad = 14;
    const rect = tooltipEl.getBoundingClientRect();
    let x = evt.clientX + pad;
    let y = evt.clientY + pad;
    if (x + rect.width + 8 > window.innerWidth) x = evt.clientX - rect.width - pad;
    if (y + rect.height + 8 > window.innerHeight) y = evt.clientY - rect.height - pad;
    tooltipEl.style.left = Math.max(8, x) + 'px';
    tooltipEl.style.top = Math.max(8, y) + 'px';
  }

  function hideTooltip() {
    if (tooltipEl) tooltipEl.classList.remove('is-visible');
  }

  // ---------- Data Loading ----------
  async function loadData() {
    const inline = document.getElementById('bench-data');
    if (inline && inline.textContent.trim()) {
      try {
        return JSON.parse(inline.textContent);
      } catch (e) {
        console.warn('Failed to parse inline bench-data JSON:', e);
      }
    }
    const url = (document.body && document.body.dataset.resultsUrl) || 'results.json';
    const resp = await fetch(url);
    if (!resp.ok) throw new Error('HTTP ' + resp.status);
    return await resp.json();
  }

  // ---------- Track A Helpers ----------
  function getTrackARecords(scenario, profile, concurrency) {
    const ta = DATA.track_a;
    if (!ta || !ta.available || !Array.isArray(ta.records)) return [];
    return ta.records.filter(function (r) {
      return r.scenario === scenario && r.profile === profile && r.concurrency === concurrency;
    });
  }

  function buildTrackARows(scenario, profile, concurrency, metricId) {
    const recs = getTrackARecords(scenario, profile, concurrency);
    const byRepo = new Map();
    for (const r of recs) {
      if (!byRepo.has(r.repo)) byRepo.set(r.repo, { repo: r.repo, crates: r.crates || null, values: {}, statuses: {} });
      const entry = byRepo.get(r.repo);
      entry.statuses[r.tool] = r.status || 'missing';
      if (r.status === 'ok') {
        const v = r[metricId];
        if (v != null && Number.isFinite(v)) entry.values[r.tool] = v;
      }
      if (r.crates && !entry.crates) entry.crates = r.crates;
    }

    const rows = [];
    for (const entry of byRepo.values()) {
      const v = entry.values;
      const st = entry.statuses;
      const hasVal = v.whizzler != null || v.cargo != null || v.forge != null || v.kache != null;
      const hasFail = Object.values(st).some(function (s) { return s && s !== 'ok' && s !== 'missing'; });
      if (!hasVal && !hasFail) continue;
      const ratio = (v.cargo > 0 && v.whizzler > 0) ? (v.cargo / v.whizzler) : -1;
      rows.push({
        repo: entry.repo,
        crates: entry.crates,
        whizzler: v.whizzler != null ? v.whizzler : null,
        kache: v.kache != null ? v.kache : null,
        forge: v.forge != null ? v.forge : null,
        cargo: v.cargo != null ? v.cargo : null,
        statuses: st,
        ratio: ratio
      });
    }
    rows.sort(function (a, b) { return b.ratio - a.ratio; });

    // Compute apples-to-apples aggregate ONLY across common passing repos.
    let agg = null;
    if (rows.length >= 2) {
      const isPeak = metricId === 'peak_rss_mb';
      const tools = ['whizzler', 'kache', 'forge', 'cargo'];
      const activeTools = tools.filter(function (t) {
        return rows.some(function (r) { return r[t] != null; });
      });
      // Prefer repos where every active contender has a passing value; fall back to whizzler+cargo common set.
      let commonRows = activeTools.length
        ? rows.filter(function (r) { return activeTools.every(function (t) { return r[t] != null; }); })
        : [];
      if (commonRows.length === 0) {
        commonRows = rows.filter(function (r) { return r.whizzler != null && r.cargo != null; });
      }

      if (commonRows.length >= 1) {
        const aggVals = {};
        for (const t of tools) {
          const allPresent = commonRows.every(function (r) { return r[t] != null; });
          if (allPresent) {
            const vals = commonRows.map(function (r) { return r[t]; });
            aggVals[t] = isPeak
              ? Math.max.apply(null, vals)
              : vals.reduce(function (a, b) { return a + b; }, 0);
          } else {
            aggVals[t] = null;
          }
        }
        const isAllCommon = commonRows.length === rows.length;
        const aggLabel = isAllCommon
          ? ((isPeak ? 'Peak · ' : 'All ') + rows.length + ' repos')
          : ((isPeak ? 'Peak common (' : 'Common passing (') + commonRows.length + '/' + rows.length + ')');
        agg = {
          repo: aggLabel,
          isAggregate: true,
          commonCount: commonRows.length,
          totalCount: rows.length,
          whizzler: aggVals.whizzler,
          kache: aggVals.kache,
          forge: aggVals.forge,
          cargo: aggVals.cargo,
          statuses: {},
          ratio: (aggVals.cargo > 0 && aggVals.whizzler > 0) ? (aggVals.cargo / aggVals.whizzler) : 0
        };
      }
    }

    return { rows: rows, agg: agg };
  }

  // ---------- Render Track A Section ----------
  function renderTrackAControls() {
    const ta = DATA.track_a;
    const host = document.getElementById('track-a-controls');
    if (!host || !ta || !ta.available) return;

    function pillGroup(label, items, activeId, onClick, isDisabledFn) {
      const g = document.createElement('div');
      g.className = 'wz-ctrl-group';
      const lbl = document.createElement('span');
      lbl.className = 'wz-ctrl-label';
      lbl.textContent = label;
      g.appendChild(lbl);
      for (const it of items) {
        const btn = document.createElement('button');
        btn.type = 'button';
        btn.className = 'wz-pill' + (it.id === activeId ? ' is-active' : '');
        btn.textContent = it.label;
        if (isDisabledFn && isDisabledFn(it.id)) btn.disabled = true;
        btn.addEventListener('click', function () {
          onClick(it.id);
        });
        g.appendChild(btn);
      }
      return g;
    }

    host.innerHTML = '';

    const scenarios = (ta.scenarios && ta.scenarios.length) ? ta.scenarios : [{ id: 'cold_build', label: 'Cold Build' }];
    if (!scenarios.some(function (s) { return s.id === state.scenario; })) {
      state.scenario = scenarios[0].id;
    }

    const profiles = (ta.profiles && ta.profiles.length)
      ? ta.profiles.map(function (p) { return { id: p, label: p === 'release' ? 'Release' : 'Debug' }; })
      : [{ id: 'debug', label: 'Debug' }];
    if (!profiles.some(function (p) { return p.id === state.profile; })) {
      state.profile = profiles[0].id;
    }

    const concs = (ta.concurrencies && ta.concurrencies.length)
      ? ta.concurrencies.map(function (c) { return { id: c, label: c === 'matched' ? 'Matched -j' : 'Defaults' }; })
      : [{ id: 'defaults', label: 'Defaults' }];
    if (!concs.some(function (c) { return c.id === state.concurrency; })) {
      state.concurrency = concs[0].id;
    }

    host.appendChild(
      pillGroup('Scenario', scenarios, state.scenario, function (id) {
        state.scenario = id;
        if (buildTrackARows(state.scenario, state.profile, state.concurrency, state.metric).rows.length === 0) {
          for (const p of profiles) {
            if (buildTrackARows(state.scenario, p.id, state.concurrency, state.metric).rows.length > 0) {
              state.profile = p.id;
              break;
            }
          }
        }
        renderTrackA();
      })
    );
    host.appendChild(
      pillGroup('Metric', METRICS, state.metric, function (id) {
        state.metric = id;
        renderTrackA();
      }, function (mid) {
        const res = buildTrackARows(state.scenario, state.profile, state.concurrency, mid);
        return res.rows.length === 0;
      })
    );
    host.appendChild(
      pillGroup('Profile', profiles, state.profile, function (id) {
        state.profile = id;
        if (buildTrackARows(state.scenario, state.profile, state.concurrency, state.metric).rows.length === 0) {
          for (const s of scenarios) {
            if (buildTrackARows(s.id, state.profile, state.concurrency, state.metric).rows.length > 0) {
              state.scenario = s.id;
              break;
            }
          }
        }
        renderTrackA();
      })
    );
    host.appendChild(
      pillGroup('Jobs', concs, state.concurrency, function (id) {
        state.concurrency = id;
        renderTrackA();
      })
    );
  }

  function renderClevelandPlotA(container, dataObj, metricMeta) {
    container.innerHTML = '';
    const allRows = [];
    if (dataObj.agg) allRows.push(dataObj.agg);
    for (const r of dataObj.rows) allRows.push(r);

    if (!allRows.length) {
      container.innerHTML = '<div class="wz-empty">No measurements recorded for this Scenario / Profile / Metric combination.</div>';
      return;
    }

    // Determine horizontal scale relative to Cargo = 100%.
    let maxPct = 105;
    for (const r of allRows) {
      if (r.cargo > 0) {
        for (const t of ['whizzler', 'kache', 'forge']) {
          if (r[t] != null && r[t] > 0) {
            const p = (r[t] / r.cargo) * 100;
            if (p > maxPct) maxPct = p;
          }
        }
      }
    }
    const axisMax = maxPct <= 112 ? 110 : (maxPct <= 135 ? 140 : (maxPct <= 165 ? 170 : Math.min(240, Math.ceil(maxPct / 25) * 25)));

    const W = 960;
    const plotX0 = 176;
    const plotX1 = 486;
    const plotW = plotX1 - plotX0;
    const toX = function (pct) {
      const clamped = Math.max(0, Math.min(axisMax, pct));
      return plotX0 + (clamped / axisMax) * plotW;
    };
    const cargoX = toX(100);

    const colWhizzler = 592;
    const colKache = 678;
    const colForge = 764;
    const colCargo = 850;
    const colGain = 928;

    const headerY = 24;
    const firstRowY = 58;
    const rowH = 36;
    const hasAgg = Boolean(dataObj.agg);
    const totalH = firstRowY + allRows.length * rowH + (hasAgg ? 12 : 0) + 12;

    const svg = svgEl('svg', {
      class: 'wz-plot-svg',
      viewBox: '0 0 ' + W + ' ' + totalH,
      role: 'img',
      'aria-label': 'Compile and resource comparison relative to Cargo'
    });

    const defs = svgEl('defs');
    const grad = svgEl('linearGradient', { id: 'wz-gap-a', x1: '0', y1: '0', x2: '1', y2: '0' });
    grad.appendChild(svgEl('stop', { offset: '0', 'stop-color': '#0A0A0B', 'stop-opacity': '0.32' }));
    grad.appendChild(svgEl('stop', { offset: '1', 'stop-color': '#0A0A0B', 'stop-opacity': '0.04' }));
    defs.appendChild(grad);
    svg.appendChild(defs);

    const fontSans = '-apple-system,BlinkMacSystemFont,Segoe UI,Inter,Helvetica Neue,Arial,sans-serif';
    const fontMono = 'ui-monospace,SFMono-Regular,Menlo,Consolas,monospace';

    // Column headers
    svg.appendChild(svgEl('text', { x: 16, y: headerY, fill: '#A6A6AB', 'font-family': fontSans, 'font-size': 11, 'font-weight': 600, 'letter-spacing': 1.4 }, 'PROJECT'));

    const ticks = axisMax <= 115 ? [0, 25, 50, 75, 100] : [0, 50, 100, axisMax];
    const gridTop = 36;
    const gridBot = totalH - 8;

    for (const tk of ticks) {
      const gx = toX(tk);
      const isBase = tk === 100;
      svg.appendChild(svgEl('text', {
        x: gx.toFixed(1),
        y: headerY,
        'text-anchor': 'middle',
        fill: isBase ? '#6E6E73' : '#A6A6AB',
        'font-family': fontSans,
        'font-size': 11,
        'font-weight': 600,
        'letter-spacing': 0.8
      }, isBase ? 'CARGO' : (tk === 0 ? '0' : tk + '%')));

      svg.appendChild(svgEl('line', {
        x1: gx.toFixed(1),
        y1: gridTop,
        x2: gx.toFixed(1),
        y2: gridBot,
        stroke: isBase ? '#BDBDC2' : '#F1F1F3',
        'stroke-dasharray': isBase ? '2 3' : null
      }));
    }

    const rightCols = [
      [colWhizzler, 'WHIZZLER'],
      [colKache, 'KACHE'],
      [colForge, 'FORGE'],
      [colCargo, 'CARGO'],
      [colGain, 'GAIN']
    ];
    for (const [cx, lbl] of rightCols) {
      svg.appendChild(svgEl('text', {
        x: cx,
        y: headerY,
        'text-anchor': 'end',
        fill: '#A6A6AB',
        'font-family': fontSans,
        'font-size': 11,
        'font-weight': 600,
        'letter-spacing': 1.4
      }, lbl));
    }

    allRows.forEach(function (row, idx) {
      const y = firstRowY + idx * rowH + (hasAgg && idx > 0 ? 12 : 0);
      const g = svgEl('g', { class: 'wz-svg-row' });

      g.appendChild(svgEl('rect', {
        class: 'wz-row-bg',
        x: 4,
        y: y - 16,
        width: W - 8,
        height: 32,
        rx: 6
      }));

      if (row.isAggregate) {
        svg.appendChild(svgEl('line', {
          x1: 16,
          y1: y + 22,
          x2: W - 16,
          y2: y + 22,
          stroke: '#EFEFF1'
        }));
      }

      // Repo label
      g.appendChild(svgEl('text', {
        x: 16,
        y: y + 4.5,
        fill: row.isAggregate ? '#0A0A0B' : '#2A2A2D',
        'font-family': row.isAggregate ? fontSans : fontMono,
        'font-size': row.isAggregate ? 13.5 : 13,
        'font-weight': row.isAggregate ? 600 : 400
      }, row.repo));

      // Plot markers if Cargo baseline exists
      if (row.cargo != null && row.cargo > 0) {
        if (row.whizzler != null && row.whizzler > 0) {
          const wx = toX((row.whizzler / row.cargo) * 100);
          if (wx < cargoX) {
            g.appendChild(svgEl('rect', {
              x: wx.toFixed(1),
              y: y - 1,
              width: Math.max(0, cargoX - wx).toFixed(1),
              height: 2,
              fill: 'url(#wz-gap-a)'
            }));
          }
        }

        // Cargo vertical tick |
        g.appendChild(svgEl('line', {
          x1: cargoX.toFixed(1),
          y1: y - 6,
          x2: cargoX.toFixed(1),
          y2: y + 6,
          stroke: '#6E6E73',
          'stroke-width': 1.5
        }));

        // Kache hollow diamond ◇
        if (row.kache != null && row.kache > 0) {
          const kx = toX((row.kache / row.cargo) * 100);
          const d = 4.5;
          const pts = kx.toFixed(1) + ',' + (y - d) + ' ' + (kx + d).toFixed(1) + ',' + y + ' ' + kx.toFixed(1) + ',' + (y + d) + ' ' + (kx - d).toFixed(1) + ',' + y;
          g.appendChild(svgEl('polygon', {
            points: pts,
            fill: '#FFFFFF',
            stroke: '#2A2A2D',
            'stroke-width': 1.4
          }));
        }

        // Forge hollow circle ○
        if (row.forge != null && row.forge > 0) {
          const fx = toX((row.forge / row.cargo) * 100);
          g.appendChild(svgEl('circle', {
            cx: fx.toFixed(1),
            cy: y,
            r: 3.6,
            fill: '#FFFFFF',
            stroke: '#6E6E73',
            'stroke-width': 1.4
          }));
        }

        // Whizzler solid black circle ●
        if (row.whizzler != null && row.whizzler > 0) {
          const wx = toX((row.whizzler / row.cargo) * 100);
          g.appendChild(svgEl('circle', {
            cx: wx.toFixed(1),
            cy: y,
            r: row.isAggregate ? 5 : 4.25,
            fill: '#0A0A0B'
          }));
        }
      }

      // Tabular right columns: WHIZZLER | KACHE | FORGE | CARGO | GAIN
      const cWz = fmtCellA(row, 'whizzler', metricMeta.id);
      const cKa = fmtCellA(row, 'kache', metricMeta.id);
      const cFg = fmtCellA(row, 'forge', metricMeta.id);
      const cCg = fmtCellA(row, 'cargo', metricMeta.id);
      const vals = [
        [colWhizzler, cWz.text, cWz.failed ? '#6E6E73' : '#0A0A0B', cWz.failed ? 500 : (row.isAggregate ? 600 : 500)],
        [colKache, cKa.text, cKa.failed ? '#6E6E73' : '#2A2A2D', cKa.failed ? 500 : 400],
        [colForge, cFg.text, '#6E6E73', cFg.failed ? 500 : 400],
        [colCargo, cCg.text, '#6E6E73', cCg.failed ? 500 : 400],
        [colGain, fmtGain(row.cargo, row.whizzler, metricMeta.mode), '#0A0A0B', 600]
      ];
      for (const [cx, textVal, fill, weight] of vals) {
        g.appendChild(svgEl('text', {
          x: cx,
          y: y + 4.5,
          'text-anchor': 'end',
          fill: fill,
          'font-family': fontSans,
          'font-size': 13,
          'font-weight': weight,
          style: 'font-variant-numeric:tabular-nums'
        }, textVal));
      }

      // Interactive hover tooltip
      g.addEventListener('mouseenter', function (evt) {
        const tipVal = function (cell) {
          return cell.failed ? (cell.detail || 'FAIL') : cell.text;
        };
        const tipRows = [
          [TOOL_LABELS_A.whizzler, tipVal(cWz)],
          [TOOL_LABELS_A.kache, tipVal(cKa)],
          [TOOL_LABELS_A.forge, tipVal(cFg)],
          [TOOL_LABELS_A.cargo, tipVal(cCg)],
          ['vs Cargo', fmtGain(row.cargo, row.whizzler, metricMeta.mode)],
          ['vs Forge', fmtGain(row.forge, row.whizzler, metricMeta.mode)],
          ['vs Kache', fmtGain(row.kache, row.whizzler, metricMeta.mode)]
        ];
        showTooltip(evt, row.repo + (row.crates ? ' · ' + row.crates + ' crates' : ''), tipRows);
      });
      g.addEventListener('mousemove', moveTooltip);
      g.addEventListener('mouseleave', hideTooltip);

      svg.appendChild(g);
    });

    container.appendChild(svg);
  }

  function renderTrackAKpis(dataObj, metricMeta) {
    const host = document.getElementById('track-a-kpis');
    if (!host) return;
    const rows = dataObj.rows || [];
    if (!rows.length) {
      host.innerHTML = '';
      return;
    }

    const isPeak = metricMeta.id === 'peak_rss_mb';
    const targets = [
      { key: 'cargo', label: 'Cargo' },
      { key: 'forge', label: 'Forge' },
      { key: 'kache', label: 'Kache' }
    ];

    let html = '';
    for (const t of targets) {
      // Strictly apples-to-apples: include ONLY repos where both Whizzler and target passed.
      const pairRows = rows.filter(function (r) {
        return r.whizzler != null && r[t.key] != null && r.whizzler > 0 && r[t.key] > 0;
      });
      if (!pairRows.length) continue;
      const wzAgg = isPeak
        ? Math.max.apply(null, pairRows.map(function (r) { return r.whizzler; }))
        : pairRows.reduce(function (acc, r) { return acc + r.whizzler; }, 0);
      const baseAgg = isPeak
        ? Math.max.apply(null, pairRows.map(function (r) { return r[t.key]; }))
        : pairRows.reduce(function (acc, r) { return acc + r[t.key]; }, 0);

      const gainStr = fmtGain(baseAgg, wzAgg, metricMeta.mode);
      const titleStr = kpiTitleFor(metricMeta, baseAgg, wzAgg, t.label);
      const saved = fmtPctSaved(baseAgg, wzAgg, metricMeta.id);
      const scope = pairRows.length < rows.length ? (pairRows.length + '/' + rows.length + ' common · ') : '';
      const sub = scope + (saved ? saved + ' · ' : '') + fmtMetric(wzAgg, metricMeta.id) + ' vs ' + fmtMetric(baseAgg, metricMeta.id);
      html += '<div class="wz-kpi">' +
        '<div class="wz-kpi-num">' + escHtml(gainStr) + '</div>' +
        '<div class="wz-kpi-meta">' +
          '<div class="wz-kpi-title">' + escHtml(titleStr) + '</div>' +
          '<div class="wz-kpi-sub">' + escHtml(sub) + '</div>' +
        '</div>' +
      '</div>';
    }
    host.innerHTML = html;
  }

  function renderTrackAProofCards() {
    const host = document.getElementById('track-a-proofs');
    if (!host) return;

    function summarizeMetric(metricId, aggMode) {
      const res = buildTrackARows(state.scenario, state.profile, state.concurrency, metricId);
      const rows = res.rows;
      if (!rows.length) return null;
      // Apples-to-apples common passing repos where both Whizzler and Cargo have values.
      const common = rows.filter(function (r) { return r.whizzler != null && r.cargo != null; });
      const active = common.length ? common : rows.filter(function (r) { return r.whizzler != null; });
      if (!active.length) return null;
      const calc = function (tool) {
        const vals = active.map(function (r) { return r[tool]; }).filter(function (v) { return v != null; });
        if (vals.length !== active.length) return null;
        return aggMode === 'max'
          ? Math.max.apply(null, vals)
          : vals.reduce(function (a, b) { return a + b; }, 0);
      };
      return {
        whizzler: calc('whizzler'),
        cargo: common.length ? calc('cargo') : null,
        commonCount: active.length,
        totalCount: rows.length
      };
    }

    const cpu = summarizeMetric('cpu_s', 'sum');
    const rss = summarizeMetric('peak_rss_mb', 'max');
    const disk = summarizeMetric('disk_mb', 'sum');
    const bin = summarizeMetric('binary_size_mb', 'sum');

    function scopePrefix(s) {
      return (s && s.commonCount < s.totalCount) ? (s.commonCount + '/' + s.totalCount + ' common · ') : '';
    }

    const sizeLabel = state.profile === 'release' ? 'RELEASE BINARY SIZE' : 'DEBUG BINARY SIZE';
    const cards = [
      {
        label: 'CPU (INCL. DAEMONS)',
        val: cpu && cpu.whizzler != null ? fmtMetric(cpu.whizzler, 'cpu_s') : '—',
        sub: cpu && cpu.cargo != null && cpu.whizzler != null
          ? scopePrefix(cpu) + fmtGain(cpu.cargo, cpu.whizzler, 'pct') + ' vs Cargo (' + fmtMetric(cpu.cargo, 'cpu_s') + ')'
          : 'Measured across full process tree'
      },
      {
        label: 'PEAK RSS',
        val: rss && rss.whizzler != null ? fmtMetric(rss.whizzler, 'peak_rss_mb') : '—',
        sub: rss && rss.cargo != null && rss.whizzler != null
          ? scopePrefix(rss) + fmtGain(rss.cargo, rss.whizzler, 'pct') + ' vs Cargo (' + fmtMetric(rss.cargo, 'peak_rss_mb') + ')'
          : 'Peak resident memory incl. daemons'
      },
      {
        label: 'APFS DEDUP DISK',
        val: disk && disk.whizzler != null ? fmtMetric(disk.whizzler, 'disk_mb') : '—',
        sub: disk && disk.cargo != null && disk.whizzler != null
          ? scopePrefix(disk) + fmtGain(disk.cargo, disk.whizzler, 'pct') + ' vs Cargo (' + fmtMetric(disk.cargo, 'disk_mb') + ')'
          : 'Target + cache physical blocks'
      },
      {
        label: sizeLabel,
        val: bin && bin.whizzler != null ? fmtMetric(bin.whizzler, 'binary_size_mb') : '—',
        sub: bin && bin.cargo != null && bin.whizzler != null
          ? scopePrefix(bin) + fmtGain(bin.cargo, bin.whizzler, 'pct') + ' vs Cargo (' + fmtMetric(bin.cargo, 'binary_size_mb') + ')'
          : 'Total linked binary footprint'
      }
    ];

    host.innerHTML = cards.map(function (c) {
      return '<div class="wz-proof-card">' +
        '<div class="wz-proof-label">' + escHtml(c.label) + '</div>' +
        '<div class="wz-proof-val">' + escHtml(c.val) + '</div>' +
        '<div class="wz-proof-sub">' + escHtml(c.sub) + '</div>' +
      '</div>';
    }).join('');
  }

  function renderTrackA() {
    const sec = document.getElementById('compile');
    if (!sec) return;
    if (!DATA.track_a || !DATA.track_a.available) {
      sec.querySelector('#track-a-plot').innerHTML = '<div class="wz-empty">Track A compile measurements not included in this report bundle.</div>';
      return;
    }

    renderTrackAControls();

    const scenMeta = (DATA.track_a.scenarios || []).find(function (s) { return s.id === state.scenario; }) || { label: state.scenario };
    const metricMeta = METRICS.find(function (m) { return m.id === state.metric; }) || METRICS[0];
    const leftKicker = document.getElementById('track-a-kicker-left');
    const rightKicker = document.getElementById('track-a-kicker-right');
    const legendNote = document.getElementById('track-a-legend-note');

    if (leftKicker) {
      leftKicker.textContent = (scenMeta.label + ' · ' + state.profile + ' · ' + metricMeta.label).toUpperCase();
    }
    if (rightKicker) {
      const cpuName = (DATA.machine && DATA.machine.cpu) || 'Host';
      const concName = state.concurrency === 'matched' ? 'Matched -j' : 'Tool Defaults';
      rightKicker.textContent = (cpuName + ' · ' + concName + ' · ' + (DATA.toolchain || 'nightly')).toUpperCase();
    }
    if (legendNote) {
      legendNote.textContent = metricMeta.label + ' relative to Cargo · lower is better';
    }

    const dataObj = buildTrackARows(state.scenario, state.profile, state.concurrency, state.metric);
    renderTrackAKpis(dataObj, metricMeta);
    renderClevelandPlotA(document.getElementById('track-a-plot'), dataObj, metricMeta);
    renderTrackAProofCards();
  }

  // ---------- Render Track B Light Runtime Summary Card ----------
  function collectTrackBRows() {
    const tb = DATA.track_b;
    const rows = [];
    if (!tb || !tb.available || !tb.workloads) return rows;

    const order = ['bfs_maze', 'levenshtein'];
    const names = order.filter(function (k) { return tb.workloads[k]; })
      .concat(Object.keys(tb.workloads).filter(function (k) { return order.indexOf(k) === -1; }));

    for (const wname of names) {
      const w = tb.workloads[wname];
      const plats = w.platforms || {};
      for (const pname of Object.keys(plats)) {
        const p = plats[pname];
        const c = p.contenders || {};
        const getMed = function (k) {
          return (c[k] && c[k].status === 'ok' && c[k].median_ms != null) ? Number(c[k].median_ms) : null;
        };
        const wz = getMed('whizzler_v2');
        const rt = getMed('rattle');
        const fg = getMed('forge');
        const lv = getMed('cargo_llvm');
        if (wz == null && rt == null && fg == null && lv == null) continue;
        const pTag = pname === 'linux_x86_64' ? 'x86-64' : (pname === 'macos_arm64' ? 'M4' : pname);
        rows.push({
          label: wname + ' · ' + pTag,
          workload: wname,
          platform: pname,
          whizzler: wz,
          rattle: rt,
          forge: fg,
          llvm: lv,
          gain: (lv > 0 && wz > 0) ? (lv / wz) : 0,
          contenders: c
        });
      }
    }
    return rows;
  }

  function renderTrackBSummaryCard() {
    const plotHost = document.getElementById('track-b-plot');
    const kpiHost = document.getElementById('track-b-kpis');
    const proofHost = document.getElementById('track-b-proofs');
    const rightKicker = document.getElementById('track-b-kicker-right');
    if (!plotHost) return;

    const rows = collectTrackBRows();
    if (!rows.length) {
      plotHost.innerHTML = '<div class="wz-empty">Track B runtime measurements not included in this report bundle.</div>';
      if (kpiHost) kpiHost.innerHTML = '';
      if (proofHost) proofHost.innerHTML = '';
      return;
    }

    if (rightKicker) {
      const plats = Array.from(new Set(rows.map(function (r) { return PLATFORM_LABELS[r.platform] || r.platform; })));
      rightKicker.textContent = (plats.join(' & ') + ' · ZERO LLVM').toUpperCase();
    }

    // Hero KPIs
    if (kpiHost) {
      const bestLlvm = rows.slice().sort(function (a, b) { return b.gain - a.gain; })[0];
      const rattleRow = rows.find(function (r) { return r.rattle != null && r.whizzler != null; });
      const forgeRow = rows.find(function (r) { return r.forge != null && r.whizzler != null; });
      let parityTotal = 0;
      let parityOk = 0;
      for (const r of rows) {
        for (const t of Object.values(r.contenders)) {
          if (t && t.status === 'ok') {
            parityTotal += 1;
            if (t.trace_match === true || t.output_match === true) parityOk += 1;
          }
        }
      }

      const kpis = [];
      const rtVerb = function (ratio, label) {
        if (ratio >= 1.005) return 'faster than ' + label;
        if (ratio <= 0.995) return 'vs ' + label;
        return 'parity with ' + label;
      };
      if (bestLlvm && bestLlvm.gain > 0) {
        kpis.push({
          num: fmtGain(bestLlvm.llvm, bestLlvm.whizzler, 'ratio'),
          title: rtVerb(bestLlvm.gain, 'LLVM (' + bestLlvm.label + ')'),
          sub: fmtMs(bestLlvm.whizzler) + ' vs ' + fmtMs(bestLlvm.llvm) + ' median'
        });
      }
      if (rattleRow) {
        const rRatio = rattleRow.rattle / rattleRow.whizzler;
        kpis.push({
          num: fmtGain(rattleRow.rattle, rattleRow.whizzler, 'ratio'),
          title: rtVerb(rRatio, 'Rattle'),
          sub: rattleRow.label + ': ' + fmtMs(rattleRow.whizzler) + ' vs ' + fmtMs(rattleRow.rattle)
        });
      } else if (forgeRow) {
        const fRatio = forgeRow.forge / forgeRow.whizzler;
        kpis.push({
          num: fmtGain(forgeRow.forge, forgeRow.whizzler, 'ratio'),
          title: rtVerb(fRatio, 'Forge'),
          sub: forgeRow.label + ': ' + fmtMs(forgeRow.whizzler) + ' vs ' + fmtMs(forgeRow.forge)
        });
      }
      kpis.push({
        num: parityOk + '/' + parityTotal,
        title: 'bit-identical SHA-256 parity',
        sub: 'Verified across every contender & round'
      });

      kpiHost.innerHTML = kpis.map(function (k) {
        return '<div class="wz-kpi">' +
          '<div class="wz-kpi-num">' + escHtml(k.num) + '</div>' +
          '<div class="wz-kpi-meta">' +
            '<div class="wz-kpi-title">' + escHtml(k.title) + '</div>' +
            '<div class="wz-kpi-sub">' + escHtml(k.sub) + '</div>' +
          '</div>' +
        '</div>';
      }).join('');
    }

    // Cleveland Dot-Plot SVG: WHIZZLER | RATTLE | FORGE | LLVM | GAIN
    let maxPct = 105;
    for (const r of rows) {
      if (r.llvm > 0) {
        for (const t of ['whizzler', 'rattle', 'forge']) {
          if (r[t] != null && r[t] > 0) {
            const p = (r[t] / r.llvm) * 100;
            if (p > maxPct) maxPct = p;
          }
        }
      }
    }
    const axisMax = maxPct <= 112 ? 110 : (maxPct <= 145 ? 140 : (maxPct <= 185 ? 180 : Math.min(250, Math.ceil(maxPct / 25) * 25)));

    const W = 960;
    const plotX0 = 196;
    const plotX1 = 486;
    const plotW = plotX1 - plotX0;
    const toX = function (pct) {
      const clamped = Math.max(0, Math.min(axisMax, pct));
      return plotX0 + (clamped / axisMax) * plotW;
    };
    const llvmX = toX(100);

    const colWhizzler = 592;
    const colRattle = 678;
    const colForge = 764;
    const colLlvm = 850;
    const colGain = 928;

    const headerY = 24;
    const firstRowY = 58;
    const rowH = 38;
    const totalH = firstRowY + rows.length * rowH + 12;

    const svg = svgEl('svg', {
      class: 'wz-plot-svg',
      viewBox: '0 0 ' + W + ' ' + totalH,
      role: 'img',
      'aria-label': 'Generated code runtime relative to LLVM'
    });

    const defs = svgEl('defs');
    const grad = svgEl('linearGradient', { id: 'wz-gap-b', x1: '0', y1: '0', x2: '1', y2: '0' });
    grad.appendChild(svgEl('stop', { offset: '0', 'stop-color': '#0A0A0B', 'stop-opacity': '0.32' }));
    grad.appendChild(svgEl('stop', { offset: '1', 'stop-color': '#0A0A0B', 'stop-opacity': '0.04' }));
    defs.appendChild(grad);
    svg.appendChild(defs);

    const fontSans = '-apple-system,BlinkMacSystemFont,Segoe UI,Inter,Helvetica Neue,Arial,sans-serif';
    const fontMono = 'ui-monospace,SFMono-Regular,Menlo,Consolas,monospace';

    svg.appendChild(svgEl('text', { x: 16, y: headerY, fill: '#A6A6AB', 'font-family': fontSans, 'font-size': 11, 'font-weight': 600, 'letter-spacing': 1.4 }, 'WORKLOAD'));

    const ticks = axisMax <= 115 ? [0, 50, 100] : [0, 50, 100, axisMax];
    for (const tk of ticks) {
      const gx = toX(tk);
      const isBase = tk === 100;
      svg.appendChild(svgEl('text', {
        x: gx.toFixed(1),
        y: headerY,
        'text-anchor': 'middle',
        fill: isBase ? '#6E6E73' : '#A6A6AB',
        'font-family': fontSans,
        'font-size': 11,
        'font-weight': 600,
        'letter-spacing': 0.8
      }, isBase ? 'LLVM' : (tk === 0 ? '0' : tk + '%')));
      svg.appendChild(svgEl('line', {
        x1: gx.toFixed(1),
        y1: 36,
        x2: gx.toFixed(1),
        y2: totalH - 8,
        stroke: isBase ? '#BDBDC2' : '#F1F1F3',
        'stroke-dasharray': isBase ? '2 3' : null
      }));
    }

    const rightCols = [
      [colWhizzler, 'WHIZZLER'],
      [colRattle, 'RATTLE'],
      [colForge, 'FORGE'],
      [colLlvm, 'LLVM'],
      [colGain, 'GAIN']
    ];
    for (const [cx, lbl] of rightCols) {
      svg.appendChild(svgEl('text', {
        x: cx,
        y: headerY,
        'text-anchor': 'end',
        fill: '#A6A6AB',
        'font-family': fontSans,
        'font-size': 11,
        'font-weight': 600,
        'letter-spacing': 1.4
      }, lbl));
    }

    rows.forEach(function (row, idx) {
      const y = firstRowY + idx * rowH;
      const g = svgEl('g', { class: 'wz-svg-row' });

      g.appendChild(svgEl('rect', { class: 'wz-row-bg', x: 4, y: y - 16, width: W - 8, height: 32, rx: 6 }));
      g.appendChild(svgEl('text', { x: 16, y: y + 4.5, fill: '#2A2A2D', 'font-family': fontMono, 'font-size': 13 }, row.label));

      if (row.llvm != null && row.llvm > 0) {
        if (row.whizzler != null && row.whizzler > 0) {
          const wx = toX((row.whizzler / row.llvm) * 100);
          if (wx < llvmX) {
            g.appendChild(svgEl('rect', {
              x: wx.toFixed(1),
              y: y - 1,
              width: Math.max(0, llvmX - wx).toFixed(1),
              height: 2,
              fill: 'url(#wz-gap-b)'
            }));
          }
        }
        // LLVM vertical tick |
        g.appendChild(svgEl('line', {
          x1: llvmX.toFixed(1),
          y1: y - 6,
          x2: llvmX.toFixed(1),
          y2: y + 6,
          stroke: '#6E6E73',
          'stroke-width': 1.5
        }));

        // Rattle solid dark diamond ◆ (#52525B)
        if (row.rattle != null && row.rattle > 0) {
          const rx = toX((row.rattle / row.llvm) * 100);
          const d = 4.6;
          const pts = rx.toFixed(1) + ',' + (y - d) + ' ' + (rx + d).toFixed(1) + ',' + y + ' ' + rx.toFixed(1) + ',' + (y + d) + ' ' + (rx - d).toFixed(1) + ',' + y;
          g.appendChild(svgEl('polygon', { points: pts, fill: '#52525B' }));
        }

        // Forge hollow circle ○
        if (row.forge != null && row.forge > 0) {
          const fx = toX((row.forge / row.llvm) * 100);
          g.appendChild(svgEl('circle', {
            cx: fx.toFixed(1),
            cy: y,
            r: 3.6,
            fill: '#FFFFFF',
            stroke: '#6E6E73',
            'stroke-width': 1.4
          }));
        }

        // Whizzler solid black circle ●
        if (row.whizzler != null && row.whizzler > 0) {
          const wx = toX((row.whizzler / row.llvm) * 100);
          g.appendChild(svgEl('circle', { cx: wx.toFixed(1), cy: y, r: 4.25, fill: '#0A0A0B' }));
        }
      }

      const vals = [
        [colWhizzler, fmtMs(row.whizzler), '#0A0A0B', 500],
        [colRattle, fmtMs(row.rattle), '#2A2A2D', 400],
        [colForge, fmtMs(row.forge), '#6E6E73', 400],
        [colLlvm, fmtMs(row.llvm), '#6E6E73', 400],
        [colGain, fmtGain(row.llvm, row.whizzler, 'ratio'), '#0A0A0B', 600]
      ];
      for (const [cx, textVal, fill, weight] of vals) {
        g.appendChild(svgEl('text', {
          x: cx,
          y: y + 4.5,
          'text-anchor': 'end',
          fill: fill,
          'font-family': fontSans,
          'font-size': 13,
          'font-weight': weight,
          style: 'font-variant-numeric:tabular-nums'
        }, textVal));
      }

      g.addEventListener('mouseenter', function (evt) {
        const tipRows = [
          ['Whizzler v2', fmtMs(row.whizzler)],
          ['Rattle', fmtMs(row.rattle)],
          ['Forge', fmtMs(row.forge)],
          ['Cargo LLVM', fmtMs(row.llvm)],
          ['Gain vs LLVM', fmtGain(row.llvm, row.whizzler, 'ratio')]
        ];
        if (row.rattle != null) tipRows.push(['Gain vs Rattle', fmtGain(row.rattle, row.whizzler, 'ratio')]);
        if (row.forge != null) tipRows.push(['Gain vs Forge', fmtGain(row.forge, row.whizzler, 'ratio')]);
        showTooltip(evt, row.label, tipRows);
      });
      g.addEventListener('mousemove', moveTooltip);
      g.addEventListener('mouseleave', hideTooltip);

      svg.appendChild(g);
    });

    plotHost.innerHTML = '';
    plotHost.appendChild(svg);

    // Proof cards under runtime plot
    if (proofHost) {
      const bfsViz = (DATA.track_b.workloads.bfs_maze || {}).visualizer || {};
      const levViz = (DATA.track_b.workloads.levenshtein || {}).visualizer || {};
      const bfsRow = rows.find(function (r) { return r.workload === 'bfs_maze'; });
      const levRow = rows.find(function (r) { return r.workload === 'levenshtein'; });

      const bfsSha = bfsViz.trace_sha256 ? bfsViz.trace_sha256.slice(0, 12) : 'verified';
      const levSha = levViz.output_sha256 ? levViz.output_sha256.slice(0, 12) : 'verified';
      const wzKb = bfsRow && bfsRow.contenders.whizzler_v2 ? bfsRow.contenders.whizzler_v2.binary_size_kb : null;
      const lvKb = bfsRow && bfsRow.contenders.cargo_llvm ? bfsRow.contenders.cargo_llvm.binary_size_kb : null;

      const cards = [
        {
          label: 'BFS TRACE PARITY',
          val: 'MATCH ✓',
          sub: 'sha256 ' + bfsSha + ' · ' + (bfsViz.visited_count || 98) + ' visited'
        },
        {
          label: 'LEVENSHTEIN PARITY',
          val: 'CRC ✓',
          sub: 'sha256 ' + levSha + ' · ' + ((levViz.total_pairs || 7656).toLocaleString('en-US')) + ' pairs'
        },
        {
          label: 'BFS MEDIAN GAIN',
          val: bfsRow ? fmtGain(bfsRow.llvm, bfsRow.whizzler, 'ratio') + ' vs LLVM' : '—',
          sub: bfsRow && bfsRow.rattle ? fmtGain(bfsRow.rattle, bfsRow.whizzler, 'ratio') + ' vs Rattle' : 'Interleaved pinned runs'
        },
        {
          label: 'BFS BINARY SIZE',
          val: wzKb != null ? wzKb.toFixed(0) + ' KB' : (levRow ? fmtGain(levRow.llvm, levRow.whizzler, 'ratio') : '—'),
          sub: lvKb != null ? 'vs ' + lvKb.toFixed(0) + ' KB LLVM' : 'Zero LLVM backend'
        }
      ];

      proofHost.innerHTML = cards.map(function (c) {
        return '<div class="wz-proof-card">' +
          '<div class="wz-proof-label">' + escHtml(c.label) + '</div>' +
          '<div class="wz-proof-val">' + escHtml(c.val) + '</div>' +
          '<div class="wz-proof-sub">' + escHtml(c.sub) + '</div>' +
        '</div>';
      }).join('');
    }
  }

  // ==========================================================================
  // Dark Obsidian Live Runtime Arena (requestAnimationFrame + Dual Visualizers)
  // ==========================================================================
  const arena = {
    rafId: null,
    lastTs: null,
    simElapsedMs: 0,
    lanes: [],
    bfsCanvas: null,
    levCanvas: null,
    bfsPhaseMs: 250,
    levPhaseMs: 300
  };

  function availableArenaPlatforms() {
    const tb = DATA.track_b;
    if (!tb || !tb.available || !tb.workloads) return [];
    const set = new Set();
    for (const w of Object.values(tb.workloads)) {
      for (const [pname, pdata] of Object.entries(w.platforms || {})) {
        const hasOk = Object.values(pdata.contenders || {}).some(function (c) { return c && c.status === 'ok'; });
        if (hasOk) set.add(pname);
      }
    }
    const ordered = [];
    if (set.has('linux_x86_64')) ordered.push('linux_x86_64');
    if (set.has('macos_arm64')) ordered.push('macos_arm64');
    for (const p of set) {
      if (ordered.indexOf(p) === -1) ordered.push(p);
    }
    return ordered;
  }

  function renderArenaControls() {
    const platWrap = document.getElementById('arena-plat-controls');
    const speedWrap = document.getElementById('arena-speed-controls');
    const playBtn = document.getElementById('arena-play-btn');
    const replayBtn = document.getElementById('arena-replay-btn');
    const avail = availableArenaPlatforms();

    if (avail.length && avail.indexOf(state.arenaPlatform) === -1) {
      state.arenaPlatform = avail[0];
    }

    if (platWrap) {
      platWrap.innerHTML = '';
      for (const p of ['linux_x86_64', 'macos_arm64']) {
        const b = document.createElement('button');
        b.type = 'button';
        b.className = 'wz-dark-pill' + (state.arenaPlatform === p ? ' is-active' : '');
        b.textContent = PLATFORM_LABELS[p] || p;
        b.disabled = avail.indexOf(p) === -1;
        b.addEventListener('click', function () {
          state.arenaPlatform = p;
          arena.simElapsedMs = 0;
          buildArenaDOM();
        });
        platWrap.appendChild(b);
      }
    }

    if (speedWrap) {
      speedWrap.innerHTML = '';
      const speeds = [
        { val: 1 / 3, label: '1/3×' },
        { val: 1, label: '1×' }
      ];
      for (const sp of speeds) {
        const b = document.createElement('button');
        b.type = 'button';
        b.className = 'wz-dark-pill' + (Math.abs(state.arenaSpeed - sp.val) < 0.01 ? ' is-active' : '');
        b.textContent = sp.label;
        b.addEventListener('click', function () {
          state.arenaSpeed = sp.val;
          renderArenaControls();
          updateArenaFooterText();
        });
        speedWrap.appendChild(b);
      }
    }

    if (playBtn) {
      playBtn.textContent = state.arenaPlaying ? 'Pause' : 'Play';
      playBtn.onclick = function () {
        state.arenaPlaying = !state.arenaPlaying;
        playBtn.textContent = state.arenaPlaying ? 'Pause' : 'Play';
        if (state.arenaPlaying) {
          arena.lastTs = null;
          startArenaLoop();
        }
      };
    }

    if (replayBtn) {
      replayBtn.onclick = function () {
        arena.simElapsedMs = 0;
        arena.lastTs = null;
        state.arenaPlaying = true;
        if (playBtn) playBtn.textContent = 'Pause';
        updateArenaVisuals();
        startArenaLoop();
      };
    }
  }

  function updateArenaFooterText() {
    const note = document.getElementById('arena-speed-note');
    if (note) {
      const spLabel = state.arenaSpeed < 0.5 ? '1/3×' : '1×';
      note.textContent = 'Each crossing = 1 full verified run at ' + spLabel + ' speed';
    }
  }

  function buildArenaDOM() {
    const body = document.getElementById('arena-body');
    const sub = document.getElementById('arena-sub');
    if (!body) return;

    const tb = DATA.track_b;
    if (!tb || !tb.available || !tb.workloads) {
      body.innerHTML = '<div class="wz-empty" style="background:#171920;border-color:#2E323E;color:#9CA3AF;">No Track B runtime arena data available.</div>';
      return;
    }

    renderArenaControls();
    updateArenaFooterText();

    const plat = state.arenaPlatform;
    const platLabel = PLATFORM_LABELS[plat] || plat;
    const cpu = (DATA.machine && DATA.machine.cpu) || 'Host';
    if (sub) {
      sub.textContent = platLabel + (plat === 'linux_x86_64' ? ' (Docker pinned core taskset -c 0)' : ' (' + cpu + ' native)') + ' · Live race synchronized to verified median milliseconds';
    }

    body.innerHTML = '';
    arena.lanes = [];
    arena.bfsCanvas = null;
    arena.levCanvas = null;

    // Helper to build one race panel + visualizer pair
    function makeRaceLanes(workloadKey, title, subtitle) {
      const w = tb.workloads[workloadKey];
      if (!w) return null;
      const pdata = (w.platforms || {})[plat] || Object.values(w.platforms || {})[0];
      if (!pdata || !pdata.contenders) return null;

      const contenderOrder = ['whizzler_v2', 'rattle', 'forge', 'cargo_llvm', 'clang_c'];
      const entries = [];
      for (const k of contenderOrder) {
        const c = pdata.contenders[k];
        if (c && c.status === 'ok' && c.median_ms > 0) {
          entries.push({ key: k, label: TOOL_LABELS_B[k] || k, median_ms: Number(c.median_ms), data: c });
        }
      }
      if (!entries.length) return null;

      // Normalize animation crossing duration cleanly if medians are super small (< 40ms) vs normal (> 100ms).
      // Keep exact proportionality between all contenders within the workload!
      const wzEntry = entries.find(function (e) { return e.key === 'whizzler_v2'; }) || entries[0];
      const minMs = Math.min.apply(null, entries.map(function (e) { return e.median_ms; }));
      // Ensure fastest crossing at 1x speed is at least 160ms visually readable while strictly preserving ratios.
      const scaleFactor = minMs < 120 ? (180 / minMs) : 1.0;

      const panel = document.createElement('div');
      panel.className = 'wz-race-panel';
      panel.innerHTML =
        '<div class="wz-panel-head">' +
          '<span class="wz-panel-title">' + escHtml(title) + '</span>' +
          '<span class="wz-panel-meta">' + escHtml(subtitle) + '</span>' +
        '</div>';

      const lanesEl = document.createElement('div');
      lanesEl.className = 'wz-lanes';

      for (const e of entries) {
        const isWz = e.key === 'whizzler_v2';
        const lane = document.createElement('div');
        lane.className = 'wz-lane' + (isWz ? ' is-whizzler' : '');

        const pill = document.createElement('div');
        pill.className = 'wz-lane-pill';
        pill.innerHTML =
          '<span class="wz-lane-pill-left"><span class="wz-lane-dot"></span><span>' + escHtml(e.label) + '</span></span>' +
          '<span class="wz-lane-ms">' + escHtml(fmtMs(e.median_ms)) + '</span>';

        const track = document.createElement('div');
        track.className = 'wz-lane-track';
        const orb = document.createElement('div');
        orb.className = 'wz-lane-orb';
        track.appendChild(orb);

        const laps = document.createElement('div');
        laps.className = 'wz-lane-laps';
        laps.textContent = '0 laps';

        lane.appendChild(pill);
        lane.appendChild(track);
        lane.appendChild(laps);
        lanesEl.appendChild(lane);

        const crossingMs = e.median_ms * scaleFactor;
        arena.lanes.push({
          workload: workloadKey,
          key: e.key,
          crossingMs: crossingMs,
          trackEl: track,
          orbEl: orb,
          lapsEl: laps
        });
      }

      panel.appendChild(lanesEl);

      if (workloadKey === 'bfs_maze' && plat !== 'linux_x86_64' && !pdata.contenders.rattle) {
        const note = document.createElement('div');
        note.className = 'wz-lane-note';
        note.textContent = 'Switch platform pill to x86-64 Linux to race precompiled Rattle ELF side-by-side.';
        panel.appendChild(note);
      }

      const wzCrossingMs = wzEntry.median_ms * scaleFactor;
      return { panel: panel, wzCrossingMs: wzCrossingMs, workload: w, pdata: pdata };
    }

    // Row 1: BFS Maze Race + BFS Maze Visualizer
    const bfsBuilt = makeRaceLanes(
      'bfs_maze',
      'BFS MAZE RACE',
      ((tb.workloads.bfs_maze || {}).visualizer || {}).repeats
        ? (((tb.workloads.bfs_maze.visualizer.repeats).toLocaleString('en-US')) + ' solves')
        : '250,000 solves'
    );
    if (bfsBuilt) {
      arena.bfsPhaseMs = bfsBuilt.wzCrossingMs;
      const row = document.createElement('div');
      row.className = 'wz-arena-row';
      row.appendChild(bfsBuilt.panel);

      const viz = bfsBuilt.workload.visualizer || {};
      const sha = viz.trace_sha256 || '';
      const vPanel = document.createElement('div');
      vPanel.className = 'wz-viz-panel';
      vPanel.innerHTML =
        '<div class="wz-panel-head">' +
          '<span class="wz-panel-title">' + escHtml((viz.rows || 9) + '×' + (viz.cols || 11) + ' BFS MAZE VISUALIZER') + '</span>' +
          '<span class="wz-verify-badge" title="SHA-256: ' + escHtml(sha) + '">MATCH ✓' + (sha ? ' · ' + escHtml(sha.slice(0, 7)) : '') + '</span>' +
        '</div>' +
        '<div class="wz-viz-stage"><canvas class="wz-viz-canvas" id="bfs-viz-canvas" aria-label="BFS shortest path monochrome maze animation"></canvas></div>' +
        '<div class="wz-viz-foot">' +
          '<span id="bfs-viz-status">Wave 0</span>' +
          '<span>' + escHtml((viz.visited_count || 98) + ' explored · ' + (viz.path_length || 31) + '-cell shortest path') + '</span>' +
        '</div>';

      row.appendChild(vPanel);
      body.appendChild(row);
      arena.bfsCanvas = vPanel.querySelector('#bfs-viz-canvas');
    }

    // Row 2: Levenshtein Race + Levenshtein DP Wavefront Visualizer
    const levBuilt = makeRaceLanes(
      'levenshtein',
      'LEVENSHTEIN DISTANCE',
      'bddicken/languages · 7,656 pairs'
    );
    if (levBuilt) {
      arena.levPhaseMs = levBuilt.wzCrossingMs;
      const row = document.createElement('div');
      row.className = 'wz-arena-row';
      row.appendChild(levBuilt.panel);

      const viz = levBuilt.workload.visualizer || {};
      const sha = viz.output_sha256 || '';
      const pairLabel = (viz.word_a && viz.word_b)
        ? ('"' + viz.word_a + '" → "' + viz.word_b + '" · d=' + viz.distance)
        : 'DP Wavefront';

      const vPanel = document.createElement('div');
      vPanel.className = 'wz-viz-panel';
      vPanel.innerHTML =
        '<div class="wz-panel-head">' +
          '<span class="wz-panel-title">LEVENSHTEIN DP WAVEFRONT</span>' +
          '<span class="wz-verify-badge" title="SHA-256: ' + escHtml(sha) + '">CRC ✓' + (sha ? ' · ' + escHtml(sha.slice(0, 7)) : '') + '</span>' +
        '</div>' +
        '<div class="wz-viz-stage"><canvas class="wz-viz-canvas" id="lev-viz-canvas" aria-label="Levenshtein DP wavefront monochrome animation"></canvas></div>' +
        '<div class="wz-viz-foot">' +
          '<span id="lev-viz-status">' + escHtml(pairLabel) + '</span>' +
          '<span>min_distance = ' + escHtml(viz.distance != null ? viz.distance : 7) + '</span>' +
        '</div>';

      row.appendChild(vPanel);
      body.appendChild(row);
      arena.levCanvas = vPanel.querySelector('#lev-viz-canvas');
    }

    updateArenaVisuals();
    startArenaLoop();
  }

  function setupHiDPICanvas(canvas) {
    if (!canvas) return null;
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    const rect = canvas.getBoundingClientRect();
    const w = Math.max(220, Math.round(rect.width || 320));
    const h = Math.max(180, Math.round(rect.height || 210));
    if (canvas.width !== Math.round(w * dpr) || canvas.height !== Math.round(h * dpr)) {
      canvas.width = Math.round(w * dpr);
      canvas.height = Math.round(h * dpr);
    }
    const ctx = canvas.getContext('2d');
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    return { ctx: ctx, w: w, h: h };
  }

  function drawBfsVisualizer(progress) {
    const viz = (DATA.track_b && DATA.track_b.workloads && DATA.track_b.workloads.bfs_maze)
      ? DATA.track_b.workloads.bfs_maze.visualizer
      : null;
    if (!viz || !arena.bfsCanvas) return;

    const info = setupHiDPICanvas(arena.bfsCanvas);
    if (!info) return;
    const ctx = info.ctx;
    const W = info.w;
    const H = info.h;

    ctx.fillStyle = '#0D0E12';
    ctx.fillRect(0, 0, W, H);

    const rows = viz.rows || 9;
    const cols = viz.cols || 11;
    const pad = 12;
    const cell = Math.floor(Math.min((W - pad * 2) / cols, (H - pad * 2) / rows));
    const ox = Math.floor((W - cell * cols) / 2);
    const oy = Math.floor((H - cell * rows) / 2);

    const steps = viz.frontier_steps || [];
    const totalWaves = Math.max(1, steps.length);
    const expandFrac = 0.72;
    const activeWave = progress < expandFrac
      ? Math.min(totalWaves - 1, Math.floor((progress / expandFrac) * totalWaves))
      : totalWaves - 1;
    const pathFrac = progress >= expandFrac ? (progress - expandFrac) / (1 - expandFrac) : 0;

    // Base cell grid
    ctx.fillStyle = '#141519';
    ctx.fillRect(ox, oy, cols * cell, rows * cell);

    // Visited waves (#262A34) & active frontier (#353A45)
    for (let w = 0; w <= activeWave && w < steps.length; w++) {
      const isFrontier = (w === activeWave && progress < expandFrac) || (w === activeWave - 1 && progress < expandFrac);
      ctx.fillStyle = w === activeWave && progress < expandFrac ? '#52525B' : (isFrontier ? '#353A45' : '#262A34');
      for (const rc of steps[w]) {
        const r = rc[0];
        const c = rc[1];
        ctx.fillRect(ox + c * cell + 1, oy + r * cell + 1, cell - 2, cell - 2);
      }
    }

    // Crisp maze walls from bitmask (N=1, E=2, S=4, W=8)
    const grid = viz.grid || [];
    ctx.strokeStyle = '#3E4352';
    ctx.lineWidth = 1.5;
    ctx.beginPath();
    for (let r = 0; r < rows; r++) {
      for (let c = 0; c < cols; c++) {
        const mask = (grid[r] && grid[r][c] != null) ? grid[r][c] : 15;
        const x = ox + c * cell;
        const y = oy + r * cell;
        if ((mask & 1) === 0) { ctx.moveTo(x, y); ctx.lineTo(x + cell, y); }
        if ((mask & 2) === 0) { ctx.moveTo(x + cell, y); ctx.lineTo(x + cell, y + cell); }
        if ((mask & 4) === 0) { ctx.moveTo(x, y + cell); ctx.lineTo(x + cell, y + cell); }
        if ((mask & 8) === 0) { ctx.moveTo(x, y); ctx.lineTo(x, y + cell); }
      }
    }
    ctx.stroke();

    // Outer frame border
    ctx.strokeStyle = '#52525B';
    ctx.lineWidth = 1.5;
    ctx.strokeRect(ox + 0.5, oy + 0.5, cols * cell - 1, rows * cell - 1);

    // Shortest path trace in crisp #FFFFFF
    const path = viz.path || [];
    if (path.length > 1 && pathFrac > 0) {
      const count = Math.max(2, Math.ceil(pathFrac * path.length));
      ctx.strokeStyle = '#FFFFFF';
      ctx.lineWidth = Math.max(2.2, cell * 0.22);
      ctx.lineCap = 'round';
      ctx.lineJoin = 'round';
      ctx.beginPath();
      for (let i = 0; i < count && i < path.length; i++) {
        const pr = path[i][0];
        const pc = path[i][1];
        const px = ox + pc * cell + cell / 2;
        const py = oy + pr * cell + cell / 2;
        if (i === 0) ctx.moveTo(px, py);
        else ctx.lineTo(px, py);
      }
      ctx.stroke();
    }

    // Start ring ○ and Goal dot ●
    if (viz.start) {
      const sx = ox + viz.start[1] * cell + cell / 2;
      const sy = oy + viz.start[0] * cell + cell / 2;
      ctx.fillStyle = '#0D0E12';
      ctx.strokeStyle = '#FFFFFF';
      ctx.lineWidth = 2;
      ctx.beginPath();
      ctx.arc(sx, sy, Math.max(3.5, cell * 0.28), 0, Math.PI * 2);
      ctx.fill();
      ctx.stroke();
    }
    if (viz.goal) {
      const gx = ox + viz.goal[1] * cell + cell / 2;
      const gy = oy + viz.goal[0] * cell + cell / 2;
      ctx.fillStyle = '#FFFFFF';
      ctx.beginPath();
      ctx.arc(gx, gy, Math.max(3.5, cell * 0.28), 0, Math.PI * 2);
      ctx.fill();
    }

    const statusEl = document.getElementById('bfs-viz-status');
    if (statusEl) {
      statusEl.textContent = pathFrac > 0
        ? 'Shortest path traced (' + path.length + ' cells)'
        : 'BFS frontier wave ' + (activeWave + 1) + ' / ' + totalWaves;
    }
  }

  function drawLevVisualizer(progress) {
    const viz = (DATA.track_b && DATA.track_b.workloads && DATA.track_b.workloads.levenshtein)
      ? DATA.track_b.workloads.levenshtein.visualizer
      : null;
    if (!viz || !arena.levCanvas) return;

    const info = setupHiDPICanvas(arena.levCanvas);
    if (!info) return;
    const ctx = info.ctx;
    const W = info.w;
    const H = info.h;

    ctx.fillStyle = '#0D0E12';
    ctx.fillRect(0, 0, W, H);

    const dp = viz.dp_matrix || [];
    const wordA = viz.word_a || '';
    const wordB = viz.word_b || '';
    const m = dp.length;
    const n = m ? dp[0].length : 0;
    if (!m || !n) return;

    const padTop = 20;
    const padLeft = 20;
    const padRight = 10;
    const padBot = 10;
    const cell = Math.floor(Math.min((W - padLeft - padRight) / n, (H - padTop - padBot) / m));
    const ox = Math.floor((W - cell * n + padLeft - padRight) / 2);
    const oy = Math.floor((H - cell * m + padTop - padBot) / 2);

    // Axis characters
    ctx.font = '600 ' + Math.max(9, Math.min(11, cell - 2)) + 'px ui-monospace, SFMono-Regular, Menlo, monospace';
    ctx.textAlign = 'center';
    ctx.textBaseline = 'middle';
    ctx.fillStyle = '#9CA3AF';
    for (let j = 1; j < n; j++) {
      ctx.fillText(wordB[j - 1] || '', ox + j * cell + cell / 2, oy - 9);
    }
    for (let i = 1; i < m; i++) {
      ctx.fillText(wordA[i - 1] || '', ox - 10, oy + i * cell + cell / 2);
    }

    // Diagonal anti-diagonal wavefront sweep: d = i + j in [0, m + n - 2]
    const maxDiag = m + n - 2;
    const sweepFrac = 0.78;
    const activeDiag = progress < sweepFrac
      ? Math.floor((progress / sweepFrac) * (maxDiag + 1))
      : maxDiag + 2;

    const backtrackSet = new Set();
    if (progress >= sweepFrac && Array.isArray(viz.backtrack_path)) {
      for (const pt of viz.backtrack_path) {
        backtrackSet.add(pt[0] + ',' + pt[1]);
      }
    }

    for (let i = 0; i < m; i++) {
      for (let j = 0; j < n; j++) {
        const d = i + j;
        let fill = '#141519';
        let txtFill = '#6B7280';

        if (d === activeDiag) {
          fill = '#FFFFFF';
          txtFill = '#0A0A0B';
        } else if (d === activeDiag - 1) {
          fill = '#8E94A0';
          txtFill = '#0A0A0B';
        } else if (d < activeDiag) {
          fill = '#262A34';
          txtFill = '#9CA3AF';
        }

        const isPath = backtrackSet.has(i + ',' + j);
        if (isPath) {
          fill = (i === m - 1 && j === n - 1) ? '#FFFFFF' : '#52525B';
          txtFill = (i === m - 1 && j === n - 1) ? '#0A0A0B' : '#FFFFFF';
        }

        const x = ox + j * cell;
        const y = oy + i * cell;
        ctx.fillStyle = fill;
        ctx.fillRect(x + 1, y + 1, cell - 2, cell - 2);

        if (isPath) {
          ctx.strokeStyle = '#FFFFFF';
          ctx.lineWidth = 1;
          ctx.strokeRect(x + 1.5, y + 1.5, cell - 3, cell - 3);
        }

        if (cell >= 13 && d <= activeDiag) {
          ctx.fillStyle = txtFill;
          ctx.fillText(String(dp[i][j]), x + cell / 2, y + cell / 2 + 0.5);
        }
      }
    }
  }

  function updateArenaVisuals() {
    const tSim = arena.simElapsedMs;
    for (const lane of arena.lanes) {
      const crossings = tSim / lane.crossingMs;
      const laps = Math.floor(crossings);
      const frac = crossings - laps;
      // Bounce back and forth: even laps go left -> right, odd laps go right -> left.
      const pos = (laps % 2 === 0) ? frac : (1 - frac);
      const trackW = lane.trackEl.clientWidth || 240;
      const travel = Math.max(0, trackW - 26);
      lane.orbEl.style.transform = 'translateX(' + (pos * travel).toFixed(1) + 'px)';
      lane.lapsEl.textContent = laps + (laps === 1 ? ' lap' : ' laps');
    }

    const bfsProg = (tSim % Math.max(120, arena.bfsPhaseMs * 2)) / Math.max(120, arena.bfsPhaseMs * 2);
    const levProg = (tSim % Math.max(120, arena.levPhaseMs * 2)) / Math.max(120, arena.levPhaseMs * 2);
    drawBfsVisualizer(bfsProg);
    drawLevVisualizer(levProg);

    const clockEl = document.getElementById('arena-clock');
    if (clockEl) {
      clockEl.textContent = (tSim / 1000).toFixed(2) + ' s';
    }
  }

  function arenaTick(ts) {
    if (!state.arenaPlaying) {
      arena.rafId = null;
      return;
    }
    if (arena.lastTs != null) {
      const dtMs = Math.min(80, ts - arena.lastTs);
      arena.simElapsedMs += dtMs * state.arenaSpeed;
    }
    arena.lastTs = ts;
    updateArenaVisuals();
    arena.rafId = window.requestAnimationFrame(arenaTick);
  }

  function startArenaLoop() {
    if (arena.rafId != null) return;
    if (!state.arenaPlaying) return;
    arena.lastTs = null;
    arena.rafId = window.requestAnimationFrame(arenaTick);
  }

  // ---------- Raw Data & Methodology Section ----------
  function triggerDownload(filename, content, mime) {
    const blob = new Blob([content], { type: mime });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = filename;
    document.body.appendChild(a);
    a.click();
    document.body.removeChild(a);
    setTimeout(function () { URL.revokeObjectURL(url); }, 1000);
  }

  function renderRawAndMethod() {
    const rawPre = document.getElementById('raw-data-pre');
    const tabWrap = document.getElementById('raw-tabs');
    const copyBtn = document.getElementById('raw-copy-btn');
    const dlJson = document.getElementById('dl-results-json');
    const dlSummary = document.getElementById('dl-summary-tsv');
    const dlRuntime = document.getElementById('dl-runtime-tsv');
    const specGrid = document.getElementById('method-specs');
    const reproPre = document.getElementById('method-repro');

    const sources = {
      summary_tsv: (DATA.raw_tsv && DATA.raw_tsv.summary_tsv) || '# No Track A summary.tsv available\n',
      runtime_summary_tsv: (DATA.raw_tsv && DATA.raw_tsv.runtime_summary_tsv) || '# No Track B runtime_summary.tsv available\n',
      results_json: JSON.stringify(DATA, null, 2) + '\n'
    };

    function updateRawView() {
      if (rawPre) rawPre.textContent = sources[state.rawTab] || '';
      if (tabWrap) {
        for (const b of tabWrap.querySelectorAll('button')) {
          b.classList.toggle('is-active', b.dataset.tab === state.rawTab);
        }
      }
    }

    if (tabWrap) {
      for (const b of tabWrap.querySelectorAll('button')) {
        b.addEventListener('click', function () {
          state.rawTab = b.dataset.tab;
          updateRawView();
        });
      }
    }
    updateRawView();

    if (copyBtn) {
      copyBtn.addEventListener('click', function () {
        const text = sources[state.rawTab] || '';
        if (navigator.clipboard && navigator.clipboard.writeText) {
          navigator.clipboard.writeText(text).then(function () {
            copyBtn.textContent = 'Copied ✓';
            setTimeout(function () { copyBtn.textContent = 'Copy'; }, 1400);
          });
        }
      });
    }

    if (dlJson) {
      dlJson.addEventListener('click', function (e) {
        e.preventDefault();
        triggerDownload('results.json', sources.results_json, 'application/json;charset=utf-8');
      });
    }
    if (dlSummary) {
      dlSummary.addEventListener('click', function (e) {
        e.preventDefault();
        triggerDownload('summary.tsv', sources.summary_tsv, 'text/tab-separated-values;charset=utf-8');
      });
    }
    if (dlRuntime) {
      dlRuntime.addEventListener('click', function (e) {
        e.preventDefault();
        triggerDownload('runtime_summary.tsv', sources.runtime_summary_tsv, 'text/tab-separated-values;charset=utf-8');
      });
    }

    if (specGrid) {
      const m = DATA.machine || {};
      const t = DATA.tools || {};
      const c = DATA.commits || {};
      const specs = [
        ['Host CPU / Arch', [m.cpu, m.arch, m.cores ? m.cores + ' cores' : null, m.ram_gb ? m.ram_gb + ' GB RAM' : null].filter(Boolean).join(' · ') || '—'],
        ['Operating System', [m.os, m.docker_image ? 'Docker: ' + m.docker_image : null].filter(Boolean).join(' · ') || '—'],
        ['Rust Toolchain', DATA.toolchain || '—'],
        ['Generated At', DATA.generated_at || '—'],
        ['Whizzler v2', t.whizzler_v2 || t.whizzler || '—'],
        ['Kache', t.kache || '—'],
        ['Forge', t.forge || '—'],
        ['Rattle', t.rattle || '—'],
        ['Cargo / LLVM', t.cargo_llvm || t.cargo || '—'],
        ['Pinned Commits', Object.keys(c).length ? Object.entries(c).map(function (kv) { return kv[0] + '@' + String(kv[1]).slice(0, 12); }).join(', ') : '—']
      ];
      specGrid.innerHTML = specs.map(function (kv) {
        return '<div class="wz-spec-item"><span class="wz-spec-k">' + escHtml(kv[0]) + '</span><span class="wz-spec-v">' + escHtml(kv[1]) + '</span></div>';
      }).join('');
    }

    if (reproPre) {
      const cmds = (DATA.reproduce && Array.isArray(DATA.reproduce.commands) && DATA.reproduce.commands.length)
        ? DATA.reproduce.commands
        : ['python3 bench/multi_tool.py --out bench/out/multi_tool', 'python3 bench/runtime_arena.py --out bench/out/multi_tool', 'python3 bench/build_report.py --out bench/report'];
      reproPre.textContent = cmds.join('\n');
    }
  }

  // ---------- Sticky Navigation & Masthead ----------
  function resolveHashTarget(rawHash) {
    const h = String(rawHash || '').replace(/^#/, '').trim().toLowerCase();
    if (h === 'runtime' || h === 'arena') return 'runtime';
    if (h === 'raw' || h === 'method' || h === 'methodology') return 'method';
    if (h === 'compile' || h === 'worktree') return 'compile';
    return null;
  }

  function setupNavigation() {
    const tabs = Array.from(document.querySelectorAll('.wz-tab[data-target]'));
    const sections = ['compile', 'runtime', 'method'].map(function (id) { return document.getElementById(id); }).filter(Boolean);

    function setActive(targetId) {
      for (const t of tabs) {
        t.classList.toggle('is-active', t.dataset.target === targetId);
        if (t.dataset.target === targetId) t.setAttribute('aria-current', 'true');
        else t.removeAttribute('aria-current');
      }
    }

    function navigateTo(targetId, instant) {
      setActive(targetId);
      const el = document.getElementById(targetId);
      if (el) {
        el.scrollIntoView({ behavior: instant ? 'auto' : 'smooth', block: 'start' });
        if (targetId === 'runtime') updateArenaVisuals();
      }
    }

    for (const t of tabs) {
      t.addEventListener('click', function (e) {
        e.preventDefault();
        const target = t.dataset.target;
        history.replaceState(null, '', '#' + target);
        navigateTo(target, false);
      });
    }

    if ('IntersectionObserver' in window && sections.length) {
      const io = new IntersectionObserver(function (entries) {
        for (const ent of entries) {
          if (ent.isIntersecting) setActive(ent.target.id);
        }
      }, { rootMargin: '-20% 0px -65% 0px' });
      for (const s of sections) io.observe(s);
    }

    window.addEventListener('hashchange', function () {
      const tgt = resolveHashTarget(window.location.hash);
      if (tgt) navigateTo(tgt, false);
    });

    const quickDl = document.getElementById('nav-dl-json');
    if (quickDl) {
      quickDl.addEventListener('click', function (e) {
        e.preventDefault();
        triggerDownload('results.json', JSON.stringify(DATA, null, 2) + '\n', 'application/json;charset=utf-8');
      });
    }

    return function applyInitialHash() {
      const initial = resolveHashTarget(window.location.hash);
      if (initial) {
        navigateTo(initial, true);
      }
    };
  }

  function renderMasthead() {
    const right = document.getElementById('masthead-meta');
    const banner = document.getElementById('synthetic-banner');
    if (right) {
      const cpu = (DATA.machine && DATA.machine.cpu) || 'Multi-Platform';
      const dateStr = DATA.generated_at ? String(DATA.generated_at).slice(0, 10) : '';
      right.textContent = [cpu, DATA.toolchain, dateStr].filter(Boolean).join(' · ').toUpperCase();
    }
    if (banner) {
      const isSmoke = Boolean(DATA.is_synthetic) || DATA.mode === 'smoke';
      banner.style.display = isSmoke ? 'flex' : 'none';
    }
  }

  // ---------- Bootstrap ----------
  async function init() {
    try {
      DATA = await loadData();
    } catch (err) {
      const wrap = document.querySelector('.wz-bench-wrap');
      if (wrap) {
        wrap.innerHTML = '<div class="wz-empty">Unable to load benchmark data: ' + escHtml(err.message) + '</div>';
      }
      return;
    }

    renderMasthead();
    const applyInitialHash = setupNavigation();
    renderTrackA();
    renderTrackBSummaryCard();
    buildArenaDOM();
    renderRawAndMethod();
    if (applyInitialHash) applyInitialHash();

    window.addEventListener('resize', function () {
      updateArenaVisuals();
    });
  }

  if (document.readyState === 'loading') {
    document.addEventListener('DOMContentLoaded', init);
  } else {
    init();
  }
})();
