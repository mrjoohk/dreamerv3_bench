'use strict';

// ── Chart group definitions ──────────────────────────────────────────────────
// 스케일이 다른 지표는 별도 차트로 분리 (실측 기준)
const CHART_GROUPS = [
  // ── Episode (score: -1~6 / length: 28~514 → 86× 차이) ─────────────
  {
    id: 'ep_score',
    title: 'Episode Score',
    metrics: ['episode/score'],
  },
  {
    id: 'ep_length',
    title: 'Episode Length',
    metrics: ['episode/length'],
  },

  // ── World Model Losses ─────────────────────────────────────────────
  // image: 15~434 / dyn·rep: 3~11 → 40× 차이
  {
    id: 'wm_latent',
    title: 'WM: Latent KL Losses',
    metrics: ['train/loss/dyn', 'train/loss/rep'],
  },
  {
    id: 'wm_image',
    title: 'WM: Image Reconstruction Loss',
    metrics: ['train/loss/image'],
  },
  // rew: 0~4 / con: 0~0.1 → 40× 차이
  {
    id: 'wm_rew',
    title: 'WM: Reward Loss',
    metrics: ['train/loss/rew'],
  },
  {
    id: 'wm_con',
    title: 'WM: Continuation Loss',
    metrics: ['train/loss/con'],
  },

  // ── Actor-Critic ───────────────────────────────────────────────────
  // value: 1.5~5.5 / policy+adv: 0~0.11 → 100× 차이
  {
    id: 'ac_value',
    title: 'Value Loss',
    metrics: ['train/loss/value'],
  },
  {
    id: 'ac_policy',
    title: 'Policy Loss & Advantage',
    // policy: 0~0.11 / adv: 0.005~0.08 / adv_std: 0.002~0.13 → 동일 스케일
    metrics: ['train/loss/policy', 'train/adv', 'train/adv_std'],
  },
  {
    id: 'ac_returns',
    title: 'Returns & Randomness',
    // ret: 0~0.6 / rand: 0.1~1.0 → 동일 0~1 스케일
    metrics: ['train/ret', 'train/rand/action'],
  },

  // ── Optimizer ──────────────────────────────────────────────────────
  // grad_norm: 115~2706 / param_rms: 0.03~0.04 → 67,000× 차이
  {
    id: 'opt_grad',
    title: 'Gradient Norm',
    metrics: ['train/opt/grad_norm'],
  },
  {
    id: 'opt_rms',
    title: 'Param / Update RMS',
    metrics: ['train/opt/param_rms', 'train/opt/update_rms'],
  },

  // ── Entropy ────────────────────────────────────────────────────────
  // dyn_ent·rep_ent: 24~89 / ent/action: 0.4~2.8 → 30× 차이
  {
    id: 'ent_latent',
    title: 'Latent Entropy',
    metrics: ['train/dyn_ent', 'train/rep_ent'],
  },
  {
    id: 'ent_action',
    title: 'Action Entropy',
    metrics: ['train/ent/action'],
  },

  // ── Replay Buffer ──────────────────────────────────────────────────
  // ratio: 260~520 / ram_gb: 0~3 / items: 2k~100k → 모두 다른 스케일
  {
    id: 'replay_ratio',
    title: 'Replay Ratio',
    metrics: ['replay/replay_ratio'],
  },
  {
    id: 'replay_ram',
    title: 'Replay RAM (GB)',
    metrics: ['replay/ram_gb'],
  },
  {
    id: 'replay_items',
    title: 'Replay Items',
    metrics: ['replay/items'],
  },

  // ── System Resources ───────────────────────────────────────────────
  // fps/train: 4200~4900 / fps/policy: 9~17 → 500× 차이
  {
    id: 'sys_usage',
    title: 'GPU / CPU Utilization',
    // compute·memory·cpu 모두 0~1 fraction
    metrics: [
      'usage/nvsmi/compute_avg/gpu0',
      'usage/nvsmi/memory_avg/gpu0',
      'usage/psutil/proc_cpu_usage',
    ],
  },
  {
    id: 'sys_fps_train',
    title: 'Train FPS',
    metrics: ['fps/train'],
  },
  {
    id: 'sys_fps_env',
    title: 'Env FPS',
    metrics: ['fps/policy'],
  },
];

const STATUS_CARDS = [
  { key: 'episode/score',                   label: 'Score',     fmt: v => v.toFixed(3) },
  { key: 'train/loss/image',                label: 'Img Loss',  fmt: v => v.toFixed(1) },
  { key: 'train/opt/grad_norm',             label: 'Grad Norm', fmt: v => v.toFixed(0) },
  { key: 'usage/nvsmi/compute_avg/gpu0',    label: 'GPU %',     fmt: v => (v * 100).toFixed(0) + '%' },
  { key: 'fps/train',                       label: 'FPS Train', fmt: v => v.toFixed(0) },
  { key: 'fps/policy',                      label: 'FPS Env',   fmt: v => v.toFixed(0) },
];

const COLORS = [
  '#4f8ef7', '#4caf82', '#f0c040', '#e07050', '#a066cc',
  '#40c8d0', '#e05555', '#88cc44', '#f07840', '#7090f0',
];

// ── State ────────────────────────────────────────────────────────────────────
const State = {
  runs: [],
  selectedRun: null,
  compareRuns: [],
  compareMode: false,
  lastStep: {},       // { run: step }
  allData: {},        // { run: { key: [[step, val], ...] } }
  smooth: 10,
  charts: {},         // { groupId: Chart instance }
  modalChart: null,
  pollTimer: null,
  lastUpdate: null,
};

// ── DOM refs ─────────────────────────────────────────────────────────────────
const $ = id => document.getElementById(id);

// ── Utilities ─────────────────────────────────────────────────────────────────
function shortKey(k) {
  return k.split('/').slice(-2).join('/');
}

function formatNum(v) {
  if (v === null || v === undefined) return '—';
  if (Math.abs(v) >= 1e6) return (v / 1e6).toFixed(2) + 'M';
  if (Math.abs(v) >= 1e3) return (v / 1e3).toFixed(1) + 'k';
  if (Math.abs(v) < 0.01 && v !== 0) return v.toExponential(2);
  return v.toFixed(3);
}

async function apiFetch(path) {
  const r = await fetch(path);
  if (!r.ok) throw new Error(`API ${path} → ${r.status}`);
  return r.json();
}

// ── Bootstrap ─────────────────────────────────────────────────────────────────
async function init() {
  buildChartCards();
  bindEvents();
  await refreshRunList();
  schedulePoll();
}

function buildChartCards() {
  const main = $('main');
  main.innerHTML = '';
  for (const g of CHART_GROUPS) {
    const card = document.createElement('div');
    card.className = 'chart-card';
    card.dataset.groupId = g.id;
    card.innerHTML = `<div class="chart-title">${g.title}</div><canvas id="chart-${g.id}" height="160"></canvas>`;
    card.addEventListener('click', () => openModal(g));
    main.appendChild(card);
  }
}

function bindEvents() {
  $('run-select').addEventListener('change', e => {
    selectRun(e.target.value);
  });

  $('compare-btn').addEventListener('click', () => {
    State.compareMode = !State.compareMode;
    $('compare-btn').classList.toggle('active', State.compareMode);
    renderRunList();
    refreshCharts();
  });

  $('smooth-slider').addEventListener('input', e => {
    State.smooth = parseInt(e.target.value);
    $('smooth-val').textContent = State.smooth;
    // 스무딩 변경 시 전체 데이터 재요청
    State.lastStep = {};
    State.allData = {};
    refreshCharts();
    poll();
  });

  $('modal-close').addEventListener('click', closeModal);
  $('modal-overlay').addEventListener('click', e => {
    if (e.target === $('modal-overlay')) closeModal();
  });
}

// ── Run list ──────────────────────────────────────────────────────────────────
async function refreshRunList() {
  const data = await apiFetch('/api/runs');
  State.runs = data.runs || [];

  // populate select
  const sel = $('run-select');
  const prev = sel.value;
  sel.innerHTML = '<option value="">— run 선택 —</option>';
  for (const r of State.runs) {
    const opt = document.createElement('option');
    opt.value = r.name;
    opt.textContent = r.name;
    sel.appendChild(opt);
  }
  if (prev && State.runs.find(r => r.name === prev)) {
    sel.value = prev;
  } else if (State.runs.length > 0 && !State.selectedRun) {
    sel.value = State.runs[0].name;
    State.selectedRun = State.runs[0].name;
    loadConfig(State.selectedRun);
  }

  renderRunList();
}

function renderRunList() {
  const list = $('run-list');
  list.innerHTML = '';
  for (const r of State.runs) {
    const item = document.createElement('div');
    item.className = 'run-item' + (r.name === State.selectedRun ? ' selected' : '');

    if (State.compareMode) {
      const cb = document.createElement('input');
      cb.type = 'checkbox';
      cb.checked = State.compareRuns.includes(r.name);
      cb.addEventListener('change', () => {
        if (cb.checked) {
          if (!State.compareRuns.includes(r.name)) State.compareRuns.push(r.name);
        } else {
          State.compareRuns = State.compareRuns.filter(n => n !== r.name);
        }
        refreshCharts();
      });
      item.appendChild(cb);
    }

    const nameEl = document.createElement('div');
    nameEl.style.flex = '1';
    nameEl.innerHTML = `<div class="run-name">${r.name}</div><div class="run-step">step ${r.last_step.toLocaleString()}</div>`;
    item.appendChild(nameEl);

    item.addEventListener('click', e => {
      if (e.target.type === 'checkbox') return;
      selectRun(r.name);
    });
    list.appendChild(item);
  }
}

function selectRun(name) {
  State.selectedRun = name;
  $('run-select').value = name;
  MediaState.selectedSteps = {};
  renderRunList();
  loadConfig(name);
  poll();
}

// ── Config Panel ──────────────────────────────────────────────────────────────
(function initConfigPanel() {
  const header = $('config-header');
  if (!header) return;
  header.addEventListener('click', () => {
    const body = $('config-body');
    const toggle = $('config-toggle');
    const open = body.classList.toggle('open');
    toggle.textContent = open ? '▴' : '▾';
  });
})();

async function loadConfig(run) {
  if (!run) return;
  try {
    const cfg = await apiFetch(`/api/config?run=${encodeURIComponent(run)}`);
    renderConfig(cfg);
  } catch (e) {
    // config 로드 실패 시 무시
  }
}

function renderConfig(cfg) {
  const body = $('config-body');
  if (!body) return;
  body.innerHTML = '';
  const flat = flattenObj(cfg);
  for (const [k, v] of Object.entries(flat)) {
    const row = document.createElement('div');
    row.className = 'cfg-row';
    row.innerHTML = `<span class="cfg-key" title="${k}">${k.split('.').pop()}</span><span class="cfg-val">${v}</span>`;
    body.appendChild(row);
  }
}

function flattenObj(obj, prefix = '', out = {}) {
  if (obj === null || typeof obj !== 'object' || Array.isArray(obj)) {
    out[prefix] = Array.isArray(obj) ? obj.join(', ') : String(obj);
    return out;
  }
  for (const [k, v] of Object.entries(obj)) {
    flattenObj(v, prefix ? `${prefix}.${k}` : k, out);
  }
  return out;
}

// ── Polling ───────────────────────────────────────────────────────────────────
function schedulePoll() {
  if (State.pollTimer) clearInterval(State.pollTimer);
  State.pollTimer = setInterval(poll, 5000);
}

async function poll() {
  const runsToFetch = State.compareMode
    ? [...new Set([State.selectedRun, ...State.compareRuns].filter(Boolean))]
    : (State.selectedRun ? [State.selectedRun] : []);

  if (runsToFetch.length === 0) return;

  await Promise.all(runsToFetch.map(fetchMetrics));
  await refreshLatest();
  refreshCharts();

  State.lastUpdate = Date.now();
  updateStatusText();
}

async function fetchMetrics(run) {
  const since = State.lastStep[run] || 0;
  const url = `/api/metrics?run=${encodeURIComponent(run)}&since_step=${since}&smooth=${State.smooth}`;
  const data = await apiFetch(url);

  if (!State.allData[run]) State.allData[run] = {};
  for (const [key, pts] of Object.entries(data.metrics || {})) {
    if (!State.allData[run][key]) State.allData[run][key] = [];
    State.allData[run][key].push(...pts);
  }
  if (data.last_step > (State.lastStep[run] || 0)) {
    State.lastStep[run] = data.last_step;
  }
}

async function refreshLatest() {
  if (!State.selectedRun) return;
  const data = await apiFetch(`/api/latest?run=${encodeURIComponent(State.selectedRun)}`);
  renderCards(data);
}

function updateStatusText() {
  if (!State.lastUpdate) return;
  const secs = Math.round((Date.now() - State.lastUpdate) / 1000);
  $('status-text').textContent = `Updated ${secs}s ago  |  step ${(State.lastStep[State.selectedRun] || 0).toLocaleString()}`;
}
setInterval(() => { if (State.lastUpdate) updateStatusText(); }, 1000);

// ── Status Cards ──────────────────────────────────────────────────────────────
let _prevAlertKeys = new Set();

function renderCards(latestData) {
  const container = $('cards');
  container.innerHTML = '';
  const vals = latestData.values || {};
  const alerts = latestData.alerts || {};

  for (const def of STATUS_CARDS) {
    const v = vals[def.key];
    const card = document.createElement('div');
    card.className = 'card' + (alerts[def.key] !== undefined ? ' alert' : '');
    card.innerHTML = `
      <div class="card-label">${def.label}</div>
      <div class="card-value">${v !== undefined ? def.fmt(v) : '—'}</div>
    `;
    container.appendChild(card);
  }

  // 알림 뱃지
  const alertKeys = Object.keys(alerts);
  const badge = $('alert-badge');
  if (alertKeys.length > 0) {
    badge.textContent = `⚠ ${alertKeys.length}`;
    badge.classList.remove('hidden');
  } else {
    badge.classList.add('hidden');
  }

  // 새로 발생한 알림에만 토스트 표시
  for (const key of alertKeys) {
    if (!_prevAlertKeys.has(key)) {
      showToast(key, alerts[key]);
    }
  }
  _prevAlertKeys = new Set(alertKeys);
}

function showToast(key, val) {
  const container = $('toast-container');
  const el = document.createElement('div');
  el.className = 'toast';
  el.innerHTML = `<div class="toast-title">⚠ Alert</div>${shortKey(key)}: ${formatNum(val)}`;
  container.appendChild(el);
  setTimeout(() => el.remove(), 6000);
}

// ── Charts ────────────────────────────────────────────────────────────────────
function getActiveRuns() {
  if (State.compareMode && State.compareRuns.length > 0) return State.compareRuns;
  return State.selectedRun ? [State.selectedRun] : [];
}

function buildDatasets(group) {
  const runs = getActiveRuns();
  const datasets = [];
  let colorIdx = 0;

  for (const run of runs) {
    const runData = State.allData[run] || {};
    for (const metric of group.metrics) {
      const pts = runData[metric];
      if (!pts || pts.length === 0) continue;
      const color = COLORS[colorIdx % COLORS.length];
      colorIdx++;
      const label = (runs.length > 1 ? `${run.slice(-12)}/` : '') + shortKey(metric);
      datasets.push({
        label,
        data: pts.map(([x, y]) => ({ x, y })),
        borderColor: color,
        backgroundColor: color + '22',
        borderWidth: 1.5,
        pointRadius: 0,
        tension: 0.3,
        fill: false,
      });
    }
  }
  return datasets;
}

const CHART_DEFAULTS = {
  type: 'line',
  options: {
    animation: false,
    responsive: true,
    maintainAspectRatio: true,
    interaction: { mode: 'index', intersect: false },
    plugins: {
      legend: {
        labels: { color: '#8888aa', font: { size: 10 }, boxWidth: 12 },
        position: 'bottom',
      },
      tooltip: { mode: 'index', intersect: false },
    },
    scales: {
      x: {
        type: 'linear',
        ticks: { color: '#8888aa', font: { size: 9 }, maxTicksLimit: 6,
          callback: v => v >= 1e6 ? (v/1e6).toFixed(1)+'M' : v >= 1e3 ? (v/1e3).toFixed(0)+'k' : v },
        grid: { color: '#2a2a4a' },
      },
      y: {
        ticks: {
          color: '#8888aa', font: { size: 9 }, maxTicksLimit: 5,
          callback: v => Math.abs(v) >= 1e6 ? (v/1e6).toFixed(1)+'M'
                      : Math.abs(v) >= 1e3 ? (v/1e3).toFixed(1)+'k'
                      : Math.abs(v) < 0.01 && v !== 0 ? v.toExponential(1)
                      : v.toFixed(Math.abs(v) < 1 ? 3 : 1),
        },
        grid: { color: '#2a2a4a' },
      },
    },
  },
};

function refreshCharts() {
  for (const g of CHART_GROUPS) {
    const canvasId = `chart-${g.id}`;
    const canvas = document.getElementById(canvasId);
    if (!canvas) continue;

    const datasets = buildDatasets(g);
    if (State.charts[g.id]) {
      State.charts[g.id].data.datasets = datasets;
      State.charts[g.id].update('none');
    } else {
      State.charts[g.id] = new Chart(canvas, {
        ...CHART_DEFAULTS,
        data: { datasets },
        options: JSON.parse(JSON.stringify(CHART_DEFAULTS.options)),
      });
    }
  }

  // 모달이 열려 있으면 업데이트
  if ($('modal-overlay').classList.contains('open') && State.modalChart) {
    const groupId = State.modalChart._groupId;
    const g = CHART_GROUPS.find(g => g.id === groupId);
    if (g) {
      State.modalChart.data.datasets = buildDatasets(g);
      State.modalChart.update('none');
    }
  }
}

// ── Modal ─────────────────────────────────────────────────────────────────────
function openModal(group) {
  $('modal-title').textContent = group.title;
  $('modal-overlay').classList.add('open');

  if (State.modalChart) {
    State.modalChart.destroy();
    State.modalChart = null;
  }

  const canvas = $('modal-canvas');
  const datasets = buildDatasets(group);
  const opts = JSON.parse(JSON.stringify(CHART_DEFAULTS.options));
  opts.maintainAspectRatio = false;

  State.modalChart = new Chart(canvas, {
    ...CHART_DEFAULTS,
    data: { datasets },
    options: opts,
  });
  State.modalChart._groupId = group.id;
  $('modal-canvas-wrap').style.height = '55vh';
}

function closeModal() {
  $('modal-overlay').classList.remove('open');
  if (State.modalChart) {
    State.modalChart.destroy();
    State.modalChart = null;
  }
  // Media 모달로 바뀐 경우 canvas 복원
  const wrap = $('modal-canvas-wrap');
  if (!wrap.querySelector('canvas')) {
    wrap.innerHTML = '<canvas id="modal-canvas"></canvas>';
    wrap.style.height = '';
    wrap.style.display = '';
    wrap.style.justifyContent = '';
    wrap.style.alignItems = '';
    wrap.style.padding = '';
  }
}

// ── Tab switching ─────────────────────────────────────────────────────────────
function initTabs() {
  document.querySelectorAll('.tab-btn').forEach(btn => {
    btn.addEventListener('click', () => {
      const tab = btn.dataset.tab;
      document.querySelectorAll('.tab-btn').forEach(b => b.classList.remove('active'));
      document.querySelectorAll('.tab-content').forEach(c => c.classList.remove('active'));
      btn.classList.add('active');
      document.getElementById(`tab-${tab}`).classList.add('active');
      if (tab === 'tensorboard') loadTensorBoard();
      if (tab === 'media') loadMedia();
    });
  });
}

// ── Media Tab ─────────────────────────────────────────────────────────────────
const MediaState = {
  timer: null,
  collapsedSections: new Set(),
  selectedSteps: {},   // { sectionKey: Set<step> }
};

const TAG_LABELS = {
  'epstats_policy_image':         'Episode Rollouts (policy_image)',
  'report_openloop_image':        'World Model Predictions (openloop/image)',
  'report_openloop_image_png':    'World Model Predictions — Filmstrip (PNG)',
};

const TAG_WIDTHS = {
  'report_openloop_image':     '50%',
  'report_openloop_image_png': '50%',
};

function tagLabel(tag) {
  return TAG_LABELS[tag] || tag.replace(/_/g, '/');
}

function makeMediaCard(entry, originalTag) {
  const card = document.createElement('div');
  card.className = 'gif-card';
  const img = document.createElement('img');
  img.src = entry.url;
  img.loading = 'lazy';
  img.alt = `step ${entry.step} (${entry.ext.toUpperCase()})`;
  const stepEl = document.createElement('div');
  stepEl.className = 'gif-step';
  stepEl.textContent = `step ${entry.step.toLocaleString()} (${entry.ext.toUpperCase()})`;
  card.appendChild(img);
  card.appendChild(stepEl);
  card.addEventListener('click', () => openMediaModal(entry, originalTag));
  return card;
}

function buildMediaSection(body, sectionKey, originalTag, entries, cardWidth) {
  const total = entries.length;
  const sorted = [...entries].sort((a, b) => b.step - a.step).slice(0, 50);
  if (sorted.length === 0) return;

  if (!MediaState.selectedSteps[sectionKey]) {
    MediaState.selectedSteps[sectionKey] = new Set([sorted[0].step]);
  }
  const sel = MediaState.selectedSteps[sectionKey];

  const section = document.createElement('div');
  section.className = 'media-section';

  const isCollapsed = MediaState.collapsedSections.has(sectionKey);
  const header = document.createElement('div');
  header.className = 'media-section-header';
  const countLabel = total > 50 ? `${sorted.length} / ${total}` : `${total}`;
  header.innerHTML = `<span>${tagLabel(sectionKey)} <span style="color:var(--accent)">(${countLabel})</span></span><span class="media-section-toggle">${isCollapsed ? '▾' : '▴'}</span>`;
  section.appendChild(header);

  const sectionBody = document.createElement('div');
  sectionBody.style.display = isCollapsed ? 'none' : 'block';

  // ── Step 선택 바 ──
  const selectorRow = document.createElement('div');
  selectorRow.className = 'media-step-selector';
  const labelEl = document.createElement('span');
  labelEl.className = 'step-selector-label';
  labelEl.textContent = '표시:';
  selectorRow.appendChild(labelEl);

  const allBtn = document.createElement('button');
  allBtn.className = 'step-sel-btn';
  allBtn.textContent = 'All';
  allBtn.addEventListener('click', () => { sorted.forEach(e => sel.add(e.step)); rebuildChips(); rebuildGrid(); });
  selectorRow.appendChild(allBtn);

  const noneBtn = document.createElement('button');
  noneBtn.className = 'step-sel-btn';
  noneBtn.textContent = 'None';
  noneBtn.addEventListener('click', () => { sel.clear(); rebuildChips(); rebuildGrid(); });
  selectorRow.appendChild(noneBtn);

  const chipsWrap = document.createElement('div');
  chipsWrap.className = 'step-chips';
  selectorRow.appendChild(chipsWrap);
  sectionBody.appendChild(selectorRow);

  const grid = document.createElement('div');
  grid.className = 'media-grid';
  sectionBody.appendChild(grid);

  function rebuildChips() {
    chipsWrap.innerHTML = '';
    for (const entry of sorted) {
      const chip = document.createElement('span');
      chip.className = 'step-chip' + (sel.has(entry.step) ? ' active' : '');
      chip.textContent = `step ${entry.step.toLocaleString()}`;
      chip.addEventListener('click', () => {
        sel.has(entry.step) ? sel.delete(entry.step) : sel.add(entry.step);
        chip.classList.toggle('active', sel.has(entry.step));
        rebuildGrid();
      });
      chipsWrap.appendChild(chip);
    }
  }

  function rebuildGrid() {
    grid.innerHTML = '';
    for (const entry of sorted.filter(e => sel.has(e.step))) {
      const wrap = document.createElement('div');
      wrap.style.width = cardWidth;
      wrap.appendChild(makeMediaCard(entry, originalTag));
      grid.appendChild(wrap);
    }
  }

  rebuildChips();
  rebuildGrid();

  header.addEventListener('click', () => {
    const collapsed = MediaState.collapsedSections.has(sectionKey);
    if (collapsed) {
      MediaState.collapsedSections.delete(sectionKey);
      sectionBody.style.display = 'block';
      header.querySelector('.media-section-toggle').textContent = '▴';
    } else {
      MediaState.collapsedSections.add(sectionKey);
      sectionBody.style.display = 'none';
      header.querySelector('.media-section-toggle').textContent = '▾';
    }
  });

  section.appendChild(sectionBody);
  body.appendChild(section);
}

async function loadMedia() {
  if (MediaState.timer) clearInterval(MediaState.timer);
  await refreshMedia();
  const cb = $('media-autorefresh');
  if (cb && cb.checked) {
    MediaState.timer = setInterval(refreshMedia, 30000);
  }
  cb && cb.addEventListener('change', () => {
    if (MediaState.timer) clearInterval(MediaState.timer);
    if (cb.checked) MediaState.timer = setInterval(refreshMedia, 30000);
  });
}

async function refreshMedia() {
  const run = State.selectedRun;
  const statusEl = $('media-status');
  const body = $('media-body');
  if (!run) {
    if (statusEl) statusEl.textContent = 'run을 선택하면 GIF가 표시됩니다.';
    return;
  }
  try {
    const data = await apiFetch(`/api/gifs?run=${encodeURIComponent(run)}`);
    const tags = data.tags || {};
    const tagList = Object.keys(tags);

    if (tagList.length === 0) {
      body.innerHTML = '<div class="media-empty">아직 생성된 GIF가 없습니다. 학습이 진행되면 자동으로 표시됩니다.<br><small>tb output 설정 및 report 단계 도달 필요</small></div>';
      if (statusEl) statusEl.textContent = `${run} — GIF 없음`;
      return;
    }

    body.innerHTML = '';

    // 1차: 메인 섹션 (GIF 우선, GIF 없으면 PNG)
    for (const tag of tagList) {
      const all = tags[tag];
      const gifEntries = all.filter(e => e.ext === 'gif');
      const mainEntries = gifEntries.length > 0 ? gifEntries : all.filter(e => e.ext === 'png');
      buildMediaSection(body, tag, tag, mainEntries, TAG_WIDTHS[tag] || '25%');
    }

    // 2차: PNG 전용 섹션 (GIF도 함께 있는 태그만)
    for (const tag of tagList) {
      const all = tags[tag];
      const pngEntries = all.filter(e => e.ext === 'png');
      const hasGif    = all.some(e => e.ext === 'gif');
      if (!hasGif || pngEntries.length === 0) continue;
      buildMediaSection(body, `${tag}_png`, tag, pngEntries, TAG_WIDTHS[`${tag}_png`] || '25%');
    }

    const totalSections = tagList.length + tagList.filter(t => tags[t].some(e => e.ext === 'gif') && tags[t].some(e => e.ext === 'png')).length;
    if (statusEl) statusEl.textContent = `${run} — ${totalSections}개 섹션, 갱신: ${new Date().toLocaleTimeString()}`;
  } catch (e) {
    if (statusEl) statusEl.textContent = 'GIF 목록 로드 실패';
  }
}

function openMediaModal(entry, tag) {
  $('modal-title').textContent = `${tagLabel(tag)} — step ${entry.step.toLocaleString()}`;
  $('modal-overlay').classList.add('open');
  if (State.modalChart) { State.modalChart.destroy(); State.modalChart = null; }

  const wrap = $('modal-canvas-wrap');
  wrap.innerHTML = '';
  wrap.style.height = 'auto';
  wrap.style.display = 'flex';
  wrap.style.justifyContent = 'center';
  wrap.style.alignItems = 'center';
  wrap.style.padding = '8px';

  const img = document.createElement('img');
  img.src = entry.url;
  img.style.maxWidth = '100%';
  img.style.maxHeight = '65vh';
  img.style.borderRadius = '6px';
  img.style.imageRendering = 'pixelated';
  wrap.appendChild(img);
}

let tbLoaded = false;
async function loadTensorBoard() {
  if (tbLoaded) return;
  try {
    const data = await apiFetch('/api/tbport');
    const port = data.port;
    const statusEl = $('tb-status');
    const iframe = $('tb-iframe');
    const linkEl = $('tb-newwindow');
    if (!port) {
      statusEl.textContent = 'TensorBoard를 사용할 수 없습니다. 학습 시작 후 재시도하세요.';
      return;
    }
    const url = `http://localhost:${port}`;
    linkEl.href = url;
    statusEl.textContent = `TensorBoard 연결 중 (port ${port})...`;
    iframe.src = url;
    iframe.onload = () => {
      statusEl.textContent = `TensorBoard (port ${port})`;
      tbLoaded = true;
    };
    iframe.onerror = () => {
      statusEl.textContent = `연결 실패. 직접 접속: ${url}`;
    };
  } catch (e) {
    $('tb-status').textContent = 'TensorBoard 포트 조회 실패';
  }
}

// ── Start ─────────────────────────────────────────────────────────────────────
initTabs();
init().catch(console.error);
