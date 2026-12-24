// Страница моделей: таблица метрик, ошибка по горизонтам, запуск переобучения.
setupCharts();

const runsBody = document.getElementById('runs');
const thead = document.getElementById('thead');
const trainButton = document.getElementById('train');
const trainMsg = document.getElementById('train-msg');
const PALETTE = ['#A9C4B6', '#F4F7F1', '#7CC6A4', '#FFB224', '#F28F6B', '#89BDFF'];
let chart = null;
let timer = null;
const report = document.getElementById('report');
const titles = {
  seasonal_naive: 'Сезонная наивная', weekly_profile: 'Типовой профиль недели',
  gradient_boosting: 'Градиентный бустинг', horizon_blend: 'Комбинация по горизонту',
  gru: 'Нейросеть GRU', lstm: 'Нейросеть LSTM',
};
let local;
let experiment;

function showReport() {
  const historical = report.value !== 'local';
  if (trainButton) document.getElementById('retrain').hidden = historical;
  if (!historical) {
    if (local) render(local);
    return;
  }
  const w = experiment.windows[Number(report.value)];
  const baseline = w.models.seasonal_naive.mae;
  const runs = Object.entries(w.models).map(([name, metrics]) => ({
    name, title: titles[name], active: w.selected === name,
    metrics: { ...metrics, skill: 1 - metrics.mae / baseline },
  }));
  render({ runs, coverage_target: experiment.coverage_target, window: w });
}

report.addEventListener('change', showReport);
api('/static/gym.json').then(data => {
  experiment = data;
  data.windows.forEach((w, index) => {
    const date = value => value.split('-').reverse().join('.');
    report.add(new Option(`Campus Gym · ${date(w.test_start)} – ${date(w.end)}`, String(index)));
  });
}).catch(() => { document.getElementById('lead').textContent += ' Архив Campus Gym недоступен.'; });

function render(data) {
  const pill = document.getElementById('data');
  const note = document.getElementById('trained');
  const label = pill.querySelector('span');
  if (data.window) {
    const w = data.window;
    label.textContent = 'Campus Gym · открытые данные';
    note.textContent = `Архивный эксперимент. За тестовую неделю есть замеры в ${w.test_observed_steps} из 672 интервалов. Обучение 28 дней, выбор и калибровка по 7 дней. Прогноз на сутки, шаг 15 минут.`;
  } else {
    const sources = {demo: 'Имитация', video: 'Видео', import: 'Импорт'};
    const mode = data.data.sources.map(s => sources[s] || s).join(', ');
    label.textContent = data.data.rows
      ? `${mode} · ${data.data.start} – ${data.data.end} · ${data.data.rows.toLocaleString('ru-RU')} записей`
      : 'Истории пока нет';
    report.options[0].text = mode ? `Мои зоны · ${mode}` : 'Мои зоны';
    note.textContent = data.trained
      ? `Обучение от ${data.trained}. Шаг ${data.freq_minutes} минут, горизонт ${data.horizon_steps * data.freq_minutes / 60} ч. Метрики усреднены по зонам.`
      : '';
  }
  pill.className = 'pill on';
  document.getElementById('no-runs').hidden = data.runs.length > 0;
  document.getElementById('horizons').closest('section').hidden = !data.runs.length;
  if (!data.runs.length) { thead.replaceChildren(); runsBody.replaceChildren(); return; }

  const buckets = Object.keys(data.runs[0].metrics.by_horizon || {});
  thead.replaceChildren(el('tr', {},
    el('th', { text: 'Модель' }), el('th', { class: 'num', text: 'MAE выбора' }), el('th', { class: 'num', text: 'MAE' }), el('th', { class: 'num', text: 'RMSE' }),
    el('th', { class: 'num', text: 'WAPE' }),
    el('th', { class: 'num', text: 'Ширина' }),
    el('th', { class: 'num', text: `Покрытие, цель ${Math.round(data.coverage_target * 100)} %` }),
    el('th', { class: 'num', text: 'Выигрыш' })));
  const sorted = [...data.runs].sort((a, b) => a.metrics.mae - b.metrics.mae);
  runsBody.replaceChildren(...sorted.map((run) => {
    const m = run.metrics;
    const name = el('td', { text: run.title });
    if (run.active) name.append(el('span', { class: 'tag', text: data.window ? 'выбрана' : 'используется' }));
    return el('tr', { class: run.active ? 'best' : '' }, name,
      el('td', { class: 'num', text: num(m.selection_mae, 3) }),
      el('td', { class: 'num', text: num(m.mae, 3) }), el('td', { class: 'num', text: num(m.rmse, 3) }),
      el('td', { class: 'num', text: pct(m.wape, 1) }),
      el('td', { class: 'num', text: num(m.interval_width, 2) }),
      el('td', { class: 'num', text: pct(m.coverage, 1) }),
      el('td', { class: 'num', text: m.skill === undefined ? '—' : pct(m.skill, 1) }));
  }));

  const config = {
    type: 'bar',
    data: {
      labels: buckets,
      datasets: data.runs.map((run, index) => ({
        label: run.title, data: buckets.map((label) => run.metrics.by_horizon[label]),
        backgroundColor: PALETTE[index % PALETTE.length], borderRadius: 4,
      })),
    },
    options: {
      scales: {
        x: { grid: { display: false }, border: { color: COLORS.grid } },
        y: { beginAtZero: true, grid: { color: COLORS.grid }, border: { display: false },
             title: { display: true, text: 'MAE, человек' } },
      },
      plugins: {
        legend: { labels: { color: COLORS.mist, usePointStyle: true, pointStyle: 'rectRounded' } },
        tooltip: { callbacks: { label: (item) => ` ${item.dataset.label} ${num(item.raw, 3)}` } },
      },
    },
  };
  if (chart) chart.destroy();
  chart = new Chart(document.getElementById('horizons'), config);
}

function showTraining(training) {
  if (!trainMsg) return;
  const running = training.state === 'running';
  trainButton.disabled = running;
  if (training.state === 'idle') setMessage(trainMsg, '');
  else if (running) setMessage(trainMsg, `Идёт с ${training.started}. ${training.message || ''}`);
  else setMessage(trainMsg, `${training.message || ''} Завершено в ${training.finished}.`, training.state === 'error' ? 'err' : 'ok');
  if (running && !timer) timer = setInterval(load, 4000);
  if (!running && timer) { clearInterval(timer); timer = null; }
}

async function load() {
  try {
    const data = await api('/api/models');
    local = data;
    showReport();
    showTraining(data.training);
  } catch (error) {
    document.getElementById('trained').textContent = `Не удалось загрузить. ${error.message}`;
  }
}

if (trainButton) {
  trainButton.addEventListener('click', async () => {
    try {
      const training = await api('/api/admin/train', {
        method: 'POST', body: { include_neural: document.getElementById('neural').checked },
      });
      showTraining(training);
    } catch (error) {
      setMessage(trainMsg, error.message, 'err');
    }
  });
}

load();
