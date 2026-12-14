const state = {
  managerOverrides: {},
  shelfLifeOverrides: {},
};

async function fetchOverview() {
  const res = await fetch('/api/overview');
  if (res.status === 401) {
    window.location.href = '/login';
    return;
  }
  const data = await res.json();

  const meta = data.model_metadata;
  const selected = meta.selected_model;
  const testMetrics = meta.metrics_summary.test[selected];

  document.getElementById('kpiModel').textContent = `${selected} (${meta.version})`;
  document.getElementById('kpiMae').textContent = `${testMetrics.latent_demand_mae} units`;
  document.getElementById('kpiCov').textContent = `${(meta.metrics_summary.test_interval_80_coverage * 100).toFixed(1)}%`;
  document.getElementById('kpiSavings').textContent =
    `₹${data.policy_simulation.net_savings_vs_naive_baseline_inr} (${data.policy_simulation.net_savings_vs_naive_baseline_pct}%)`;
  document.getElementById('kpiDisc').textContent = data.cleaning_summary.reconciliation_summary.DISCREPANCY || 0;

  renderPolicySimulation(data.policy_simulation);
  renderClosures(data.overrides.closure_days || []);
}

function renderPolicySimulation(sim) {
  const container = document.getElementById('policyCards');
  container.innerHTML = '';
  sim.policies.forEach((p, idx) => {
    const div = document.createElement('div');
    div.className = 'policy-card' + (idx === 2 ? ' winner' : '');
    div.innerHTML = `
      <div style="display:flex;justify-content:space-between;align-items:center;">
        <strong>${p.policy_name}</strong>
        <strong>Total Cost: ₹${p.total_mismatch_cost_inr.toLocaleString()}</strong>
      </div>
      <div class="muted" style="margin-top:0.25rem;">
        Waste: ₹${p.waste_cost_inr.toLocaleString()} (${p.total_waste_units} units) ·
        Lost Sales: ₹${p.lost_sales_cost_inr.toLocaleString()} (${p.total_shortage_units} units) ·
        Fill Rate: ${p.fill_rate_pct}% · Stockout Rate: ${p.stockout_rate_pct}%
      </div>
    `;
    container.appendChild(div);
  });

  const a = sim.cost_and_assumptions;
  const h = sim.time_horizon;
  document.getElementById('assumptionsBox').innerHTML = `
    <strong>NFR-02 Declared Horizon &amp; Assumptions:</strong> ${h.start_date} to ${h.end_date} (${h.active_days} days, ${h.active_item_slot_services} services) ·
    Shortage Multiplier: <strong>${a.shortage_penalty_multiplier}x</strong> ·
    Net Savings vs Naive Baseline: <strong>₹${sim.net_savings_vs_naive_baseline_inr} (${sim.net_savings_vs_naive_baseline_pct}%)</strong><br/>
    Waste = ${a.waste_cost_formula} | Shortage = ${a.shortage_cost_formula}
  `;
}

function renderClosures(closures) {
  const ul = document.getElementById('closureList');
  ul.innerHTML = '';
  closures.forEach((c) => {
    const li = document.createElement('li');
    li.textContent = `${c.service_date} [${c.meal_slot}] — ${c.reason} (${c.approved_by || 'Manager'})`;
    ul.appendChild(li);
  });
}

async function runForecastAndSim() {
  const errBox = document.getElementById('forecastError');
  errBox.hidden = true;
  const mult = parseFloat(document.getElementById('shortageMult').value);
  document.getElementById('shortageMultVal').textContent = `${mult.toFixed(1)}x`;

  const payload = {
    service_date: document.getElementById('fcDate').value,
    meal_slot: document.getElementById('fcSlot').value,
    day_type: document.getElementById('fcDayType').value,
    event_flag: document.getElementById('fcEvent').checked ? 1 : 0,
    exam_flag: document.getElementById('fcExam').checked ? 1 : 0,
    rain_flag: document.getElementById('fcRain').checked ? 1 : 0,
    is_closure: document.getElementById('fcClosure').checked,
    temp_c: parseFloat(document.getElementById('fcTemp').value || 27),
    shortage_penalty_multiplier: mult,
    manager_overrides: state.managerOverrides,
    shelf_life_overrides: state.shelfLifeOverrides,
  };

  const res = await fetch('/api/forecast', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(payload),
  });
  const data = await res.json();
  if (!res.ok) {
    errBox.textContent = data.error || 'Forecast error';
    errBox.hidden = false;
    return;
  }

  const tbody = document.getElementById('forecastTableBody');
  tbody.innerHTML = '';
  data.items.forEach((item) => {
    const key = `${item.item_id}__${item.meal_slot}`;
    const tr = document.createElement('tr');
    tr.innerHTML = `
      <td><strong>${item.item_name}</strong><br/><span class="muted">${item.item_id}</span></td>
      <td><strong>${item.pred_p50}</strong><br/><span class="muted">[${item.pred_p10} – ${item.pred_p90}] (±${item.pred_std})</span></td>
      <td>${(item.critical_ratio * 100).toFixed(1)}%</td>
      <td>
        <select class="shelf-select" data-item="${item.item_id}">
          <option value="1" ${item.shelf_life_slots === 1 ? 'selected' : ''}>1</option>
          <option value="2" ${item.shelf_life_slots === 2 ? 'selected' : ''}>2</option>
        </select>
      </td>
      <td><strong>${item.policy_newsvendor_qty}</strong>${item.capped_by_safety ? ' <span class="pill warn">CAP</span>' : ''}</td>
      <td><input type="number" min="0" class="override-input" data-key="${key}" placeholder="${item.policy_newsvendor_qty}" value="${item.manager_override_qty !== null ? item.manager_override_qty : ''}" /></td>
      <td>₹${item.expected_waste_cost} / ₹${item.expected_shortage_cost}<br/><span class="muted">Stockout prob ${(item.stockout_probability * 100).toFixed(1)}%</span></td>
    `;
    tbody.appendChild(tr);
  });

  document.querySelectorAll('.override-input').forEach((inp) => {
    inp.addEventListener('change', (e) => {
      const k = e.target.dataset.key;
      if (e.target.value === '') delete state.managerOverrides[k];
      else state.managerOverrides[k] = parseInt(e.target.value, 10);
      runForecastAndSim();
    });
  });

  document.querySelectorAll('.shelf-select').forEach((sel) => {
    sel.addEventListener('change', (e) => {
      state.shelfLifeOverrides[e.target.dataset.item] = parseInt(e.target.value, 10);
      runForecastAndSim();
    });
  });

  const t = data.totals;
  document.getElementById('forecastTotals').innerHTML = `
    <strong>Service Total (${t.assumptions.time_horizon}):</strong>
    Recommended = <strong>${t.recommended_prep_units}</strong> units ·
    Final (with overrides) = <strong>${t.final_prep_units}</strong> units ·
    Exp. Waste = ₹${t.expected_waste_cost} · Exp. Shortage = ₹${t.expected_shortage_cost} ·
    <span class="muted">${t.assumptions.food_safety_note}</span>
  `;

  const simRes = await fetch('/api/simulate', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ shortage_penalty_multiplier: mult, shelf_life_overrides: state.shelfLifeOverrides }),
  });
  if (simRes.ok) {
    renderPolicySimulation(await simRes.json());
  }
}

async function loadLedger(status = '') {
  const url = '/api/ledger?limit=25' + (status ? `&status=${encodeURIComponent(status)}` : '');
  const res = await fetch(url);
  const data = await res.json();
  const tbody = document.getElementById('ledgerBody');
  tbody.innerHTML = '';
  data.rows.forEach((r) => {
    const cls = r.reconciliation_status === 'PASS' ? 'pass' : (r.reconciliation_status === 'DISCREPANCY' ? 'fail' : 'warn');
    const tr = document.createElement('tr');
    tr.innerHTML = `
      <td>${r.service_date_str}</td>
      <td>${r.meal_slot}</td>
      <td>${r.item_name}</td>
      <td>${r.units_prepared}</td>
      <td>${r.units_sold}</td>
      <td>${r.leftover_units}</td>
      <td>${r.other_disposal_units} ${r.disposal_reason ? `(${r.disposal_reason})` : ''}</td>
      <td>${r.reconciliation_diff}</td>
      <td><span class="pill ${cls}">${r.reconciliation_status}</span></td>
      <td>${r.censoring_note}</td>
    `;
    tbody.appendChild(tr);
  });
}

document.getElementById('runForecastBtn').addEventListener('click', runForecastAndSim);
document.getElementById('shortageMult').addEventListener('input', () => {
  document.getElementById('shortageMultVal').textContent = `${parseFloat(document.getElementById('shortageMult').value).toFixed(1)}x`;
});
document.getElementById('shortageMult').addEventListener('change', runForecastAndSim);

document.getElementById('addClosureBtn').addEventListener('click', async () => {
  const res = await fetch('/api/closure', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({
      service_date: document.getElementById('clsDate').value,
      meal_slot: document.getElementById('clsSlot').value,
      reason: document.getElementById('clsReason').value || 'Manual manager closure override',
    }),
  });
  const data = await res.json();
  if (res.ok) renderClosures(data.closure_days);
});

document.querySelectorAll('.btn-chip').forEach((btn) => {
  btn.addEventListener('click', (e) => {
    document.querySelectorAll('.btn-chip').forEach((b) => b.classList.remove('active'));
    e.target.classList.add('active');
    loadLedger(e.target.dataset.status);
  });
});

(async () => {
  await fetchOverview();
  await runForecastAndSim();
  await loadLedger('');
})();
