// FleetFace AI — Pastel Bento Web Admin Dashboard (Firebase RTDB Free & Relay compatible)
const STORAGE_URL_KEY = "fleetface_cloud_url";
const STORAGE_AUTH_KEY = "fleetface_cloud_auth";

const defaultUrl = window.location.protocol.startsWith("http")
  ? `${window.location.origin}/cloud`
  : "http://127.0.0.1:8080/cloud";

let cloudBaseUrl = (localStorage.getItem(STORAGE_URL_KEY) || defaultUrl).replace(/\/+$/, "");
let cloudAuth = localStorage.getItem(STORAGE_AUTH_KEY) || "";

let state = { devices: {}, drivers: {}, shifts: {}, notifications: {}, settings: {} };
let calDate = new Date();

function buildUrl(path) {
  const clean = path.replace(/^\/+/, "");
  const q = cloudAuth ? `?auth=${encodeURIComponent(cloudAuth)}` : "";
  return `${cloudBaseUrl}/${clean}.json${q}`;
}

async function cloudGet(path) {
  const res = await fetch(buildUrl(path));
  if (!res.ok) throw new Error(`HTTP ${res.status}`);
  return await res.json();
}
async function cloudPut(path, payload) {
  const res = await fetch(buildUrl(path), {
    method: "PUT",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload)
  });
  if (!res.ok) throw new Error(`HTTP ${res.status}`);
  return await res.json();
}
async function cloudDelete(path) {
  const res = await fetch(buildUrl(path), { method: "DELETE" });
  if (!res.ok) throw new Error(`HTTP ${res.status}`);
  return true;
}

function escapeHtml(s) {
  return String(s ?? "").replace(/[&<>"']/g, c => ({"&":"&amp;","<":"&lt;",">":"&gt;","\"":"&quot;","'":"&#39;"}[c]));
}

function fmtDuration(sec) {
  sec = Math.max(0, parseInt(sec || 0, 10));
  const h = String(Math.floor(sec / 3600)).padStart(2, "0");
  const m = String(Math.floor((sec % 3600) / 60)).padStart(2, "0");
  const s = String(sec % 60).padStart(2, "0");
  return `${h}:${m}:${s}`;
}

function nowStr() {
  const d = new Date();
  const pad = n => String(n).padStart(2, "0");
  return `${d.getFullYear()}-${pad(d.getMonth()+1)}-${pad(d.getDate())} ${pad(d.getHours())}:${pad(d.getMinutes())}:${pad(d.getSeconds())}`;
}

function setConnStatus(ok, label) {
  document.getElementById("conn-dot").className = "conn-pill " + (ok ? "ok" : "err");
  document.getElementById("conn-label").textContent = label;
  document.getElementById("conn-url").textContent = cloudBaseUrl;
}

const pageTitles = {
  overview: "Xin chào, Điều hành viên 👋",
  alerts: "Cảnh báo & Quét khuôn mặt 🔔",
  drivers: "Hồ sơ Tài xế (MobileFaceNet) 👤",
  shifts: "Nhật ký Ca lái Toàn đội xe 🕒",
  settings: "Cloud Free & Tham số AI ☁️"
};

function switchPage(pageKey) {
  document.querySelectorAll(".rail-btn").forEach(b => b.classList.toggle("active", b.dataset.page === pageKey));
  document.querySelectorAll(".page").forEach(p => p.classList.toggle("active", p.id === `page-${pageKey}`));
  document.getElementById("page-title").textContent = pageTitles[pageKey] || "FleetFace AI";
}

document.querySelectorAll(".rail-btn").forEach(btn => {
  btn.addEventListener("click", () => switchPage(btn.dataset.page));
});

async function refreshAll() {
  try {
    const [devices, drivers, shifts, notifications, settings] = await Promise.all([
      cloudGet("devices"),
      cloudGet("drivers"),
      cloudGet("shifts"),
      cloudGet("notifications"),
      cloudGet("settings")
    ]);
    state.devices = devices || {};
    state.drivers = drivers || {};
    state.shifts = shifts || {};
    state.notifications = notifications || {};
    state.settings = settings || {};

    setConnStatus(true, cloudBaseUrl.includes("firebase") ? "Firebase Cloud Free" : "Cloud Relay Online");
    document.getElementById("last-sync").textContent = "Đồng bộ: " + nowStr().split(" ")[1];
    renderAll();
  } catch (err) {
    setConnStatus(false, "Mất kết nối Cloud");
  }
}

function getQuery() {
  return (document.getElementById("global-search")?.value || "").trim().toLowerCase();
}

function renderAll() {
  const q = getQuery();
  let devList = Object.values(state.devices || {});
  let drvList = Object.values(state.drivers || {});
  let shfList = Object.values(state.shifts || {});
  let ntfList = Object.values(state.notifications || {}).sort((a, b) => (b.timestamp_ms || 0) - (a.timestamp_ms || 0));

  if (q) {
    devList = devList.filter(d => JSON.stringify(d).toLowerCase().includes(q));
    drvList = drvList.filter(d => JSON.stringify(d).toLowerCase().includes(q));
    shfList = shfList.filter(s => JSON.stringify(s).toLowerCase().includes(q));
    ntfList = ntfList.filter(n => JSON.stringify(n).toLowerCase().includes(q));
  }

  const onlineBoxes = devList.filter(d => d.status === "ONLINE").length;
  const activeShifts = shfList.filter(s => s.status === "ACTIVE").length;
  const dangerAlerts = ntfList.filter(n => n.severity === "danger").length;
  const avgFps = devList.length
    ? (devList.reduce((acc, d) => acc + Number(d.fps || 0), 0) / devList.length).toFixed(1)
    : "0.0";

  document.getElementById("hero-total-count").textContent = `(${devList.length + ntfList.length})`;
  document.getElementById("hero-fps").textContent = avgFps;
  document.getElementById("hero-boxes-sub").textContent = `${onlineBoxes}/${devList.length} Android Box đang trực tuyến`;
  document.getElementById("hero-alerts-num").textContent = ntfList.length;
  document.getElementById("hero-danger-sub").textContent = `${dangerAlerts} cảnh báo bất thường cần chú ý`;

  document.getElementById("kpi-boxes").textContent = `${onlineBoxes}/${devList.length}`;
  document.getElementById("kpi-active-shifts").textContent = activeShifts;
  document.getElementById("kpi-drivers").textContent = drvList.length;
  document.getElementById("nav-alert-badge").textContent = ntfList.length;

  renderDevices(devList);
  renderRecentAlerts(ntfList.slice(0, 5));
  renderCalendar(ntfList, shfList);
  renderAlerts();
  renderDrivers(drvList);
  renderShifts();
  populateSettingsForm();
}

function renderDevices(devList) {
  const el = document.getElementById("devices-grid");
  if (!devList.length) {
    el.innerHTML = `
      <div class="vehicle-bento yellow">
        <div class="vb-top">
          <div class="vb-tag"><span class="vb-icon">🚗</span> Chưa có Android Box trực tuyến</div>
          <span class="arrow-circle" onclick="switchPage('settings')">↗</span>
        </div>
        <h3 class="vb-title">Kết nối Android Box hoặc nạp dữ liệu mẫu</h3>
        <div class="vb-meta">Mở tab Cấu hình Cloud (⚙️) để bấm "Nạp dữ liệu mẫu" hoặc cấu hình URL Cloud trên APK Android Box.</div>
        <div class="progress-track"><div class="progress-fill" style="width:12%"></div></div>
      </div>
    `;
    return;
  }

  const maxShift = Number(state.settings?.max_shift_sec || 14400);
  const colors = ["yellow", "pink", "mint", "lavender"];
  el.innerHTML = devList.map((d, idx) => {
    const pct = d.shift_active ? Math.min(100, Math.round((Number(d.shift_duration_sec || 0) / maxShift) * 100)) : 0;
    const tone = colors[idx % colors.length];
    return `
      <div class="vehicle-bento ${tone}">
        <div class="vb-top">
          <div class="vb-tag">
            <span class="vb-icon">🚘</span>
            <span>${escapeHtml(d.vehicle_plate || d.device_id)} • ${escapeHtml(d.mode || 'IDLE')}</span>
          </div>
          <span class="rating-pill">${escapeHtml(d.status || 'OFFLINE')} • ${Number(d.fps || 0).toFixed(1)} FPS</span>
        </div>
        <div class="vb-meta">Tài xế: <strong>${escapeHtml(d.current_driver || 'Chưa xác định')}</strong> • Sim ${Number(d.similarity || 0).toFixed(2)} • Liveness ${Number(d.liveness_score || 0).toFixed(2)}</div>
        <div class="vb-top">
          <h3 class="vb-title">${d.shift_active ? `Đang lái: ${fmtDuration(d.shift_duration_sec)}` : 'Chờ mở ca lái'}</h3>
          <span class="vb-meta">${pct}% giới hạn ca</span>
        </div>
        <div class="progress-track"><div class="progress-fill" style="width:${Math.max(4, pct)}%"></div></div>
      </div>
    `;
  }).join("");
}

function renderRecentAlerts(list) {
  const el = document.getElementById("recent-alerts");
  if (!list.length) {
    el.innerHTML = `<div class="schedule-pill"><div class="sched-icon">✨</div><div><div class="sched-title">Chưa có sự kiện quét nào</div><div class="sched-meta">Thông báo từ Android Box sẽ hiện tại đây</div></div></div>`;
    return;
  }
  el.innerHTML = list.map(n => {
    const iconHtml = n.snapshot_b64
      ? `<img src="${escapeHtml(n.snapshot_b64)}" alt="snap" />`
      : (n.severity === "danger" ? "🚨" : n.severity === "warning" ? "⚠️" : "✅");
    const cls = n.severity === "danger" ? "danger" : n.severity === "warning" ? "warning" : "";
    const clickAction = n.snapshot_b64
      ? `openModal('${escapeHtml(n.snapshot_b64)}','${escapeHtml(n.title)} — ${escapeHtml(n.created_at)}')`
      : `switchPage('alerts')`;
    return `
      <div class="schedule-pill ${cls}" onclick="${clickAction}">
        <div class="sched-icon">${iconHtml}</div>
        <div style="min-width:0;flex:1;">
          <div class="sched-title">${escapeHtml(n.title || n.event_type)}</div>
          <div class="sched-meta">${escapeHtml(n.vehicle_plate || n.device_id || '--')} • ${escapeHtml((n.created_at || '').split(' ')[1] || n.created_at || '')}</div>
        </div>
      </div>
    `;
  }).join("");
}

function shiftCalMonth(delta) {
  calDate = new Date(calDate.getFullYear(), calDate.getMonth() + delta, 1);
  renderCalendar(Object.values(state.notifications || {}), Object.values(state.shifts || {}));
}

function renderCalendar(ntfList, shfList) {
  const y = calDate.getFullYear();
  const m = calDate.getMonth();
  const monthNames = ["Tháng 1","Tháng 2","Tháng 3","Tháng 4","Tháng 5","Tháng 6","Tháng 7","Tháng 8","Tháng 9","Tháng 10","Tháng 11","Tháng 12"];
  document.getElementById("cal-month-label").textContent = `${monthNames[m]}, ${y}`;

  const eventDays = new Set();
  const collectDate = (s) => {
    if (!s) return;
    const part = String(s).split(" ")[0];
    const [yy, mm, dd] = part.split("-").map(Number);
    if (yy === y && mm === m + 1 && dd) eventDays.add(dd);
  };
  ntfList.forEach(n => collectDate(n.created_at));
  shfList.forEach(s => collectDate(s.start_time));

  const today = new Date();
  const isCurMonth = today.getFullYear() === y && today.getMonth() === m;
  const firstDow = (new Date(y, m, 1).getDay() + 6) % 7; // Mon=0
  const daysInMonth = new Date(y, m + 1, 0).getDate();
  const prevDays = new Date(y, m, 0).getDate();

  let html = ["T2","T3","T4","T5","T6","T7","CN"].map(d => `<div class="cal-dow">${d}</div>`).join("");
  for (let i = firstDow - 1; i >= 0; i--) {
    html += `<div class="cal-day muted">${prevDays - i}</div>`;
  }
  for (let day = 1; day <= daysInMonth; day++) {
    const isToday = isCurMonth && day === today.getDate();
    const hasEv = eventDays.has(day);
    const cls = isToday ? "today" : (hasEv ? "has-event" : "");
    html += `<div class="cal-day ${cls}">${day}</div>`;
  }
  document.getElementById("cal-grid").innerHTML = html;
}

function renderAlerts() {
  const filter = document.getElementById("alert-filter").value;
  const q = getQuery();
  let list = Object.values(state.notifications || {}).sort((a, b) => (b.timestamp_ms || 0) - (a.timestamp_ms || 0));
  if (filter !== "ALL") list = list.filter(n => n.event_type === filter);
  if (q) list = list.filter(n => JSON.stringify(n).toLowerCase().includes(q));
  const el = document.getElementById("all-alerts");
  if (!list.length) {
    el.innerHTML = `<div class="muted" style="padding:20px;">Không có cảnh báo phù hợp.</div>`;
    return;
  }
  el.innerHTML = list.map(n => `
    <div class="alert-card ${escapeHtml(n.severity || 'info')}">
      ${n.snapshot_b64 ? `<img class="alert-thumb" src="${escapeHtml(n.snapshot_b64)}" alt="snap" onclick="openModal('${escapeHtml(n.snapshot_b64)}','${escapeHtml(n.title)} — ${escapeHtml(n.created_at)}')" />` : ""}
      <div style="min-width:0;flex:1;">
        <div class="sched-title">${escapeHtml(n.title || n.event_type)}</div>
        <div class="sched-meta" style="margin:4px 0;">${escapeHtml(n.message || '')}</div>
        <div class="muted">${escapeHtml(n.vehicle_plate || n.device_id || '--')} • ${escapeHtml(n.created_at || '')}</div>
      </div>
    </div>
  `).join("");
}

function renderDrivers(drvList) {
  const tbody = document.getElementById("drivers-tbody");
  if (!drvList.length) {
    tbody.innerHTML = `<tr><td colspan="7" class="muted" style="text-align:center;">Chưa có tài xế nào trên Cloud. Hãy đăng ký từ Android Box APK.</td></tr>`;
    return;
  }
  tbody.innerHTML = drvList.map(d => {
    const dim = Array.isArray(d.embedding) ? d.embedding.length : 128;
    const avatar = d.avatar_b64 ? `<img class="avatar-sm" src="${escapeHtml(d.avatar_b64)}" alt="avt" />` : "—";
    return `
      <tr>
        <td>${avatar}</td>
        <td><code>${escapeHtml(d.driver_code)}</code></td>
        <td><strong>${escapeHtml(d.full_name)}</strong></td>
        <td>${escapeHtml(d.vehicle_assigned || 'Tất cả xe')}</td>
        <td><span class="chip lavender">${dim}-D L2 (${d.sample_count || 5} mẫu)</span></td>
        <td>${escapeHtml(d.created_at || '--')}</td>
        <td><button class="btn danger sm" onclick="deleteDriver('${escapeHtml(d.driver_code)}')">Xóa</button></td>
      </tr>
    `;
  }).join("");
}

function renderShifts() {
  const filter = document.getElementById("shift-filter").value;
  const q = getQuery();
  let list = Object.values(state.shifts || {}).sort((a, b) => String(b.start_time || "").localeCompare(String(a.start_time || "")));
  if (filter !== "ALL") list = list.filter(s => s.status === filter);
  if (q) list = list.filter(s => JSON.stringify(s).toLowerCase().includes(q));
  const tbody = document.getElementById("shifts-tbody");
  if (!list.length) {
    tbody.innerHTML = `<tr><td colspan="7" class="muted" style="text-align:center;">Chưa có ca lái nào.</td></tr>`;
    return;
  }
  tbody.innerHTML = list.map(s => `
    <tr>
      <td><code>${escapeHtml(s.id)}</code></td>
      <td>${escapeHtml(s.vehicle_plate || s.device_id || '--')}</td>
      <td><strong>${escapeHtml(s.driver_name)}</strong></td>
      <td>${escapeHtml(s.start_time)}</td>
      <td>${escapeHtml(s.end_time || '—')}</td>
      <td>${fmtDuration(s.duration_sec)}</td>
      <td><span class="chip ${s.status === 'ACTIVE' ? '' : 'yellow'}">${escapeHtml(s.status)}</span></td>
    </tr>
  `).join("");
}

let settingsLoadedOnce = false;
function populateSettingsForm() {
  if (settingsLoadedOnce) return;
  document.getElementById("inp-cloud-url").value = cloudBaseUrl;
  document.getElementById("inp-cloud-auth").value = cloudAuth;
  const s = state.settings || {};
  if (s.cosine_threshold !== undefined) document.getElementById("set-tau").value = s.cosine_threshold;
  if (s.reverify_n !== undefined) document.getElementById("set-n").value = s.reverify_n;
  if (s.voting_k !== undefined) document.getElementById("set-k").value = s.voting_k;
  if (s.cooldown_sec !== undefined) document.getElementById("set-cool").value = s.cooldown_sec;
  if (s.max_shift_sec !== undefined) document.getElementById("set-tmax").value = s.max_shift_sec;
  if (s.liveness_threshold !== undefined) document.getElementById("set-live-th").value = s.liveness_threshold;
  if (s.liveness_enabled !== undefined) document.getElementById("set-live-on").checked = Boolean(s.liveness_enabled);
  settingsLoadedOnce = true;
}

async function saveCloudConfig() {
  const url = document.getElementById("inp-cloud-url").value.trim().replace(/\/+$/, "");
  const auth = document.getElementById("inp-cloud-auth").value.trim();
  if (!url) return;
  cloudBaseUrl = url;
  cloudAuth = auth;
  localStorage.setItem(STORAGE_URL_KEY, cloudBaseUrl);
  localStorage.setItem(STORAGE_AUTH_KEY, cloudAuth);
  settingsLoadedOnce = false;
  await refreshAll();
  document.getElementById("cloud-test-msg").textContent = "Đã lưu cấu hình Cloud và đồng bộ thành công!";
}

function useLocalCloud() {
  document.getElementById("inp-cloud-url").value = defaultUrl;
  document.getElementById("inp-cloud-auth").value = "";
  saveCloudConfig();
}

async function pushAiSettings() {
  const payload = {
    cosine_threshold: parseFloat(document.getElementById("set-tau").value),
    reverify_n: parseInt(document.getElementById("set-n").value, 10),
    voting_k: parseInt(document.getElementById("set-k").value, 10),
    cooldown_sec: parseInt(document.getElementById("set-cool").value, 10),
    max_shift_sec: parseInt(document.getElementById("set-tmax").value, 10),
    liveness_threshold: parseFloat(document.getElementById("set-live-th").value),
    liveness_enabled: document.getElementById("set-live-on").checked,
    updated_at: nowStr()
  };
  await cloudPut("settings", payload);
  document.getElementById("ai-save-msg").textContent = "Đã đẩy tham số AI lên Cloud! Các Android Box sẽ tự áp dụng.";
  await refreshAll();
}

async function deleteDriver(code) {
  if (!confirm(`Xóa tài xế ${code} khỏi Cloud?`)) return;
  await cloudDelete(`drivers/${encodeURIComponent(code)}`);
  await refreshAll();
}

async function clearCloudAlerts() {
  if (!confirm("Xóa toàn bộ lịch sử cảnh báo trên Cloud?")) return;
  await cloudDelete("notifications");
  await refreshAll();
}

async function sendTestAlert() {
  const ts = Date.now();
  const id = `NT-${ts}`;
  await cloudPut(`notifications/${id}`, {
    id,
    device_id: "BOX-01",
    vehicle_plate: "51G-123.45",
    event_type: "CHECK_IN",
    severity: "success",
    title: "Kiểm tra thông báo từ Web Điều hành",
    message: "Kết nối Cloud Free ↔ App Chủ phương tiện hoạt động bình thường!",
    driver_name: "Nguyễn Văn A",
    similarity: 0.72,
    liveness_score: 0.89,
    created_at: nowStr(),
    timestamp_ms: ts
  });
  await refreshAll();
}

async function seedDemoData() {
  const ts = Date.now();
  await cloudPut("devices/BOX-01", {
    device_id: "BOX-01",
    vehicle_plate: "51G-123.45",
    status: "ONLINE",
    current_driver: "Nguyễn Văn A",
    mode: "CSRT_TRACKING",
    fps: 29.2,
    similarity: 0.74,
    liveness_score: 0.91,
    shift_active: true,
    shift_duration_sec: 4320,
    last_seen: nowStr()
  });
  await cloudPut("devices/BOX-02", {
    device_id: "BOX-02",
    vehicle_plate: "51H-886.20",
    status: "ONLINE",
    current_driver: "Trần Minh B",
    mode: "CSRT_TRACKING",
    fps: 27.8,
    similarity: 0.69,
    liveness_score: 0.86,
    shift_active: true,
    shift_duration_sec: 9850,
    last_seen: nowStr()
  });
  await cloudPut(`shifts/SH-${ts}`, {
    id: `SH-${ts}`,
    device_id: "BOX-01",
    vehicle_plate: "51G-123.45",
    driver_code: "TX-DEMO01",
    driver_name: "Nguyễn Văn A",
    start_time: nowStr(),
    end_time: "",
    duration_sec: 4320,
    status: "ACTIVE"
  });
  await sendTestAlert();
  document.getElementById("cloud-test-msg").textContent = "Đã nạp dữ liệu mẫu lên Cloud thành công!";
}

function exportShiftsCsv() {
  const rows = Object.values(state.shifts || {});
  const header = ["MaCa", "Xe_Box", "TaiXe", "BatDau", "KetThuc", "ThoiLuongGiay", "TrangThai"];
  const lines = [header.join(",")].concat(
    rows.map(s => [s.id, s.vehicle_plate || s.device_id, s.driver_name, s.start_time, s.end_time || "", s.duration_sec || 0, s.status]
      .map(v => `"${String(v ?? '').replace(/"/g, '""')}"`).join(","))
  );
  const blob = new Blob(["\uFEFF" + lines.join("\n")], { type: "text/csv;charset=utf-8;" });
  const a = document.createElement("a");
  a.href = URL.createObjectURL(blob);
  a.download = `bao_cao_ca_lai_${Date.now()}.csv`;
  a.click();
}

function openModal(src, caption) {
  document.getElementById("modal-img").src = src;
  document.getElementById("modal-caption").textContent = caption;
  document.getElementById("img-modal").classList.remove("hidden");
}
function closeModal() {
  document.getElementById("img-modal").classList.add("hidden");
}

document.getElementById("inp-cloud-url").value = cloudBaseUrl;
document.getElementById("inp-cloud-auth").value = cloudAuth;
refreshAll();
setInterval(refreshAll, 3000);
