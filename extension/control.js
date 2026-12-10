const defaults = { enabled: false, backend: 'npu', strength: 0.9, detail: 0, subtitles: 1 };
const get = (id) => document.getElementById(id);
const toggle = get('switch');

function render(settings) {
  toggle.setAttribute('aria-checked', String(settings.enabled));
  toggle.textContent = settings.enabled ? 'On' : 'Off';
  get('status').textContent = settings.enabled ? '3D is on for browser videos.' : 'Videos play normally.';
  get('backend').value = settings.backend;
  get('strength').value = settings.strength;
  const detail = get('detail');
  detail.disabled = settings.backend === 'npu';
  detail.value = settings.detail;
  if (detail.selectedIndex === -1) detail.selectedIndex = 0;
  get('subtitles').checked = Boolean(settings.subtitles);
}

async function refresh() {
  render(await chrome.storage.local.get(defaults));
  toggle.disabled = false;
}

toggle.onclick = async () => {
  toggle.disabled = true;
  try {
    const { enabled } = await chrome.storage.local.get(defaults);
    await chrome.storage.local.set({ enabled: !enabled });
    await refresh();
  } catch {
    get('status').textContent = 'Could not save. Try again.';
    toggle.disabled = false;
  }
};

get('backend').onchange = (event) => chrome.storage.local.set({ backend: event.target.value === 'cpu' ? 'cpu' : 'npu' });
get('strength').onchange = (event) => chrome.storage.local.set({ strength: Number(event.target.value), presetChanged: true });
get('detail').onchange = (event) => chrome.storage.local.set({ detail: Number(event.target.value), presetChanged: true });
get('subtitles').onchange = (event) => chrome.storage.local.set({ subtitles: Number(event.target.checked) });
get('browse').onclick = () => chrome.tabs.create({});
chrome.storage.onChanged.addListener((changes, area) => {
  if (area === 'local' && Object.keys(defaults).some((key) => key in changes)) refresh();
});
async function initialize() {
  if (new URLSearchParams(location.search).has('first-run')) {
    const settings = await chrome.storage.local.get(['enabled', 'backend']);
    const initial = {};
    if (settings.enabled === undefined) initial.enabled = true;
    if (settings.backend === undefined) initial.backend = 'npu';
    if (Object.keys(initial).length) await chrome.storage.local.set(initial);
  }
  await refresh();
}

initialize().catch(() => { get('status').textContent = 'Could not load your 3D settings.'; });
