// The picture models, as one dropdown: the chosen model in one row (name and state), the list in a popover with
// every model in it (name, installed or the size to download, Install), room for more later. Each model is
// installed, not installed, downloading (with progress) or failed (with the reason and Retry); choosing one that is
// not installed and pressing Generate installs it first, then generates.
import { listenDialogKey } from './dialog_keys.js';
import { el, icon, t, tip, button } from './image_view_ui.js';
import { localized } from './i18n_tables.js';
import { holdNames, holdNamesIn } from './i18n.js';

export const IMAGE_MODELS = Object.freeze([
    {id: 'minimax-h3-image', name: 'MiniMax H3 Image', short: 'H3 Image'},
    {id: 'qwen-image-2.1-turbo', name: 'Qwen-Image 2.1', short: 'Qwen-Image 2.1'},
    {id: 'moss-image-sft', name: 'MOSS-Image', short: 'MOSS-Image'},
]);
export const CLOUD_IMAGE_MODELS = Object.freeze([
    {id: 'grok-oauth', name: 'Grok Imagine', short: 'Grok', cloud: true},
    {id: 'xai-api', name: 'Grok Imagine 2.0 · xAI API', short: 'xAI API', cloud: true},
]);
export const KNOWN_IMAGE_MODELS = Object.freeze([...IMAGE_MODELS, ...CLOUD_IMAGE_MODELS]);
export const CLOUD_IMAGE_SETTINGS_ID = 'fv-cloud-image-settings';
export const IMAGE_MODEL_CHANGED = 'freevideo-image-model-changed';

export function cloudImageRows(info) {
    const entries = Array.isArray(info?.cloud_models) ? info.cloud_models : [];
    return CLOUD_IMAGE_MODELS.flatMap(model => {
        return entries.some(entry => entry.id === model.id) ? [{...model, group: t('Cloud', '云端')}] : [];
    });
}

export function cloudImageStatus(row) {
    switch (row?.auth_state) {
    case 'ready': return row.id === 'xai-api' ? t('Key set for this session', '已为本次会话设置密钥') : t('Connected', '已连接');
    case 'signing_in': return t('Waiting for Grok sign-in…', '正在等待 Grok 登录…');
    case 'login_required': return t('Sign in to Grok', '请登录 Grok');
    default: return row?.ready ? t('Connected', '已连接') : row?.id === 'xai-api'
        ? t('An API key is required', '需要 API 密钥') : t('Check the Grok connection', '请检查 Grok 连接');
    }
}

export function imagePackageRows(info) {
    const entries = Array.isArray(info?.image_packages) ? info.image_packages : [];
    return IMAGE_MODELS.flatMap(base => {
        if (info?.models && !info.models.some(row => row.id === base.id && row.available !== false)) return [];
        return entries.filter(row => row?.family === base.id && typeof row.id === 'string').map(row => ({
            ...base, packageId: row.id, name: row.builtin ? base.name : (row.name || base.name), active: row.active === true,
            group: t(row.type_label || base.name, row.type_label_zh || base.name),
        }));
    });
}

export function imagePackageState(info, id, entry) {
    if (entry?.cloud) {
        const row = info?.cloud_models?.find(item => item.id === id) || {id};
        return {state: row?.ready ? 'ready' : 'configure', cloud: true, row};
    }
    const family = modelState(info, id);
    if (!entry?.packageId || family.state === 'checking' || family.state === 'unavailable') return family;
    const row = info.image_packages?.find(item => item.id === entry.packageId && item.family === id);
    if (!row || row.components_ready === false || (row.ready === false && family.state === 'ready')) return {
        ...family, state: 'unavailable', reason: t('Model package unavailable. Choose another package or repair its weights in Settings.', '模型包不可用。请选择其他模型包，或在设置中修复它的权重。'),
    };
    return family;
}

export function preferredImagePackage(info, rows, localPackage, previous) {
    if (!Array.isArray(info?.image_packages)) return null;
    if (localPackage) return rows.find(row => row.packageId === localPackage) || {...previous, packageId: localPackage};
    const offered = rows.filter(row => imagePackageState(info, row.id, row).state !== 'unavailable');
    return offered.find(row => row.active) || offered.find(row => imagePackageState(info, row.id, row).state === 'ready')
        || offered[0] || rows.find(row => row.active) || rows[0] || null;
}

// One model row from the engine's info as a state the page can draw. `info` absent: still asking.
export function modelState(info, id) {
    if (!info) return {state: 'checking'};
    const row = info.models?.find(m => m.id === id);
    if (!row || row.available === false) return {state: info.models ? 'unavailable' : 'checking'};
    if (row.ready) return {state: 'ready', row};
    // The engine is re-checking files that are already there: they are being verified, not missing.
    if (row.checking && !row.install?.state) return {state: 'downloading', row, total: row.bytes_total || 0, done: 0, fraction: 0, verifying: true, unknown: true, paused: false, rate: 0};
    const install = row.install || {};
    const total = install.total || row.bytes_total || 0, done = install.done || row.bytes_done || 0;
    const verifying = install.state === 'running' && install.phase === 'verify';
    const fraction = verifying ? (install.verify_total > 0 ? Math.min(1, (install.verify_done || 0) / install.verify_total) : 0)
        : total > 0 ? Math.min(1, done / total) : 0;
    if (row.downloading || install.state === 'running' || install.state === 'paused_for_generation')
        return {state: 'downloading', row, total, done, fraction, verifying, paused: install.state === 'paused_for_generation',
            waitsFor: install.state === 'paused_for_generation' ? install.reason || 'busy_engine' : '', rate: install.bytes_per_second || 0,
            // A setup, update or cleanup holds the installation: the download goes on by itself and cannot be asked to go on.
            locked: install.state === 'paused_for_generation' && install.reason === 'busy_setup'};
    if (install.state === 'failed')
        return {state: 'failed', row, total, done, fraction, reason: localized({en: install.message_en || '', zh: install.message_zh || ''}, t) || install.reason || ''};
    return {state: 'missing', row, total, done, fraction, resume: done > 0};
}

const gb = bytes => (bytes / 1e9).toFixed(1);
// Why a download waits, as the engine reports it: only a video or a picture being made pauses it, and the user can
// continue it at once.
// What pressing Continue download does: the download runs now, beside the video or picture being made.
export const continueUse = () => t('Download now; a video or image being made may take longer', '现在就下载；正在进行的生成可能会变慢');
export function pausedText(state) {
    return state.waitsFor === 'busy_video' ? t('Paused while a video generates; resumes after it, or continue now', '视频生成中，下载已暂停，之后自动继续，也可以现在继续下载')
        : state.waitsFor === 'busy_picture' ? t('Paused while an image is made; resumes after it, or continue now', '正在出图，下载已暂停，出完自动继续，也可以现在继续下载')
        : state.waitsFor === 'busy_setup' ? t('Paused while FreeVideo installs, updates or cleans up; resumes after it', 'FreeVideo 正在安装、更新或清理，下载已暂停，结束后自动继续')
        : t('Paused while FreeVideo uses the graphics card for another task; resumes after it, or continue now', 'FreeVideo 正在用显卡做别的任务，下载已暂停，之后自动继续，也可以现在继续下载');
}
// Checking files already on disk: a percentage only when the engine reports one.
export const verifyText = state => state.unknown ? t('Verifying', '正在校验') : t('Verifying {percent}%', '正在校验 {percent}%', { percent: Math.floor(state.fraction * 100) });
// The size to download, said once: files the video models already have are not fetched again.
export function downloadText(state) {
    if (!state.total) return t('Download needed', '需下载');
    if (state.resume) return t('{done} of {total} GB', '已下载 {done} / {total} GB', { done: gb(state.done), total: gb(state.total) });
    return t('Download needed · {total} GB', '需下载 · {total} GB', { total: gb(state.total) });
}
export function statusLine(state) {
    if (state.cloud) return cloudImageStatus(state.row);
    switch (state.state) {
    case 'ready': return t('Installed', '已安装');
    case 'downloading': return state.paused ? t('Paused', '已暂停') : state.verifying ? verifyText(state) : `${Math.floor(state.fraction * 100)}%`;
    case 'failed': return t('Download failed. Retry to continue.', '下载失败，请重试以继续。');
    case 'missing': return downloadText(state);
    case 'unavailable': return state.reason ? t('Package unavailable', '模型包不可用') : t('Needs an NVIDIA graphics card', '需要 NVIDIA 显卡');
    default: return t('Checking…', '正在检查…');
    }
}

const ICON_OF = {ready: 'check', failed: 'warn', downloading: 'down', unavailable: 'info', missing: 'cloud', checking: 'clock'};
const gbOf = state => state.total ? (state.total / 1e9).toFixed(1) : '';
const displayName = (model, state) => model?.packageId ? model.name : (state.row?.profile?.label || model.name);
function useOf(model, state) {
    if (model.cloud) {
        if (!state.row?.ready) return cloudImageStatus(state.row);
        return model.id === 'grok-oauth' ? t('Uses your Grok plan', '使用你的 Grok 套餐额度') : t('Billed to your xAI API account', '按 xAI API 账户计费');
    }
    const shared = model.id !== 'moss-image-sft';
    const size = state.total ? shared ? t('about {size} GB, files shared with video are not downloaded again', '约 {size} GB，和视频共用的文件不重复下载', { size: gbOf(state) })
        : t('about {size} GB', '约 {size} GB', { size: gbOf(state) }) : '';
    return {
        ready: model.id === IMAGE_MODELS[0].id ? t('Large, detailed images, up to 16 references', '大尺寸、细节多，最多 16 张参考图')
            : model.id === 'moss-image-sft' ? t('Images from a text prompt', '根据文字提示出图') : t('Fast images, up to 4 references', '出图快，最多 4 张参考图'),
        missing: state.row?.blocked_by ? t('Not installed: another model is downloading; this one installs after it, or when you press Generate', '未安装：另一个模型正在下载，完成后才会安装这个，也可点生成')
            : t('Not installed: Generate installs it first, {size}', '未安装：点生成会先安装，{size}', { size }),
        downloading: state.paused ? pausedText(state) : state.verifying ? (state.unknown ? t('Verifying the files; usable when done', '正在校验文件，完成后可以使用') : t('Verifying the files {percent}%; usable when done', '正在校验文件 {percent}%，完成后即可使用', { percent: Math.floor(state.fraction * 100) })) : t('Downloading {percent}%; usable when done', '正在下载 {percent}%，完成后即可使用', { percent: Math.floor((state.fraction || 0) * 100) }),
        // The engine's sentence ends with its own full stop; the other states have none, and the tips add one after it.
        failed: state.reason ? String(state.reason).replace(/[.。]\s*$/, '') : t('The download stopped; choose "Retry"', '下载已中断，请点击“重试”'),
        unavailable: state.reason || (model.id === 'moss-image-sft' ? t('MOSS-Image needs an NVIDIA graphics card, which this computer does not have. Choose another model', 'MOSS-Image 需要 NVIDIA 显卡，这台电脑没有。请选别的模型')
            : t('This model needs an NVIDIA graphics card, which this computer does not have. Choose another model', '这个模型需要 NVIDIA 显卡，这台电脑没有。请选别的模型')),
        checking: t('Asking the engine', '正在询问引擎'),
    }[state.state];
}
const actionOf = state => state.state === 'configure' ? t('Set up', '去设置') : state.locked ? '' : state.state === 'missing' ? (state.resume ? t('Resume', '继续') : t('Install', '安装')) : state.state === 'failed' ? t('Retry', '重试') : state.state === 'downloading' && state.paused ? t('Continue download', '继续下载') : state.state === 'downloading' && !state.verifying ? t('Pause', '暂停') : '';

// The picker: one row for the chosen model; the list opens below it (above when there is no room), takes the
// arrow keys, Home, End, Enter and Escape, and scrolls when there are more models than fit.
export function modelPicker({host, onPick, onInstall, onPause, models = IMAGE_MODELS, readState = modelState,
    describe = useOf, actionLabel = actionOf, labelStatus = statusLine, menuClass = ''}) {
    const root = el('div', 'fv-iv-mpick');
    const trigger = el('button', 'fv-iv-mpick-btn'); trigger.type = 'button'; trigger.setAttribute('aria-haspopup', 'listbox'); trigger.setAttribute('aria-expanded', 'false');
    const name = el('b', 'fv-iv-mpick-name'), status = el('span', 'fv-iv-mpick-status');
    trigger.append(name, status, icon('chev', 'fv-iv-mpick-chev'));
    const action = button('fv-iv-text-btn fv-iv-mpick-act'), bar = el('i', 'fv-iv-mpick-bar');
    root.append(trigger, action, bar);
    const list = el('div', 'fv-iv-mlist fv-glass fv-g3'); list.hidden = true; list.setAttribute('role', 'listbox'); list.setAttribute('aria-label', t('Model', '模型'));
    if (menuClass) list.classList.add(menuClass);
    let catalog = models, last = {info: null, chosen: '', pending: false};
    const keyOf = model => model?.packageId || model?.id || '';
    const states = () => catalog.map(model => ({model, state: readState(last.info, model.id, model)}));
    function open() {
        paintList(); list.hidden = false; trigger.setAttribute('aria-expanded', 'true');
        ((typeof host === 'function' ? host() : host) || document.body).append(list); place();
        requestAnimationFrame(() => (list.querySelector('[aria-selected=true]') || list.querySelector('[role=option]'))?.focus());
    }
    function close(focus = true) { if (list.hidden) return; list.hidden = true; trigger.setAttribute('aria-expanded', 'false'); if (focus) trigger.focus({preventScroll: true}); }
    // Fixed to the row, so the panel's clipping and scrolling never cut it.
    function place() {
        const r = root.getBoundingClientRect(), h = Math.min(list.scrollHeight, 320), below = innerHeight - r.bottom - 8;
        const width = Math.min(innerWidth - 16, Math.max(r.width, Number(root.dataset.minMenuWidth) || 0));
        list.style.left = `${Math.round(Math.max(8, Math.min(r.left, innerWidth - width - 8)))}px`; list.style.width = `${Math.round(width)}px`;
        if (below >= h || below >= r.top) { list.style.top = `${Math.round(r.bottom + 4)}px`; list.style.bottom = ''; }
        else { list.style.top = ''; list.style.bottom = `${Math.round(innerHeight - r.top + 4)}px`; }
    }
    function paintList() {
        let previous = '';
        const nodes = [];
        for (const {model, state} of states()) {
            if (model.group && model.group !== previous) { nodes.push(el('div', 'fv-iv-mgroup', model.group)); previous = model.group; }
            const key = keyOf(model);
            const row = el('div', 'fv-iv-mopt'); row.setAttribute('role', 'option'); row.tabIndex = -1; row.dataset.model = key; row.dataset.state = state.state;
            row.setAttribute('aria-selected', String(key === last.chosen)); row.setAttribute('aria-disabled', String(state.state === 'unavailable'));
            const label = displayName(model, state);
            const text = el('span', 'fv-iv-mopt-tx'); text.append(holdNamesIn(el('b', '', label)), el('small', '', labelStatus(state)));
            row.append(icon('check', 'fv-iv-mopt-mark'), text);
            const act = actionLabel(state);
            if (act) {
                const b = button('fv-iv-text-btn fv-iv-mopt-act', {label: act, name: act, use: state.paused ? continueUse() : describe(model, state)});
                b.addEventListener('click', event => { event.stopPropagation(); if (state.state === 'downloading' && !state.paused) onPause(model); else onInstall(model); close(false); });
                row.append(b);
            }
            if (state.state === 'downloading') { const p = el('i', 'fv-iv-mpick-bar'); p.style.setProperty('--p', String(state.fraction || 0)); row.append(p); }
            tip(row, holdNames(label), describe(model, state));
            row.addEventListener('click', () => { if (state.state === 'unavailable') return; onPick(model); close(); });
            nodes.push(row);
        }
        list.replaceChildren(...nodes);
    }
    trigger.addEventListener('click', () => list.hidden ? open() : close());
    listenDialogKey(trigger, 'keydown', event => { if (['ArrowDown', 'ArrowUp'].includes(event.key) && list.hidden) { event.preventDefault(); open(); } });
    listenDialogKey(list, 'keydown', event => {
        const rows = [...list.querySelectorAll('[role=option]:not([aria-disabled=true])')], at = rows.indexOf(document.activeElement);
        if (event.key === 'ArrowDown' || event.key === 'ArrowUp') { event.preventDefault(); rows[(at + (event.key === 'ArrowDown' ? 1 : -1) + rows.length) % rows.length]?.focus(); }
        else if (event.key === 'Home' || event.key === 'End') { event.preventDefault(); (event.key === 'Home' ? rows[0] : rows.at(-1))?.focus(); }
        else if ((event.key === 'Enter' || event.key === ' ') && document.activeElement?.matches('[role=option]')) { event.preventDefault(); document.activeElement.click(); }
        else if (event.key === 'Escape' || event.key === 'Tab') { if (event.key === 'Escape') { event.preventDefault(); event.stopPropagation(); } close(event.key === 'Escape'); }
    });
    const outside = event => { if (!list.hidden && !list.contains(event.target) && !root.contains(event.target)) close(false); };
    const resize = () => { if (!list.hidden) place(); };
    document.addEventListener('pointerdown', outside, true);
    addEventListener('resize', resize);
    action.addEventListener('click', () => { const model = catalog.find(m => keyOf(m) === last.chosen); if (!model) return; const state = readState(last.info, model.id, model); if (state.state === 'downloading' && !state.paused) onPause(model); else onInstall(model); });

    function paint(info, chosen, pending) {
        last = {info, chosen, pending};
        const model = catalog.find(m => keyOf(m) === chosen) || catalog[0], state = readState(info, model.id, model);
        root.dataset.state = state.state;
        const label = displayName(model, state);
        name.textContent = label; holdNamesIn(name);
        status.replaceChildren(icon(state.unknown ? 'clock' : ICON_OF[state.state] || 'cloud'), el('span', '', labelStatus(state)));
        // Closed, the row names the model only; it speaks when something needs doing (to download, downloading, failed).
        status.hidden = state.state === 'ready' || state.state === 'checking';
        tip(trigger, t('Model', '模型'), t('{name}: {state}. You can also choose another model.', '{name}：{state}。也可以换用其他模型。', { name: label, state: describe(model, state) }));
        const act = actionLabel(state); action.hidden = !act; action.replaceChildren(el('span', 'fv-iv-btn-label', act));
        if (act) tip(action, state.cloud ? act : state.paused ? t('Continue download', '继续下载') : state.state === 'downloading' ? t('Pause download', '暂停下载') : state.state === 'failed' ? t('Retry download', '重新下载') : t('Install {short}', '安装 {short}', { short: model.short }),
            state.paused ? continueUse() : describe(model, state));
        bar.hidden = state.state !== 'downloading'; bar.style.setProperty('--p', String(state.fraction || 0));
        if (!list.hidden) {
            const focused = list.contains(document.activeElement) ? document.activeElement.closest('[role=option]')?.dataset.model : '';
            paintList(); place();
            if (focused) [...list.querySelectorAll('[role=option]')].find(row => row.dataset.model === focused)?.focus({preventScroll: true});
        }
    }
    return {element: root, paint, close, setModels(next) { if (Array.isArray(next) && next.length) catalog = next; }, dispose() {
        document.removeEventListener('pointerdown', outside, true);
        removeEventListener('resize', resize);
        list.remove();
    }};
}
