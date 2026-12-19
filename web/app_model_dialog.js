import {button, el} from './settings_kit.js';
import {t} from './settings_words.js';
import {createModelControls} from './settings_model_controls.js';
import {cloudImageSettings} from './settings_image_cloud.js';
import {createImageGenClient} from './image_generation.js';

export function openModelDialog(title) {
    const dialog = el('dialog', 'fv-set fv-model-dialog');
    dialog.setAttribute('aria-label', title);
    // Settings may be opened before Studio has loaded the shared theme.
    for (const name of ['./tokens.css', './glass/settings.css']) {
        const style = el('link');
        style.rel = 'stylesheet';
        style.href = new URL(name, import.meta.url).href;
        dialog.append(style);
    }
    const pane = el('section', 'st-col st-pane'), header = el('header', 'st-ph');
    const close = button(t('Close', '关闭'), {kind: 'fill', iconName: 'x'});
    close.onclick = () => dialog.close();
    header.append(el('h1', '', title), close);
    const status = el('p', 'st-state', t('Reading model settings…', '正在读取模型设置…'));
    status.setAttribute('role', 'status');

    const fetchApi = window.fetch.bind(window);
    let token, timer, sequence = 0;
    async function request(action, value, retry = true) {
        const response = await fetchApi('/freevideo/setup' + (action ? '/' + action : ''), action ? {
            method: 'POST', headers: {'Content-Type': 'application/json', 'X-FreeVideo-Setup': token},
            body: JSON.stringify(value || {}),
        } : {cache: 'no-store'});
        if (action && response.status === 403 && retry && dialog.open) {
            token = (await request()).discovery.token;
            return request(action, value, false);
        }
        const result = await response.json();
        if (!response.ok || result.error) throw new Error(result.error || response.statusText);
        return result;
    }
    const controls = createModelControls({fetchApi, request, refresh});
    async function refresh() {
        if (!dialog.open) return;
        clearTimeout(timer);
        const current = ++sequence;
        try {
            const info = await request();
            if (!dialog.open || current !== sequence) return;
            token = info.discovery.token;
            controls.update(info, info.task?.busy);
            status.hidden = true;
            if (info.task?.busy || controls.busy()) timer = setTimeout(refresh, 750);
        } catch (error) {
            if (!dialog.open || current !== sequence) return;
            const retry = button(t('Retry', '重试'), {kind: 'fill'});
            retry.onclick = refresh;
            status.replaceChildren(error.message, ' ', retry);
            status.hidden = false;
        }
    }
    const client = createImageGenClient(fetchApi);
    const cloud = cloudImageSettings({client, t, active: () => dialog.open});
    pane.append(header, status, ...controls.video, ...controls.image, cloud.element);
    dialog.append(pane);
    dialog.addEventListener('close', () => {
        clearTimeout(timer);
        controls.dispose();
        cloud.dispose();
        dialog.remove();
    });
    document.body.append(dialog);
    dialog.showModal();
    void refresh();
    client.info().then(info => cloud.update(info.cloud_models)).catch(() => {
        if (dialog.open) pane.append(el('p', 'st-state', t('Could not read cloud image settings.', '未能读取云端图像设置。')));
    });
}
