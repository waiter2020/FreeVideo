import { button, card, el, field, groupHead, groupNote, row, setText } from './settings_kit.js';
import { CLOUD_IMAGE_SETTINGS_ID, cloudImageStatus, IMAGE_MODEL_CHANGED } from './image_view_models.js';
import { imageGenError } from './image_generation.js';
import { copyText } from './clipboard_text.js';

function verificationURL(value) {
    try {
        const url = new URL(value);
        if (url.protocol === 'https:' && !url.username && !url.password && !url.port
            && ['accounts.x.ai', 'auth.x.ai'].includes(url.hostname)) return url.href;
    } catch { /* an absent or malformed URL has no action */ }
    return '';
}

export function cloudImageSettings({client, t, active}) {
    const element = el('div', 'st-image-cloud'); element.id = CLOUD_IMAGE_SETTINGS_ID; element.hidden = true; element.tabIndex = -1;
    const refresh = button(t('Check status', '检查状态'));
    const signIn = button(t('Sign in to Grok', '登录 Grok'), {kind: 'fill'});
    const signOut = button(t('Sign out of Grok', '退出 Grok'));
    const grok = row({title: t('Grok account', 'Grok 账户'), end: [signIn, signOut]});
    const verify = el('a', 'st-btn is-fill', t('Open Grok sign-in', '打开 Grok 登录'));
    verify.target = '_blank'; verify.rel = 'noopener noreferrer';
    const code = el('code'), copy = button(t('Copy code', '复制验证码'));
    const device = row({title: t('Verification code', '验证码'), end: [code, copy, verify]});
    const provider = row({title: 'xAI API'});
    const key = el('input'); key.type = 'password'; key.autocomplete = 'off'; key.spellcheck = false;
    key.placeholder = t('xAI API key', 'xAI API 密钥'); key.setAttribute('aria-label', key.placeholder);
    const useKey = button(t('Use key', '使用密钥'), {kind: 'fill'}), clearKey = button(t('Clear key', '清除密钥'));
    const keyRow = row({title: t('API key', 'API 密钥'), end: [field(key, {mono: true}), useKey, clearKey], cls: 'st-cloud-key'});
    function agentAccess(backend, title) {
        const input = el('input'); input.type = 'checkbox'; input.setAttribute('aria-label', title);
        const control = row({title, end: [input]});
        input.addEventListener('change', () => void run('set_agent_access', {backend, enabled: input.checked}));
        return {input, control};
    }
    const grokAgent = agentAccess('grok-oauth', t('Allow Agents to use Grok account', '允许 Agent 使用 Grok 账户'));
    const apiAgent = agentAccess('xai-api', t('Allow Agents to use xAI API', '允许 Agent 使用 xAI API'));
    const status = el('p', 'st-state'); status.setAttribute('role', 'status'); status.hidden = true;
    element.append(groupHead(t('Cloud image models', '云端图像模型'), refresh),
        card(grok.element, device.element, grokAgent.control.element, provider.element, keyRow.element, apiAgent.control.element),
        groupNote(t('Grok sign-in uses your Grok plan. xAI API is billed separately. Cloud requests send your prompt and selected references to xAI.',
            '使用 Grok 账户登录会消耗 Grok 套餐额度。xAI API 单独计费。使用云端模型时，提示词和所选参考图会发送给 xAI。')), status);

    let rows = [], pending = '', timer = 0, disposed = false;
    const grokAccount = () => rows.find(entry => entry.id === 'grok-oauth');
    const api = () => rows.find(entry => entry.id === 'xai-api');
    function paint() {
        element.hidden = !rows.length;
        const a = grokAccount(), b = api(), signingIn = a?.auth_state === 'signing_in';
        grok.element.hidden = !a; provider.element.hidden = keyRow.element.hidden = !b;
        grokAgent.control.element.hidden = !a; apiAgent.control.element.hidden = !b;
        grokAgent.input.checked = a?.agent_enabled === true; apiAgent.input.checked = b?.agent_enabled === true;
        grokAgent.input.disabled = apiAgent.input.disabled = Boolean(pending);
        grok.sub.hidden = provider.sub.hidden = false;
        grok.sub.textContent = a?.code && !a.ready ? imageGenError(a.code, null, t) : cloudImageStatus(a);
        provider.sub.textContent = cloudImageStatus(b);
        signIn.hidden = !a || a.ready || signingIn;
        signOut.hidden = !a?.ready && !signingIn;
        setText(signOut, signingIn ? t('Cancel sign-in', '取消登录') : t('Sign out of Grok', '退出 Grok'));
        const url = verificationURL(a?.verification_uri), challenge = a?.user_code;
        const live = signingIn && url && typeof challenge === 'string' && /^[A-Za-z0-9-]{3,64}$/.test(challenge)
            && (!a.expires_at || a.expires_at > Date.now() / 1000);
        device.element.hidden = !live;
        code.textContent = live ? challenge : '';
        if (live) verify.href = url; else verify.removeAttribute('href');
        signIn.disabled = signOut.disabled = refresh.disabled = Boolean(pending);
        useKey.disabled = Boolean(pending) || !key.value.trim();
        clearKey.hidden = !b?.ready && !b?.key_set;
        clearKey.disabled = key.disabled = Boolean(pending);
        clearTimeout(timer);
        if (signingIn && !pending && active() && !disposed) timer = setTimeout(() => void run('status'), 1200);
    }
    function update(next) {
        if (!disposed && !pending && Array.isArray(next)) { rows = next; paint(); }
    }
    function message(text = '') {
        status.hidden = !text; status.classList.toggle('is-fail', Boolean(text)); status.textContent = text;
    }
    async function run(action, value = {}) {
        if (disposed || pending || !rows.length) return;
        pending = action; message(); paint();
        try {
            const reply = await client.cloudConfig(action, value);
            if (disposed) return;
            const next = reply.cloud_models;
            if (Array.isArray(next)) {
                const changed = JSON.stringify(next) !== JSON.stringify(rows);
                rows = next;
                if (action !== 'status' || changed) window.dispatchEvent(new Event(IMAGE_MODEL_CHANGED));
            }
        } catch (error) {
            if (!disposed) message(imageGenError(error?.code, null, t));
        } finally {
            pending = '';
            if (!disposed) paint();
        }
    }
    refresh.addEventListener('click', () => void run('status'));
    copy.addEventListener('click', () => { if (code.textContent) void copyText(code.textContent); });
    signIn.addEventListener('click', () => void run('login'));
    signOut.addEventListener('click', () => void run('logout'));
    clearKey.addEventListener('click', () => { key.value = ''; void run('clear_key'); });
    key.addEventListener('input', paint);
    key.addEventListener('keydown', event => { if (event.key === 'Enter' && !useKey.disabled) { event.preventDefault(); useKey.click(); } });
    useKey.addEventListener('click', () => { const entered = key.value.trim(); key.value = ''; if (entered) void run('set_key', {key: entered}); });
    return {element, update, refresh: () => run('status'), dispose() { disposed = true; clearTimeout(timer); key.value = ''; }};
}
