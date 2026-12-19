// The distributed app has no extension registry. Mount only on the Models page and
// wait for a click before loading the controls or making any requests.
import {isChinese, translator} from './i18n.js';

const t = translator(isChinese());
function attach(models) {
    if (models.querySelector('.fv-model-controls')) return;
    const open = document.createElement('button');
    open.type = 'button';
    open.className = 'fvset-button fv-model-controls';
    open.setAttribute('aria-haspopup', 'dialog');
    const label = t('Model library and cloud images', '模型库与云端图像');
    open.textContent = label;
    open.onclick = async () => {
        open.disabled = true;
        try {
            const {openModelDialog} = await import('./app_model_dialog.js');
            if (open.isConnected) openModelDialog(label);
            open.textContent = label;
        } catch {
            open.textContent = t('Could not open the model library. Retry', '模型库未能打开，点击重试');
        } finally { open.disabled = false; }
    };
    models.prepend(open);
}

function visit(root) {
    if (root.matches?.('.fvmod')) attach(root);
    else root.querySelectorAll?.('.fvmod').forEach(attach);
}
visit(document);
new MutationObserver(changes => {
    for (const change of changes) for (const node of change.addedNodes) {
        if (node.nodeType === Node.ELEMENT_NODE) visit(node);
    }
}).observe(document.body, {childList: true, subtree: true});
