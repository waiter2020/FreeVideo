import assert from 'node:assert/strict';
import {readFile} from 'node:fs/promises';
import test from 'node:test';
import * as modules from 'node:module';
import {resolve} from './editor_test_hooks.mjs';
if (modules.registerHooks) modules.registerHooks({resolve});
else modules.register('./editor_test_hooks.mjs', import.meta.url);
import {mediaName, uploadMedia} from '../web/media_upload.js';
// Shown text is compared as plain text: the page holds quoted names together with marks that are not words.
import {plainText} from '../web/i18n.js';
import {outputDownloadURL, checkedDownload, anchoredNotice, unreadableVideoText} from '../web/output_download.js';
import * as studioQueue from '../web/studio_queue.js';
import {referenceInputs, mediaRows, requestRow} from '../web/prompt_references.js';
import {expandCast} from '../web/cast_mention.js';
import {cleanAudioUse, cleanOptionalPrompt, cleanOptionalWidgets, optionalInputValue} from '../web/optional_inputs.js';
import {hfModelSettings} from '../web/settings_video_models.js';
import {createModelManagement} from '../web/model_management.js';
import {createModelPackages} from '../web/model_packages.js';
import {t as settingsText} from '../web/settings_words.js';
import {activeVideoModel, applyVideoModelSnapshot, createVideoModelPicker, MODEL_PACKAGES_CHANGED,
    piVideoModeInfo, piVideoProblem, sameVideoChoice} from '../web/video_model.js';
import {imagePackageRows, imagePackageState, preferredImagePackage} from '../web/image_view_models.js';
import {piVideoPacks} from '../web/pi_video_packs.js';

class Element {
    constructor(tag) {
        this.tag = tag; this.children = []; this.dataset = {}; this.attributes = {};
        const classes = new Set();
        this.classList = {toggle(name, force) {
            const enabled = force ?? !classes.has(name);
            if (enabled) classes.add(name); else classes.delete(name);
            return enabled;
        }, add(...names) { names.forEach(name => classes.add(name)); }, remove(...names) { names.forEach(name => classes.delete(name)); },
            contains: name => classes.has(name)};
        this.style = {setProperty(name, value) { this[name] = value; }}; this.offsetHeight = 66;
    }
    append(...children) { for (const child of children) { child.parentNode = this; this.children.push(child); } }
    after(...children) {
        if (!this.parentNode) return;
        const parent = this.parentNode, index = parent.children.indexOf(this);
        for (const child of children) { child.remove?.(); child.parentNode = parent; }
        parent.children.splice(index + 1, 0, ...children);
    }
    remove() { if (this.parentNode) this.parentNode.children = this.parentNode.children.filter(child => child !== this); this.parentNode = null; }
    prepend(...children) { this.children.unshift(...children); }
    replaceChildren(...children) { this.children = [...children]; }
    setAttribute(name, value) { this.attributes[name] = value; }
    removeAttribute(name) { delete this.attributes[name]; }
    addEventListener() {}
    removeEventListener() {}
    focus() {}
    querySelector() { return null; }
    querySelectorAll() { return []; }
    getClientRects() { return this.unrendered ? [] : [{}]; }
    get childElementCount() { return this.children.length; }
    click() { this.clicked = true; }
    showModal() { this.open = true; }
    close() { this.open = false; this.onclose?.(); }
}

globalThis.__permissionAsks = [];
test('main browser entry registers both views and preserves node hooks', async t => {
    const extensions = [], opened = [], installed = [], events = new EventTarget();
    const issueURLs = [];
    let whatsNewInFront, refreshed = 0, compatibilityChecks = 0, updateChecks = 0, doneNotifyStarts = 0, whatsNewStarts = 0, rememberedView = null;
    const openingEvents = [];
    let restoreReleases = 0;
    let launchReady = null;
    const opening = {setName: name => openingEvents.push(['name', name]), cover: () => openingEvents.push(['cover']), finish: () => openingEvents.push(['finish'])};
    const casts = [];
    let progressView, progressOptions, realProgressFactory, studioView, doneNotifyOptions;
    const app = {
        registerExtension(extension) { extensions.push(extension); },
        graph: {extra: {freevideo_studio: true}, _nodes: [], getNodeById() {}},
    };
    const api = Object.assign(events, {apiURL: value => value});
    const document = {head: new Element('head'), body: new Element('body'), createElement: tag => new Element(tag),
        createElementNS: (namespaceURI, tag) => Object.assign(new Element(tag), {namespaceURI}),
        createRange: () => ({createContextualFragment: () => new Element('span')})};
    const dependencies = {
        app, api, mediaName, uploadMedia, outputDownloadURL, checkedDownload, anchoredNotice, unreadableVideoText, ...studioQueue, referenceInputs, mediaRows, expandCast, cleanAudioUse, cleanOptionalPrompt, cleanOptionalWidgets, optionalInputValue,
        createCastLibrary: options => {
            // notice: the could-not-read line the real library returns for the page to place.
            const cast = {element: new Element('cast'), notice: new Element('notice'), options, destroyed: false, destroy() { this.destroyed = true; }};
            casts.push(cast); return cast;
        },
        secondPassAction: () => new Element('button'),
        createErrorPanel: () => ({element: new Element('error'), show() {}, clear() {}}),
        createErrorReport: () => ({}), adviceFor: () => ({advice: {}}),
        errorText: value => String(value),
        openStudio: node => { opened.push(node); return studioView; },
        loraPanel: () => () => {}, loraWarning: () => 'LoRA warning',
        createGenerationProgress: (_t, _now, options) => {
            if (realProgressFactory) {
                progressView = realProgressFactory(_t, _now, options);
                return progressView;
            }
            progressOptions = options;
            progressView = {element: new Element('progress'), stall: new Element('stall'), report: new Element('report'),
                updateReport() {}, update() {}, hide() {}, dispose() {}, noticeCount: () => 0,
                stallShown: () => !progressView.stall.hidden, percentShown: () => progressView.percent !== false};
            progressView.stall.hidden = true; progressView.report.hidden = true;
            return progressView;
        },
        referenceTrimText: row => `trimmed ${row.kind} ${row.number}`,
        thermalText: thermal => `thermal ${thermal.sm_clock_mean_mhz}`,
        powerLimitText: limit => `power ${limit.sm_clock_mean_mhz}`,
        sharedGpuText: shared => `shared GPU ${shared.other_mean_percent}%`,
        encoderFileText: file => `encoder ${file.sizes.join(' / ')} GiB`,
        encoderFilePath: file => file?.offline_installation ? file.path || '' : '',
        createProgressConnection: () => ({start() {}, refresh() {}, reset() {}}),
        notifyCompatibility: async () => { compatibilityChecks++; },
        startUpdateChecks: () => { updateChecks++; }, productVersion: () => '0.5.0', setNewsWaiting: () => {},
        startWhatsNew: options => { whatsNewStarts++; whatsNewInFront = options.inFront; },
        startWhiteboxWorker: () => ({stop() {}}),
        startDoneNotify: options => { doneNotifyStarts++; doneNotifyOptions = options; },
        installNavigation: callback => installed.push(callback),
        refreshNavigation: () => refreshed++, preferredView: () => rememberedView,
        beginWorkspaceRestore: () => { openingEvents.push(['begin']); return opening; }, finishWorkspaceRestore: () => { restoreReleases++; }, waitForLauncherRestore: () => launchReady,
        attachReferencePicker() {}, referenceItems: () => [], syncReferencePrompt() {}, requestRow,
        shareButton: () => new Element('button'), reportFileName: () => 'FreeVideo-report-20261008-101530.json',
        rememberPromptDraft() {}, savePromptDraft: async () => false, openImageEditor: async () => null, icon: () => '',
        AUDIO_USE: {reference: 'reference', original: 'original'}, usesOriginal: row => row?.use === 'original', checkOriginal: async () => ({ok: true}),
        checkedLength: () => null, failureText: () => '', multipleText: () => '', createUseSwitch: () => globalThis.document.createElement('div'), originalBlocked: () => false, stuckText: () => '', liftBlock: () => ({ok: true, note: ''}),
    };
    const previous = new Map();
    for (const [name, value] of Object.entries({
        document, navigator: {language: 'en'}, window: events, open: url => issueURLs.push(new URL(url)), addEventListener: (type, fn, options) => events.addEventListener(type, fn, options),
        getComputedStyle: element => ({marginTop: '8px', marginBottom: '8px', display: element.hidden ? 'none' : 'block', ...element.style}),
        CustomEvent: class extends Event { constructor(name, options) { super(name); this.detail = options?.detail; } },
        requestAnimationFrame: callback => callback(), __freevideoEntryTest: dependencies,
    })) {
        previous.set(name, Object.getOwnPropertyDescriptor(globalThis, name));
        Object.defineProperty(globalThis, name, {value, configurable: true});
    }
    try {
        let source = await readFile(new URL('../web/freevideo.js', import.meta.url), 'utf8');
        // has_mirror.js keeps CSS state attributes on live DOM nodes and installs itself on import (a MutationObserver on the
        // whole document); this test's document is a stub, and what it checks (registration and node hooks) does not use it.
        source = source.replace("import './has_mirror.js';", '');
        source = source.replace("import { beginWorkspaceRestore, finishWorkspaceRestore, waitForLauncherRestore } from './workspace_restore.js';", 'const {beginWorkspaceRestore,finishWorkspaceRestore,waitForLauncherRestore} = globalThis.__freevideoEntryTest;');
        source = source.replace("import { openEditorView } from './editor_loader.js';", 'const openEditorView = (...args) => globalThis.__freevideoEntryTest.openEditorView?.(...args);');
        source = source.replace("from './issue_button.js'", `from '${new URL('../web/issue_button.js', import.meta.url).href}'`);
        source = source.replace("from './user_message.js'", `from '${new URL('../web/user_message.js', import.meta.url).href}'`);
        source = source.replace("from './prompt_sections.js'", `from '${new URL('../web/prompt_sections.js', import.meta.url).href}'`);
        // The play bar draws into a real document (and its menu module adds a sheet on import); what is checked here is
        // registration and node hooks, so a bar that draws nothing stands in.
        source = source.replace("import { attach as attachPlayer } from './glass/player_bar.js';", 'const attachPlayer = () => ({element: {classList: {add() {}}}, detach() {}});');
        source = source.replace("import { enlarged, toggleEnlarge } from './video_enlarge.js';", 'const enlarged = () => false, toggleEnlarge = () => {};');
        source = source.replace("from './fv_select.js'", `from '${new URL('../web/fv_select.js', import.meta.url).href}'`);
        source = source.replace("from './tip_words.js'", `from '${new URL('../web/tip_words.js', import.meta.url).href}'`);
        // i18n.js decides the page's language once, when it loads (as a page does on each load). Each round below sets
        // navigator.language and loads freevideo.js again, so it gets an i18n.js of its own, read under that language;
        // a single shared one would keep the system language Node started with (LANG=zh_CN gave the zh rules in en rounds).
        const i18nHref = new URL('../web/i18n.js', import.meta.url).href;
        source = source.replace("from './i18n.js'", `from '${i18nHref}'`);
        const withLanguage = text => text.replaceAll(`from '${i18nHref}'`, `from '${i18nHref}?navigator=${encodeURIComponent(globalThis.navigator.language)}'`);
        source = source.replace("from './cut_tip.js'", `from '${new URL('../web/cut_tip.js', import.meta.url).href}'`);
        source = source.replace("from './middle_frames.js'", `from '${new URL('../web/middle_frames.js', import.meta.url).href}'`);
        source = source.replace("from './workflow_drafts.js'", `from '${new URL('../web/workflow_drafts.js', import.meta.url).href}'`);
        // The storage mirror wraps the page's localStorage; here each load only says it was asked to (user_store_mirror.mjs tests it).
        source = source.replace("import { installMirror } from './user_store_mirror.js';", 'const installMirror = () => { globalThis.__freevideoEntryTest.mirrors = (globalThis.__freevideoEntryTest.mirrors || 0) + 1; };');
        source = source
            .replace("import { createErrorPanel, errorText, createErrorReport, adviceFor } from './error_panel.js';", 'const {createErrorPanel,errorText,createErrorReport,adviceFor} = globalThis.__freevideoEntryTest;')
            .replace('import { app } from "../../scripts/app.js";', 'const {app} = globalThis.__freevideoEntryTest;')
            .replace('import { api } from "../../scripts/api.js";', 'const {api} = globalThis.__freevideoEntryTest;')
            .replace("import { openStudio, loraPanel, loraWarning } from \"./studio.js\";", 'const {openStudio,loraPanel,loraWarning} = globalThis.__freevideoEntryTest;')
            .replace("import { createGenerationProgress, referenceTrimText, thermalText, powerLimitText, sharedGpuText, keepSoundText, encoderFileText, encoderFilePath } from './generation_progress.js';", 'const {createGenerationProgress,referenceTrimText,thermalText,powerLimitText,sharedGpuText,encoderFileText,encoderFilePath} = globalThis.__freevideoEntryTest; const keepSoundText = () => "";')
            .replace("import { createProgressConnection } from './progress_connection.js';", 'const {createProgressConnection} = globalThis.__freevideoEntryTest;')
            .replace("import { notifyCompatibility } from './compatibility.js';", 'const {notifyCompatibility} = globalThis.__freevideoEntryTest;')
            .replace("import { startWhiteboxWorker } from './whitebox_worker.js';", 'const {startWhiteboxWorker} = globalThis.__freevideoEntryTest;')
            // Whatever names the page takes from the updates module come from the stub (the list changes with the page).
            .replace(/import\s*\{([^}]*)\}\s*from\s*'\.\/updates\.js';/, (_, names) => `const {${names}} = globalThis.__freevideoEntryTest;`)
            .replace("import { startWhatsNew } from './whatsnew.js';", 'const {startWhatsNew} = globalThis.__freevideoEntryTest;')
            .replace("import { startDoneNotify, askDesktopPermission, DESKTOP_SETTING } from './done_notify.js';", 'const {startDoneNotify} = globalThis.__freevideoEntryTest; const askDesktopPermission = (...args) => globalThis.__permissionAsks.push(args); const DESKTOP_SETTING = "FreeVideo.DoneNotify.Desktop";')
            .replace("import { attachReferencePicker, referenceItems, syncReferencePrompt, referenceInputs, mediaRows, mediaNodeOf, withoutReferenceGaps, requestRow } from './prompt_references.js';", 'const {attachReferencePicker,referenceItems,syncReferencePrompt,referenceInputs,mediaRows,requestRow} = globalThis.__freevideoEntryTest; const mediaNodeOf = () => null; const withoutReferenceGaps = text => text;')
            .replace("import { timedText } from './timed_prompt.js';", 'const timedText = text => text;')
            .replace("import { openReferenceMenu } from './image_library.js';", 'const openReferenceMenu = () => {};')
            .replace("import { pinSoon } from './private_pin.js';", 'const pinSoon = () => {};')
            .replace("import { expandCast } from './cast_mention.js';", 'const {expandCast} = globalThis.__freevideoEntryTest;')
            .replace("import { outputDownloadURL, checkedDownload, anchoredNotice, unreadableVideoText } from './output_download.js';", 'const {outputDownloadURL, checkedDownload, anchoredNotice, unreadableVideoText} = globalThis.__freevideoEntryTest;')
            .replace("import { shareButton } from './share.js';", 'const {shareButton} = globalThis.__freevideoEntryTest;')
            .replace("import { reportFileName } from './report_issue.js';", 'const {reportFileName} = globalThis.__freevideoEntryTest;')
            .replace("import { rememberPromptDraft, savePromptDraft, trackPromptDraft, watchPromptHistory, promptHistoryRestoring } from './prompt_draft.js';", 'const {rememberPromptDraft,savePromptDraft} = globalThis.__freevideoEntryTest; const trackPromptDraft = () => {}; const watchPromptHistory = () => {}; const promptHistoryRestoring = () => false;')
            .replace("import { cleanOptionalWidgets, cleanOptionalPrompt, optionalInputValue, cleanAudioUse } from './optional_inputs.js';", 'const {cleanOptionalWidgets,cleanOptionalPrompt,optionalInputValue,cleanAudioUse} = globalThis.__freevideoEntryTest;')
            // The queue helpers come from the real module whatever names the page imports: matched by the module, not
            // by the list of names, which changes with the page.
            .replace(/import\s*\{([^}]*)\}\s*from\s*'\.\/studio_queue\.js';/, (_, names) => `const {${names}} = globalThis.__freevideoEntryTest;`)
            .replace("import { secondPassAction } from './result_actions.js';", 'const {secondPassAction} = globalThis.__freevideoEntryTest;')
            .replace("import { openImageEditor, icon } from './image_editor.js';", 'const {openImageEditor,icon} = globalThis.__freevideoEntryTest;')
            .replace("import { installNavigation, refreshNavigation, preferredView, collapseWorkspaces, openImage } from './view_navigation.js';", 'const {installNavigation,refreshNavigation,preferredView} = globalThis.__freevideoEntryTest; const collapseWorkspaces = () => { globalThis.__freevideoEntryTest.collapsed = (globalThis.__freevideoEntryTest.collapsed || 0) + 1; }; const openImage = async () => false;')
            // The video model is installed here, so the workspace opens on Create as before the Images view existed.
            .replace("import { videoModelState } from './video_model.js';", 'const videoModelState = async () => ({installed: true});')
            .replace("import { isLaunchVisit, freeVideoInFront } from './launch_visit.js';", 'const isLaunchVisit = () => false, freeVideoInFront = launched => () => launched;')
            // Only a launcher visit opens the workspace; the test flips this to compare a plain tab with a launched one.
            .replace('&& launchVisit;', '&& globalThis.__freevideoEntryTest.launchVisit;')
            .replace("import { openFreeVideoWorkflow } from './launcher.js';", 'const openFreeVideoWorkflow = (...args) => globalThis.__freevideoEntryTest.openFreeVideoWorkflow?.(...args);')
            .replace("import { imageGenerationSupported } from './image_generation.js';", 'const imageGenerationSupported = () => true;')
            .replace("import { mediaName, uploadMedia } from './media_upload.js';", 'const {mediaName, uploadMedia} = globalThis.__freevideoEntryTest;')
            .replace("import { pinSoon } from './private_pin.js';", 'const pinSoon = () => {};')
            .replace("import { createCastLibrary } from './cast_library.js';", 'const {createCastLibrary} = globalThis.__freevideoEntryTest;')
            .replace("import { swapState, requestRows, swapMissing, withPrefix, peopleOf } from './replace_state.js';", 'const swapState = () => null, requestRows = () => [], swapMissing = () => [], withPrefix = body => body, peopleOf = () => [];')
            .replace("import { swapMissingText } from './replace_person.js';", 'const swapMissingText = () => "";')
            .replace("import { agentInterfaceState } from './agent_connect.js';", "const agentInterfaceState = async () => 'off';")
            .replace("import { installNativeErrorGuard } from './native_errors.js';", 'const installNativeErrorGuard = () => {};')
            .replace("import { installTranslateGuard } from './translate_guard.js';", 'const installTranslateGuard = () => {};')
            .replace("import { AUDIO_USE, usesOriginal, checkOriginal, checkedLength, failureText, multipleText, createUseSwitch, originalBlocked, stuckText, liftBlock } from './audio_original.js';", 'const {AUDIO_USE,usesOriginal,checkOriginal,checkedLength,failureText,multipleText,createUseSwitch,originalBlocked,stuckText,liftBlock} = globalThis.__freevideoEntryTest;');
        await import('data:text/javascript;base64,' + Buffer.from(withLanguage(source)).toString('base64'));
        const extension = extensions.find(row => row.name === 'FreeVideo.UnifiedMedia');
        assert.ok(extension, 'the main extension must register');
        await extension.setup();
        assert.equal(installed.length, 1, 'the Create / Nodes navigation must be installed');
        assert.equal(compatibilityChecks, 1);
        assert.equal(updateChecks, 1);
        assert.equal(whatsNewStarts, 1);
        assert.equal(whatsNewInFront?.(), false, "what's new waits on a page the launcher did not open");
        assert.equal(doneNotifyStarts, 1);

        await t.test('desktop notification uses the registered default without overwriting stored opt-outs', () => {
            const setting = extension.settings.find(row => row.id === 'FreeVideo.DoneNotify.Desktop');
            assert.equal(setting.defaultValue, true);
            assert.equal(typeof setting.onChange, 'function', 'turning the setting on is a user request');
            globalThis.__permissionAsks.length = 0;
            setting.onChange(true, undefined);
            setting.onChange(true, true);
            setting.onChange(false, true);
            assert.equal(globalThis.__permissionAsks.length, 0, 'registration and unrelated changes never ask');
            setting.onChange(true, false);
            assert.equal(globalThis.__permissionAsks.length, 1, 'switching from off to on asks once');
            assert.equal(doneNotifyOptions.desktop(), true, 'missing values use the new default');
            // ComfyUI keeps explicit values separately and get() uses value ?? default.
            // Registration must not write true over a previously stored false.
            const values = new Map();
            app.extensionManager = {setting: {get: key => values.get(key) ?? setting.defaultValue}};
            app.ui = {settings: {getSettingValue: () => true}};
            assert.equal(doneNotifyOptions.desktop(), true);
            assert.equal(values.size, 0, 'an untouched default is not persisted');
            values.set(setting.id, false);
            assert.equal(doneNotifyOptions.desktop(), false, 'modern false wins over legacy true');
            assert.equal(values.get(setting.id), false);
            app.extensionManager.setting.get = () => undefined;
            app.ui.settings.getSettingValue = () => false;
            assert.equal(doneNotifyOptions.desktop(), false, 'legacy false is also preserved');
            app.ui.settings.getSettingValue = () => undefined;
            assert.equal(doneNotifyOptions.desktop(), true);
            app.graph._nodes.push({type: 'KSampler'});
            assert.equal(doneNotifyOptions.isFreeVideoWorkflow(), false);
            app.graph._nodes.push({comfyClass: 'FreeVideoGenerate'});
            assert.equal(doneNotifyOptions.isFreeVideoWorkflow(), true);
            app.graph._nodes.length = 0;
            delete app.extensionManager; delete app.ui;
        });

        class GenerateNode {
            constructor() {
                this.id = 7; this.type = 'FreeVideoGenerate';
                this.widgets = [{name: 'base_steps', value: 12}, {name: 'refine_steps', value: 3},
                    {name: 'force_regenerate', value: true}];
                this.inputs = []; this.size = [400, 300]; this.dom = []; this.buttons = [];
                this.graph = app.graph;
            }
            onNodeCreated() { this.created = (this.created || 0) + 1; return 'created'; }
            onConfigure() { this.configured = (this.configured || 0) + 1; return 'configured'; }
            onConnectionsChange() { this.connections = (this.connections || 0) + 1; }
            onRemoved(...args) { this.removed = (this.removed || 0) + 1; this.removedArgs = args; return 'removed'; }
            addDOMWidget(name, type, element, options) { this.dom.push({name, type, element, options}); }
            addWidget(type, name, value, callback) { this.buttons.push({type, name, value, callback}); }
            setSize(size) { this.size = size; }
            arrange() { this.arranged = (this.arranged || 0) + 1; }
            computeSize() { return [this.size[0], this.dom.reduce((height, row) => height + (row.options?.getMinHeight?.() || 0), 0)]; }
        }
        for (const [language, tooltip] of [
            ['en', 'Changing steps may lower quality. Default: 8 first-pass and 3 second-pass steps. With other first-pass steps the video is made in one pass. Second-pass steps other than 3 must be fewer than first-pass steps.'],
            ['zh', '改步数可能降低质量。默认第一遍 8 步、第二遍 3 步；第一遍不是 8 步时只生成一遍；第二遍步数不是 3 时需少于第一遍步数。'],
        ]) {
            await t.test(`${language} node step tooltips include the three-step exception for valid plans`, async () => {
                navigator.language = language;
                try {
                    await import('data:text/javascript;base64,' + Buffer.from(withLanguage(source) + `\n// tooltip language: ${language}`).toString('base64'));
                    const localized = extensions.at(-1);
                    class LocalizedGenerateNode extends GenerateNode {}
                    await localized.beforeRegisterNodeDef(LocalizedGenerateNode, {name: 'FreeVideoGenerate'});
                    for (const [base, refine] of [[1, 3], [2, 3], [3, 3], [8, 3], [8, 2]]) {
                        const node = new LocalizedGenerateNode();
                        node.widgets[0].value = base; node.widgets[1].value = refine;
                        node.onNodeCreated();
                        assert.equal(node.widgets[0].tooltip, tooltip, `${base} + ${refine}: first-pass tooltip`);
                        assert.equal(node.widgets[1].tooltip, tooltip, `${base} + ${refine}: refine tooltip`);
                        assert.deepEqual(node.widgets.slice(0, 2).map(widget => widget.value), [base, refine]);
                        node.onRemoved();
                    }
                } finally { navigator.language = 'en'; }
            });
            await t.test(`${language} advanced node labels preserve keys, values and untranslated copy`, async () => {
                navigator.language = language;
                try {
                    await import('data:text/javascript;base64,' + Buffer.from(withLanguage(source) + `\n// label language: ${language}`).toString('base64'));
                    const localized = extensions.at(-1);
                    class LocalizedGenerateNode extends GenerateNode {}
                    await localized.beforeRegisterNodeDef(LocalizedGenerateNode, {name: 'FreeVideoGenerate'});
                    const rows = [
                        ['width', 'width', '宽度', 1344],
                        ['height', 'height', '高度', 768],
                        ['seconds', 'Duration (s)', '时长（秒）', 10],
                        ['seed', 'seed', '种子', 2026090903],
                        ['force_regenerate', 'Force regeneration', '重新生成', false, '跳过已保存结果的缓存。'],
                        ['preview', 'Preview first', '先出预览', false,
                            '先出低分辨率预览，满意后在结果里点“继续第二遍”，成片与直接生成一致。'],
                        ['refine_from', 'Second pass of preview', '继续第二遍', 'preview.mp4', '从这个预览继续生成全分辨率视频。'],
                        ['continue_from', 'Extend from video', '接着生成', 'previous.mp4'],
                        ['frames', 'Total frames', '帧数', 141],
                        ['first_frame_reference', 'First-frame reference', '首帧参考', true, '减小漂移'],
                        ['step_cache', 'Step cache', '步间缓存', 'none',
                            '复用相近采样步之间的计算，更快完成，结果会有细微变化。'],
                        ['upscale_factor', 'Upscale factor', '放大倍数', '2', '第二遍时成片相对第一遍的放大倍数。'],
                        ['voice_reference', 'Voice reference', '声音参考', true,
                            '接着生成对白时，沿用原视频开头的声音，让前后声音一致。'],
                        ['hide_tail', 'Hide dialogue tail', '隐藏对白尾段', true, '多生成 17 帧后丢弃，让对白在前后两段之间连贯。'],
                        ['allow_empty_prompt', 'Allow empty prompt', '允许空提示词', false, '提示词为空时直接生成，不再提示。'],
                    ];
                    const node = new LocalizedGenerateNode();
                    node.widgets = rows.map(([name, label, , value]) => ({name, label, value, tooltip: `original ${name}`}));
                    node.onNodeCreated();
                    assert.deepEqual(node.widgets.map(w => [w.name, w.value]), rows.map(([name, , , value]) => [name, value]));
                    for (const [name, en, zh, , tooltip] of rows) {
                        const widget = node.widgets.find(w => w.name === name);
                        assert.equal(widget.label, language === 'zh' ? zh : en, name);
                        assert.equal(plainText(widget.tooltip), language === 'zh' && tooltip ? tooltip : `original ${name}`, name);
                    }
                    assert.equal(node.widgets.find(w => w.name === 'force_regenerate').type, 'hidden');
                    assert.equal(node.widgets.find(w => w.name === 'force_regenerate').serializeValue(), false);
                    node.onRemoved();
                } finally { navigator.language = 'en'; }
            });
        }
        await extension.beforeRegisterNodeDef(GenerateNode, {name: 'FreeVideoGenerate'});
        const node = new GenerateNode(); app.graph._nodes = [node];
        assert.equal(node.onNodeCreated(), 'created');
        assert.equal(node.created, 1);
        assert.deepEqual(node.dom.map(row => row.name),
            ['freevideo_result']);
        assert.deepEqual(node.dom.find(row => row.name === 'freevideo_result').element.children.slice(0, 3).map(child => child.tag),
            ['progress', 'stall', 'report'], 'The separate stall belongs between the progress card and report');
        assert.equal(node.buttons[0].name, 'Open creative workspace');
        assert.equal(node.onConfigure(), 'configured');
        assert.equal(node.configured, 1, 'the original ComfyUI node hook must run exactly once');
        assert.equal(node.widgets[0].value, 12, 'Keep sampling values from public workflows');
        assert.equal(node.widgets[2].serializeValue(), false);
        assert.deepEqual(node.widgets[2].computeSize(), [0, -4]);
        node.widgets[0].value = false; node.onConfigure();
        assert.equal(node.widgets[0].value, 8, 'Migrate the previous private force-checkbox slot');
        node.buttons[0].callback();
        const quiet = opened.length;
        const releasesBefore = restoreReleases;
        extension.afterConfigureGraph();
        assert.equal(opened.length, quiet, 'a tab restored with the page does not open the workspace on its own');
        assert.equal(restoreReleases, releasesBefore + 1, 'the page-load cover is released when nothing opens');
        events.dispatchEvent(new Event('pointerdown')); events.dispatchEvent(new Event('keydown'));
        extension.afterConfigureGraph(); for (let i = 0; i < 10; i++) await Promise.resolve();
        assert.equal(opened.length, quiet, 'clicking or typing in a plain tab does not open the workspace');
        dependencies.launchVisit = true;
        // With no remembered view the entry first asks whether the video model is installed, then opens Create.
        extension.afterConfigureGraph(); for (let i = 0; i < 10; i++) await Promise.resolve();
        assert.deepEqual(opened, [node, node]);
        // A workflow without FreeVideo nodes is the user's own: every workspace makes way and none opens.
        const nodes = app.graph._nodes, collapsed = dependencies.collapsed || 0;
        app.graph._nodes = [];
        extension.afterConfigureGraph();
        assert.equal(dependencies.collapsed, collapsed + 1); assert.deepEqual(opened, [node, node]);
        // The menu entry opens the workspace of the workflow in front, or FreeVideo's own workflow when it has no node.
        const entry = extension.commands.find(row => row.id === 'FreeVideo.Open');
        assert.equal(entry.label, 'FreeVideo'); assert.deepEqual(extension.menuCommands[0].commands, ['FreeVideo.Open']);
        let workflows = 0;
        dependencies.openFreeVideoWorkflow = async () => { workflows++; return node; };
        const before = opened.length;
        await entry.function();
        assert.equal(workflows, 1); assert.equal(opened.length, before + 1); assert.equal(app.graph._nodes.length, 0);
        app.graph._nodes = nodes;
        await entry.function();
        assert.equal(workflows, 1); assert.equal(opened.length, before + 2);
        app.graph._nodes = [];
        dependencies.openFreeVideoWorkflow = async () => { throw new Error('workflow fixture unavailable'); };
        const warn = console.warn; console.warn = () => {};
        try { await entry.function(); } finally { console.warn = warn; }
        // A failure goes to the page check's card (health.js), which says why and what to do and carries the error to
        // the report; the entry opens no dialog of its own (W12).
        const reported = (window.__freevideoHealth || []).filter(row => row.where === 'menu');
        assert.equal(reported.length, 1); assert.equal(reported[0].type, 'error');
        assert.equal(reported[0].error.message, 'workflow fixture unavailable');
        assert.equal(document.body.children.some(child => child.className?.includes('fv-menu-failure')), false);
        app.graph._nodes = nodes; await entry.function();
        assert.equal((window.__freevideoHealth || []).filter(row => row.where === 'menu').length, 1, 'a successful opening reports nothing');
        rememberedView = 'editor';
        const restored = [];
        let finishLaunch, finishEditor;
        launchReady = new Promise(resolve => { finishLaunch = resolve; });
        const ready = new Promise(resolve => { finishEditor = resolve; });
        dependencies.openEditorView = (value, options) => { restored.push({node:value, studio:options.studio}); options.onProjectLoaded({name: 'saved project'}); return {ready}; };
        const beforeRestore = opened.length;
        extension.afterConfigureGraph();
        assert.equal(restored.length, 0, 'wait for launcher/session restoration before choosing the workspace');
        finishLaunch(); await Promise.resolve(); await Promise.resolve();
        assert.equal(restored[0].node, node);
        assert.equal(restored[0].studio, undefined, 'restore enters the editor directly');
        assert.equal(opened.length, beforeRestore, 'the creation panel never flashes during a successful recovery');
        assert.deepEqual(openingEvents, [['begin'], ['name', 'saved project'], ['cover']]);
        finishEditor(); await Promise.resolve(); await Promise.resolve();
        assert.deepEqual(openingEvents.at(-1), ['finish'], 'keep the opening status and update suppression until editor.ready');
        launchReady = null;
        await t.test('a graph replaced while launcher restoration waits cannot reopen its editor', async () => {
            let release, calls = 0;
            launchReady = new Promise(resolve => { release = resolve; });
            dependencies.openEditorView = () => { calls++; return {ready: Promise.resolve()}; };
            extension.beforeConfigureGraph(); extension.afterConfigureGraph();
            extension.beforeConfigureGraph(); app.graph._nodes = [];
            const releases = restoreReleases; extension.afterConfigureGraph();
            assert.equal(restoreReleases, releases + 1);
            release(); await Promise.resolve(); await Promise.resolve();
            assert.equal(calls, 0, 'a stale launcher callback must not import or open an editor');
            launchReady = null; app.graph._nodes = nodes;
        });
        await t.test('a graph replaced while the editor import waits cannot cover the new workflow', async () => {
            let release, options;
            dependencies.openEditorView = async (_node, value) => {
                options = value;
                await new Promise(resolve => { release = resolve; });
                return value.isCurrent() ? {ready: Promise.resolve()} : null;
            };
            extension.beforeConfigureGraph(); extension.afterConfigureGraph();
            assert.equal(options.isCurrent(), true);
            extension.beforeConfigureGraph(); app.graph._nodes = []; extension.afterConfigureGraph();
            const covered = openingEvents.filter(row => row[0] === 'cover').length;
            assert.equal(options.isCurrent(), false);
            release(); await Promise.resolve(); await Promise.resolve(); await Promise.resolve();
            assert.equal(openingEvents.filter(row => row[0] === 'cover').length, covered);
            app.graph._nodes = nodes;
        });
        // The lazy loader owns failed imports: it notifies, reports through onFailure and resolves null.
        const studioStatus = new Element('div'); studioView = {querySelector: () => studioStatus};
        dependencies.openEditorView = async (node, options) => { options.onFailure(new Error('editor unavailable')); return null; };
        extension.afterConfigureGraph(); for (let i = 0; i < 10; i++) await Promise.resolve();
        assert.ok(window.__freevideoHealth.some(row => row.where === 'editor'));
        assert.equal(opened.at(-1), node, 'editor failure leaves the restored studio available');
        const editorIssue = studioStatus.children.find(child => child.className?.includes('fv-issue-button'));
        assert.ok(editorIssue); assert.notEqual(editorIssue.hidden, true);
        await editorIssue.onclick();
        assert.match(issueURLs.at(-1).searchParams.get('feedback'), /Where: Open editor\nError: Could not complete\. Try again\./);
        studioStatus.replaceChildren(); dependencies.openEditorView = async () => ({ready: Promise.resolve()});
        extension.afterConfigureGraph(); for (let i = 0; i < 10; i++) await Promise.resolve();
        assert.equal(studioStatus.children.length, 0, 'successful editor opening adds no issue button');
        studioView = null;
        rememberedView = 'nodes';
        const count = opened.length; extension.afterConfigureGraph();
        assert.equal(opened.length, count, 'remembered Nodes does not open either dialog');
        rememberedView = null;
        assert.ok(refreshed >= 2);
        node.freevideoShowProgress({phase: 'load'});
        // A node already tall enough lays its widgets out again, so the panel grows.
        assert.ok(node.arranged >= 1, 'showing progress lays the node out again');
        const resultWidget = node.dom.find(row => row.name === 'freevideo_result');
        const normalPanelHeight = resultWidget.options.getMinHeight();
        // Before the first percentage the panel reserves less, so the card sits higher.
        progressView.percent = false;
        assert.equal(resultWidget.options.getMinHeight(), normalPanelHeight - 48);
        delete progressView.percent;
        const [width, normalNodeHeight] = node.size;
        progressView.stall.hidden = false; progressOptions.onLayout();
        assert.equal(resultWidget.options.getMinHeight(), normalPanelHeight + 90,
            'Reserve notice space even when the timer changes visibility without an engine event');
        assert.equal(resultWidget.options.getMaxHeight(), normalPanelHeight + 90);
        assert.deepEqual(node.size, [width, normalNodeHeight + 90], 'The layout callback must grow the node and keep its width');
        progressView.stall.scrollHeight = 108;
        assert.equal(resultWidget.options.getMinHeight(), normalPanelHeight + 126,
            'Narrow nodes reserve the measured wrapped notice height and spacing');
        delete progressView.stall.scrollHeight;
        progressView.stall.hidden = true; progressOptions.onLayout();
        assert.equal(resultWidget.options.getMinHeight(), normalPanelHeight);
        assert.equal(resultWidget.options.getMaxHeight(), normalPanelHeight);
        assert.deepEqual(node.size, [width, normalNodeHeight + 90], 'Hiding the notice must preserve the existing node size');
        const video = 'FreeVideo/2026-10-03/' + '1'.repeat(32) + '/video.mp4';
        node.freevideoShowResult({freevideo_summary: [{video, report: video.replace('.mp4', '.debug.json')}]});
        const links = node.dom.find(row => row.name === 'freevideo_result').element.children[1].children;
        assert.deepEqual(node.dom.find(row => row.name === 'freevideo_result').element.children.slice(2, 4).map(child => child.tag),
            ['stall', 'report'], 'Completed results retain the same notice/report order');
        assert.equal(links[0].href, '/freevideo/library/download?' + new URLSearchParams({id: '2026-10-03/'+'1'.repeat(32)}));
        assert.equal(links[0].download, '', 'Use the server filename instead of video.mp4');
        assert.match(links[1].href, /^\/view\?/);
        const encoder_file = {bytes: 27141342152, expected_bytes: 15687142551, sizes: ['25.3', '14.6'],
            launcher: true, offline_installation: false};
        const resultWidth = node.size[0];
        node.setSize([resultWidth, 100]);
        node.freevideoShowResult({freevideo_summary: [{video, result_cache_hit: true, sample_seconds: 99, encoder_file,
            thermal: {sm_clock_mean_mhz: 900}, power_limit: {sm_clock_mean_mhz: 1400}, shared_gpu: {other_mean_percent: 42}}]});
        const reused = node.dom.find(row => row.name === 'freevideo_result').element;
        assert.equal(reused.children[0].hidden, true, 'Do not show the old sampling time as current work');
        assert.ok(reused.children[1].children.some(e => e.textContent === 'Reused previous result'));
        assert.ok(reused.children.some(e => e.className === 'fv-note' && e.textContent === 'encoder 25.3 / 14.6 GiB'),
            'A cached result still came from the same encoder file');
        assert.ok(!reused.children.some(e => e.textContent === 'shared GPU 42%'), 'A cached result did not share the GPU this time');
        assert.ok(!reused.children.some(e => e.textContent === 'power 1400'), 'Nor was it held back by the power limit this time');
        assert.deepEqual(node.size, [resultWidth, node.computeSize()[1]], 'Grow the node after appending the encoder notice');
        const again = reused.children[1].children.at(-1);
        assert.equal(again.textContent, 'Regenerate');
        let submitted;
        api.fetchApi = async () => ({ok: true, json: async () => ({})});
        app.graphToPrompt = async () => ({output: {'7': {class_type: 'FreeVideoGenerate', inputs: {text: 'current draft', seed: 42}}}});
        api.queuePrompt = async (_, prompt) => { submitted = prompt; return {prompt_id: 'new'}; };
        await again.onclick();
        assert.equal(submitted.output['7'].inputs.force_regenerate, true);
        assert.equal(submitted.output['7'].inputs.text, 'current draft');
        assert.equal(again.textContent, 'Queued');
        node.freevideoShowProgress({label: 'Preparing video', new_request: true, reset: true});
        assert.ok(!reused.children.some(e => ['fv-stats', 'fv-links'].includes(e.className)),
            'The new video must not display the previous result statistics or downloads');
        const progressHeight = node.size[1];
        node.freevideoShowResult({freevideo_summary: [{video, sample_seconds: 5}]});
        assert.equal(reused.children[0].hidden, false, 'Show statistics again only for a completed result');
        assert.ok(!reused.children.some(e => e.textContent === 'encoder 25.3 / 14.6 GiB'), 'Clear the previous encoder notice');
        assert.ok(node.computeSize()[1] < progressHeight);
        assert.deepEqual(node.size, [resultWidth, progressHeight], 'Shorter results must not shrink the node');
        node.freevideoShowResult({freevideo_summary: [{video, sample_seconds: 5, encoder_file, thermal: {sm_clock_mean_mhz: 900},
            power_limit: {sm_clock_mean_mhz: 1400}, shared_gpu: {other_mean_percent: 42},
            reference_trims: [{kind: 'video', number: 1, seconds: 20.3, used_seconds: 5.17}]}]});
        assert.deepEqual(reused.children.filter(e => e.className === 'fv-note fv-trim-note').map(e => e.textContent),
            ['trimmed video 1'], 'Say which reference was shortened, never cut silently');
        assert.deepEqual(reused.children.filter(e => e.className === 'fv-note' && !e.hidden).map(e => e.textContent),
            ['thermal 900', 'power 1400', 'shared GPU 42%', 'encoder 25.3 / 14.6 GiB'], 'Show thermal, power limit, shared GPU and encoder notices in order');
        assert.ok(node.computeSize()[1] > progressHeight);
        assert.deepEqual(node.size, [resultWidth, node.computeSize()[1]], 'Measure the result height after all notices are appended');

        await t.test('result widget measures all visible content and keeps other state heights', () => {
            const node = new GenerateNode(); node.onNodeCreated();
            const {element, options} = node.dom.find(row => row.name === 'freevideo_result');
            element.style = {paddingTop: '11px', paddingBottom: '17px', borderTopWidth: '1px', borderBottomWidth: '2px'};
            assert.equal(options.margin, 10);
            assert.equal(options.getMinHeight(), 140);
            node.freevideoShowResult({freevideo_summary: [{video}]});
            assert.equal(options.getMinHeight(), 215, 'Measure statistics, actions, margins, padding and borders');
            element.children[1].offsetHeight = 101;
            element.children[1].style = {marginTop: '3px', marginBottom: '5px'};
            assert.equal(options.getMinHeight(), 242, 'Wrapped actions contribute their actual height');
            node.freevideoShowResult({freevideo_summary: [{video, encoder_file}]});
            assert.equal(options.getMinHeight(), 297, 'Include the notice and both margins');
            assert.equal(options.getMaxHeight(), options.getMinHeight());
            element.unrendered = true;
            assert.equal(options.getMinHeight(), 180, 'Estimate the notices while the canvas is hidden');
            element.unrendered = false;
            node.freevideoShowResult({freevideo_summary: [{video, encoder_file, result_cache_hit: true}]});
            assert.equal(options.getMinHeight(), 215, 'Hidden statistics do not reserve height or margins');
            const path = String.raw`D:\FreeVideo models\文本编码器.safetensors`;
            node.freevideoShowResult({freevideo_summary: [{video, encoder_file: {...encoder_file, offline_installation: true, path}}]});
            const note = element.children.find(e => e.className === 'fv-note' && !e.hidden);
            assert.equal(note.children[0].className, 'fv-encoder-path');
            assert.equal(note.children[0].textContent, path, 'Keep the selectable path separate and unchanged');
            note.offsetHeight = 112;
            assert.equal(options.getMinHeight(), 343, 'Include the wrapped path in its note height');
            node.freevideoShowResult({freevideo_summary: [{video, encoder_file: {...encoder_file, offline_installation: true}}]});
            assert.equal(element.children.find(e => e.className === 'fv-note' && !e.hidden).children.length, 0,
                'A library result without a path has no path line');
            node.freevideoShowResult({freevideo_summary: [{video}]});
            assert.equal(options.getMinHeight(), 215, 'Replacing a result clears its measured notices');
            node.freevideoShowResult({freevideo_summary: [{video, encoder_file}]});
            node.freevideoShowProgress({label: 'Preparing video', new_request: true, reset: true});
            assert.equal(options.getMinHeight(), 330, 'Progress keeps its existing height');
            node.freevideoStopProgress();
            assert.equal(options.getMinHeight(), 140, 'Clearing a result drops its notice height');
            node.freevideoShowFailure({exception_message: 'Failed'});
            assert.equal(options.getMinHeight(), 420, 'Failure keeps its existing height');
            node.freevideoShowResult({freevideo_summary: [{video, low_memory: true, thermal: {sm_clock_mean_mhz: 900},
                shared_gpu: {other_mean_percent: 42},
                reference_trims: [{kind: 'video', number: 1}]}]});
            assert.equal(options.getMinHeight(), 543, 'Add 82 px for the shared GPU notice: 66 px text height and two 8 px margins');
        });

        class MediaNode extends GenerateNode {
            constructor() {
                super(); this.id = 8; this.type = 'FreeVideoMedia';
                this.widgets = [{name: 'assets', value: '[]'}];
                this.inputs = [{name: 'reference_audio', link: 1}];
                this.graph = {links: {1: {origin_id: 9}}, getNodeById: () => ({title: 'Load Audio'}), change() {}};
            }
        }
        await extension.beforeRegisterNodeDef(MediaNode, {name: 'FreeVideoMedia'});
        const media = new MediaNode(); media.onNodeCreated();
        const panel = media.dom.find(row => row.name === 'freevideo_media').element;
        const [libraries, toolbar, note, connections] = panel.children;
        const [castRow, sceneRow, propRow, unreadable] = libraries.children;
        assert.equal(libraries.className, 'fv-cast-libraries');
        assert.equal(castRow, casts[0].element);
        assert.equal(sceneRow, casts[1].element);
        assert.equal(propRow, casts[2].element);
        assert.equal(unreadable, casts[0].notice, 'One could-not-read line follows all three rows');
        assert.equal(casts[1].options.kind, 'setting');
        assert.equal(casts[2].options.kind, 'prop');
        assert.equal(casts[0].options.api, api);
        assert.equal(typeof casts[0].options.uploadOne, 'function');
        assert.equal(typeof casts[0].options.viewURL, 'function');
        assert.equal(panel.children.some(e => e.className === 'fv-mode'), false, 'The media card has no mode capsule');
        assert.match(connections.children[0].textContent, /Reference audio.*Connected/);
        const audioButton = toolbar.children.find(e => e.tag === 'button' && e.textContent === 'Reference audio');
        const audioPicker = toolbar.children.find(e => e.tag === 'input' && e.accept.startsWith('.wav'));
        audioButton.onclick(); assert.equal(audioPicker.clicked, true);
        api.fetchApi = async (url, options) => {
            assert.equal(url, '/freevideo/media/upload');
            assert.equal(options.body.get('file').name, 'voice.wav');
            return {ok: true, json: async () => ({file: 'freevideo/' + 'a'.repeat(32) + '/media.wav', name: 'voice.wav'})};
        };
        audioPicker.files = [new File(['wave'], 'voice.wav', {type: 'audio/wav'})];
        await audioPicker.onchange();
        // The stored file may have a plain name; the item keeps the name the user's file had, for the label.
        assert.deepEqual(JSON.parse(media.widgets[0].value), [{file: 'freevideo/' + 'a'.repeat(32) + '/media.wav', name: 'voice.wav', role: 'reference', enabled: true}]);
        assert.equal(media.isUploading, false);
        // A connected first frame next to a reference is used together with it.
        media.inputs = [{name: 'first', link: 1}]; media.onConnectionsChange(); await Promise.resolve();
        assert.equal(note.textContent, '');
        media.widgets[0].value = '[]'; media.inputs = []; media.onConnectionsChange(); await Promise.resolve();
        assert.equal(note.textContent, '');
        const imageRole = toolbar.children.find(e => e.tag === 'div' && e.className === 'fv-select')?.children.find(e => e.tag === 'select');
        const imagePicker = toolbar.children.find(e => e.tag === 'input' && e.accept.startsWith('.png'));
        assert.equal(imageRole.value, 'reference');
        api.fetchApi = async () => ({ok: true, json: async () => ({file: 'image.png'})});
        imagePicker.files = [new File(['image'], 'image.png', {type: 'image/png'})];
        await imagePicker.onchange();
        assert.equal(JSON.parse(media.widgets[0].value)[0].role, 'reference');
        imageRole.value = 'first';
        imagePicker.files = [new File(['image'], 'image.png', {type: 'image/png'})];
        await imagePicker.onchange();
        assert.deepEqual(JSON.parse(media.widgets[0].value).map(row => row.role), ['reference', 'first']);
        media.onRemoved();
        assert.equal(casts[0].destroyed, true); assert.equal(casts[1].destroyed, true); assert.equal(casts[2].destroyed, true);
        const mounted = new Element('mount'), disposeMedia = media.freevideoCreateMediaEditor(mounted);
        assert.equal(mounted.children[0].children[0].className, 'fv-cast-libraries');
        assert.equal(mounted.children[0].children[0].children[0], casts[3].element);
        assert.equal(mounted.children[0].children[0].children[1], casts[4].element);
        assert.equal(mounted.children[0].children[0].children[2], casts[5].element);
        disposeMedia(); assert.equal(casts[3].destroyed, true); assert.equal(casts[4].destroyed, true); assert.equal(casts[5].destroyed, true);

        for (const language of ['en', 'zh']) {
            await t.test(`${language} audio warning follows the widget, connections and restored workflows`, async () => {
                navigator.language = language;
                const calls = [], changes = [];
                const callback = function (...args) { calls.push({receiver: this, args}); return 'chosen'; };
                try {
                    await import('data:text/javascript;base64,' + Buffer.from(withLanguage(source) + `\n// audio warning: ${language}`).toString('base64'));
                    class AudioMedia extends GenerateNode {
                        constructor() {
                            super(); this.id = 570; this.type = 'FreeVideoMedia';
                            this.widgets = [{name: 'assets', value: '[]'}, {name: 'audio_use', value: 'original', callback}];
                            this.graph = {links: {}, change: () => changes.push('changed')};
                        }
                    }
                    await extensions.at(-1).beforeRegisterNodeDef(AudioMedia, {name: 'FreeVideoMedia'});
                    const owner = new AudioMedia(); owner.onNodeCreated();
                    const nodePanel = owner.dom.find(row => row.name === 'freevideo_media').element;
                    const warning = nodePanel.children.find(child => child.className === 'fv-note');
                    const expected = language === 'zh'
                        ? '请连接“参考音频”，或把“音频用途”改为“参考”后再生成。'
                        : 'Connect audio to "Reference audio", or set "Audio use" to "reference", before generating.';
                    const assertWarning = enabled => {
                        assert.equal(plainText(warning.textContent) === expected, enabled);
                        assert.equal(warning.classList.contains('fv-error'), enabled);
                    };
                    assertWarning(true);
                    const widget = owner.widgets[1], receiver = {fixture: true};
                    widget.value = 'reference';
                    const before = changes.length;
                    assert.equal(widget.callback.call(receiver, 'reference', 12), 'chosen');
                    assert.deepEqual(calls, [{receiver, args: ['reference', 12]}]);
                    assert.equal(changes.length, before + 1, 'one graph update per widget callback');
                    assertWarning(false);
                    widget.value = 'original'; widget.callback('original'); assertWarning(true);
                    // Link id zero is valid; an unrelated image connection does not count as audio.
                    for (const link of [0, 23]) {
                        owner.inputs = [{name: 'reference_audio', link}]; owner.onConnectionsChange();
                        await Promise.resolve(); assertWarning(false);
                    }
                    owner.inputs = [{name: 'reference_audio', link: null}, {name: 'reference', link: 1}];
                    owner.onConnectionsChange(); await Promise.resolve(); assertWarning(true);
                    // Uploaded audio has its own use switch: the warning points to the card while it is a reference.
                    owner.widgets[0].value = JSON.stringify([{file: 'voice.wav', role: 'reference'}]);
                    owner.onConfigure(); await Promise.resolve();
                    assert.equal(plainText(warning.textContent), language === 'zh'
                        ? '请在音频卡片上选“原样使用”，或把“音频用途”改为“参考”后再生成。'
                        : 'Choose "Use as is" on the audio card, or set "Audio use" to "reference", before generating.');
                    assert.equal(warning.classList.contains('fv-error'), true);
                    // A card used as is says it all: the node's setting has nothing left to warn about.
                    owner.widgets[0].value = JSON.stringify([{file: 'voice.wav', role: 'reference', use: 'original'}]);
                    owner.onConfigure(); await Promise.resolve(); assertWarning(false);
                    assert.equal(warning.classList.contains('fv-error'), false);
                    // A card that is turned off is not sent, so the warning is back.
                    owner.widgets[0].value = JSON.stringify([{file: 'voice.wav', role: 'reference', use: 'original', enabled: false}]);
                    owner.onConfigure(); await Promise.resolve(); assertWarning(true);
                    owner.widgets[0].value = '[]';
                    widget.value = ''; owner.onConfigure(); await Promise.resolve();
                    assert.equal(widget.value, 'reference'); assertWarning(false);
                    widget.value = 'original'; owner.inputs = [];
                    owner.onConfigure(); await Promise.resolve(); assertWarning(true);
                    const wrapped = widget.callback, mount = new Element('mount');
                    const dispose = owner.freevideoCreateMediaEditor(mount);
                    assert.equal(widget.callback, wrapped, 'opening the Studio editor does not wrap again');
                    const mountedWarning = mount.children[0].children.find(child => child.className === 'fv-note');
                    assert.equal(plainText(mountedWarning.textContent), expected);
                    widget.value = 'reference'; widget.callback('reference');
                    assertWarning(false); assert.notEqual(plainText(mountedWarning.textContent), expected);
                    dispose(); owner.onRemoved();
                    // A new widget without a prior callback and old saves without the widget both work.
                    for (const widgets of [[{name: 'audio_use', value: 'reference'}], []]) {
                        const legacy = new AudioMedia(); legacy.widgets.splice(1, 1, ...widgets);
                        legacy.onNodeCreated();
                        if (widgets.length) {
                            legacy.widgets[1].value = 'original';
                            assert.doesNotThrow(() => legacy.widgets[1].callback('original'));
                            const legacyWarning = legacy.dom.find(row => row.name === 'freevideo_media').element.children.find(child => child.className === 'fv-note');
                            assert.equal(plainText(legacyWarning.textContent), expected);
                        }
                        legacy.onRemoved();
                    }
                } finally { navigator.language = 'en'; }
            });
        }

        await t.test('Generate node removal preserves the original hook when setSize throws', async () => {
            const previousInterval = globalThis.setInterval, previousClear = globalThis.clearInterval;
            const previousWarn = console.warn;
            const timers = new Set(), cleared = [], warnings = [];
            let tick, timerId = 0, removalNode;
            globalThis.setInterval = callback => { tick = callback; timers.add(++timerId); return timerId; };
            globalThis.clearInterval = id => { cleared.push(id); timers.delete(id); };
            console.warn = (...args) => warnings.push(args);
            try {
                const {createGenerationProgress} = await import('../web/generation_progress.js');
                const now = 181000;
                realProgressFactory = (t, _now, options) => createGenerationProgress(t, () => now, options);
                removalNode = new GenerateNode(); removalNode.id = 10; removalNode.onNodeCreated();
                removalNode.freevideoShowProgress({phase: 'load', received_at: 0});
                const progress = progressView;
                assert.deepEqual(progress.element.children.slice(0, 10).map(child => child.className), [
                    'fv-generation-heading', 'fv-generation-track', 'fv-generation-label',
                    'fv-generation-mini', 'fv-generation-picture', 'fv-generation-times', 'fv-generation-late', 'fv-generation-compatibility', 'fv-generation-status', 'fv-generation-live']);
                const activity = progress.snapshot().label;
                removalNode.freevideoShowProgress({compatibility: {level: 2, name_en: 'Compatible', name_zh: '兼容'}});
                assert.equal(progress.snapshot().label, activity, 'The node must not replace the activity for settings-only events');
                assert.match(progress.snapshot().status, /so far|已进行/, 'pause has priority over a settings-only compatibility notice');
                removalNode.freevideoShowProgress({phase: 'recovery', retry: {kind: 'ram_pressure'}});
                assert.match(progress.snapshot().status, /Out of RAM|内存不足/);
                removalNode.freevideoShowProgress({new_request: true, phase: 'load', received_at: 0});
                assert.match(progress.snapshot().status, /so far|已进行/, 'An aged new request clears retry and compatibility but shows its own pause');
                assert.doesNotMatch(progress.snapshot().status, /Out of RAM|内存不足|Compatibility setting|兼容档/);
                assert.equal(progress.stall.hidden, false);
                assert.equal(timers.size, 1);
                let layoutCalls = 0, timersDuringLayout;
                removalNode.setSize = () => {
                    layoutCalls++; timersDuringLayout = timers.size;
                    throw new Error('setSize failed during removal');
                };
                const beforeRemoval = refreshed;
                assert.equal(removalNode.onRemoved('removed from graph'), 'removed');
                assert.equal(removalNode.removed, 1, 'The original hook must run with the node as this');
                assert.deepEqual(removalNode.removedArgs, ['removed from graph']);
                assert.ok(refreshed > beforeRemoval, 'The outer removal hook must also finish');
                assert.equal(progress.element.hidden, true);
                assert.equal(progress.stall.hidden, true);
                assert.equal(timersDuringLayout, 0);
                assert.equal(timers.size, 0);
                assert.deepEqual(cleared, [1]);
                assert.equal(layoutCalls, 1);
                assert.equal(warnings.length, 1);
                assert.match(warnings[0].join(' '), /layout.*setSize failed during removal/i);
                assert.doesNotThrow(() => { tick(); tick(); });
                assert.equal(layoutCalls, 1, 'Queued ticks must not resize the deleted node');
                assert.equal(warnings.length, 1);
            } finally {
                try { progressView?.dispose(); }
                finally {
                    realProgressFactory = null;
                    console.warn = previousWarn;
                    globalThis.setInterval = previousInterval; globalThis.clearInterval = previousClear;
                }
            }
        });
    } finally {
        for (const [name, descriptor] of previous) {
            if (descriptor) Object.defineProperty(globalThis, name, descriptor);
            else delete globalThis[name];
        }
    }
});

test('every node report placement and the Studio output put stall immediately before report', async () => {
    const [entry, studio] = await Promise.all([
        readFile(new URL('../web/freevideo.js', import.meta.url), 'utf8'),
        readFile(new URL('../web/studio.js', import.meta.url), 'utf8'),
    ]);
    const placements = [...entry.matchAll(/panel\.(?:append|replaceChildren)\(([^;]*?\bprogress\.report)\);/g)];
    assert.equal(placements.length, 4, 'Check initial, resumed, reattached and completed node output');
    for (const [, argumentsText] of placements) assert.match(argumentsText, /progress\.stall,\s*progress\.report$/);
    assert.match(studio, /output\.append\([^;]*progress\.stall,\s*progress\.report[,)]/);
});

const descendants = element => element.children.flatMap(child => [child, ...descendants(child)]);

class SettingsElement extends Element {
    constructor(tag) {
        super(tag);
        this.tagName = tag.toUpperCase();
        this.value = '';
        this.isConnected = true;
    }
    append(...children) {
        super.append(...children.map(child => typeof child === 'string'
            ? Object.assign(new SettingsElement('#text'), {textContent: child}) : child));
        if (this.tag === 'select' && !this.value) this.value = children[0]?.value || '';
    }
    querySelectorAll(tag) { return descendants(this).filter(node => node.tag === tag); }
    hasAttribute(name) { return Object.hasOwn(this.attributes, name); }
    querySelector(selector) {
        if (selector.startsWith('.')) return descendants(this).find(node => node.className?.split(' ').includes(selector.slice(1)));
        return this.children.find(node => selector === ':scope > .st-btn-t' && node.className === 'st-btn-t');
    }
}

test('model library reviews, installs and switches a replacement without removing the active version', async () => {
    const original = globalThis.document;
    globalThis.document = {createElement: tag => new SettingsElement(tag), createElementNS: (_, tag) => new SettingsElement(tag)};
    try {
        const builtin = {id: 'builtin', label: 'Qwen3-VL-4B-Instruct', source: 'official', installed: true, actions: ['verify', 'reset']};
        const version = {id: 'custom', label: 'Local Qwen', source: 'local', bytes: 20000, installed: true};
        const model = {id: 'prompt-vlm', group: 'prompt', label: 'Prompt enhancement', label_zh: '提示词增强',
            supported: true, default: builtin, active_id: builtin.id, versions: [], actions: ['install', 'activate', 'verify', 'reset', 'remove']};
        const initial = {slots: [model], local_available: true};
        const installed = {...initial, slots: [{...model, versions: [version]}]};
        const calls = [];
        const panel = createModelManagement({t: settingsText, refresh() {}, request: async (action, payload) => {
            assert.equal(action, 'model-component');
            calls.push(payload);
            switch (payload.action) {
                case 'inspect': return {candidate: {...version, id: 'candidate-1', files: ['weights.safetensors']}};
                case 'install': return {model_components: {...initial, job: {id: 'work', slot: model.id, phase: 'copying', done_bytes: 1, total_bytes: 2}}};
                case 'activate': return {model_components: {...installed, slots: [{...installed.slots[0], active_id: version.id}]}};
                case 'reset': return {model_components: installed};
                case 'remove': return {model_components: initial};
                default: assert.fail(`Unexpected operation ${payload.action}`);
            }
        }});
        const all = () => descendants(panel.element);
        const control = (en, zh) => all().find(node => node.className === 'st-btn-t' && node.textContent === settingsText(en, zh))?.parentNode;
        const confirm = () => {
            const check = all().find(node => node.type === 'checkbox');
            check.checked = true;
            check.onchange();
        };
        panel.update(initial);
        control('Manage', '管理').onclick();
        const path = all().find(node => node.type === 'text');
        path.value = 'D:/models/prompt';
        path.oninput();
        await all().find(node => node.tag === 'form').onsubmit({preventDefault() {}});
        assert.deepEqual(calls.at(-1), {action: 'inspect', slot: model.id, source: 'local', path: path.value});
        assert.equal(control('Install version', '安装版本').disabled, true);
        confirm();
        await control('Install version', '安装版本').onclick();
        assert.deepEqual(calls.at(-1), {action: 'install', slot: model.id, candidate_id: 'candidate-1', accepted: true});
        assert.equal(panel.busy(), true);
        assert.equal(all().find(node => node.attributes.role === 'progressbar').attributes['aria-valuenow'], '50');
        panel.update(installed);
        await control('Use model', '使用模型').onclick();
        assert.deepEqual(calls.at(-1), {action: 'activate', slot: model.id, version_id: 'custom'});
        assert.equal(control('Remove', '移除'), undefined);
        await control('Restore default', '恢复默认').onclick();
        assert.deepEqual(calls.at(-1), {action: 'reset', slot: model.id});
        control('Remove', '移除').onclick();
        assert.equal(control('Remove version', '移除版本').disabled, true);
        confirm();
        await control('Remove version', '移除版本').onclick();
        assert.deepEqual(calls.at(-1), {action: 'remove', slot: model.id, version_id: 'custom', accepted: true});
        assert.equal(control('Use model', '使用模型'), undefined);
    } finally { globalThis.document = original; }
});

test('model library opens the native picker for each supported local selection', async () => {
    const original = globalThis.document;
    globalThis.document = {createElement: tag => new SettingsElement(tag), createElementNS: (_, tag) => new SettingsElement(tag)};
    try {
        const model = {id: 'prompt-vlm', group: 'prompt', label: 'Prompt and vision model', supported: true, actions: ['inspect', 'install', 'pick']};
        const files = {file: 'D:/models/custom.safetensors', directory: 'D:/models/custom'};
        const calls = [];
        const panel = createModelManagement({t: settingsText, request: async (route, payload) => {
            assert.equal(route, 'model-component');
            calls.push(payload);
            if (payload.action === 'inspect') return {candidate: {id: 'reviewed', label: 'Reviewed model', files: [payload.path]}};
            return {path: files[payload.kind]};
        }});
        const all = () => descendants(panel.element);
        const button = (en, zh) => all().find(node => node.className === 'st-btn-t' && node.textContent === settingsText(en, zh))?.parentNode;
        const file = () => button('Choose a file', '选择文件'), folder = () => button('Choose a folder', '选择文件夹');
        const browse = () => button('Browse', '浏览'), path = () => all().find(node => node.type === 'text');
        const inspect = () => all().find(node => node.tag === 'form').onsubmit({preventDefault() {}});
        const update = (local_selection, native_picker) => panel.update({slots: [{...model, local_selection}], local_available: true, native_picker});

        update(['file', 'directory'], true);
        button('Manage', '管理').onclick();
        assert.equal(browse(), undefined);
        assert.ok(all().some(node => node.textContent?.includes('model.safetensors.index.json')));
        await file().onclick();
        assert.deepEqual(calls.at(-1), {action: 'pick', slot: model.id, kind: 'file'});
        assert.equal(path().value, files.file);
        await inspect();
        assert.ok(button('Install version', '安装版本'));
        await folder().onclick();
        assert.deepEqual(calls.at(-1), {action: 'pick', slot: model.id, kind: 'directory'});
        assert.equal(path().value, files.directory);
        assert.equal(button('Install version', '安装版本'), undefined);

        update(['file'], true);
        assert.ok(file());
        assert.equal(folder(), undefined);
        update(['directory'], true);
        assert.equal(file(), undefined);
        assert.ok(folder());

        update(['file', 'directory'], false);
        assert.ok(!file() && !folder() && !browse());
        path().value = files.file; path().oninput();
        await inspect();
        assert.deepEqual(calls.at(-1), {action: 'inspect', slot: model.id, source: 'local', path: files.file});

        update(undefined, undefined);
        assert.ok(!file() && !folder());
        await browse().onclick();
        assert.deepEqual(calls.at(-1), {action: 'pick', slot: model.id});
    } finally { globalThis.document = original; }
});

test('prompt model review identifies built-in files reused by a standalone checkpoint', async () => {
    const original = globalThis.document;
    globalThis.document = {createElement: tag => new SettingsElement(tag), createElementNS: (_, tag) => new SettingsElement(tag)};
    try {
        const model = {id: 'prompt-vlm', group: 'prompt', label: 'Prompt and vision model', supported: true,
            actions: ['inspect', 'install'], local_selection: ['file', 'directory']};
        const weights = 'D:/models/custom.safetensors';
        const builtin_files = ['config.json', 'tokenizer.json', 'tokenizer_config.json'];
        const calls = [];
        const panel = createModelManagement({t: settingsText, request: async (route, payload) => {
            calls.push([route, payload]);
            if (payload.action === 'inspect') return {candidate: {id: 'standalone', label: 'Custom weights', bytes: 2 ** 31,
                files: ['model.safetensors', ...builtin_files], builtin_files}};
            return {};
        }});
        const all = () => descendants(panel.element);
        const button = (en, zh) => all().find(node => node.className === 'st-btn-t' && node.textContent === settingsText(en, zh))?.parentNode;
        const update = ready => panel.update({slots: [{...model, local_uses_builtin_files: ready}], local_available: true, native_picker: true});
        update(false);
        button('Manage', '管理').onclick();
        assert.ok(all().some(node => node.textContent?.includes('model.safetensors.index.json')));
        update(true);
        assert.ok(all().some(node => node.textContent?.includes('Qwen3-VL Safetensors')));
        const path = all().find(node => node.type === 'text');
        path.value = weights; path.oninput();
        await all().find(node => node.tag === 'form').onsubmit({preventDefault() {}});
        assert.deepEqual(calls.at(-1), ['model-component', {action: 'inspect', slot: model.id, source: 'local', path: weights}]);
        const review = all().find(node => node.className === 'st-model-review');
        assert.ok(review.children.some(node => node.textContent === settingsText('This import reuses files from the installed built-in model.',
            '本次导入会复用已安装内置模型的文件。')));
        assert.ok(review.children.some(node => node.textContent === builtin_files.join(' · ')));
        assert.ok(review.children.some(node => node.textContent === `2.0 GB · ${settingsText('{count} files', '{count} 个文件', {count: 4})}`));
        const agreements = all().filter(node => node.type === 'checkbox');
        assert.equal(agreements.length, 1);
        const [accept] = agreements;
        const install = button('Install version', '安装版本');
        assert.equal(install.disabled, true);
        accept.checked = true; accept.onchange();
        assert.equal(install.disabled, false);
        await install.onclick();
        assert.deepEqual(calls.at(-1), ['model-component', {action: 'install', slot: model.id, candidate_id: 'standalone', accepted: true}]);
    } finally { globalThis.document = original; }
});

test('system models and pi-H3 pair imports have separate controls', async () => {
    const original = globalThis.document;
    globalThis.document = {createElement: tag => new SettingsElement(tag), createElementNS: (_, tag) => new SettingsElement(tag)};
    try {
        const video = {id: 'video-h3', group: 'video', label: 'Video checkpoint', manager: 'video', default: {id: 'builtin', label: 'MiniMax H3'}};
        const speech = {id: 'voice-clone', group: 'audio', label: 'Voice cloning', default: {id: 'builtin', label: 'CosyVoice3'}};
        const image = {id: 'qwen-image-2.1-turbo-dit', group: 'image', label: 'Qwen denoiser', manager: 'image'};
        const fast = {id: 'pi-h3-2-step', group: 'video', label: 'pi-H3 2-step adapter', supported: true, actions: ['inspect', 'install']};
        const prompt = {id: 'prompt-vlm', group: 'prompt', label: 'Prompt enhancement', default: {id: 'builtin', label: 'Qwen'}};
        const panel = createModelManagement({t: settingsText});
        panel.update({slots: [video, speech, image, fast, prompt], local_available: false});
        const all = () => descendants(panel.element);
        const toggles = () => all().filter(node => node.dataset.modelToggle).map(node => node.dataset.modelToggle);
        assert.deepEqual(toggles().sort(), [prompt.id, speech.id].sort());
        assert.equal(all().some(node => node.className === 'st-gh' && node.textContent?.includes('视频生成')), false);
        const search = all().find(node => node.type === 'search');
        search.value = 'cosyvoice';
        search.oninput();
        assert.deepEqual(toggles(), [speech.id]);
        all().find(node => node.dataset.modelToggle === speech.id).onclick();
        assert.equal(all().some(node => node.tag === 'form'), false);
        search.value = 'pi-h3';
        search.oninput();
        assert.deepEqual(toggles(), []);
        const calls = [], weights = createModelManagement({t: settingsText, piWeights: true, request: async (action, payload) => {
            calls.push([action, payload]);
            return {candidate: {id: 'pair', files: ['adapter', 'constants']}};
        }});
        weights.update({slots: [video, speech, image, fast, prompt], local_available: true, native_picker: false});
        const controls = () => descendants(weights.element);
        const [toggle] = controls().filter(node => node.dataset.modelToggle);
        assert.equal(toggle.dataset.modelToggle, fast.id);
        toggle.onclick();
        const path = controls().find(node => node.type === 'text');
        path.value = '/model-library/pi-h3-pair'; path.oninput();
        await controls().find(node => node.tag === 'form').onsubmit({preventDefault() {}});
        assert.deepEqual(calls, [['model-component', {action: 'inspect', slot: fast.id, source: 'local', path: path.value}]]);
    } finally { globalThis.document = original; }
});

test('package editing preserves drafts while an import adds a new binding choice', async () => {
    const original = globalThis.document;
    const hadWindow = Object.hasOwn(globalThis, 'window');
    const originalWindow = globalThis.window;
    globalThis.document = {createElement: tag => new SettingsElement(tag), createElementNS: (_, tag) => new SettingsElement(tag)};
    globalThis.window = {dispatchEvent() {}};
    try {
        const imported = 'ab'.repeat(12), calls = [];
        const spec = {
            id: 'qwen-image-2.1', category: 'image', family: 'qwen-image-2.1-turbo',
            label: 'Qwen-Image 2.1', label_zh: 'Qwen-Image 2.1',
            roles: [{id: 'dit', label: 'Denoiser', label_zh: '去噪器', choices: [
                {id: 'builtin', label: 'Built-in', label_zh: '内置', builtin: true},
            ]}],
            parameters: [],
        };
        const doc = {
            types: [spec],
            packages: [{id: 'pkg_' + 'cd'.repeat(16), type: spec.id, name: 'Mine', builtin: false,
                bindings: {dit: 'builtin'}, parameters: {}, ready: true}],
            active: {image: 'builtin:qwen-image-2.1'}, legacy_fast: {}, shared_encoder: 'builtin',
        };
        const panel = createModelPackages({t: settingsText, onImportImage: (...args) => { calls.push(args); return true; },
            request: async (action, payload) => { calls.push([action, payload]); return {}; }});
        panel.update(doc);
        const all = () => descendants(panel.element);
        const pack = doc.packages[0], field = name => all().find(node => node.dataset.packageField === `${pack.id}/${name}`);
        const button = (en, zh) => all().find(node => node.className === 'st-btn-t' && node.textContent === settingsText(en, zh)).parentNode;
        field('name').value = 'Adjusted'; field('name').oninput();
        button('Manage weights', '管理权重').onclick();
        assert.deepEqual(calls, [[spec.family, 'dit']]);
        const next = structuredClone(doc);
        next.types[0].roles[0].choices.push({id: imported, label: 'Imported weight'});
        panel.update(next);
        assert.equal(field('name').value, 'Adjusted');
        assert.ok(field('dit').children.some(choice => choice.value === imported));
        field('dit').value = imported; field('dit').onchange();
        await button('Save', '保存').onclick();
        assert.deepEqual(calls.at(-1), ['model-package', {action: 'update', id: pack.id, name: 'Adjusted', bindings: {dit: imported}}]);
    } finally {
        globalThis.document = original;
        if (hadWindow) globalThis.window = originalWindow;
        else delete globalThis.window;
    }
});

test('a local picture package survives a global switch and reports missing or damaged weights', () => {
    const family = 'qwen-image-2.1-turbo';
    const builtin = {id: 'builtin:qwen-image-2.1', family, builtin: true, ready: true, active: false};
    const custom = {id: 'pkg_' + 'ab'.repeat(16), family, name: 'My Qwen', ready: true, active: true};
    const info = {models: [{id: family, ready: true}], image_packages: [builtin, custom]};
    const rows = imagePackageRows(info);
    assert.equal(preferredImagePackage(info, rows, null).packageId, custom.id);
    assert.equal(preferredImagePackage(info, rows, builtin.id).packageId, builtin.id);
    info.image_packages = [builtin, {...custom, components_ready: false, ready: false}];
    assert.equal(imagePackageState(info, family, rows[1]).state, 'unavailable');
    info.image_packages = [builtin];
    const removed = preferredImagePackage(info, imagePackageRows(info), custom.id, rows[1]);
    assert.equal(removed.packageId, custom.id);
    assert.equal(imagePackageState(info, family, removed).state, 'unavailable');
    info.models[0].ready = false;
    info.image_packages = [{...builtin, ready: false, components_ready: true}];
    assert.equal(imagePackageState(info, family, rows[0]).state, 'missing');
});

test('local H3 scans keep checkpoints independent through review, copy and activation', async () => {
    const original = globalThis.document;
    globalThis.document = {createElement: tag => new SettingsElement(tag), createElementNS: (_, tag) => new SettingsElement(tag)};
    try {
        const builtin = {id: 'official', label: 'MiniMax H3'};
        const imported = {id: 'ref-profile', label: 'Checkpoint One', kind: 'comfy_h3', source_kind: 'local',
            compatible: true, preset: 'ref2va', bytes: 2 ** 30, format: 'comfy_int8'};
        const presets = [{id: 'fl2va', label: 'FL2VA'}, {id: 'ref2va', label: 'Ref2VA'}];
        const initial = {available: true, local_available: true, comfy_h3_available: true, installed: [builtin], active: builtin};
        const waiting = {phase: 'copying', id: imported.id, source_kind: 'local'};
        const ready = {...initial, installed: [builtin, imported]};
        const requests = [];
        let activated, refreshes = 0, picker = 0;
        const panel = hfModelSettings({refresh: () => { refreshes++; }, onActivate: model => { activated = model; },
            request: async (action, payload) => {
                requests.push([action, payload]);
                if (action === 'video-model-local-pick') {
                    if (picker++ === 1) return {video_models: initial};
                    return {video_models: initial, candidates: [
                        {id: 'one', label: imported.label, bytes: imported.bytes, format: imported.format, compatible: true, presets},
                        {id: 'two', label: 'Other Checkpoint', bytes: 2 ** 28, format: 'comfy_float', compatible: true, presets},
                        {id: 'bad', label: 'Unsupported File', compatible: false, presets, compatibility_reason: 'Invalid tensor layout.'},
                    ]};
                }
                if (action === 'video-model-local-comfy-inspect') return {candidate: imported};
                if (action === 'video-model-local-copy') return {video_models: {...initial, task: waiting}};
                if (action === 'video-model-activate') return {video_models: {...ready, active: imported}};
                assert.fail(`Unexpected action ${action}`);
            }});
        const all = () => panel.elements.flatMap(descendants);
        const named = text => all().find(node => node.textContent === text);
        const button = text => named(text)?.parentNode;
        const row = example => named(example).parentNode.parentNode;
        panel.update({...initial, comfy_h3_available: false});
        const scanLabel = settingsText('Scan ComfyUI H3 folder', '扫描 ComfyUI H3 权重目录');
        const copyLabel = settingsText('Copy and verify', '复制并验证');
        assert.equal(button(scanLabel).hidden, true);
        panel.update(initial);
        const scan = button(scanLabel);
        assert.equal(scan.hidden, false);
        await scan.onclick();
        assert.equal(named('Invalid tensor layout.').className, 'is-warn');
        assert.equal(row('Unsupported File').querySelectorAll('button')[0].hidden, true);
        assert.ok(named('ComfyUI INT8 · 1.0 GB'));
        const one = row('Checkpoint One'), two = row('Other Checkpoint');
        const [firstPreset] = one.querySelectorAll('select'), [secondPreset] = two.querySelectorAll('select');
        firstPreset.value = 'ref2va';
        firstPreset.onchange();
        assert.equal(secondPreset.value, 'fl2va');
        await scan.onclick();
        assert.equal(firstPreset.value, 'ref2va', 'Cancelling the picker retains the previous scan and choice');
        await one.querySelectorAll('button')[0].onclick();
        assert.deepEqual(requests.at(-1), ['video-model-local-comfy-inspect', {id: 'one', preset: 'ref2va'}]);
        assert.equal(button(copyLabel).disabled, false);
        await button(copyLabel).onclick();
        assert.deepEqual(requests.at(-1), ['video-model-local-copy', {id: 'ref-profile', accepted: true}]);
        assert.ok(named(settingsText('Importing', '正在导入')));
        assert.equal(two.querySelectorAll('button')[0].disabled, true);
        panel.update(ready);
        assert.ok(named(settingsText('Installed', '已安装')));
        await one.querySelectorAll('button')[0].onclick();
        assert.deepEqual(requests.at(-1), ['video-model-activate', {id: 'ref-profile'}]);
        assert.equal(activated, imported);
        assert.ok(refreshes >= 3);
        assert.equal(one.querySelectorAll('button')[0].hidden, true);
    } finally { globalThis.document = original; }
});

test('video replacement accepts a configured path when the local native picker is unavailable', async () => {
    const original = globalThis.document;
    globalThis.document = {createElement: tag => new SettingsElement(tag), createElementNS: (_, tag) => new SettingsElement(tag)};
    try {
        const requests = [];
        const panel = hfModelSettings({refresh() {}, request: async (action, payload) => {
            requests.push([action, payload]);
            return {};
        }});
        const all = () => panel.elements.flatMap(descendants);
        const control = (en, zh) => all().find(node => node.textContent === settingsText(en, zh))?.parentNode;
        panel.update({available: true, local_available: true, native_picker: false});
        const manifest = control('Check cache manifest', '检查缓存清单');
        const pathLabel = control('Path in a configured model folder', '已配置模型文件夹中的路径');
        const path = pathLabel.querySelectorAll('input')[0];
        assert.equal(pathLabel.hidden, false);
        assert.equal(manifest.disabled, true);
        path.value = ' /models/prepare/manifest.json ';
        path.oninput();
        assert.equal(manifest.disabled, false);
        await manifest.onclick();
        assert.deepEqual(requests.at(-1), ['video-model-local-pick', {selection: 'cache', path: '/models/prepare/manifest.json'}]);
    } finally { globalThis.document = original; }
});

test('video Hub import checks the selected native H3 preset and can still inspect VDN models', async () => {
    const original = globalThis.document;
    globalThis.document = {createElement: tag => new SettingsElement(tag), createElementNS: (_, tag) => new SettingsElement(tag)};
    try {
        const stock = {id: 'official', label: 'MiniMax H3'};
        const repo = 'catalog/mini-max-h3', reference = `https://huggingface.co/${repo}`;
        const remote = {id: 'remote-h3', kind: 'comfy_h3', preset: 'ref2va', label: 'Native checkpoint', repo,
            revision: 'f'.repeat(40), license: 'apache-2.0', format: 'comfy_int8', compatible: true, bytes: 2 ** 30};
        const initial = {available: true, local_available: true, comfy_h3_available: true, installed: [stock], active: stock};
        const installed = {...initial, installed: [stock, remote]};
        const calls = [];
        let active;
        const panel = hfModelSettings({refresh() {}, onActivate: value => { active = value; }, request: async (action, payload) => {
            calls.push([action, payload]);
            if (action === 'video-model-inspect') return {candidate: payload.preset ? remote : null};
            if (action === 'video-model-install') return {video_models: installed};
            if (action === 'video-model-activate') return {video_models: {...installed, active: remote}};
            assert.fail(`Unexpected action ${action}`);
        }});
        const all = () => panel.elements.flatMap(descendants);
        const find = (en, zh) => all().find(node => node.textContent === settingsText(en, zh));
        const check = () => find('Check compatibility', '检查兼容性').parentNode.onclick();
        panel.update(initial);
        const input = find('Hugging Face model', 'Hugging Face 模型').parentNode.querySelectorAll('input')[0];
        const preset = find('Video model and preset', '视频模型与预设').parentNode.querySelectorAll('select')[0];
        input.value = reference;
        input.oninput();
        assert.equal(preset.value, '');
        await check();
        assert.deepEqual(calls.at(-1), ['video-model-inspect', {reference}]);
        assert.equal(panel.focusComfy(), true);
        assert.equal(preset.value, 'fl2va');
        preset.value = 'ref2va';
        preset.onchange();
        await check();
        assert.deepEqual(calls.at(-1), ['video-model-inspect', {reference, preset: 'ref2va'}]);
        const agreement = all().find(node => node.type === 'checkbox');
        const download = find('Download model', '下载模型').parentNode;
        assert.equal(download.disabled, true);
        agreement.checked = true;
        agreement.onchange();
        await download.onclick();
        assert.deepEqual(calls.at(-1), ['video-model-install', {id: remote.id, accepted: true}]);
        await find('Use model', '使用模型').parentNode.onclick();
        assert.deepEqual(calls.at(-1), ['video-model-activate', {id: remote.id}]);
        assert.equal(active, remote);
        assert.equal(panel.focusVideo(), true);
        assert.equal(preset.value, '');
    } finally { globalThis.document = original; }
});

test('settings import and activate the shared H3 encoder independently of H3 Image readiness', async () => {
    const original = globalThis.document;
    globalThis.document = {createElement: tag => new SettingsElement(tag), createElementNS: (_, tag) => new SettingsElement(tag)};
    try {
        const model = 'minimax-h3-image', component = 'text_encoder';
        const builtin = {id: `official:${model}:${component}`, model, component, label: 'FreeVideo encoder'};
        const imported = {id: 'encoder-profile', model, component, label: 'New shared encoder', format: 'nvfp4',
            source_kind: 'local', compatible: true, bytes: 2 ** 30};
        const status = (active, installed, task = {}) => ({available: true, local_available: true,
            families: [{id: model, ready: false, label: 'MiniMax H3 Image'}], installed: [], task,
            components: {[model]: {dit: {ready: false, installed: []}, [component]: {ready: true, active, installed}}}});
        const requests = [];
        let activations = 0;
        const waiting = {id: imported.id, candidate: imported, operation: 'activate', phase: 'waiting_for_gpu'};
        const panel = hfModelSettings({kind: 'image', refresh() {}, onActivate: () => { activations++; },
            request: async (action, payload) => {
                requests.push([action, payload]);
                if (action === 'image-model-local-pick') return {candidate: imported};
                if (action === 'image-model-local-copy') return {image_models: status(builtin, [builtin], {phase: 'copying'})};
                if (action === 'image-model-activate') return {image_models: status(builtin, [builtin, imported], waiting)};
                assert.fail(`Unexpected action ${action}`);
            }});
        const all = () => panel.elements.flatMap(descendants);
        const button = (en, zh) => all().find(node => node.textContent === settingsText(en, zh))?.parentNode;
        panel.update(status(builtin, [builtin]));
        panel.focusComponent(model, component);
        const [family, role] = all().filter(node => node.tag === 'select');
        assert.deepEqual([family.value, role.value], [model, component]);
        assert.ok(all().some(node => node.textContent?.includes('Qwen3-VL 32B') &&
            node.textContent.includes(settingsText('NVFP4 AWQ or plain NVFP4', 'NVFP4 AWQ 或普通 NVFP4'))));
        await button('Choose local file', '选择本地文件').onclick();
        assert.deepEqual(requests.at(-1), ['image-model-local-pick', {model, component}]);
        await button('Copy and verify', '复制并验证').onclick();
        assert.deepEqual(requests.at(-1), ['image-model-local-copy', {id: imported.id, accepted: true, model, component}]);
        panel.update(status(builtin, [builtin, imported]));
        await button('Use model', '使用模型').onclick();
        assert.deepEqual(requests.at(-1), ['image-model-activate', {id: imported.id, model, component}]);
        assert.equal(activations, 0);
        panel.update(status(imported, [builtin, imported], {...waiting, phase: 'ready'}));
        panel.update(status(imported, [builtin, imported], {...waiting, phase: 'ready'}));
        assert.equal(activations, 1);
    } finally { globalThis.document = original; }
});

test('Qwen encoder settings name the built-in checkpoint and link the inspected examples', () => {
    const original = globalThis.document;
    globalThis.document = {createElement: tag => new SettingsElement(tag), createElementNS: (_, tag) => new SettingsElement(tag)};
    try {
        const model = 'qwen-image-2.1-turbo', role = 'text_encoder';
        const builtin = {id: `official:${model}:${role}`, model, component: role, label: 'FreeVideo Encoder', format: 'FreeVideo'};
        const panel = hfModelSettings({kind: 'image', refresh() {}, request: () => assert.fail('Rendering should be local')});
        panel.update({available: true, families: [{id: model, label: 'Qwen-Image 2.1', ready: true}],
            components: {[model]: {[role]: {ready: true, active: builtin, installed: [builtin]}}}});
        const all = () => panel.elements.flatMap(descendants);
        assert.ok(all().some(node => node.textContent === settingsText('qwen3vl_8b_int8_convrot.safetensors (default)',
            'qwen3vl_8b_int8_convrot.safetensors（默认）')));
        const links = all().filter(node => node.tag === 'a' && node.href?.includes('/blob/'));
        assert.equal(links.length, 4);
        assert.equal(links[0].parentNode.parentNode.hidden, true);
        panel.focusComponent(model, role);
        assert.equal(links[0].parentNode.parentNode.hidden, false);
        assert.ok(links[0].href.includes('/Comfy-Org/Qwen-Image-2.1/blob/'));
        assert.ok(links[1].href.includes('/pottokao/Qwen-Image-2.1-Text-Encoder-Heretic-int8-convrot/blob/'));
        assert.ok(links[2].href.includes('/NidAll/Qwen3VL-8B-Abliterated-INT8-ConvRot/blob/'));
        assert.ok(links[3].href.includes('/paralaif/Huihui-Qwen3-VL-8B-Instruct-abliterated-comfy-int8-convrot/blob/'));
        assert.ok(all().some(node => node.textContent?.includes('BF16') && node.textContent.includes('256')));
    } finally { globalThis.document = original; }
});

test('Studio applies native H3 defaults to a frozen request without changing its saved VDN settings', async () => {
    const native = {id: 'managed-ref', kind: 'comfy_h3', preset: 'ref2va'};
    assert.equal(await activeVideoModel(async path => {
        assert.equal(path, '/freevideo/setup');
        return {ok: true, json: async () => ({video_models: {active: native}})};
    }), native);
    const inputs = {base_steps: 8, two_pass: true, preview: true, step_cache: 'fbcache', fast_mode: 'fast2',
        upscale_factor: '1.2', seed: 42, text: 'An original note', loras: ['1', 0]};
    const graph = {output: {1: {class_type: 'FreeVideoGenerate', inputs},
        2: {class_type: 'FreeVideoGenerate', inputs: {...inputs}}}};
    const snapshot = applyVideoModelSnapshot(structuredClone(graph), 1, native);
    assert.deepEqual(snapshot.output[1].inputs, {...inputs, native_h3_preset: 'managed-ref', base_steps: 20,
        two_pass: false, preview: false, step_cache: 'none', upscale_factor: '2', fast_mode: 'none'});
    assert.deepEqual(snapshot.output[2], graph.output[2]);
    assert.equal(graph.output[1].inputs.two_pass, true);
    const vdn = applyVideoModelSnapshot(structuredClone(graph), 1, {id: 'official'});
    assert.deepEqual(vdn.output[1].inputs, {...inputs, native_h3_preset: ''});
});

test('A pi-H3 snapshot fixes the adapter and steps without changing the draft or the active model', () => {
    const active = {id: 'managed-ref', kind: 'comfy_h3'};
    const draft = {output: {1: {class_type: 'FreeVideoGenerate', inputs: {
        text: 'Rain', base_steps: 8, refine_steps: 6, two_pass: true, preview: true, step_cache: 'fbcache', upscale_factor: '1.5',
    }}}};
    for (const [model, steps] of [['fast2', 2], ['fast4', 4]]) {
        const submitted = applyVideoModelSnapshot(structuredClone(draft), 1, active, model);
        assert.deepEqual(submitted.output[1].inputs, {text: 'Rain', base_steps: steps, refine_steps: 3,
            two_pass: false, preview: false, step_cache: 'none', upscale_factor: '2', fast_mode: model, native_h3_preset: ''});
        assert.equal(cleanOptionalPrompt(submitted).output[1].inputs.fast_mode, model);
        assert.equal(submitted.output[1].inputs.video_package, undefined);
    }
    const packaged = applyVideoModelSnapshot(structuredClone(draft), 1, active, 'fast2', 'builtin:pi-h3-2-step');
    assert.equal(packaged.output[1].inputs.video_package, 'builtin:pi-h3-2-step');
    assert.equal(packaged.output[1].inputs.fast_mode, 'fast2');
    assert.equal(packaged.output[1].inputs.base_steps, 2);
    const rejected = applyVideoModelSnapshot(structuredClone(draft), 1, active, 'fast4', 'not-a-package');
    assert.equal(cleanOptionalPrompt(rejected).output[1].inputs.video_package, 'not-a-package');
    assert.equal(optionalInputValue('video_package', 'pkg_' + 'ab'.repeat(16)), 'pkg_' + 'ab'.repeat(16));
    assert.equal(optionalInputValue('video_package', true), '');
    const current = applyVideoModelSnapshot(structuredClone(draft), 1, {id: 'official'}, 'current');
    assert.deepEqual(current.output[1].inputs, {...draft.output[1].inputs, fast_mode: 'none', native_h3_preset: ''});
    assert.equal(applyVideoModelSnapshot(packaged, 1, {id: 'official'}, 'current').output[1].inputs.video_package, '');
    const linked = structuredClone(draft); linked.output[1].inputs.base_steps = ['2', 0];
    assert.throws(() => applyVideoModelSnapshot(linked, 1, active, 'fast4'), /pi_h3_linked_sampling/);
    assert.deepEqual(linked.output[1].inputs.base_steps, ['2', 0]);
});

test('the video catalog restores a custom package and a captured choice survives another choice in the same mode', async () => {
    const names = ['document', 'window', 'localStorage', 'addEventListener', 'removeEventListener'];
    const previous = names.map(name => [name, Object.getOwnPropertyDescriptor(globalThis, name)]);
    const make = tag => new SettingsElement(tag), noop = () => {};
    const first = 'pkg_' + 'ab'.repeat(16), second = 'pkg_' + 'cd'.repeat(16);
    const scope = 'package-test', selection = new Map([[`freevideo.video.model.${scope}`, first]]);
    const events = new EventTarget(), changes = [], requests = [];
    globalThis.document = {head: make('head'), createElement: make, createElementNS: (_, tag) => make(tag),
        querySelectorAll: () => [], addEventListener: noop, removeEventListener: noop};
    globalThis.window = events;
    globalThis.localStorage = {getItem: key => selection.get(key), setItem: (key, value) => selection.set(key, value)};
    globalThis.addEventListener = globalThis.removeEventListener = noop;
    const type = 'pi-h3-2-step', spec = {id: type, category: 'video', mode: 'fast2', label: 'pi-H3 2-step'};
    const packages = [{id: first, type, name: 'First', ready: true}, {id: second, type, name: 'Second', ready: true}];
    let officialStatus = {present: false, published: true, compatible: true, install: {state: 'idle'}};
    const fetchApi = async path => {
        requests.push(path);
        return {ok: true, json: async () => path.includes('view=video-packages')
            ? {video_models: {active: {id: 'official'}}, model_packages: {types: [spec], packages}}
            : path.includes('target=builtin') ? officialStatus : {present: true}};
    };
    const picker = createVideoModelPicker({t: settingsText, scope, onChange: () => changes.push(picker.choice()), fetchApi});
    try {
        assert.deepEqual(picker.choice(), {mode: null, packageId: first, pending: true});
        await picker.ready();
        const captured = picker.choice();
        assert.deepEqual(captured, {mode: 'fast2', packageId: first, pending: false});
        assert.deepEqual(changes, [captured]);
        assert.deepEqual(requests.filter(path => path.startsWith('/freevideo/setup')), ['/freevideo/setup?view=video-packages']);
        picker.select(second);
        assert.equal(sameVideoChoice(captured, picker.choice()), false);
        const draft = {output: {1: {class_type: 'FreeVideoGenerate', inputs: {}}}};
        const input = applyVideoModelSnapshot(draft, 1, picker.active(), captured.mode, captured.packageId).output[1].inputs;
        assert.equal(input.video_package, first);
        const official = piVideoPacks(fetchApi, 'builtin');
        await official.read('fast2');
        officialStatus = {...officialStatus, install: {state: 'running', done: 10}};
        await official.read('fast2');
        officialStatus = {...officialStatus, install: {state: 'running', done: 20}};
        await official.read('fast2');
        assert.equal(requests.filter(path => path.startsWith('/freevideo/setup')).length, 1);
        officialStatus = {...officialStatus, present: true, install: {state: 'done'}};
        await official.read('fast2');
        await picker.ready();
        assert.equal(requests.filter(path => path.startsWith('/freevideo/setup')).length, 2);
        packages.pop();
        events.dispatchEvent(new Event(MODEL_PACKAGES_CHANGED));
        await picker.ready();
        assert.deepEqual(picker.choice(), {mode: null, packageId: second, pending: false});
        assert.equal(picker.status('fast2', second).compatibility_reason, 'package');
    } finally {
        picker.dispose();
        for (const [name, value] of previous) {
            if (value) Object.defineProperty(globalThis, name, value); else delete globalThis[name];
        }
    }
});

test('Video admission reads the model-specific duration and preserves legacy fast2 grids', () => {
    const grid = {status: 'ready', sizes: [{width: 384, height: 256}], lengths: [{frames: 39}, {frames: 56}],
        fast_mode: {listed: true, max_frames: [56], plan: [[0, 0]], estimate_seconds: [[5, 6]]},
        fast_modes: {fast4: {listed: true, max_frames: [39], plan: [[0, -1]], estimate_seconds: [[9, null]]}}};
    const info = (mode, frames) => piVideoModeInfo(grid, mode, 384, 256, frames);
    const en = en => en;
    assert.equal(info('fast2', 56).seconds, 6);
    assert.equal(info('fast4', 39).seconds, 9);
    assert.match(piVideoProblem(en, 'fast4', {info: info('fast4', 56), frames: 56}), /exceed/);
    assert.equal(piVideoProblem(en, 'fast2', {info: info('fast2', 56), frames: 56}), '');
    assert.match(piVideoProblem(en, 'fast4', {multipart: true}), /independent clip/);
    assert.match(piVideoProblem(en, 'fast4', {originalAudio: true}), /own audio/);
    assert.match(piVideoProblem(en, 'fast4', {info: {known: true, listed: false, reason: 'gpu'}}), /NVIDIA/);
});
