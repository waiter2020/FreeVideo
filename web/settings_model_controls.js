// Shared by the standalone Models page and the original settings room.
import {groupHead} from './settings_kit.js';
import {t} from './settings_words.js';
import {IMAGE_MODEL_CHANGED} from './image_view_models.js';
import { hfModelSettings } from './settings_video_models.js';
import { createModelManagement } from './model_management.js';
import { createModelPackages } from './model_packages.js';
import { createSettingsPiVideoPacks } from './settings_pi_video_packs.js';
import { MODEL_PACKAGES_CHANGED, VIDEO_MODEL_CHANGED } from './video_model.js';

export function createModelControls({fetchApi, request, refresh, onImageChange}) {
    const modelRequest = {request, refresh};
    const videoModels = hfModelSettings({...modelRequest, onActivate: active => {
        window.dispatchEvent(new CustomEvent(VIDEO_MODEL_CHANGED, {detail: active}));
    }});
    const imageModels = hfModelSettings({...modelRequest, kind: 'image', onActivate: () => {
        window.dispatchEvent(new Event(IMAGE_MODEL_CHANGED));
        onImageChange?.();
    }});
    const [videoHead] = videoModels.elements;
    const packageChanged = () => window.dispatchEvent(new Event(MODEL_PACKAGES_CHANGED));
    const modelPackages = createModelPackages({...modelRequest, t, onImportImage: imageModels.focusComponent});
    const piWeights = createModelManagement({...modelRequest, t, piWeights: true, onReady: packageChanged});
    const piFiles = createSettingsPiVideoPacks({fetchApi, t, target: 'builtin', onReady: () => { packageChanged(); void refresh(); }});
    const modelManagement = createModelManagement({...modelRequest, t, onManage: model => {
        if (model.manager === 'video' && (model.manager_component === 'comfy_h3' ? videoModels.focusComfy() : videoModels.focusVideo())) return;
        const target = model.manager === 'pi-video' ? modelPackages.element : model.manager === 'video' ? videoHead : imageModels.elements[0];
        target.scrollIntoView?.({block: 'start'});
        target.tabIndex = -1;
        target.focus({preventScroll: true});
    }});
    function update(info = {}, busy = false) {
        modelManagement.update(info.model_components, busy);
        piWeights.update(info.model_components, busy);
        const installing = busy || modelManagement.busy();
        const image = info.image_models;
        videoModels.update(info.video_models, installing || modelPackages.busy());
        imageModels.update(image?.task?.operation === 'set-shared-encoder' ? {...image, task: null} : image,
            installing || modelPackages.busy());
        const blocked = busy || videoModels.busy() || imageModels.busy();
        modelPackages.update(info.model_packages, blocked || modelManagement.busy());
        modelManagement.update(undefined, blocked || modelPackages.busy());
        piWeights.update(undefined, blocked || modelPackages.busy());
    }
    return {
        video: [modelManagement.element, ...videoModels.elements, groupHead(t('Built-in pi-H3 files', 'pi-H3 内置文件')),
            piFiles.element, modelPackages.element, piWeights.element],
        image: imageModels.elements,
        update,
        busy: () => videoModels.busy() || imageModels.busy() || modelManagement.busy() || modelPackages.busy(),
        dispose: piFiles.dispose,
    };
}
