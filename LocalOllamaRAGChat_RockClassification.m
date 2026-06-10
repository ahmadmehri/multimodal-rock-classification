function LocalOllamaRAGChat_RockClassification

close all force hidden;
clc;
evalin('base', 'clear;');


fig = uifigure('Name', 'Ollama RAG Chat + Rock Classification', 'Position', [100 100 1500 800]);
movegui(fig, 'center');
fig.WindowState = 'maximized';

fig.UserData = struct(...
    'apiType', 'local',...
    'apiUrl', "http://localhost:11434/api/generate",...
    'embedUrl', "http://localhost:11434/api/embed",...
    'cloudChatUrl', "https://api.ollama.com/v1/chat/completions",...
    'cloudEmbedUrl', "https://api.ollama.com/api/embed",...
    'apiKey', '',...
    'httpOptions', weboptions('MediaType', 'application/json',...
    'RequestMethod', 'post',...
    'ArrayFormat', 'json',...
    'Timeout', 300),...
    'messages', struct('role', {'system'}, 'content', {'You are a helpful assistant with access to uploaded documents.'}),...
    'currentFiles', {{}},...
    'model', '',...
    'embedModel', '',...        % discovered from the running Ollama at connect time — never hardcoded
    'systemPrompt', ['You are a helpful geological and research assistant with access to: ' ...
    '(1) uploaded text documents, and (2) a rock classification database with visual and ' ...
    'textual descriptions. When answering questions about rocks or minerals, cite specific ' ...
    'samples from the database when relevant. Provide scientifically accurate responses.'],...
    'modelOptions', struct(...
    'temperature', 0.1,...
    'top_p', 0.5,...
    'top_k', 40,...
    'num_ctx', 2048,...
    'seed', 0,...
    'num_predict', -1),...
    'connectionStatus', 'unknown',...
    'availableModels', {{}},...
    'availableEmbedModels', {{}},...
    'documentChunks', {{}},...
    'chunkEmbeddings', [],...
    'chunkMetadata', {{}},...
    'ragEnabled', true,...
    'maxRetrievals', 3,...
    'chunkSize', 500,...
    'similarityThreshold', 0.1,...
    'rockModule', [],...
    'rockQueryImage', '',...
    'rockRetrievalK', 3,...
    'rockSimilarityThreshold', 0.5,...
    'rockAmbiguityTolerance', 0.05,...
    'visionModel', '',...
    'verifiedCloudModels', {{}},...
    'failedCloudModels',  {{}},...
    'visionImageMode', 'Individual images',...
    'availableVisionModels', {{}},...
    'multiCNNMode', false,...
    'activeModels', {{'resnet50','resnet18','vgg16','vgg19','googlenet'}});

historyBox = uihtml(fig,...
    'Position', [20 180 760 550],...
    'HTMLSource', '<html><body style="font-family: Arial; font-size: 12px; background-color: white; padding: 10px;"></body></html>');

rockPanel = uipanel(fig, 'Title', 'Rock Classification', ...
    'Position', [790 410 590 300], ...
    'BackgroundColor', [1 0.95 0.95]);
fig.UserData.rockPanel = rockPanel;   % referenced by the "busy" banner (color-weight + CNN switch)

RX = 180;
RW = 390;
PANELBG = [1 0.95 0.95];

rockImageAxes = uiaxes(rockPanel, 'Position', [10 40 160 160]);
rockImageAxes.XTick = [];
rockImageAxes.YTick = [];
rockImageAxes.Color = PANELBG;
rockImageAxes.XColor = PANELBG;
rockImageAxes.YColor = PANELBG;
title(rockImageAxes, 'Query Image', 'FontSize', 10);

uibutton(rockPanel, 'push', 'Text', '✂ Crop (free-shape)', ...
    'Position', [10 11 160 26], ...
    'FontSize', 10, ...
    'Tooltip', ['Draw a free-shape boundary around the rock to remove the ' ...
                'background. Only pixels inside the boundary are kept for ' ...
                'classification.'], ...
    'ButtonPushedFcn', @(~,~) cropRockImage());

uibutton(rockPanel, 'push', 'Text', 'Select Image', ...
    'Position', [RX 182 100 28], ...
    'ButtonPushedFcn', @(btn,event) selectRockImage);

uibutton(rockPanel, 'push', 'Text', 'Classification', ...
    'Position', [RX+116 182 100 28], ...
    'BackgroundColor', [0.8 0.3 0.3], ...
    'FontColor', [1 1 1], ...
    'ButtonPushedFcn', @(btn,event) classifyRock);

uibutton(rockPanel, 'push', 'Text', 'Manage Database', ...
    'Position', [RX+290 182 110 28], ...
    'ButtonPushedFcn', @(btn,event) openRockDatabaseManager);

rockStatusLabel = uilabel(rockPanel, ...
    'Position', [RX 154 RW 22], ...
    'Text', 'Rock Database: Not initialized', ...
    'FontColor', [0.5 0.5 0.5], ...
    'FontSize', 11);
fig.UserData.rockStatus = rockStatusLabel;

uilabel(rockPanel, 'Position', [RX 124 64 22], 'Text', 'Samples K:', ...
    'Tooltip', 'How many nearest database samples the CNN retrieves.');
kSpinner = uispinner(rockPanel, ...
    'Position', [RX+66 124 44 22], ...
    'Limits', [1 10], ...
    'Value', 3, ...
    'ValueChangedFcn', @(sp,~) updateRetrievalK(sp.Value));

uilabel(rockPanel, 'Position', [RX+118 124 56 22], 'Text', 'CNN Min:', ...
    'Tooltip', sprintf(['Minimum CNN (visual) similarity to accept a match.\n' ...
    'If the top CNN match is below this, classification is aborted.']));
simThreshSpinner = uispinner(rockPanel, ...
    'Position', [RX+176 124 50 22], ...
    'Limits', [0 1], ...
    'Step', 0.05, ...
    'Value', fig.UserData.rockSimilarityThreshold, ...
    'ValueDisplayFormat', '%.2f', ...
    'ValueChangedFcn', @(sp,~) setfield_wrapper('rockSimilarityThreshold', sp.Value));

uilabel(rockPanel, 'Position', [RX+234 124 56 22], 'Text', 'Sem Min:', ...
    'Tooltip', sprintf(['Dual-Stream: minimum SEMANTIC (text) similarity for a ' ...
    'candidate found ONLY by the text stream to be added to the pool.\n\n' ...
    'Lower = the semantic stream contributes more candidates (the LLM still ' ...
    'filters them visually).\n' ...
    '  ~0.50  built-in offline embedding (recommended)\n' ...
    '  ~0.70  sharper neural embedding models\n\n' ...
    'The #1 semantic match is always included regardless of this value.']));
semMinSpinner = uispinner(rockPanel, ...
    'Position', [RX+292 124 50 22], ...
    'Limits', [0 1], ...
    'Step', 0.05, ...
    'Value', 0.70, ...
    'ValueDisplayFormat', '%.2f', ...
    'Tooltip', 'Dual-Stream semantic-only admission threshold. Lower = more semantic candidates.', ...
    'ValueChangedFcn', @(sp,~) onSemMinChanged(sp.Value));
fig.UserData.semanticOnlyMinSim = 0.70;
fig.UserData.dualStreamWeight   = 0.50;   % CNN vs semantic fusion balance (Settings → RAG)
fig.UserData.semMinSpinner      = semMinSpinner;

uilabel(rockPanel, 'Position', [RX+216 94 75 22], ...
    'Text', 'Color Weight:', ...
    'Tooltip', sprintf(['HSV color-histogram contribution to the blended embedding.\n' ...
    '  0.00 = pure CNN  (model swap has full effect)\n' ...
    '  0.30 = CNN-favoured  (recommended)\n' ...
    '  0.50 = balanced\n' ...
    '  0.75 = color-dominated  (CNN choice barely matters)\n\n' ...
    'Changing this re-blends the kd-trees INSTANTLY — no image re-extraction.\n' ...
    'Requires samples in the new separated format (cnn_only + color_only).']));
colorWeightSpinner = uispinner(rockPanel, ...
    'Position', [RX+290 94 58 22], ...             % narrowed 58 → 48 to fit the button
    'Limits', [0 1], ...
    'Step', 0.05, ...
    'Value', 0.30, ...
    'ValueDisplayFormat', '%.2f', ...
    'Enable', 'off', ...                            % stays off until a database is loaded/initialized
    'Tooltip', 'Color contribution to similarity. Lower = CNN matters more.', ...
    'ValueChangedFcn', @(sp, ~) onColorWeightPending(sp.Value));  % lightweight: marks pending only
fig.UserData.colorWeightSpinner = colorWeightSpinner;

colorWeightApplyBtn = uibutton(rockPanel, 'push', ...
    'Text',            '↻ Apply', ...
    'Position',        [RX+348 94 45 22], ...       % x = 520, right-edge = 570 (matches panel)
    'FontSize',        9, ...
    'FontWeight',      'bold', ...
    'BackgroundColor', [0.60 0.60 0.60], ...        % grey = nothing pending
    'FontColor',       [1 1 1], ...
    'Enable',          'off', ...                   % off until a DB is loaded AND the weight is changed
    'Tooltip',         'Apply the selected color weight to the database', ...
    'ButtonPushedFcn', @(~, ~) applyColorWeight());
fig.UserData.colorWeightApplyBtn = colorWeightApplyBtn;

uilabel(rockPanel, 'Position', [RX 94 140 22], 'Text', 'LLM Candidates (0=off):', ...
    'Tooltip', '0 = skip LLM (pure CNN), 1 = validate top hit, 2-5 = rank candidates. Values above 5 shrink composite tiles and may reduce accuracy.');
refImagesSpinner = uispinner(rockPanel, ...
    'Position', [RX+144 94 58 22], ...
    'Limits', [0 10], ...
    'Value', 3, ...
    'Tooltip', '0 = skip LLM (pure CNN), 1 = validate top hit, 2-5 = rank candidates. Values above 5 shrink composite tiles and may reduce accuracy.', ...
    'ValueChangedFcn', @(sp,~) updateReferenceImageCount(sp.Value));
fig.UserData.rockReferenceImageCount = 3;

uilabel(rockPanel, 'Position', [RX+300 250 72 22], 'Text', 'CNN Model:');
cnnDropdown = uidropdown(rockPanel, ...
    'Position', [RX+284 230 100 22], ...
    'Items', {'resnet50', 'resnet18', 'vgg16', 'vgg19', 'googlenet'}, ...
    'Value', 'resnet50', ...
    'ValueChangedFcn', @(dd,~) onSingleCNNModelChanged(dd.Value));
fig.UserData.cnnDropdown = cnnDropdown;

visionModelPanel = uipanel(rockPanel, 'Title', 'Vision Model (Sanity Check)', ...
    'Position', [RX 10 RW 50], ...
    'BackgroundColor', [1 0.92 0.85], ...
    'FontSize', 9);

visionModelDropdown = uidropdown(visionModelPanel, ...
    'Position', [6 6 192 24], ...
    'Items', {'(detecting vision models...)'}, ...
    'Value', '(detecting vision models...)', ...
    'Tooltip', 'Select a vision-capable model for the image sanity check', ...
    'ValueChangedFcn', @(dd,~) onVisionModelChanged(dd.Value));
fig.UserData.visionModelDropdown = visionModelDropdown;

uibutton(visionModelPanel, 'push', 'Text', '↻', ...
    'Position', [204 6 26 24], 'FontSize', 13, ...
    'Tooltip', 'Refresh vision model list', ...
    'ButtonPushedFcn', @(~,~) refreshVisionModels());

uibutton(visionModelPanel, 'push', 'Text', 'Test', ...
    'Position', [236 6 52 24], ...
    'Tooltip', 'Send a blank test call to verify the selected vision model works', ...
    'ButtonPushedFcn', @(~,~) testVisionModel());

visionStatusBadge = uilabel(visionModelPanel, ...
    'Position', [294 6 90 24], 'Text', '● Not tested', ...
    'FontSize', 9, 'FontColor', [0.5 0.5 0.5]);
fig.UserData.visionStatusBadge = visionStatusBadge;

% ── Image delivery mode selector ─────────────────────────────────────────────
uilabel(rockPanel, 'Position', [RX 66 105 22], ...
    'Text', 'Image Delivery:', ...
    'Tooltip', 'How images are sent to the vision LLM during classification');
imageModeDropdown = uidropdown(rockPanel, ...
    'Position', [RX+109 66 235 22], ...
    'Items', {'Individual images', 'Composite grid'}, ...
    'Value', 'Individual images', ...
    'Tooltip', sprintf(['Individual: query + each candidate sent as separate images\n' ...
    '  → use when your model supports multiple images (e.g. LLaVA, qwen-vl)\n' ...
    'Composite: all images stitched into one tiled grid\n' ...
    '  → use for models that only accept a single image per call']), ...
    'ValueChangedFcn', @(dd,~) setfield_wrapper('visionImageMode', dd.Value));
fig.UserData.visionImageMode = 'Individual images';

% ── Multi-CNN pipeline controls ──────────────────────────────────────────────
% New parallel controls; existing cnnDropdown and all elements above unchanged.
uilabel(rockPanel, 'Position', [10 250 130 22], ...
    'Text', 'CNN Pipeline:', ...
    'FontWeight', 'bold', ...
    'FontSize', 10, ...
    'Tooltip', 'Single: uses the CNN Model dropdown above. Multi: fuses all checked models via RRF.');
multiCNNToggle = uidropdown(rockPanel, ...
    'Position', [144 250 230 22], ...
    'Items', {'Single CNN', 'Multi CNN  (RRF fusion)'}, ...
    'Value', 'Single CNN', ...
    'Tooltip', sprintf(['Single: existing single-model pipeline (unchanged).\n' ...
    'Multi: each checked model builds its own index; results fused via RRF.\n' ...
    'Build Index in Multi mode to populate per-model embeddings.']), ...
    'ValueChangedFcn', @(dd,~) onMultiCNNToggleChanged(dd.Value));
fig.UserData.multiCNNToggle = multiCNNToggle;

uilabel(rockPanel, 'Position', [10 230 130 22], ...
    'Text', 'Active CNN Models:', ...
    'FontSize', 9, ...
    'FontColor', [0.4 0.4 0.4], ...
    'Tooltip', 'Check models to include in Multi-CNN retrieval. Ignored in Single mode.');

cbModels = {'resnet50','resnet18','vgg16','vgg19','googlenet'};
cbXPos   = [144, 216, 288, 344, 400];
cbWidths = [ 70,   70,  54,  54,  80];
multiCNNCBs = cell(1, 5);
for cbi_ = 1:5
    multiCNNCBs{cbi_} = uicheckbox(rockPanel, ...
        'Position',  [cbXPos(cbi_) 230 cbWidths(cbi_) 20], ...
        'Text',      cbModels{cbi_}, ...
        'Value',     true, ...
        'FontSize',  9, ...
        'Enable',    'off', ...
        'ValueChangedFcn', @(~,~) onActiveModelsChanged());
end
fig.UserData.multiCNNCBs = multiCNNCBs;

    function onMultiCNNToggleChanged(newVal)
        fig.UserData.multiCNNMode = contains(newVal, 'Multi');
        enableStr = 'off';
        if fig.UserData.multiCNNMode, enableStr = 'on'; end
        for cbi__ = 1:numel(fig.UserData.multiCNNCBs)
            fig.UserData.multiCNNCBs{cbi__}.Enable = enableStr;
        end
        % Deactivate the single-model "CNN Model:" dropdown when Multi-CNN
        % pipeline is selected — model selection is handled by the checkboxes.
        if fig.UserData.multiCNNMode
            fig.UserData.cnnDropdown.Enable = 'off';
        else
            fig.UserData.cnnDropdown.Enable = 'on';
        end
        onActiveModelsChanged();
        if fig.UserData.multiCNNMode
            updateHistory('system', ['🔀 Switched to Multi-CNN mode. ' ...
                'Build/Rebuild Search Index to populate per-model embeddings.']);
        else
            updateHistory('system', '⚙️  Switched to Single-CNN mode (existing pipeline).');
        end
    end

    function onActiveModelsChanged()
        cbNames = {'resnet50','resnet18','vgg16','vgg19','googlenet'};
        selected = {};
        for cbi__ = 1:numel(fig.UserData.multiCNNCBs)
            if fig.UserData.multiCNNCBs{cbi__}.Value
                selected{end+1} = cbNames{cbi__};
            end
        end
        if isempty(selected)
            selected = {'resnet50'};   % always keep at least one
            fig.UserData.multiCNNCBs{1}.Value = true;
        end
        fig.UserData.activeModels = selected;
    end

    function onSingleCNNModelChanged(newModel)

        % ── Guard: module not yet initialized ────────────────────────────
        if isempty(fig.UserData.rockModule)
            updateHistory('system', sprintf( ...
                '⚙️  CNN model set to %s (will apply on next Initialize).', newModel));
            return;
        end

        % ── Guard: same model already active ─────────────────────────────
        if strcmpi(fig.UserData.rockModule.modelName, newModel)
            return;
        end

        oldModel      = fig.UserData.rockModule.modelName;
        newModelLower = lower(strtrim(newModel));

        % ── IMMEDIATE feedback (paint the banner BEFORE any heavy work) ────
        % The per-sample scan loop and (slow-path) network load below can each
        % take a moment; if we waited until then to show the banner the window
        % would look frozen the instant the user picks a model. So disable the
        % dropdown and paint the red "busy" banner as the very FIRST action — a
        % native uilabel renders at once on drawnow, so the busy state appears
        % immediately, before the scan loop even starts.
        fig.UserData.cnnDropdown.Enable       = 'off';
        fig.UserData.modelIndicator.Text      = sprintf( ...
            '⏳  Switching CNN model  %s → %s …', oldModel, newModelLower);
        fig.UserData.modelIndicator.FontColor = [0.85 0.25 0.0];
        showBusyBanner(sprintf( ...
            '⏳  SWITCHING CNN MODEL  %s → %s — please wait, do not click…', ...
            oldModel, newModelLower));
        drawnow;   % ← banner is on screen NOW, before the scan loop below

        nSamples = length(fig.UserData.rockModule.rockDatabase);

        % ── Guard: empty database → reinitialize ──────────────────────────
        if nSamples == 0
            initializeRockModule();
            hideBusyBanner();
            fig.UserData.cnnDropdown.Enable = 'on';
            updateModelIndicator();
            updateHistory('system', sprintf( ...
                '🔄 Module reinitialized with %s (database was empty).', newModel));
            return;
        end

        % ── Count how many samples have cnn_only data for the target model ─
        nWithData = 0;
        for i = 1:nSamples
            s = fig.UserData.rockModule.rockDatabase{i};
            if isfield(s,'cnn_only') && isstruct(s.cnn_only) && ...
                    isfield(s.cnn_only, newModelLower) && ...
                    ~isempty(s.cnn_only.(newModelLower))
                nWithData = nWithData + 1;
            end
        end

        % =================================================================
        % FAST PATH  (every sample already has cnn_only.<newModel>)
        % =================================================================
        if nWithData == nSamples

            % Phase A ── banner already on screen (shown above); just refresh
            % the text for the fast-switch case and flush before deferring work.
            fig.UserData.modelIndicator.Text = sprintf( ...
                '⏳  Fast switch  %s → %s  —  loading network …', oldModel, newModelLower);
            drawnow;   % CEF renders during StartDelay below

            % Phase B ── defer heavy work
            t = timer('ExecutionMode', 'singleShot', 'StartDelay', 0.4, ...
                'ObjectVisibility', 'off', ...
                'TimerFcn', @(src, ~) doFastSwitch(src));
            fig.UserData.pendingCNNTimer = t;
            start(t);
            return;   % ← CEF now has 400 ms to paint the 3 changes above
        end

        % =================================================================
        % SLOW PATH  (uiconfirm first — modal, blocks correctly)
        % =================================================================
        % This path needs a user decision: drop the busy banner and re-enable
        % the dropdown so the confirm dialog is not shown under a "please wait".
        % Phase A below re-shows the banner once the user chooses to proceed.
        hideBusyBanner();
        fig.UserData.cnnDropdown.Enable = 'on';
        updateModelIndicator();

        if nWithData == 0
            msgText = sprintf([ ...
                'Switching CNN model from "%s" to "%s".\n\n' ...
                'No sample currently has cnn_only.%s data — the seed embeddings ' ...
                'must be re-extracted by running\n' ...
                '   Manage Database → Build/Rebuild Search Index\n\n' ...
                'All cnn_only data for other models, color histograms, LLM descriptions ' ...
                'and text embeddings are preserved.\n\nProceed?'], ...
                oldModel, newModel, newModelLower);
        else
            msgText = sprintf([ ...
                'Switching CNN model from "%s" to "%s".\n\n' ...
                '%d of %d sample(s) already have cnn_only.%s data — those will be ' ...
                're-blended instantly.\n' ...
                'The remaining %d sample(s) will need their %s features extracted via\n' ...
                '   Manage Database → Build/Rebuild Search Index\n\n' ...
                'All cnn_only / color / LLM / text data is preserved.\n\nProceed?'], ...
                oldModel, newModel, nWithData, nSamples, newModelLower, ...
                nSamples - nWithData, newModelLower);
        end

        choice = uiconfirm(fig, msgText, 'Switch CNN Model', ...
            'Options',       {'Preserve & Switch', 'Cancel'}, ...
            'DefaultOption', 2, 'CancelOption', 2, 'Icon', 'warning');
        if ~strcmp(choice, 'Preserve & Switch')
            fig.UserData.cnnDropdown.Value = oldModel;
            updateModelIndicator();
            return;
        end

        % Phase A ── 3 CEF messages only; callback exits immediately after
        fig.UserData.cnnDropdown.Enable       = 'off';
        fig.UserData.modelIndicator.Text      = sprintf( ...
            '⏳  Loading CNN network "%s" …', newModelLower);
        fig.UserData.modelIndicator.FontColor = [0.85 0.25 0.0];
        showBusyBanner(sprintf( ...
            '⏳  SWITCHING CNN MODEL  %s → %s — please wait, do not click…', ...
            oldModel, newModelLower));
        drawnow;

        % Phase B ── defer heavy work
        t = timer('ExecutionMode', 'singleShot', 'StartDelay', 0.4, ...
            'ObjectVisibility', 'off', ...
            'TimerFcn', @(src, ~) doSlowSwitch(src));
        fig.UserData.pendingCNNTimer = t;
        start(t);
        % ← CEF now has 400 ms to paint the 3 changes above

        % =================================================================
        %  NESTED TIMER CALLBACKS
        %  Outer variables (oldModel, newModel, newModelLower, nSamples,
        %  nWithData) are captured automatically via nested-function closure.
        % =================================================================

        function doFastSwitch(timerObj)
            % stop() sets Running='off'; callback continues executing.
            % delete() called later (in afterSwitchWork) will then be clean.
            stop(timerObj);

            % Render window: the 3 changes from Phase A become visible here.
            drawnow; pause(0.15);

            % Freeze the rest of the UI (happens during work — that is fine).
            % Snapshot records cnnDropdown='off' (set in Phase A); afterSwitchWork
            % explicitly overrides it back to 'on' after restoreInteractives.
            guiSnap    = freezeAllInteractives(fig);
            cleanupGUI = onCleanup(@() afterSwitchWork(timerObj, guiSnap)); %#ok<NASGU>

            try
                fig.UserData.rockModule.modelName = newModelLower;

                fig.UserData.modelIndicator.Text = sprintf( ...
                    '⏳  Loading CNN network "%s" …', newModelLower);
                showBusyBanner(sprintf( ...
                    '⏳  Loading CNN network "%s" — please wait, do not click…', newModelLower));
                drawnow; pause(0.05);

                fig.UserData.rockModule.loadCNNModel();

                fig.UserData.modelIndicator.Text = sprintf( ...
                    '⏳  Re-blending %d sample(s) …', nSamples);
                showBusyBanner(sprintf( ...
                    '⏳  Re-blending %d sample(s) — please wait, do not click…', nSamples));
                drawnow; pause(0.05);

                fig.UserData.rockModule.rebuildBlendedCache(false);

                updateHistory('system', sprintf([ ...
                    '⚡ Fast switch  %s → %s.  %d sample(s) re-blended from ' ...
                    'existing cnn_only.%s.  Multi-CNN indices preserved.'], ...
                    oldModel, newModel, nSamples, newModelLower));

            catch ME
                % Roll back the model-name change so the module stays consistent
                fig.UserData.rockModule.modelName = oldModel;
                fig.UserData.cnnDropdown.Value    = oldModel;
                updateHistory('system', sprintf( ...
                    '⚠️  Fast switch failed (%s) — model reverted to %s.', ...
                    ME.message, oldModel));
            end
            % afterSwitchWork fires via onCleanup when doFastSwitch returns
        end % doFastSwitch

        % -----------------------------------------------------------------
        function doSlowSwitch(timerObj)
            stop(timerObj);
            drawnow; pause(0.15);

            guiSnap    = freezeAllInteractives(fig);
            cleanupGUI = onCleanup(@() afterSwitchWork(timerObj, guiSnap)); %#ok<NASGU>

            try
                fig.UserData.rockModule.modelName = newModelLower;
                showBusyBanner(sprintf( ...
                    '⏳  Loading CNN network "%s" — please wait, do not click…', newModelLower));
                drawnow; pause(0.05);
                fig.UserData.rockModule.loadCNNModel();

                fig.UserData.modelIndicator.Text = sprintf( ...
                    '⏳  Clearing stale embeddings (%d / %d) …', ...
                    nSamples - nWithData, nSamples);
                showBusyBanner(sprintf( ...
                    '⏳  Clearing stale embeddings (%d / %d) — please wait, do not click…', ...
                    nSamples - nWithData, nSamples));
                drawnow; pause(0.05);

                for i = 1:nSamples
                    s = fig.UserData.rockModule.rockDatabase{i};
                    hasNewSeed = isfield(s,'cnn_only') && isstruct(s.cnn_only) && ...
                        isfield(s.cnn_only, newModelLower) && ...
                        ~isempty(s.cnn_only.(newModelLower));
                    if ~hasNewSeed
                        s.embedding    = [];
                        s.cnn_features = [];
                        fig.UserData.rockModule.rockDatabase{i} = s;
                    end
                end

                fig.UserData.modelIndicator.Text = ...
                    '⏳  Re-blending and rebuilding indices …';
                showBusyBanner( ...
                    '⏳  Re-blending and rebuilding indices — please wait, do not click…');
                drawnow; pause(0.05);

                try
                    fig.UserData.rockModule.rebuildBlendedCache(false);
                catch
                end

                anyMissing = false;
                for i = 1:nSamples
                    s = fig.UserData.rockModule.rockDatabase{i};
                    if ~isfield(s,'embedding') || isempty(s.embedding)
                        anyMissing = true; break;
                    end
                end

                if anyMissing
                    fig.UserData.rockModule.isInitialized = false;
                    updateHistory('system', sprintf([ ...
                        '🔄 Switched %s → %s.  %d sample(s) need cnn_only.%s — ' ...
                        'run Build/Rebuild Search Index.'], ...
                        oldModel, newModel, nSamples - nWithData, newModelLower));
                else
                    updateHistory('system', sprintf( ...
                        '🔄 Switched %s → %s using cached cnn_only.%s data.', ...
                        oldModel, newModel, newModelLower));
                end

            catch ME
                fig.UserData.rockModule.modelName = oldModel;
                fig.UserData.cnnDropdown.Value    = oldModel;
                updateHistory('system', sprintf('❌ Switch failed: %s', ME.message));
            end
            % afterSwitchWork fires via onCleanup when doSlowSwitch returns
        end % doSlowSwitch

        % -----------------------------------------------------------------
        % Shared cleanup — called via onCleanup from both timer callbacks.
        % Restores all controls, then explicitly re-enables cnnDropdown
        % (the snapshot captured it as 'off'; this overrides that entry).
        function afterSwitchWork(timerObj, snap)
            hideBusyBanner();                          % drop the red "please wait" banner
            restoreInteractives(snap);
            fig.UserData.cnnDropdown.Enable = 'on';   % override snapshot's 'off' entry
            updateRockStatus();
            updateModelIndicator();                    % clears '⏳…' text
            if isvalid(timerObj), delete(timerObj); end
        end

    end % onSingleCNNModelChanged

    function onColorWeightChanged(newW)

        if isempty(fig.UserData.rockModule)
            updateHistory('system', sprintf( ...
                '⚙️  Color weight set to %.2f (applies on next Initialize).', newW));
            return;
        end
        if abs(fig.UserData.rockModule.colorWeight - newW) < 1e-6
            return;
        end

        % ── IMMEDIATE feedback (before ANY heavy work) ───────────────────
        % Show the red banner and disable the spinner the INSTANT Apply is
        % pressed, then drawnow — so the busy state paints BEFORE the database
        % scan and the freeze walk below (those were what made feedback lag).
        % A native uilabel paints at once on drawnow (no CEF async lag).
        fig.UserData.colorWeightSpinner.Enable = 'off';
        fig.UserData.modelIndicator.Text       = sprintf('⏳  Applying color weight %.2f …', newW);
        fig.UserData.modelIndicator.FontColor  = [0.85 0.25 0.0];
        showBusyBanner(sprintf( ...
            '⏳  APPLYING COLOR WEIGHT %.2f — please wait, do not click…', newW));
        drawnow;   % ← paint the red banner NOW, before the slower work below

        % Now grey-out every control so stray clicks are ignored. onCleanup
        % hides the banner and restores the UI even if the re-blend errors.
        guiSnap    = freezeAllInteractives(fig);
        cleanupGUI = onCleanup(@() afterColorWork(guiSnap)); %#ok<NASGU>
        drawnow;

        % ── Scan the database (banner already visible) ────────────────────
        nReady = 0;  nLegacy = 0;
        for i = 1:length(fig.UserData.rockModule.rockDatabase)
            s    = fig.UserData.rockModule.rockDatabase{i};
            hasC = isfield(s,'cnn_only')   && isstruct(s.cnn_only) && ...
                ~isempty(fieldnames(s.cnn_only));
            hasK = isfield(s,'color_only') && ~isempty(s.color_only);
            if hasC && hasK
                nReady = nReady + 1;
            elseif isfield(s,'embedding') && ~isempty(s.embedding)
                nLegacy = nLegacy + 1;
            end
        end

        % Legacy-only database: cannot re-blend — drop the busy state and alert.
        if nReady == 0 && nLegacy > 0
            hideBusyBanner();
            drawnow;
            fig.UserData.colorWeightSpinner.Value = fig.UserData.rockModule.colorWeight;
            uialert(fig, sprintf([ ...
                'Color weight cannot be applied — all %d sample(s) use the legacy\n' ...
                'fused-vector format and lack separated cnn_only / color_only fields.\n\n' ...
                'To migrate: Manage Database → Build/Rebuild Search Index,\n' ...
                'tick "Re-extract CNN" AND "Re-extract color", then build.\n' ...
                'After that, this spinner will re-blend instantly.'], nLegacy), ...
                'Legacy Database — Migration Needed', 'Icon', 'warning');
            return;   % onCleanup → afterColorWork restores interactives + controls
        end

        try
            % Apply the new color weight — this drives the banner text via the
            % updateColorProgress callback (re-blend loop, then per-model index).
            fig.UserData.rockModule.setColorWeight(newW, @updateColorProgress);

            if isvalid(fig.UserData.colorWeightSpinner)
                fig.UserData.colorWeightSpinner.Value = newW;
            end
            if nLegacy > 0
                updateHistory('system', sprintf( ...
                    ['🎨 Color weight → %.2f.  Re-blended %d sample(s); ' ...
                    '%d legacy sample(s) untouched.'], newW, nReady, nLegacy));
            else
                updateHistory('system', sprintf( ...
                    ['🎨 Color weight → %.2f.  %d sample(s) re-blended; ' ...
                    'kd-trees refreshed.'], newW, nReady));
            end

        catch ME
            updateHistory('system', sprintf('⚠️ Failed to change color weight: %s', ME.message));
            try
                if isvalid(fig.UserData.colorWeightSpinner) && ~isempty(fig.UserData.rockModule)
                    fig.UserData.colorWeightSpinner.Value = fig.UserData.rockModule.colorWeight;
                end
            catch
                % Ignore secondary UI restoration failures
            end
        end
        % afterColorWork() runs here via onCleanup — closes dialog, restores UI.

        % =================================================================
        %  NESTED HELPERS  (share newW / nReady / nLegacy / fig via closure)
        % =================================================================

        function afterColorWork(snap)
            % Hide the busy banner first so it never lingers over a restored UI.
            hideBusyBanner();

            restoreInteractives(snap);

            % Re-sync the Color Weight controls: the spinner goes back on (a
            % database is loaded), and Apply is disabled again because the spinner
            % now matches the freshly applied weight. The failure path reverts the
            % spinner to the committed value, so this also correctly leaves Apply
            % off (no pending difference).
            updateColorWeightControls();
            updateModelIndicator();
        end

        % Progress callback handed to setColorWeight(). Called as
        % updateColorProgress(frac, msg) from inside the re-blend loop and the
        % per-model index build; updates the native banner text and flushes (full
        % drawnow) so the user sees the work actually progressing.
        function updateColorProgress(frac, msg)
            pct = round(100 * max(0, min(1, frac)));
            if nargin > 1 && ~isempty(msg)
                showBusyBanner(sprintf('⏳  %3d%%  —  %s  (please wait)', pct, msg));
            else
                showBusyBanner(sprintf('⏳  %3d%%  —  applying color weight (please wait)', pct));
            end
            drawnow;
        end

    end % onColorWeightChanged

    function showBusyBanner(msg)
        % Big red "busy" banner across the top of the Rock Classification panel.
        % A native uilabel paints instantly on drawnow (no CEF async lag), so the
        % warning is guaranteed to appear the moment a long operation starts
        % (color-weight apply OR CNN-model switch). Created on first use and
        % reused thereafter.
        if ~isfield(fig.UserData, 'busyBanner') || ...
                isempty(fig.UserData.busyBanner) || ...
                ~isvalid(fig.UserData.busyBanner)
            if isfield(fig.UserData, 'rockPanel') && isvalid(fig.UserData.rockPanel)
                parent = fig.UserData.rockPanel;
                pos    = [8 247 574 46];     % across the top of the 590×300 panel
            else
                parent = fig;
                pos    = [790 660 590 46];
            end
            fig.UserData.busyBanner = uilabel(parent, ...
                'Position',            pos, ...
                'Text',                '', ...
                'HorizontalAlignment', 'center', ...
                'FontSize',            14, ...
                'FontWeight',          'bold', ...
                'FontColor',           [1 1 1], ...
                'BackgroundColor',     [0.80 0.10 0.10]);
        end
        b = fig.UserData.busyBanner;
        b.Text    = msg;
        b.Visible = 'on';
        try, uistack(b, 'top'); catch, end   % keep it above the panel controls
    end

    function hideBusyBanner()
        if isfield(fig.UserData, 'busyBanner') && ...
                ~isempty(fig.UserData.busyBanner) && ...
                isvalid(fig.UserData.busyBanner)
            fig.UserData.busyBanner.Visible = 'off';
        end
    end


    function flags = askRebuildOptions(parentFig, totalSamples, hasLegacyData, nManual, nBatch)
        % Modal dialog that asks what to (re-)extract during a Build/Rebuild.
        % Returns a struct of force flags + generateLLM choice. cancelled=true
        % if the user closed the dialog without confirming.
        %
        % The dialog ADAPTS to the database composition: the AI/LLM controls are
        % shown ONLY when folder-imported (batch) samples are present. A pure
        % manual database never sees LLM wording — its descriptions come from the
        % user's typed Geological Notes.
        if nargin < 4 || isempty(nManual), nManual = 0; end
        if nargin < 5 || isempty(nBatch),  nBatch  = max(0, totalSamples - nManual); end
        showLLM = (nBatch > 0);

        flags = struct('cancelled', true, 'cnn', false, 'color', false, ...
            'llm', false, 'text', false, 'generateLLM', false);

        figH = 430;
        if showLLM, figH = 540; end
        dlg = uifigure('Name','Build / Rebuild Search Index', ...
            'Position',[0 0 580 figH],'Resize','off');
        movegui(dlg,'center');
        figure(dlg);

        % ── Row plan (LLM rows added only when batch samples exist) ───────────
        rh = {32,'fit','fit',8,'fit',26,26,26};   % title, info, descNote, spacer, header, cnn, color, text
        if showLLM, rh = [rh, {26,'fit'}]; end     % cbLLM, genLLMCB
        rh = [rh, {'1x',54}];                       % filler, buttons

        gl = uigridlayout(dlg,[numel(rh) 1]);
        gl.RowHeight  = rh;
        gl.RowSpacing = 6;
        gl.Padding    = [22 18 22 18];

        uilabel(gl,'Text','🔍  Build / Rebuild Search Index', ...
            'FontSize',14,'FontWeight','bold','FontColor',[0.2 0.3 0.5]);

        % ── Info: composition + what an empty selection does ──────────────────
        if hasLegacyData
            infoTxt = sprintf([ ...
                'Database has %d sample(s)  (%d manual, %d folder-imported).\n' ...
                'Some use the OLD fused format — tick "Re-extract image features" AND ' ...
                '"Re-extract color histograms" to migrate them.\n\n' ...
                'Tick what to (re-)compute. Untouched items are kept. Leaving everything ' ...
                'OFF just rebuilds the search index (fast — e.g. after changing Color Weight).'], ...
                totalSamples, nManual, nBatch);
        else
            infoTxt = sprintf([ ...
                'Database has %d sample(s)  (%d manual, %d folder-imported).\n\n' ...
                'Tick what to (re-)compute. Untouched items are kept. Leaving everything ' ...
                'OFF just rebuilds the search index (fast — e.g. after changing Color Weight).'], ...
                totalSamples, nManual, nBatch);
        end
        uilabel(gl,'Text',infoTxt,'WordWrap','on','FontSize',11);

        % ── Plain-language note on WHERE each sample's description comes from ──
        if nBatch == 0
            descNote = ['ℹ  Descriptions come from the Geological Notes you typed for each ' ...
                'sample — no AI / vision model is used.'];
        elseif nManual == 0
            descNote = ['ℹ  Descriptions are generated automatically by the AI vision model ' ...
                'from each image.'];
        else
            descNote = ['ℹ  Manual sample(s): description = your typed Geological Notes (no AI).   ' ...
                'Folder sample(s): description = AI-generated from the image.'];
        end
        uilabel(gl,'Text',descNote,'WordWrap','on','FontSize',10.5,'FontColor',[0.2 0.4 0.25]);

        uilabel(gl,'Text','');   % spacer

        uilabel(gl,'Text','What to (re-)compute:', ...
            'FontWeight','bold','FontSize',11,'FontColor',[0.55 0.25 0.1]);

        cbCNN   = uicheckbox(gl,'Text','Re-extract image (CNN) features','Value',false);
        cbColor = uicheckbox(gl,'Text','Re-extract color histograms','Value',false);
        cbText  = uicheckbox(gl,'Text','Re-embed descriptions for text search','Value',false);

        % LLM controls only when there are folder-imported samples.
        cbLLM    = [];
        genLLMCB = [];
        if showLLM
            cbLLM = uicheckbox(gl, ...
                'Text','Regenerate AI descriptions for folder samples','Value',false);
            genLLMCB = uicheckbox(gl, ...
                'Text','Generate AI descriptions for folder samples missing one (recommended)', ...
                'Value',true);
        end

        uilabel(gl,'Text','');   % filler ('1x') — pushes buttons to the bottom

        btnGrid = uigridlayout(gl,[1 3]);
        btnGrid.ColumnWidth   = {'1x',100,150};
        btnGrid.ColumnSpacing = 10;
        btnGrid.Padding       = [0 0 0 0];

        uilabel(btnGrid);   % spacer

        uibutton(btnGrid,'push','Text','Cancel','FontSize',11, ...
            'ButtonPushedFcn',@(~,~) onCancel());

        uibutton(btnGrid,'push','Text','▶  Start Build', ...
            'FontSize',12,'FontWeight','bold', ...
            'BackgroundColor',[0.18 0.6 0.32],'FontColor',[1 1 1], ...
            'ButtonPushedFcn',@(~,~) onOK());

        fmApplyTheme(dlg);   % cohesive light theme
        uiwait(dlg);

        function onCancel()
            flags.cancelled = true;
            if isvalid(dlg), delete(dlg); end
        end
        function onOK()
            flags.cancelled   = false;
            flags.cnn         = cbCNN.Value;
            flags.color       = cbColor.Value;
            flags.text        = cbText.Value;
            if showLLM
                flags.llm         = cbLLM.Value;
                flags.generateLLM = genLLMCB.Value;
            else
                flags.llm         = false;
                flags.generateLLM = false;
            end
            if isvalid(dlg), delete(dlg); end
        end
    end


ragPanel = uipanel(fig, 'Title', 'Knowledge Base',...
    'Position', [790 100 590 300],...
    'BackgroundColor', [0.95 0.95 1]);

uibutton(ragPanel, 'push', 'Text', 'Add Documents',...
    'Position', [10 245 120 30],...
    'ButtonPushedFcn', @(btn,event) addDocuments);

uibutton(ragPanel, 'push', 'Text', 'Clear KB',...
    'Position', [140 245 80 30],...
    'ButtonPushedFcn', @(btn,event) clearKnowledgeBase);

fig.UserData.ragToggle = uicheckbox(ragPanel,...
    'Text', 'Enable RAG',...
    'Position', [230 255 100 20],...
    'Value', true);

fig.UserData.kbList = uilistbox(ragPanel,...
    'Position', [10 50 560 190],...
    'Items', {});

ragStatusLabel = uilabel(ragPanel,...
    'Position', [10 20 560 25],...
    'Text', 'Knowledge Base: Empty',...
    'FontColor', [0.5 0.5 0.5]);
fig.UserData.ragStatus = ragStatusLabel;

ragSettingsPanel = uipanel(fig, 'Title', 'RAG Models',...
    'Position', [790 20 590 70],...
    'BackgroundColor', [0.95 1 0.95]);

uilabel(ragSettingsPanel, 'Position', [10 20 120 20], 'Text', 'Embedding Model:');
fig.UserData.embedModelField = uidropdown(ragSettingsPanel,...
    'Position', [140 20 200 22],...
    'Items', {'Loading...'},...
    'Value', 'Loading...',...
    'ValueChangedFcn', @(dd,event) onEmbedModelChanged);

uibutton(ragSettingsPanel, 'push', 'Text', '↻',...
    'Position', [350 20 25 22], 'FontSize', 14,...
    'Tooltip', 'Refresh embedding models',...
    'ButtonPushedFcn', @(btn,event) refreshEmbeddingModels);

filePanel = uipanel(fig, 'Title', 'File Upload',...
    'Position', [20 20 400 140],...
    'BackgroundColor', [0.95 0.95 0.95]);

uibutton(filePanel, 'push', 'Text', 'Browse Files',...
    'Position', [10 80 100 30],...
    'ButtonPushedFcn', @(btn,event) browseFiles);

fig.UserData.fileList = uilistbox(filePanel,...
    'Position', [120 10 270 100],...
    'Multiselect', 'on');

inputPanel = uipanel(fig, 'Title', 'Chat Input',...
    'Position', [430 20 350 140],...
    'BackgroundColor', [0.95 0.95 0.95]);

inputField = uieditfield(inputPanel, 'text',...
    'Position', [10 10 200 100],...
    'Placeholder', 'Type your message here...',...
    'FontSize', 12);

sendButton = uibutton(inputPanel, 'push', 'Text', 'Send',...
    'Position', [220 70 115 40], 'FontSize', 14,...
    'BackgroundColor', [0.3 0.6 1], 'FontColor', [1 1 1],...
    'ButtonPushedFcn', @(btn,event) sendMessage);

uibutton(inputPanel, 'push', 'Text', 'New Chat',...
    'Position', [240 10 70 20], 'FontSize', 12,...
    'BackgroundColor', [0.4 0.8 0.4], 'FontColor', [1 1 1],...
    'ButtonPushedFcn', @(btn,event) handleNewChat);

fig.UserData.modelIndicator = uilabel(fig, ...
    'Position', [795 717 475 28], ...
    'Text', '🦙  Initializing...', ...
    'FontSize', 12, 'FontWeight', 'bold', ...
    'HorizontalAlignment', 'right', ...
    'FontColor', [0.4 0.4 0.4]);

uibutton(fig, 'push', 'Text', '⚙️ Settings',...
    'Position', [1280 720 100 25], 'FontSize', 12,...
    'BackgroundColor', [0.8 0.8 0.8],...
    'ButtonPushedFcn', @(btn,event) openSettings(fig));

uibutton(fig, 'push', 'Text', '❓ Help',...
    'Position', [800 720 100 25], 'FontSize', 12,...
    'BackgroundColor', [0.6 0.75 0.95], 'FontColor', [0.05 0.05 0.25],...
    'ButtonPushedFcn', @(btn,event) openLLMHelpWindow());

% Apply the cohesive light "slate / indigo" theme to the whole main window
% (colours + fonts only — never positions). See fmApplyTheme.m.
fmApplyTheme(fig);

% Pre-create the red "busy" banner now (hidden) so its very first show — on the
% first CNN-model switch or color-weight apply — is instant. Creating a uifigure
% widget on demand can cost a render pass; doing it once at startup means later
% showBusyBanner() calls only flip an existing label's Visible/Text, which paints
% immediately on drawnow.
showBusyBanner('');
hideBusyBanner();
drawnow;

initializeConnection();

    function setfield_wrapper(fieldName, value)
        fig.UserData.(fieldName) = value;
    end

    % ── Research / Developer visibility flags ─────────────────────────────────
    % Persisted per-user via getpref/setpref (survives restarts, works in the
    % compiled standalone too). Both default to FALSE so the research-only tools
    % (Evaluation tab, Batch Import button) stay hidden from normal users until a
    % researcher enables them in Settings → Research.
    function tf = getResearchFlag(key)
        try
            tf = logical(getpref('RockClassifier', key, false));
        catch
            tf = false;
        end
    end

    function setResearchFlag(key, tf)
        try
            setpref('RockClassifier', key, logical(tf));
        catch
            % Pref store not writable — ignore; flag simply won't persist.
        end
    end

    function tf = researchShowEval(),  tf = getResearchFlag('showEvaluationTab'); end
    function tf = researchShowBatch(), tf = getResearchFlag('showBatchImport');   end

    function [txt, has] = sampleDescription(s)
        % The single effective description for a sample, regardless of origin:
        %   • manual sample → the user's typed Geological Notes
        %   • batch sample  → the AI/LLM-generated visual description
        % (For batch samples the folder-derived "notes" are only an input hint to
        %  the AI and are not shown as the description.)
        if isfield(s,'source') && strcmp(s.source,'manual')
            if isfield(s,'notes'), txt = char(s.notes); else, txt = ''; end
        else
            if isfield(s,'llm_description'), txt = char(s.llm_description); else, txt = ''; end
        end
        has = ~isempty(strtrim(txt));
    end

    function has = sampleDescriptionHas(s)
        [~, has] = sampleDescription(s);
    end

    function filt = fmImageFileFilter()
        % Shared uigetfile filter for image pickers. Lists all common formats
        % (incl. WebP/AVIF/HEIC) AND an "All Files" fallback, so a user can pick
        % any image. Actual decoding is handled robustly by fmReadImage().
        filt = { ...
            ['*.jpg;*.jpeg;*.png;*.bmp;*.tif;*.tiff;*.gif;*.webp;*.avif;' ...
             '*.heic;*.heif;*.jp2;*.j2k;*.ico'], 'Images (all common formats)'; ...
            '*.*', 'All Files (*.*)'};
    end

    function str = sampleCNNModels(s)
        % Comma-separated list of CNN model names this sample has embeddings for
        % (the field names of sample.cnn_only with non-empty vectors). Falls back
        % to '(legacy)' for old fused-format samples, or '—' when none.
        names = {};
        if isfield(s,'cnn_only') && isstruct(s.cnn_only)
            fn = fieldnames(s.cnn_only);
            for k = 1:numel(fn)
                if ~isempty(s.cnn_only.(fn{k}))
                    names{end+1} = fn{k}; %#ok<AGROW>
                end
            end
        end
        if ~isempty(names)
            str = strjoin(names, ', ');
        elseif isfield(s,'cnn_features') && ~isempty(s.cnn_features)
            str = '(legacy)';
        else
            str = '—';
        end
    end

    function snap = freezeAllInteractives(parentFig)
        % Walk the parentFig graphics tree, snapshot every widget that has an
        % Enable property, then disable them all. Returns a cell array suitable
        % for restoreInteractives().
        snap = {};
        if ~isvalid(parentFig), return; end
        interactiveTypes = { ...
            'matlab.ui.control.Button', ...
            'matlab.ui.control.StateButton', ...
            'matlab.ui.control.DropDown', ...
            'matlab.ui.control.Spinner', ...
            'matlab.ui.control.EditField', ...
            'matlab.ui.control.NumericEditField', ...
            'matlab.ui.control.TextArea', ...
            'matlab.ui.control.CheckBox', ...
            'matlab.ui.control.ListBox', ...
            'matlab.ui.control.RadioButton', ...
            'matlab.ui.control.Switch', ...
            'matlab.ui.control.Slider', ...
            'matlab.ui.control.Image', ...
            'matlab.ui.control.UIAxes'};
        allObjs = findall(parentFig);
        for i = 1:numel(allObjs)
            h = allObjs(i);
            if isvalid(h) && any(strcmp(class(h), interactiveTypes)) && isprop(h,'Enable')
                try
                    snap{end+1} = {h, h.Enable}; %#ok<AGROW>
                    h.Enable = 'off';
                catch
                end
            end
        end
    end

    function restoreInteractives(snap)
        for i = 1:numel(snap)
            try
                h     = snap{i}{1};
                state = snap{i}{2};
                if isvalid(h) && isprop(h,'Enable')
                    h.Enable = state;
                end
            catch
            end
        end
    end

    function selectRockImage()
        [file, path] = uigetfile(fmImageFileFilter(), ...
            'Select a rock image for classification');
        if ~isequal(file, 0)
            figure(fig);
            fullSel = fullfile(path, file);
            try
                img = fmReadImage(fullSel);
            catch ME
                uialert(fig, ME.message, 'Cannot Read Image', 'Icon', 'error');
                return;
            end
            fig.UserData.rockQueryImage         = fullSel;
            fig.UserData.rockQueryImageOriginal = fullSel;   % crop always works from this
            imshow(img(:, :, 1:min(3, size(img,3))), 'Parent', rockImageAxes);
            title(rockImageAxes, 'Query Image', 'FontSize', 10);
            updateHistory('system', sprintf('Rock image selected: %s', file));
        end
    end

    function cropRockImage()
        % Manual crop (freehand OR rectangle). The user draws a selection around
        % the rock; everything OUTSIDE it is removed. The result is saved as a
        % 4-channel RGBA TIFF (outside = transparent) and becomes the query
        % image. The classification pipeline is already alpha-aware: the CNN
        % composites transparent pixels on the ImageNet mean and the colour
        % histogram excludes them — so the background no longer affects results.

        % Always crop from the ORIGINAL selection (not a previous crop).
        srcPath = '';
        if isfield(fig.UserData,'rockQueryImageOriginal') && ...
                ~isempty(fig.UserData.rockQueryImageOriginal) && ...
                isfile(fig.UserData.rockQueryImageOriginal)
            srcPath = fig.UserData.rockQueryImageOriginal;
        elseif ~isempty(fig.UserData.rockQueryImage) && isfile(fig.UserData.rockQueryImage)
            srcPath = fig.UserData.rockQueryImage;
        end
        if isempty(srcPath)
            uialert(fig, 'Select an image first (Select Image), then crop.', 'No Image');
            return;
        end

        try
            rgb = fmReadImage(srcPath);
        catch ME
            uialert(fig, ME.message, 'Cannot Read Image', 'Icon', 'error');
            return;
        end
        rgb = localToRGBuint8(rgb);   % normalise to HxWx3 uint8

        % ── Build the crop window ───────────────────────────────────────────
        cf = uifigure('Name', 'Crop — keep only the rock', ...
            'Position', [100 100 780 700]);
        movegui(cf, 'center');
        gl = uigridlayout(cf, [2 1]);
        gl.RowHeight  = {'1x', 46};
        gl.Padding    = [10 10 10 10];
        gl.RowSpacing = 8;

        ax = uiaxes(gl);
        imshow(rgb, 'Parent', ax);
        title(ax, 'Draw around the rock, then click "Apply Crop"', 'FontSize', 11);

        bg = uigridlayout(gl, [1 5]);
        bg.ColumnWidth   = {'1x', 150, 100, 90, 130};
        bg.ColumnSpacing = 8;
        bg.Padding       = [0 0 0 0];

        uilabel(bg, 'Text', 'Freehand: trace the outline.  Rectangle: quick box drag.', ...
            'FontColor', [0.4 0.4 0.4]);
        shapeDD = uidropdown(bg, 'Items', {'Freehand', 'Rectangle'}, ...
            'Value', 'Freehand', ...
            'Tooltip', 'Choose the selection shape, then draw on the image.', ...
            'ValueChangedFcn', @(~,~) onRedraw());   % switching shape restarts the draw
        uibutton(bg, 'push', 'Text', '↺ Redraw', 'FontSize', 11, ...
            'ButtonPushedFcn', @(~,~) onRedraw());
        uibutton(bg, 'push', 'Text', 'Cancel', 'FontSize', 11, ...
            'ButtonPushedFcn', @(~,~) onCancel());
        uibutton(bg, 'push', 'Text', '✂ Apply Crop', 'FontSize', 12, ...
            'FontWeight', 'bold', 'BackgroundColor', [0.18 0.6 0.32], ...
            'FontColor', [1 1 1], 'ButtonPushedFcn', @(~,~) onApply());

        fmApplyTheme(cf);

        % Callback-driven (NO uiwait): the interactive ROI tools run their own
        % modal loop, which conflicts with uiwait and would close the window
        % right after drawing. Instead the figure stays open and the buttons do
        % the work. drawnow ensures the figure is rendered before we start the
        % first interactive draw (otherwise freehand capture can fail).
        roi = [];
        drawnow;
        figure(cf);
        startDrawing();

        % ── nested callbacks (share roi / cf / ax / shapeDD / rgb) ──────────
        function startDrawing()
            if ~isvalid(cf), return; end
            try
                if strcmp(shapeDD.Value, 'Rectangle')
                    roi = drawrectangle(ax, 'Color', [1 0 0], ...
                        'FaceAlpha', 0.12, 'LineWidth', 1.5);
                else
                    roi = drawfreehand(ax, 'Color', [1 0 0], ...
                        'FaceAlpha', 0.12, 'LineWidth', 1.5);
                end
            catch
                roi = [];
            end
        end

        function onRedraw()
            if ~isempty(roi) && isvalid(roi), delete(roi); end
            startDrawing();
        end

        function onCancel()
            if isvalid(cf), delete(cf); end
        end

        function onApply()
            if isempty(roi) || ~isvalid(roi)
                uialert(cf, 'Draw a selection over the rock first.', ...
                    'Nothing to Crop', 'Icon', 'warning');
                return;
            end
            try
                mask = createMask(roi, rgb);
            catch
                mask = [];
            end
            if isempty(mask) || ~any(mask(:))
                uialert(cf, 'Nothing was selected — draw a selection over the rock.', ...
                    'Empty Selection', 'Icon', 'warning');
                return;
            end

            % Tighten to the selection's bounding box (removes outer pixels).
            rows = find(any(mask, 2));  cols = find(any(mask, 1));
            r1 = rows(1); r2 = rows(end);  c1 = cols(1); c2 = cols(end);
            cropRGB  = rgb(r1:r2, c1:c2, :);
            cropMask = mask(r1:r2, c1:c2);

            % Save as a 4-channel (RGBA) TIFF: unlike PNG, imread returns the
            % alpha INLINE as the 4th channel, which the classification pipeline
            % already treats as transparency (CNN composites it on the ImageNet
            % mean; the colour histogram excludes it).
            outPath = [tempname '.tif'];
            try
                imwrite(cat(3, cropRGB, uint8(cropMask) * 255), outPath);
            catch ME
                uialert(cf, sprintf('Could not save the cropped image:\n%s', ME.message), ...
                    'Crop Failed', 'Icon', 'error');
                return;
            end

            fig.UserData.rockQueryImage = outPath;   % classification uses the masked crop

            % Preview the crop with the background shown through (transparent).
            hp = imshow(cropRGB, 'Parent', rockImageAxes);
            try, hp.AlphaData = double(cropMask); catch, end
            title(rockImageAxes, 'Query Image (cropped)', 'FontSize', 10);

            updateHistory('system', ...
                '✂ Image cropped to the selection — background removed for classification.');

            if isvalid(cf), delete(cf); end
        end
    end

    function rgb = localToRGBuint8(img)
        % Normalise any decoded image to HxWx3 uint8 (drops alpha for the crop
        % canvas; the alpha is reconstructed from the user's boundary).
        if size(img, 3) > 3
            img = img(:, :, 1:3);
        elseif size(img, 3) == 1
            img = repmat(img, [1 1 3]);
        end
        if ~isa(img, 'uint8')
            if isa(img, 'uint16')
                img = uint8(double(img) / 65535 * 255);
            elseif islogical(img)
                img = uint8(img) * 255;
            elseif max(img(:)) <= 1.0
                img = uint8(double(img) * 255);
            else
                img = uint8(double(img));
            end
        end
        rgb = img;
    end

    function choice = pickClassificationMethod(titleStr, msgStr, optionLabels)
        % Modal chooser supporting MORE than 4 options (uiconfirm caps at 4).
        % Returns the chosen label, or '' if the user cancels / closes the dialog.
        choice = '';
        n = numel(optionLabels);
        d = uifigure('Name', titleStr, 'Position', [0 0 540 (150 + n*42)]);
        movegui(d, 'center');
        gl = uigridlayout(d, [n + 2, 1]);
        rh = cell(1, n + 2);
        rh{1} = '1x';
        for k = 2:n+1, rh{k} = 34; end
        rh{n+2} = 30;
        gl.RowHeight  = rh;
        gl.Padding    = [18 16 18 14];
        gl.RowSpacing = 8;

        uilabel(gl, 'Text', msgStr, 'WordWrap', 'on', 'FontSize', 12);
        for k = 1:n
            lbl = optionLabels{k};
            isRec = (k == 1);   % highlight the first (recommended) option
            bcol  = ternary(isRec, [0.18 0.5 0.8], [0.93 0.93 0.95]);
            fcol  = ternary(isRec, [1 1 1], [0.15 0.15 0.2]);
            uibutton(gl, 'push', 'Text', lbl, 'FontSize', 12, 'FontWeight', 'bold', ...
                'BackgroundColor', bcol, 'FontColor', fcol, ...
                'ButtonPushedFcn', @(~,~) onPick(lbl));
        end
        uibutton(gl, 'push', 'Text', 'Cancel', 'FontSize', 11, ...
            'ButtonPushedFcn', @(~,~) onPick(''));

        fmApplyTheme(d);
        drawnow; figure(d);
        uiwait(d);

        function onPick(lbl)
            choice = lbl;
            if isvalid(d), delete(d); end   % deleting the figure releases uiwait
        end
    end

    function isMismatch = embedDimWarnOnce(forceShow)
        % Detect an embedding-dimension mismatch and show a PROMINENT one-time
        % warning. "Once" = per unique (stored dim, query dim, embedding model)
        % state — it re-warns automatically after the model or database changes.
        if nargin < 1, forceShow = false; end
        isMismatch = false;
        if isempty(fig.UserData.rockModule), return; end
        info = fig.UserData.rockModule.checkTextEmbeddingDim();
        if ~info.checked || info.match, return; end
        isMismatch = true;
        sig = sprintf('%d|%d|%s', info.storedDim, info.queryDim, ...
            lower(strtrim(char(fig.UserData.embedModel))));
        already = isfield(fig.UserData,'embedDimWarnSig') && ...
            strcmp(fig.UserData.embedDimWarnSig, sig);
        fig.UserData.embedDimWarnSig = sig;
        if already && ~forceShow, return; end
        uialert(fig, sprintf([ ...
            'The database''s text (semantic) embeddings are %d-dimensional, but the ' ...
            'embedding model currently selected produces %d-dimensional vectors.\n\n' ...
            'Semantic / Dual-Stream / Pure-LLM retrieval CANNOT work until this is fixed:\n' ...
            '   •  Manage Database  →  "Rebuild Text Embeddings"   (re-embed with the current model), or\n' ...
            '   •  Settings → Connection  →  set the Embedding Model back to the one used to build the database.\n\n' ...
            'Until fixed: Dual-Stream silently degrades to Visual-Only, and Pure LLM cannot run.'], ...
            info.storedDim, info.queryDim), ...
            'Embedding Dimension Mismatch', 'Icon', 'warning');
    end

    function classifyRock()
        if strcmp(fig.UserData.apiType, 'cloud')
            checkCloudEmbedConfig();
        end
        if isempty(fig.UserData.rockQueryImage)
            uialert(fig, 'Please select a rock image first.', 'No Image Selected');
            return;
        end
        if isempty(fig.UserData.rockModule) || ~fig.UserData.rockModule.isInitialized
            uialert(fig, ...
                'Rock database not initialized / search index not built. Please set up the database first.', ...
                'Database Not Ready');
            return;
        end
        % Apply the current Dual-Stream tuning (survives module re-creation).
        if isfield(fig.UserData,'semanticOnlyMinSim') && ...
                isprop(fig.UserData.rockModule,'semanticOnlyMinSim')
            fig.UserData.rockModule.semanticOnlyMinSim = fig.UserData.semanticOnlyMinSim;
        end
        if isfield(fig.UserData,'dualStreamWeight') && ...
                isprop(fig.UserData.rockModule,'dualStreamWeight')
            fig.UserData.rockModule.dualStreamWeight = fig.UserData.dualStreamWeight;
        end
        % NOTE: the vision-capability gate is applied AFTER the mode choice below,
        % and only to modes that actually call an LLM. Pure CNN (and Visual-Only
        % with LLM Candidates = 0) makes no LLM call, so it must keep working when
        % Ollama is not installed / not connected and no model is selectable.
        offlineNote_ = '';
        if ~isModelVisionCapable(fig.UserData.model)
            offlineNote_ = sprintf(['\n\n⚠️  No vision-capable LLM is currently available ' ...
                '(not connected, or a text-only model is selected) — only PURE CNN will run.']);
        end

        % ── Choose pipeline mode ──────────────────────────────────────────────────
        hasLLMDescriptions = false;
        if ~isempty(fig.UserData.rockModule.rockDatabase)
            nWithDesc = sum(cellfun(@(s) isfield(s,'llm_description') && ...
                ~isempty(strtrim(s.llm_description)), ...
                fig.UserData.rockModule.rockDatabase));
            hasLLMDescriptions = (nWithDesc > 0);
        end

        usePureLLM = false;
        if hasLLMDescriptions
            methodChoice = pickClassificationMethod('Classification Method', ...
                sprintf(['Choose classification method:\n\n' ...
                'DUAL-STREAM: CNN features + semantic text matching, ' ...
                'fused by Reciprocal Rank Fusion (recommended)\n' ...
                'VISUAL ONLY: CNN feature matching → LLM visual comparison\n' ...
                'PURE CNN: Top-1 cosine similarity, no LLM (fastest)\n' ...
                'PURE LLM: LLM describes the query → semantic text retrieval → LLM picks (no CNN)%s'], ...
                offlineNote_), ...
                {'Dual-Stream', 'Visual Only', 'Pure CNN', 'Pure LLM'});
            if isempty(methodChoice), return; end
            useDualStream = strcmp(methodChoice, 'Dual-Stream');
            usePureCNN    = strcmp(methodChoice, 'Pure CNN');
            usePureLLM    = strcmp(methodChoice, 'Pure LLM');
        else
            % Pure LLM and Dual-Stream both need LLM descriptions, so they are not
            % offered here (none exist yet).
            answer = pickClassificationMethod('LLM Descriptions Not Found', ...
                sprintf(['No LLM descriptions found in database.\n\n' ...
                '• BUILD INDEX: Generate LLM descriptions now (recommended)\n' ...
                '• VISUAL ONLY: CNN visual matching → LLM (no semantic stream)\n' ...
                '• PURE CNN: Top-1 cosine similarity only (fastest)%s'], ...
                offlineNote_), ...
                {'Build Index', 'Visual Only', 'Pure CNN'});
            if isempty(answer), return; end
            if strcmp(answer, 'Build Index')
                openRockDatabaseManager();
                uialert(fig, ...
                    'Please build the search index in the Database Manager, then try again.', ...
                    'Build Index First', 'Icon', 'info');
                return;
            end
            useDualStream = false;
            usePureCNN    = strcmp(answer, 'Pure CNN');
            usePureLLM    = false;
        end

        % Pure CNN overrides dual-stream
        if usePureCNN, useDualStream = false; end

        % ── Determine mode string ─────────────────────────────────────────────────
        if usePureLLM
            modeStr = 'Pure LLM';
        elseif usePureCNN
            modeStr = 'Pure CNN';
        elseif useDualStream
            modeStr = 'Dual-Stream RAG';
        else
            modeStr = 'Visual-Only RAG';
        end

        % ── Vision-capability gate — only for modes that will call an LLM ─────────
        % Dual-Stream and Pure LLM need the chat model for the query description;
        % Visual-Only needs it for the decision unless LLM Candidates = 0. Pure CNN
        % never contacts a model and therefore runs fully offline.
        needsLLM_ = usePureLLM || useDualStream || ...
            (~usePureCNN && fig.UserData.rockReferenceImageCount > 0);
        if needsLLM_ && ~isModelVisionCapable(fig.UserData.model)
            uialert(fig, sprintf( ...
                ['%s mode needs a vision-capable chat model, but the selected model ' ...
                '"%s" cannot process images (or no model is available).\n\n' ...
                'Vision-capable models include:\n' ...
                '• llava (any variant)\n• gemini-*\n• qwen*-vl\n' ...
                '• deepseek-v3 or newer\n\n' ...
                'Change the Chat Model in Settings, or choose Pure CNN, which runs ' ...
                'entirely offline with no LLM.'], ...
                modeStr, char(fig.UserData.model)), 'Vision Model Required', 'Icon', 'warning');
            return;
        end

        % ── Proactive embedding-consistency gate for semantic modes ───────────────
        % Catch BOTH a dimension mismatch AND a same-dim-but-different-model
        % mismatch (which silently produces garbage semantic retrieval), BEFORE
        % running, so the user is never silently degraded.
        if useDualStream || usePureLLM
            ci_ = fig.UserData.rockModule.checkEmbeddingConsistency();
            if ci_.checked && (~ci_.dimMatch || ~ci_.spaceMatch)
                fig.UserData.embedDimWarnSig = sprintf('%d|%d|%s', ...
                    ci_.storedDim, ci_.queryDim, ...
                    lower(strtrim(char(fig.UserData.embedModel))));
                if ~ci_.dimMatch
                    detail_ = sprintf(['the embedding model produces %d-dim vectors but the ' ...
                        'database''s text index is %d-dim'], ci_.queryDim, ci_.storedDim);
                else
                    detail_ = sprintf(['the embedding model does NOT match the one used to build ' ...
                        'this database — re-embedding a stored description reproduces only ' ...
                        '%.2f similarity (should be ~1.00), so every query lands almost ' ...
                        'orthogonal to the index and the same few samples are returned'], ...
                        ci_.selfCosine);
                end
                fixMsg_ = ['Fix it: Manage Database → "Rebuild Text Embeddings" (re-embed the ' ...
                    'whole DB with the current model), OR Settings → Connection → set the ' ...
                    'Embedding Model back to the exact model used to build the database.'];
                if usePureLLM
                    uialert(fig, sprintf('Pure LLM cannot run: %s.\n\n%s', detail_, fixMsg_), ...
                        'Embedding Model Mismatch', 'Icon', 'warning');
                    updateHistory('system', sprintf('🚫 Pure LLM aborted — embedding mismatch (%s).', detail_));
                    return;
                else
                    ch_ = uiconfirm(fig, sprintf([ ...
                        'Semantic search is unavailable: %s.\n\n' ...
                        'Dual-Stream would therefore run as VISUAL-ONLY (CNN + LLM) — the ' ...
                        'semantic stream contributes nothing.\n\n%s\n\n' ...
                        'Proceed as Visual-Only, or cancel and fix first?'], detail_, fixMsg_), ...
                        'Semantic Unavailable — No Silent Fallback', ...
                        'Options', {'Run as Visual-Only', 'Cancel & Fix'}, ...
                        'DefaultOption', 2, 'CancelOption', 2, 'Icon', 'warning');
                    if ~strcmp(ch_, 'Run as Visual-Only')
                        updateHistory('system', '🚫 Classification cancelled — fix the embedding model / rebuild text embeddings.');
                        return;
                    end
                    useDualStream = false;
                    modeStr = 'Visual-Only RAG (semantic unavailable)';
                    updateHistory('system', ...
                        '⚠️ Dual-Stream downgraded to Visual-Only (semantic unavailable) — confirmed by user.');
                end
            end
        end

        sendButton.Enable = 'off';
        busyLabel = uilabel(inputPanel, 'Text', ...
            sprintf('%s...', modeStr), ...
            'Position', [220 40 115 20], 'FontSize', 12, 'FontColor', [1 0 0], ...
            'HorizontalAlignment', 'center');
        drawnow;

        try


            % ── Step 1: Visual sanity check ───────────────────────────────────────
            % The sanity check needs a vision LLM. In a no-LLM run (Pure CNN, or
            % Visual-Only with LLM Candidates = 0) with no vision model configured,
            % skip it silently instead of prompting on every classification.
            noVisionModel_ = isempty(fig.UserData.visionModel) || ...
                strcmp(fig.UserData.visionModel, '(no vision model found)');
            if ~needsLLM_ && noVisionModel_
                updateHistory('system', ...
                    '🔍 Step 1: Visual sanity check skipped (no vision model — running without LLM).');
            else
                updateHistory('system', '🔍 Step 1: Visual sanity check...');
                isRock = performVisualSanityCheck(fig.UserData.rockQueryImage);
                if ~isRock
                    % User either confirmed "not a rock" or cancelled — either way stop here.
                    updateHistory('system', '🚫 Classification cancelled at sanity check stage.');
                    onRequestComplete(busyLabel);
                    return;
                end
                updateHistory('system', '✅ Sanity check passed. Proceeding with classification...');
            end

            % ── Step 2: RAG document retrieval (initial) ──────────────────────────
            docContextPrompt = '';
            if fig.UserData.ragToggle.Value && ~isempty(fig.UserData.documentChunks)
                [~, imgName, ~] = fileparts(fig.UserData.rockQueryImage);
                relevantChunks  = retrieveRelevantChunks( ...
                    sprintf('rock mineral geology classification %s', imgName));
                if ~isempty(relevantChunks)
                    docContextPrompt = buildDocumentContextString(relevantChunks);
                    updateHistory('system', sprintf( ...
                        '📄 Retrieved %d doc chunk(s) from knowledge base.', length(relevantChunks)));
                end
            end

            % ── Step 3: Wide CNN retrieval (2×K pool, same as evaluation) ────────
            K            = fig.UserData.rockRetrievalK;
            maxAvailable = numel(fig.UserData.rockModule.processedIndices);
            cnnK         = min(K * 2, maxAvailable);

            threshold    = fig.UserData.rockSimilarityThreshold;
            retrieved    = {};
            useMultiCNN_ = false;

            % CNN retrieval is SKIPPED for Pure LLM (semantic-only) ───────────────
            if ~usePureLLM
            % ── Multi-CNN routing (strict: requires every checked model to be indexed) ─
            if fig.UserData.multiCNNMode
                activeLower_ = cellfun(@lower, fig.UserData.activeModels, ...
                    'UniformOutput', false);
                if ~isempty(fig.UserData.rockModule.searchIndices) && ...
                        fig.UserData.rockModule.searchIndices.Count > 0
                    indexedModels_ = fig.UserData.rockModule.searchIndices.keys();
                else
                    indexedModels_ = {};
                end
                missing_ = setdiff(activeLower_, indexedModels_);
                overlap_ = intersect(activeLower_, indexedModels_);

                if isempty(missing_) && numel(overlap_) >= 2
                    useMultiCNN_ = true;
                else
                    msg = sprintf([ ...
                        'Multi-CNN mode is enabled, but the search index is incomplete.\n\n' ...
                        '   Checked (active):  %s\n' ...
                        '   Currently indexed: %s\n' ...
                        '   Missing:           %s\n\n' ...
                        'To use Multi-CNN retrieval you must build per-model indices first:\n' ...
                        '   1. Click "Manage Database"\n' ...
                        '   2. Make sure Multi-CNN mode is selected and all desired\n' ...
                        '      models are checked\n' ...
                        '   3. Click "🔍 Build/Rebuild Search Index"\n\n' ...
                        'Aborting this classification to avoid silently falling back to single-CNN.'], ...
                        strjoin(activeLower_, ', '), ...
                        ternary(isempty(indexedModels_), '(none)', strjoin(indexedModels_, ', ')), ...
                        ternary(isempty(missing_),       '(none)', strjoin(missing_, ', ')));
                    uialert(fig, msg, 'Multi-CNN Index Incomplete', 'Icon', 'warning');
                    updateHistory('system', ...
                        '🚫 Classification aborted — Multi-CNN index incomplete.');
                    onRequestComplete(busyLabel);
                    return;
                end
            end

            if useMultiCNN_
                updateHistory('system', sprintf( ...
                    '🔀 Step 2: Multi-CNN retrieval (pool=%d, K=%d, models: %s)...', ...
                    cnnK, K, strjoin(fig.UserData.activeModels, '+')));
                try
                    retrieved = fig.UserData.rockModule.retrieveMultiCNN( ...
                        fig.UserData.rockQueryImage, cnnK);
                catch ME_mc_
                    uialert(fig, sprintf([ ...
                        'Multi-CNN retrieval failed:\n\n%s\n\n' ...
                        'Aborting classification. Rebuild the multi-CNN index and try again.'], ...
                        ME_mc_.message), ...
                        'Multi-CNN Retrieval Failed', 'Icon', 'error');
                    updateHistory('system', sprintf( ...
                        '🚫 Multi-CNN retrieval failed: %s', ME_mc_.message));
                    onRequestComplete(busyLabel);
                    return;
                end
            else
                updateHistory('system', sprintf( ...
                    '🔍 Step 2: Single-CNN retrieval (pool=%d, final K=%d, model=%s)...', ...
                    cnnK, K, fig.UserData.rockModule.modelName));
                retrieved = fig.UserData.rockModule.retrieveSimilar( ...
                    fig.UserData.rockQueryImage, cnnK);
            end

            updateHistory('system', sprintf('  ✓ Top CNN match: %s  (sim=%.3f)', ...
                retrieved{1}.sample.label, retrieved{1}.similarity));

            % Threshold check
            if retrieved{1}.similarity < threshold
                updateHistory('system', sprintf( ...
                    '🚫 Top CNN similarity %.3f below threshold %.2f. Aborting.', ...
                    retrieved{1}.similarity, threshold));
                onRequestComplete(busyLabel);
                return;
            end
            else
                updateHistory('system', ...
                    '🤖 Pure LLM: describing the query image for semantic retrieval (no CNN)...');
            end   % ~usePureLLM (CNN retrieval)

            % ── Step 4: Semantic stream (Dual-Stream AND Pure LLM) ────────────────
            queryDescription  = '';
            semanticRetrieved = {};

            if (useDualStream || usePureLLM) && ~isempty(fig.UserData.rockModule.textSearchIndex)
                try
                    updateHistory('system', '  [Stream 2 – Semantic]  Generating query description...');
                    % Use the SAME canonical generator as the evaluation path, so the
                    % semantic stream (description → embedding → retrieval) is identical.
                    queryDescription = fig.UserData.rockModule.generateQueryDescriptionForClassification( ...
                        fig.UserData.rockQueryImage, ...
                        fig.UserData.apiType, fig.UserData.apiUrl, fig.UserData.cloudChatUrl, ...
                        fig.UserData.apiKey, fig.UserData.model, fig.UserData.httpOptions);
                    descWords = numel(strsplit(strtrim(queryDescription)));
                    % DIAGNOSTICS — semantic retrieval coverage + the description used.
                    [nTextIdx_, nProcIdx_] = fig.UserData.rockModule.textIndexCoverage();
                    updateHistory('system', sprintf( ...
                        '  [Semantic] Text index covers %d of %d samples (only samples with descriptions are searchable).', ...
                        nTextIdx_, nProcIdx_));
                    if nTextIdx_ <= 5
                        updateHistory('system', sprintf( ...
                            '  ⚠️ Only %d sample(s) have descriptions — semantic search can ONLY return those, so it looks "stuck" on the same rocks. Generate descriptions for the whole DB (Build/Rebuild Search Index with AI descriptions).', ...
                            nTextIdx_));
                    end
                    qPrev_ = regexprep(strtrim(queryDescription), '\s+', ' ');
                    if numel(qPrev_) > 160, qPrev_ = [qPrev_(1:160) '…']; end
                    updateHistory('system', sprintf('  [Semantic] Query description (%d words): "%s"', descWords, qPrev_));
                    if descWords >= 20
                        updateHistory('system', '  [Stream 2 – Semantic]  Searching text embeddings...');
                        semanticRetrieved = fig.UserData.rockModule.completeSemanticStream( ...
                            queryDescription, K);
                        updateHistory('system', sprintf('  ✓ Top semantic match: %s  (text-sim=%.3f)', ...
                            semanticRetrieved{1}.sample.label, semanticRetrieved{1}.similarity));
                        if semanticRetrieved{1}.similarity < 0.15
                            updateHistory('system', [ ...
                                '  ⚠️ Top semantic similarity is very low — the query is nearly ' ...
                                'orthogonal to ALL stored descriptions. Most likely the embedding ' ...
                                'model differs from the one that built the DB (Rebuild Text ' ...
                                'Embeddings), or the embedding model is not discriminative for ' ...
                                'these descriptions (try a stronger model, e.g. mxbai-embed-large).']);
                        end
                    elseif usePureLLM
                        updateHistory('system', sprintf( ...
                            '🚫 Pure LLM: query description too short (%d words) for semantic retrieval. Aborting.', ...
                            descWords));
                        onRequestComplete(busyLabel);
                        return;
                    else
                        updateHistory('system', sprintf( ...
                            '  ⚠️ Description too short (%d words) — falling back to CNN-only.', descWords));
                        semanticRetrieved = {};
                    end
                catch ME_sem
                    if usePureLLM
                        em_ = ME_sem.message;
                        if contains(em_, 'dimension mismatch')
                            alertMsg_ = [ ...
                                'Pure LLM could not run because the database''s text embeddings ' ...
                                'were built with a DIFFERENT embedding model than the one currently ' ...
                                'selected (vector sizes do not match).' newline newline ...
                                'Fix it with either:' newline ...
                                '  • Manage Database → "Rebuild Text Embeddings"  ' ...
                                '(re-embeds with the current model), or' newline ...
                                '  • Settings → Connection → set the Embedding Model back to the ' ...
                                'one used to build the database.' newline newline ...
                                'Note: Dual-Stream hides this by falling back to CNN; Pure LLM ' ...
                                'cannot, so it stops.' newline newline ...
                                'Details: ' em_];
                        else
                            alertMsg_ = ['Pure LLM''s semantic retrieval failed:' newline newline em_];
                        end
                        uialert(fig, alertMsg_, 'Pure LLM — Semantic Retrieval Failed', 'Icon', 'warning');
                        updateHistory('system', sprintf( ...
                            '🚫 Pure LLM: semantic stream failed — %s', em_));
                        onRequestComplete(busyLabel);
                        return;
                    end
                    % Graceful fallback: semantic stream failed (e.g. cloud API error).
                    % Continue with CNN visual stream only — do NOT abort classification.
                    updateHistory('system', sprintf( ...
                        ['  ⚠️ Semantic stream failed (%s).\n' ...
                        '  Falling back to Visual-Only mode for this classification.'], ...
                        ME_sem.message));
                    semanticRetrieved = {};
                    queryDescription  = '';
                end
            elseif usePureLLM
                uialert(fig, ['Pure LLM needs the semantic text index. Build/Rebuild the ' ...
                    'search index with AI descriptions enabled so the database has text embeddings.'], ...
                    'Text Index Not Available', 'Icon', 'warning');
                updateHistory('system', '🚫 Pure LLM aborted — no semantic text index in the database.');
                onRequestComplete(busyLabel);
                return;
            elseif useDualStream
                updateHistory('system', '  ⚠️ Text search index not available — falling back to CNN-only.');
            end


            % ── Step 5: Fuse results (RRF) ────────────────────────────────────────
            if usePureLLM
                % Semantic-only: candidates come purely from the text similarity search.
                fusedResults = semanticRetrieved(1 : min(K, length(semanticRetrieved)));
                updateHistory('system', sprintf('  ✓ Top semantic match: %s  (sim=%.3f)', ...
                    fusedResults{1}.sample.label, fusedResults{1}.similarity));
            elseif useDualStream && ~isempty(semanticRetrieved)
                fusedResults = fig.UserData.rockModule.mergeRetrievalResults( ...
                    retrieved, semanticRetrieved, K);
                topCNN      = retrieved{1}.similarity;
                topSemantic = semanticRetrieved{1}.similarity;
                if topCNN < threshold && topSemantic < threshold
                    updateHistory('system', sprintf( ...
                        '🚫 Both streams below threshold (CNN=%.3f, Sem=%.3f < %.2f). Aborting.', ...
                        topCNN, topSemantic, threshold));
                    onRequestComplete(busyLabel);
                    return;
                end
                if strcmpi(strtrim(retrieved{1}.sample.label), ...
                        strtrim(semanticRetrieved{1}.sample.label))
                    updateHistory('system', sprintf('✅ Streams AGREE on top: %s', ...
                        retrieved{1}.sample.label));
                else
                    updateHistory('system', sprintf( ...
                        '⚠️  Streams DISAGREE — Visual: %s | Semantic: %s', ...
                        retrieved{1}.sample.label, semanticRetrieved{1}.sample.label));
                end
                updateHistory('system', sprintf('  ✓ Fused top match (RRF): %s', ...
                    fusedResults{1}.sample.label));
            else
                fusedResults = retrieved(1 : min(K, length(retrieved)));
            end

            % Log candidate list
            for ri = 1:length(fusedResults)
                updateHistory('system', sprintf('  Candidate %d: %s  (sim=%.3f)', ...
                    ri, fusedResults{ri}.sample.label, fusedResults{ri}.similarity));
            end

            % ── Step 6: Re-retrieve RAG docs with richer query ────────────────────
            if fig.UserData.ragToggle.Value && ~isempty(fig.UserData.documentChunks)
                reQuery = ternary(~isempty(queryDescription), queryDescription, ...
                    sprintf('rock geology %s texture mineral classification', ...
                    fusedResults{1}.sample.label));
                refinedChunks = retrieveRelevantChunks(reQuery);
                if ~isempty(refinedChunks)
                    docContextPrompt = buildDocumentContextString(refinedChunks);
                    updateHistory('system', sprintf( ...
                        '📄 Re-retrieved %d chunk(s) via refined query.', length(refinedChunks)));
                end
            end

            % ── Step 7: Prepare preview images ───────────────────────────────────
            % Load query image for display
            queryImgUint8 = [];
            try
                queryImgUint8 = fmReadImage(fig.UserData.rockQueryImage);
                if size(queryImgUint8,3) == 4
                    alpha = double(queryImgUint8(:,:,4))/255;
                    rgb   = double(queryImgUint8(:,:,1:3));
                    queryImgUint8 = uint8(rgb.*alpha + 255*(1-alpha));
                elseif size(queryImgUint8,3) == 1
                    queryImgUint8 = repmat(queryImgUint8,[1 1 3]);
                end
                queryImgUint8 = fig.UserData.rockModule.ensureUint8(queryImgUint8);
            catch
                queryImgUint8 = [];
            end


            % Build preview structs using the same helper as evaluation
            previewImgs = buildPreviewStructs(fusedResults);

            % Compute LLM window size early so Phase 1 can already show the indicator
            % 0 means skip LLM
            llmWindowSize = min(fig.UserData.rockReferenceImageCount, length(fusedResults));
            if usePureCNN, llmWindowSize = 0; end

            % ── Phase 1 display: show retrieval grid in a POPUP (no winner yet) ───
            if ~isempty(queryImgUint8)
                try
                    phase1Grid = buildClassificationGridLocal( ...
                        queryImgUint8, previewImgs, '', llmWindowSize);
                    % MODIFICATION: show in a popup figure instead of main axes
                    displayInPopup(phase1Grid, 'CNN Retrieval Results');
                    % (Keep main axes unchanged – do NOT clear)
                    drawnow;
                catch
                end
            end


            % ── Step 8: Classify ──────────────────────────────────────────────────
            if usePureCNN
                % Pure CNN: winner = top-1, no LLM call
                parsedResult = struct( ...
                    'rockType',        lower(strtrim(char(fusedResults{1}.sample.label))), ...
                    'candidateNumber', 1, ...
                    'probability',     fusedResults{1}.similarity, ...
                    'confidence',      'N/A (Pure CNN)', ...
                    'alternatives',    '', ...
                    'streamAgreement', 'N/A (Pure CNN)', ...
                    'rawText',         '(Pure CNN — no LLM call)');
                updateHistory('system', sprintf( ...
                    '⚙️ Pure CNN classification: %s  (sim=%.3f)', ...
                    parsedResult.rockType, parsedResult.probability));
            else
                % ── LLM visual ranking (evaluation methodology) ───────────────────
                updateHistory('system', sprintf( ...
                    '🤖 Step 3: LLM visual ranking [%s]...', modeStr));

                % Determine model to use
                modelToUse = fig.UserData.model;


                % Determine candidate count
                % 0 = user explicitly disabled LLM — promote to Pure CNN path
                maxCandidates = min(fig.UserData.rockReferenceImageCount, length(fusedResults));
                if maxCandidates == 0
                    updateHistory('system', '⚙️  LLM Candidates = 0 — skipping LLM, returning top CNN result.');
                    parsedResult = struct( ...
                        'rockType',        lower(strtrim(char(fusedResults{1}.sample.label))), ...
                        'candidateNumber', 1, ...
                        'probability',     fusedResults{1}.similarity, ...
                        'confidence',      'N/A (LLM skipped)', ...
                        'alternatives',    '', ...
                        'streamAgreement', 'N/A (LLM skipped)', ...
                        'rawText',         '(LLM Candidates = 0 — no LLM call made)');
                    % Jump to result display by mimicking the usePureCNN output format
                    usePureCNN = true;
                    % Re-enter the display path — skip remaining LLM steps
                else
                    % proceed into LLM block below (existing code continues unchanged)
                end

                % Encode query image
                [queryB64, queryMime] = fig.UserData.rockModule.preprocessForLLM( ...
                    fig.UserData.rockQueryImage);

                % Load candidate images — labels kept server-side only.
                % Shuffle order to break LLM position bias toward CNN rank #1.
                % candidates(ci).rank stores the original fusedResults index for
                % correct resolution after the LLM responds.
                candidates = struct('b64',{}, 'mime',{}, 'label',{}, ...
                    'similarity',{}, 'rank',{}, 'llm_description',{});
                shuffleOrder_ = randperm(maxCandidates);
                for ci = 1:maxCandidates
                    origIdx_ = shuffleOrder_(ci);
                    sample = fusedResults{origIdx_}.sample;
                    b64 = ''; mime = 'image/jpeg';
                    if isfield(sample,'image_base64') && ischar(sample.image_base64) ...
                            && length(sample.image_base64) > 100
                        b64  = sample.image_base64;
                        mime = 'image/jpeg';
                        if isfield(sample,'image_mime') && ~isempty(sample.image_mime)
                            mime = sample.image_mime;
                        end
                    elseif isfield(sample,'image_path') && isfile(sample.image_path)
                        try
                            [b64, mime] = fig.UserData.rockModule.preprocessForLLM(sample.image_path);
                        catch
                        end
                    end
                    if ~isempty(b64)
                        candidates(end+1).b64        = b64;
                        candidates(end).mime         = mime;
                        candidates(end).label        = lower(strtrim(char(sample.label)));
                        candidates(end).similarity   = fusedResults{origIdx_}.similarity;
                        candidates(end).rank         = origIdx_;
                        if isfield(sample,'llm_description') && ~isempty(strtrim(sample.llm_description))
                            candidates(end).llm_description = strtrim(sample.llm_description);
                        else
                            candidates(end).llm_description = '';
                        end
                    end
                end



                if isempty(candidates)
                    updateHistory('system', '⚠️ No candidate images could be loaded — using the top retrieved match (no LLM).');
                    uialert(fig, [ ...
                        'None of the retrieved candidates had a usable image, so the LLM step was ' ...
                        'skipped and the result is just the top retrieved match (effectively ' ...
                        'retrieval-only for this image).' newline newline ...
                        'Check that your database samples still have valid image files / stored images.'], ...
                        'No Candidate Images — Fell Back to Retrieval', 'Icon', 'warning');
                    parsedResult = struct( ...
                        'rockType',        lower(strtrim(char(fusedResults{1}.sample.label))), ...
                        'candidateNumber', 1, ...
                        'probability',     fusedResults{1}.similarity, ...
                        'confidence',      'Low (no candidate images — top-match fallback)', ...
                        'alternatives',    '', ...
                        'streamAgreement', 'N/A (fallback)', ...
                        'rawText',         '(fallback — no candidates loaded)');
                else
                    nCandidates = length(candidates);

                    % Compute color similarities (mirrors RockEvaluationModule.callLLMForClassification)
                    try
                        queryFull_ = fig.UserData.rockModule.extractFeature(fig.UserData.rockQueryImage);
                        cnnDimsMap_ = containers.Map(...
                            {'resnet50','resnet18','vgg16','vgg19','googlenet'}, ...
                            {2048, 512, 4096, 4096, 1024});
                        cnnModel_ = lower(fig.UserData.rockModule.modelName);
                        cnnDim_   = ternary(isKey(cnnDimsMap_, cnnModel_), cnnDimsMap_(cnnModel_), 2048);
                        colorDim_ = numel(queryFull_) - cnnDim_;
                        if colorDim_ > 0
                            qColorPart_ = queryFull_(cnnDim_+1 : end);
                            for ci = 1:nCandidates
                                samp_ = fusedResults{candidates(ci).rank}.sample;
                                if ~isempty(samp_.embedding) && numel(samp_.embedding) == numel(queryFull_)
                                    cColorPart_ = samp_.embedding(cnnDim_+1 : end);
                                    candidates(ci).colorSim = max(0, dot(qColorPart_, cColorPart_) / ...
                                        max(norm(qColorPart_)*norm(cColorPart_), 1e-10));
                                else
                                    candidates(ci).colorSim = NaN;
                                end
                            end
                        else
                            for ci = 1:nCandidates, candidates(ci).colorSim = NaN; end
                        end
                    catch
                        for ci = 1:nCandidates, candidates(ci).colorSim = NaN; end
                    end


                    % Build label-free prompt with color similarity scores (identical to evaluation)
                    candLines = '';
                    for ci = 1:nCandidates
                        if isfield(candidates,'colorSim') && ~isnan(candidates(ci).colorSim)
                            candLines = sprintf('%s  • Image %d = Candidate #%d  [Color similarity: %.3f]\n', ...
                                candLines, ci+1, ci, candidates(ci).colorSim);
                        else
                            candLines = sprintf('%s  • Image %d = Candidate #%d\n', ...
                                candLines, ci+1, ci);
                        end
                    end

                    % Build context: query description (if available) + candidate profiles
                    contextSection = '';
                    if ~isempty(strtrim(queryDescription))
                        contextSection = sprintf([ ...
                            '=== VISUAL DESCRIPTION OF THE QUERY IMAGE (Image 1) ===\n' ...
                            'This description was generated from Image 1 before ranking.\n' ...
                            'Use it to cross-check your visual assessment and to compare\n' ...
                            'formation process indicators against the candidate profiles below:\n\n' ...
                            '%s\n\n'], strtrim(queryDescription));
                    end

                    descSection = '';
                    for ci = 1:nCandidates
                        if isfield(candidates,'llm_description') && ~isempty(strtrim(candidates(ci).llm_description))
                            if isempty(descSection)
                                descSection = ['=== CANDIDATE VISUAL PROFILES (database records — no rock names) ===\n' ...
                                    'Compare these stored descriptions against the query description above\n' ...
                                    'AND your direct visual comparison of the images:\n\n'];
                            end
                            descSection = sprintf('%sCandidate #%d:\n  %s\n\n', ...
                                descSection, ci, strtrim(candidates(ci).llm_description));
                        end
                    end

                    fullContext = [contextSection descSection];

                    textPrompt = sprintf([ ...
                        'You are performing a VISUAL rock identification task.\n\n' ...
                        'IMAGES PROVIDED:\n' ...
                        '  • Image 1 = QUERY: the unknown rock sample to identify\n' ...
                        '%s\n' ...
                        '%s' ...
                        '=== STEP 1: COLOR ELIMINATION (mandatory first step) ===\n' ...                        'Look at Image 1 (QUERY). Note its dominant COLOR and TONE:\n' ...
                        '  - Is it light, medium, or dark overall?\n' ...
                        '  - What is the main hue (beige/grey/brown/black/white/green/red/etc.)?\n' ...
                        '  - Are there two or more contrasting colors (e.g. light base + dark specks)?\n\n' ...
                        'Now check EACH candidate. Any candidate whose dominant color or tone does NOT\n' ...
                        'match the QUERY must be ELIMINATED immediately — regardless of its rank number.\n' ...
                        'The rank order shown is NOT reliable for color. Do not let it influence you.\n\n' ...
                        '=== STEP 2: PATTERN SELECTION (among color-survivors only) ===\n' ...
                        'Among the candidates that PASSED color elimination, select the one whose\n' ...
                        'SURFACE PATTERN best matches the QUERY:\n' ...
                        '  - Speckle/crystal density and size distribution\n' ...
                        '  - Presence or absence of banding, layering, or veining\n' ...
                        '  - Uniformity vs. heterogeneity of mineral distribution\n\n' ...
                        '=== STEP 3: DESCRIPTION MATCH (decisive when colour + pattern do not separate) ===\n' ...
                        'Compare the QUERY description against each surviving candidate''s stored description above.\n' ...
                        'Weigh DISTINGUISHING features that colour alone cannot show:\n' ...
                        '  - foliation / banding / layering   vs   massive / uniform fabric\n' ...
                        '  - the mineral assemblage actually named (e.g. quartz+feldspar+mica vs calcite-only)\n' ...
                        '  - structures: veins, vugs, interlocking crystals, fine matrix with larger crystals\n' ...
                        'Prefer the candidate whose DESCRIBED features best match the QUERY description.\n\n' ...
                        '=== STEP 4: TEXTURE (only to break remaining ties) ===\n' ...
                        '  - Granular / glassy / foliated / massive / vesicular / porphyritic\n\n' ...
                        'RULES:\n' ...
                        '  ✗ Do NOT name any rock type or mineral name anywhere in your response.\n' ...
                        '  ✗ Do NOT trust the candidate rank order — it may be wrong.\n' ...
                        '  ✗ Do NOT pick a candidate just because it appears first.\n' ...
                        '  ✗ GRAIN SIZE is unreliable — images were captured at different distances.\n' ...
                        '     Do NOT use grain size as a selection criterion.\n' ...
                        '  ✓ A candidate with wrong color MUST be rejected even if rank #1.\n' ...
                        '  ✓ Choose based on color first, then pattern, then texture.\n\n' ...
                        'RESPOND IN THIS EXACT FORMAT — nothing else:\n' ...
                        '**ELIMINATED:** [list candidate numbers eliminated in Step 1, e.g. "#1, #3" or "none"]\n' ...
                        '**CANDIDATE NUMBER:** [integer between 1 and %d]\n' ...
                        '**PROBABILITY:** [integer 0-100]%%\n' ...
                        '**CONFIDENCE:** [Low / Medium / High]\n' ...
                        '**REASON:** [(1) why you eliminated each candidate by color; (2) why the chosen candidate\n' ...
                        '             best matches color+pattern of the QUERY]\n'], ...
                        candLines, fullContext, length(candidates));

                    % Call LLM with query + candidate images (no labels shown)
                    rawText = callVisionAPILocal(modelToUse, textPrompt, ...
                        queryB64, queryMime, candidates);

                    updateHistory('system', sprintf('  ✓ LLM response received (%d chars).', length(rawText)));

                    % Parse response (mirrors evaluation parseLLMResponse)
                    parsedResult = parseLLMResponseLocal(rawText, nCandidates);
                    parsedResult.rawText = rawText;

                    % Three-tier resolution (identical to evaluation)
                    resolved = false;

                    % Tier A: candidate number
                    if parsedResult.candidateNumber >= 1 && ...
                            parsedResult.candidateNumber <= nCandidates
                        idx = parsedResult.candidateNumber;
                        parsedResult.rockType = candidates(idx).label;
                        if isnan(parsedResult.probability)
                            parsedResult.probability = candidates(idx).similarity;
                        end
                        resolved = true;
                        updateHistory('system', sprintf( ...
                            '  ✓ Resolved via candidate number #%d → %s', ...
                            idx, parsedResult.rockType));

                        % Tier B: named rock type → fuzzy match, pick best by color similarity
                        % (previously broke at first match = always CNN rank #1)
                    elseif ~strcmp(parsedResult.rockType, '__PARSE_FAILED__')
                        normalize  = @(s) regexprep(lower(strtrim(strrep(char(s),'_',' '))),'\\s+',' ');
                        p_         = normalize(parsedResult.rockType);
                        bestCI_    = 0;
                        bestScore_ = -Inf;
                        for ci = 1:nCandidates
                            g_ = normalize(candidates(ci).label);
                            if strcmp(p_,g_) || contains(p_,g_) || contains(g_,p_)
                                if isfield(candidates,'colorSim') && ~isnan(candidates(ci).colorSim)
                                    score_ = candidates(ci).colorSim;
                                else
                                    score_ = candidates(ci).similarity;
                                end
                                if score_ > bestScore_
                                    bestScore_ = score_;
                                    bestCI_    = ci;
                                end
                            end
                        end
                        if bestCI_ > 0
                            parsedResult.rockType = candidates(bestCI_).label;
                            if isnan(parsedResult.probability)
                                parsedResult.probability = candidates(bestCI_).similarity;
                            end
                            resolved = true;
                            updateHistory('system', sprintf( ...
                                '  ✓ Resolved via best label match (candidate #%d) → %s', ...
                                bestCI_, parsedResult.rockType));
                        else
                            updateHistory('system', sprintf( ...
                                '  ⚠️ LLM named \"%s\" not in candidate list — CNN top-1 fallback.', ...
                                parsedResult.rockType));
                        end
                    end

                    % Tier C: CNN top-1 fallback (LLM response unusable) — NOT silent.
                    if ~resolved
                        updateHistory('system', '  ⚠️ LLM response could not be matched to a candidate — using the top retrieved match.');
                        parsedResult.rockType    = lower(strtrim(char(fusedResults{1}.sample.label)));
                        parsedResult.probability = fusedResults{1}.similarity;
                        parsedResult.confidence  = 'Low (LLM unusable — top-match fallback)';
                        uialert(fig, sprintf([ ...
                            'The vision model''s answer could not be matched to any retrieved candidate, ' ...
                            'so the result below is just the TOP retrieved match (this image effectively ' ...
                            'fell back to retrieval-only).\n\n' ...
                            'Result shown: %s  (sim=%.3f)\n\n' ...
                            'This can happen if the model returned an off-format reply or a rock type ' ...
                            'not in the database. Try again, or check the Chat Model.'], ...
                            upper(strtrim(char(fusedResults{1}.sample.label))), ...
                            fusedResults{1}.similarity), ...
                            'LLM Answer Unusable — Fell Back to Retrieval', 'Icon', 'warning');
                    end

                    % ── Evidence-based probability & confidence ─────────────────────
                    % A vision LLM almost always self-reports 100% / High, which is
                    % meaningless. Override the headline numbers with values derived
                    % from the ACTUAL retrieval evidence: the selected type's best
                    % similarity, and its margin over the best DIFFERENT type. The
                    % LLM's own rating is kept only as a transparency note.
                    selNorm_   = regexprep(lower(strtrim(strrep(char(parsedResult.rockType),'_',' '))),'\s+',' ');
                    selSim_    = NaN;
                    otherBest_ = NaN;
                    for ci = 1:nCandidates
                        cl_ = regexprep(lower(strtrim(strrep(char(candidates(ci).label),'_',' '))),'\s+',' ');
                        if strcmp(cl_, selNorm_)
                            if isnan(selSim_) || candidates(ci).similarity > selSim_
                                selSim_ = candidates(ci).similarity;
                            end
                        else
                            if isnan(otherBest_) || candidates(ci).similarity > otherBest_
                                otherBest_ = candidates(ci).similarity;
                            end
                        end
                    end
                    if ~isnan(selSim_)
                        parsedResult.llmStatedConfidence = parsedResult.confidence;
                        parsedResult.probability = selSim_;   % honest match strength
                        margin_ = NaN;
                        if ~isnan(otherBest_), margin_ = selSim_ - otherBest_; end
                        if usePureLLM
                            % Semantic (text) similarity is a different, lower scale
                            % than CNN — judge confidence by the RELATIVE margin to the
                            % next-best type, not the CNN-calibrated absolute thresholds.
                            parsedResult.confidence = localSemanticConfidence(selSim_, otherBest_);
                        else
                            parsedResult.confidence = localEvidenceConfidence(selSim_, margin_);
                        end
                        if ~isnan(margin_)
                            updateHistory('system', sprintf( ...
                                '  📊 Evidence: sim=%.3f, next-other=%.3f, margin=%.3f → %s (LLM self-rated: %s)', ...
                                selSim_, otherBest_, margin_, parsedResult.confidence, ...
                                parsedResult.llmStatedConfidence));
                        end
                    end
                end
            end

            % ── Step 9: Phase 2 display — winner highlighted, shown in a POPUP ────
            llmOrderedImgs = reorderPreviewsByWinner(previewImgs, parsedResult.rockType);
            winnerImg      = findWinnerFromPreviews(previewImgs, parsedResult.rockType);


            if ~isempty(queryImgUint8)
                try
                    phase2Grid = buildClassificationGridLocal( ...
                        queryImgUint8, previewImgs, parsedResult.rockType, llmWindowSize);
                    % MODIFICATION: show final result in a popup figure
                    displayInPopup(phase2Grid, ...
                        sprintf('Result: %s (%.0f%%)', ...
                        parsedResult.rockType, parsedResult.probability*100));
                    % (Keep main axes unchanged)
                    drawnow;
                catch
                end
            end


            % ── Step 10: Format and display result (text only) ───────────────────
            probPct = parsedResult.probability;
            if ~isnan(probPct) && probPct <= 1.0
                probPct = probPct * 100;
            end

            if ~isnan(probPct)
                probStr = sprintf('%.1f%%', probPct);
            else
                probStr = 'N/A';
            end

            if usePureLLM
                strengthLine_ = sprintf(['**Semantic Match:** %s   ' ...
                    '(text-embedding similarity — a DIFFERENT, lower scale than CNN; ' ...
                    'the "Min Similarity" setting is CNN-calibrated and does NOT apply here)\n'], ...
                    probStr);
            else
                strengthLine_ = sprintf('**Match Strength:** %s   (top retrieval similarity)\n', probStr);
            end
            resultMsg = sprintf('🪨 **ROCK CLASSIFICATION RESULT**\n\n**Rock Type:** %s\n', ...
                upper(parsedResult.rockType));
            resultMsg = [resultMsg strengthLine_ ...
                sprintf('**Confidence:** %s\n**Pipeline:** %s\n', parsedResult.confidence, modeStr)];

            % Honest abstention flag: when the evidence is weak / a near-tie (and,
            % in Dual-Stream, the two streams disagreed), say so explicitly instead
            % of presenting a shaky pick as settled.
            confLow_ = contains(lower(parsedResult.confidence), 'low') || ...
                       contains(lower(parsedResult.confidence), 'near-tie');
            streamsDisagree_ = isfield(parsedResult,'streamAgreement') && ...
                ~isempty(parsedResult.streamAgreement) && ...
                contains(lower(char(parsedResult.streamAgreement)), 'disagree');
            if confLow_
                if streamsDisagree_
                    resultMsg = [resultMsg sprintf(['\n⚠️ **UNCERTAIN** — top candidates are close ' ...
                        'AND the visual and semantic streams disagreed. Treat this as a tentative ' ...
                        'call; verify manually or add more reference samples for these types.\n'])];
                else
                    resultMsg = [resultMsg sprintf(['\n⚠️ **UNCERTAIN** — the top candidates are very ' ...
                        'close. Treat as tentative; verify manually or add more reference samples.\n'])];
                end
            end

            % Transparency: show the LLM's own (unreliable) self-rating separately,
            % so it is clear the Confidence above is evidence-based, not the LLM's.
            if isfield(parsedResult,'llmStatedConfidence') && ...
                    ~isempty(parsedResult.llmStatedConfidence)
                resultMsg = [resultMsg sprintf('**LLM self-rated:** %s  (not used for scoring)\n', ...
                    parsedResult.llmStatedConfidence)];
            end

            if ~isempty(parsedResult.alternatives)
                resultMsg = [resultMsg sprintf('**Alternatives:** %s\n', parsedResult.alternatives)];
            end

            if useDualStream && ~isempty(parsedResult.streamAgreement) && ...
                    ~strcmp(parsedResult.streamAgreement, 'Unknown')
                resultMsg = [resultMsg sprintf('**Stream Agreement:** %s\n', ...
                    parsedResult.streamAgreement)];
            end

            if ~isempty(docContextPrompt)
                resultMsg = [resultMsg sprintf('\n📄 *Knowledge base context was used.*\n')];
            end

            % Show retrieval ranking with similarity scores (CNN vs semantic)
            rankSrc_ = ternary(usePureLLM, 'semantic / text ranking', 'CNN ranking');
            resultMsg = [resultMsg sprintf('\n**Retrieved Candidates (%s):**\n', rankSrc_)];
            for ri = 1:length(fusedResults)
                isWinner = strcmpi(strtrim(fusedResults{ri}.sample.label), ...
                    strtrim(parsedResult.rockType));
                marker = ternary(isWinner, ' ← **SELECTED**', '');
                resultMsg = [resultMsg sprintf('  %d. %s  (sim=%.3f)%s\n', ...
                    ri, fusedResults{ri}.sample.label, ...
                    fusedResults{ri}.similarity, marker)];
            end

            % Extract and append LLM selection reason if available
            noLLMTags_ = {'(Pure CNN — no LLM call)', ...
                '(LLM Candidates = 0 — no LLM call made)', ...
                '(fallback — no candidates loaded)'};
            if isfield(parsedResult,'rawText') && ~isempty(parsedResult.rawText) && ...
                    ~any(strcmp(parsedResult.rawText, noLLMTags_))
                reasonMatch_ = regexp(parsedResult.rawText, ...
                    '\*\*REASON:\*\*\s*([\s\S]+?)(?=\n\*\*[A-Z]|$)', ...
                    'tokens', 'once', 'ignorecase');
                if isempty(reasonMatch_)
                    reasonMatch_ = regexp(parsedResult.rawText, ...
                        'REASON[:\s]+([\s\S]+?)(?=\n[A-Z\*]|$)', ...
                        'tokens', 'once', 'ignorecase');
                end
                if ~isempty(reasonMatch_)
                    llmReason_ = strtrim(char(reasonMatch_{1}));
                    if ~isempty(llmReason_)
                        resultMsg = [resultMsg sprintf( ...
                            '\n**LLM Selection Reason:**\n%s\n', llmReason_)];
                    end
                end
            end

            updateHistory('user', sprintf('🪨 [%s] Rock classification request', modeStr));
            updateHistory('assistant', resultMsg);
            updateHistory('system', sprintf( ...
                '✅ Classification complete [%s] → **%s** (%.1f%%)', ...
                modeStr, parsedResult.rockType, probPct));

        catch ME
            updateHistory('system', sprintf('❌ Classification error: %s\n%s', ...
                ME.message, ME.getReport('basic')));
        end

        onRequestComplete(busyLabel);

        % =========================================================================
        % NESTED HELPER FUNCTIONS (inside classifyRock)
        % =========================================================================

        % --- HELPER: display an image in a popup figure (reuse handle) ---auto-fit to screen ---
        function displayInPopup(imgData, titleStr)
            persistent popupFig
            if isempty(popupFig) || ~isvalid(popupFig)
                popupFig = figure('Name', 'Rock Classification Viewer', ...
                    'NumberTitle', 'off', 'MenuBar', 'none', ...
                    'ToolBar', 'none', 'Resize', 'off', ...
                    'Color', [0.1 0.1 0.12]);
            else
                figure(popupFig);
                clf(popupFig, 'reset');
                set(popupFig, 'Color', [0.1 0.1 0.12]);
            end

            % Get image size
            [imgH, imgW, ~] = size(imgData);

            % Get screen size (pixels)
            screenSize = get(0, 'ScreenSize');
            screenW = screenSize(3);
            screenH = screenSize(4);

            % Maximum allowed figure size (with a small margin from screen edges)
            margin = 50;
            maxW = screenW - margin;
            maxH = screenH - margin;

            % Figure size: min(image size, available screen space)
            figW = min(imgW, maxW);
            figH = min(imgH, maxH);

            % Center the figure on screen
            figX = (screenW - figW) / 2;
            figY = (screenH - figH) / 2;
            set(popupFig, 'Position', [figX, figY, figW, figH]);

            % Create axes that fills the entire figure
            ax = axes('Parent', popupFig, 'Units', 'normalized', 'Position', [0 0 1 1]);
            imshow(imgData, 'Parent', ax);
            title(ax, titleStr, 'Color', [1 1 1], 'FontSize', 12);
            drawnow;
        end
        % -------------------------------------------------------------------------
        function previews = buildPreviewStructs(fusedRes)
            % Mirrors RockEvaluationModule.prepareRetrievedImagesForPreview()
            n = numel(fusedRes);
            previews = cell(n, 1);
            for i = 1:n
                r_     = fusedRes{i};
                s_     = r_.sample;
                sim_   = r_.similarity;
                label_ = '';
                if isfield(s_,'label') && ~isempty(s_.label)
                    label_ = char(s_.label);
                end
                img_ = [];
                % Priority 1: inline base64
                if isfield(s_,'image_base64') && ischar(s_.image_base64) ...
                        && length(s_.image_base64) > 100
                    try
                        rawB = matlab.net.base64decode(s_.image_base64);
                        tmpF = [tempname '.jpg'];
                        fid_ = fopen(tmpF,'wb');
                        if fid_ ~= -1
                            fwrite(fid_, rawB, 'uint8');
                            fclose(fid_);
                            img_ = fig.UserData.rockModule.ensureUint8(imread(tmpF));
                            delete(tmpF);
                        end
                    catch
                        img_ = [];
                    end
                end
                % Priority 2: on-disk path
                if isempty(img_) && isfield(s_,'image_path') && isfile(s_.image_path)
                    try
                        img_ = fig.UserData.rockModule.ensureUint8(fmReadImage(s_.image_path));
                    catch
                        img_ = [];
                    end
                end
                previews{i} = struct('image',img_,'similarity',sim_,'label',label_,'rank',i);
            end
        end

        % -------------------------------------------------------------------------
        function compositeImg = buildClassificationGridLocal(queryImg, previews, winnerLabel, llmLimit, forLLM)
            % Mirrors RockEvaluationModule.buildComparisonGrid() with green winner border.
            % llmLimit: how many candidate tiles (1..llmLimit) the LLM actually saw.
            %           0 = Pure CNN, no LLM. Draws an amber dashed bracket around
            %           the evaluated tiles so the user can see the LLM window.
            % forLLM:   if true, suppresses sim= scores from tile labels to avoid
            %           biasing the LLM toward CNN rank #1.
            if nargin < 4, llmLimit = numel(previews); end
            if nargin < 5, forLLM = false; end

            nC      = numel(previews);
            nTiles  = nC + 1;
            tileW   = 260;  tileH = 260;
            hPad    = 14;
            vPadTop = 8;
            labelH  = 60;
            vPadBot = 6;
            figW    = nTiles * tileW + (nTiles + 1) * hPad;
            figH    = vPadTop + tileH + labelH + vPadBot;

            fh_ = figure('Visible','off','Units','pixels', ...
                'Position',[0 0 figW figH], ...
                'Color',[0.10 0.10 0.12], ...
                'PaperPositionMode','auto','InvertHardcopy','off');

            normalize_ = @(s) regexprep(lower(strtrim(strrep(char(s),'_',' '))),'\s+',' ');

            for ti_ = 0 : nC
                xLeft_ = (hPad + ti_ * (tileW + hPad)) / figW;
                yBot_  = (labelH + vPadBot) / figH;
                axW_   = tileW / figW;
                axH_   = tileH / figH;

                ax_ = axes('Parent',fh_,'Units','normalized', ...
                    'Position',[xLeft_ yBot_ axW_ axH_], ...
                    'XTick',[],'YTick',[],'Box','on');

                if ti_ == 0
                    img_         = queryImg;
                    borderClr_   = [0.95 0.13 0.13];
                    labelTxt_    = 'QUERY';
                    labelFontC_  = [1.00 0.76 0.72];
                else
                    p_   = previews{ti_};
                    img_ = p_.image;

                    % Green border for winner, blue for others
                    isWin_ = ~isempty(winnerLabel) && ...
                        (strcmp(normalize_(p_.label), normalize_(winnerLabel)) || ...
                        contains(normalize_(p_.label), normalize_(winnerLabel)) || ...
                        contains(normalize_(winnerLabel), normalize_(p_.label)));

                    if isWin_
                        borderClr_  = [0.10 0.90 0.10];
                        labelFontC_ = [0.70 1.00 0.70];
                        mark_       = ' ✓';
                    else
                        borderClr_  = [0.18 0.50 0.95];
                        labelFontC_ = [0.72 0.88 1.00];
                        mark_       = '';
                    end
                    if forLLM
                        labelTxt_ = sprintf('Candidate #%d', ti_);
                    else
                        labelTxt_ = sprintf('#%d  %s%s\nsim=%.3f', ...
                            ti_, p_.label, mark_, p_.similarity);
                    end
                end

                if isempty(img_)
                    img_ = uint8(55 * ones(tileH, tileW, 3));
                end

                imshow(img_, 'Parent', ax_);
                ax_.XColor    = borderClr_;
                ax_.YColor    = borderClr_;
                ax_.LineWidth = 3.5;
                ax_.Box       = 'on';

                annotation(fh_, 'textbox', ...
                    [xLeft_, vPadBot/figH, axW_, labelH/figH], ...
                    'String',              labelTxt_,    ...
                    'HorizontalAlignment', 'center',     ...
                    'VerticalAlignment',   'middle',     ...
                    'FontSize',            9.5,          ...
                    'FontWeight',          'bold',       ...
                    'FontName',            'Arial',      ...
                    'Color',               labelFontC_,  ...
                    'BackgroundColor',     'none',       ...
                    'EdgeColor',           'none',       ...
                    'Interpreter',         'none',       ...
                    'FitBoxToText',        'off');
            end

            % ── LLM window indicator ──────────────────────────────────────────────
            % Amber dashed rectangle around the tiles the LLM actually evaluated.
            % Drawn last so it sits on top of all tile borders.
            if llmLimit > 0
                mg_   = 4;   % pixel margin outside the tile borders
                x1px_ = hPad + 1*(tileW + hPad) - mg_;
                x2px_ = hPad + llmLimit*(tileW + hPad) + tileW + mg_;
                y1px_ = vPadBot - mg_;
                y2px_ = vPadBot + labelH + tileH + mg_;

                rx_ = x1px_ / figW;
                ry_ = y1px_ / figH;
                rw_ = (x2px_ - x1px_) / figW;
                rh_ = (y2px_ - y1px_) / figH;

                annotation(fh_, 'rectangle', [rx_, ry_, rw_, rh_], ...
                    'Color',     [1.00 0.72 0.08], ...
                    'LineWidth', 2.0, ...
                    'LineStyle', '--');

                % Badge: "👁 LLM  N/K" at top-left of the rectangle
                badgeW_ = 84 / figW;
                badgeH_ = 16 / figH;
                annotation(fh_, 'textbox', ...
                    [rx_ + 3/figW,  ry_ + rh_ - badgeH_ - 2/figH, ...
                    badgeW_,       badgeH_], ...
                    'String',              sprintf('👁 LLM  %d/%d', llmLimit, nC), ...
                    'Color',               [0.05 0.05 0.05], ...
                    'BackgroundColor',     [1.00 0.72 0.08], ...
                    'EdgeColor',           'none', ...
                    'FontSize',            7.5, ...
                    'FontWeight',          'bold', ...
                    'FontName',            'Arial', ...
                    'HorizontalAlignment', 'center', ...
                    'VerticalAlignment',   'middle', ...
                    'FitBoxToText',        'off', ...
                    'Margin',              1, ...
                    'Interpreter',         'none');
            end

            drawnow('nocallbacks');
            frame_        = getframe(fh_);
            compositeImg  = frame_.cdata;
            close(fh_);
        end

        % -------------------------------------------------------------------------
        function reordered = reorderPreviewsByWinner(previews, winnerLabel)
            % Mirrors RockEvaluationModule.reorderPreviewsByLLMDecision()
            if isempty(previews), reordered = previews; return; end
            normalize_ = @(s) regexprep(lower(strtrim(strrep(char(s),'_',' '))),'\s+',' ');
            wNorm = normalize_(winnerLabel);
            idxW  = 0;
            for k_ = 1:numel(previews)
                pNorm = normalize_(previews{k_}.label);
                if strcmp(pNorm,wNorm) || contains(pNorm,wNorm) || contains(wNorm,pNorm)
                    idxW = k_; break;
                end
            end
            if idxW == 0
                reordered = previews;
                for k_ = 1:numel(reordered), reordered{k_}.rank = k_; end
                return;
            end
            others_   = [1:idxW-1, idxW+1:numel(previews)];
            reordered = [previews(idxW); previews(others_(:))];
            for k_ = 1:numel(reordered), reordered{k_}.rank = k_; end
        end

        % -------------------------------------------------------------------------
        function winnerImg = findWinnerFromPreviews(previews, winnerLabel)
            % Mirrors RockEvaluationModule.findWinnerFromPreviews()
            winnerImg  = [];
            normalize_ = @(s) regexprep(lower(strtrim(strrep(char(s),'_',' '))),'\s+',' ');
            wNorm      = normalize_(winnerLabel);
            for i_ = 1:numel(previews)
                pNorm = normalize_(previews{i_}.label);
                if strcmp(pNorm,wNorm) || contains(pNorm,wNorm) || contains(wNorm,pNorm)
                    winnerImg = previews{i_}.image;
                    return;
                end
            end
        end

        % -------------------------------------------------------------------------
        function rawText = callVisionAPILocal(modelName, textPrompt, ...
                queryB64, queryMime, cands)
            % Sends query + candidates to the vision LLM.
            % Delivery mode is controlled by fig.UserData.visionImageMode:
            %   'Individual images' – each image sent as a separate element
            %   'Composite grid'    – all images stitched into one tiled grid
            % Both modes work for both local (Ollama) and cloud APIs.

            opts          = fig.UserData.modelOptions;
            useIndividual = strcmp(fig.UserData.visionImageMode, 'Individual images');
            nCands_       = length(cands);

            % ── Pre-build composite if needed (shared by both API branches) ───────
            if ~useIndividual
                queryImg__ = localDecodeB64(queryB64);
                candImgs__ = cell(nCands_, 1);
                for ci__ = 1:nCands_
                    candImgs__{ci__} = struct( ...
                        'image',      localDecodeB64(cands(ci__).b64), ...
                        'label',      cands(ci__).label, ...
                        'similarity', cands(ci__).similarity, ...
                        'rank',       ci__);
                end
                compositeGrid__ = buildClassificationGridLocal( ...
                    queryImg__, candImgs__, '', nCands_, true);
                tmpF__   = [tempname '.jpg'];
                imwrite(compositeGrid__, tmpF__, 'jpeg', 'Quality', 92);
                fid__    = fopen(tmpF__, 'rb');
                compositeB64__ = matlab.net.base64encode(fread(fid__, inf, '*uint8'));
                fclose(fid__); delete(tmpF__);
                layoutPrefix__ = sprintf([ ...
                    'IMPORTANT — IMAGE FORMAT: You are seeing ONE composite image.\n' ...
                    'LAYOUT: The LEFT tile (red border) is the QUERY.\n' ...
                    'The RIGHT %d tiles (blue borders) are Candidates #1 to #%d, left to right.\n' ...
                    '"Image N" references in the instructions map as:\n' ...
                    '  Image 1 = QUERY tile, Image 2 = Candidate #1 tile, etc.\n\n'], ...
                    nCands_, nCands_);
            end

            % ── CLOUD API ─────────────────────────────────────────────────────────
            if strcmp(fig.UserData.apiType, 'cloud')

                if useIndividual
                    % Cloud | Individual: one image_url content part per image
                    contentParts    = {};
                    contentParts{1} = struct('type', 'text', 'text', textPrompt);
                    contentParts{end+1} = struct('type', 'image_url', 'image_url', ...
                        struct('url', ['data:' queryMime ';base64,' queryB64]));
                    for i_ = 1:nCands_
                        contentParts{end+1} = struct('type', 'image_url', 'image_url', ...
                            struct('url', ['data:' cands(i_).mime ';base64,' cands(i_).b64]));
                    end
                else
                    % Cloud | Composite: single stitched grid image
                    dataUrl = ['data:image/jpeg;base64,' char(compositeB64__)];
                    contentParts = { ...
                        struct('type', 'text', 'text', [layoutPrefix__ textPrompt]), ...
                        struct('type', 'image_url', 'image_url', struct('url', dataUrl))};
                end

                msgCell = {struct('role', 'user', 'content', {contentParts})};
                reqData = struct('model', modelName, 'messages', {msgCell}, ...
                    'stream', false, ...
                    'temperature', opts.temperature, ...
                    'top_p',       opts.top_p, ...
                    'max_tokens',  512);
                resp    = callCloudAPI(reqData);
                rawText = char(resp.message.content);

                % ── LOCAL OLLAMA API ──────────────────────────────────────────────────
            else

                if useIndividual
                    % Local | Individual: cell array with one base64 per image.
                    % Ollama /api/generate accepts "images" as a JSON array —
                    % the model receives them in order: images[0]=QUERY, images[1]=Cand#1 …
                    % textPrompt already uses this convention (Image 1=QUERY, Image 2=Cand#1).
                    allImages    = cell(1, nCands_ + 1);
                    allImages{1} = queryB64;
                    for ci_ = 1:nCands_
                        allImages{ci_+1} = cands(ci_).b64;
                    end
                    reqData = struct('model',  modelName, ...
                        'prompt', textPrompt, ...
                        'stream', false, ...
                        'options', struct( ...
                        'temperature', opts.temperature, ...
                        'top_p',       opts.top_p, ...
                        'top_k',       opts.top_k, ...
                        'num_ctx',     opts.num_ctx, ...
                        'num_predict', 512, ...
                        'seed',        opts.seed));
                    reqData.images = allImages;   % assigned separately: cell → JSON array
                else
                    % Local | Composite: single stitched grid (original behaviour)
                    reqData = struct('model',  modelName, ...
                        'prompt', [layoutPrefix__ textPrompt], ...
                        'images', {{compositeB64__}}, ...
                        'stream', false, ...
                        'options', struct( ...
                        'temperature', opts.temperature, ...
                        'top_p',       opts.top_p, ...
                        'top_k',       opts.top_k, ...
                        'num_ctx',     opts.num_ctx, ...
                        'num_predict', 512, ...
                        'seed',        opts.seed));
                end

                resp    = webwrite(fig.UserData.apiUrl, reqData, fig.UserData.httpOptions);
                rawText = char(resp.response);
            end

            % ── Helper: base64 string → uint8 RGB image ───────────────────────────
            function img = localDecodeB64(b64str)
                img = [];
                if isempty(b64str), return; end
                try
                    rawBytes = matlab.net.base64decode(b64str);
                    tmpF = [tempname '.jpg'];
                    fid  = fopen(tmpF, 'wb');
                    if fid == -1, return; end
                    fwrite(fid, rawBytes, 'uint8');
                    fclose(fid);
                    img = fig.UserData.rockModule.ensureUint8(imread(tmpF));
                    delete(tmpF);
                catch
                    img = [];
                end
            end

        end  % callVisionAPILocal
        % -------------------------------------------------------------------------
        function img = localDecodeB64(b64str)
            img = [];
            if isempty(b64str), return; end
            try
                rawBytes = matlab.net.base64decode(b64str);
                tmpF = [tempname '.jpg'];
                fid  = fopen(tmpF, 'wb');
                if fid == -1, return; end
                fwrite(fid, rawBytes, 'uint8');
                fclose(fid);
                img = fig.UserData.rockModule.ensureUint8(imread(tmpF));
                delete(tmpF);
            catch
                img = [];
            end
        end

        % -------------------------------------------------------------------------
        function parsed = parseLLMResponseLocal(llmResponse, nCandidates)
            % Mirrors RockEvaluationModule.parseLLMResponse()
            PARSE_FAILED = '__PARSE_FAILED__';
            parsed = struct( ...
                'rockType',        PARSE_FAILED, ...
                'candidateNumber', 0,            ...
                'probability',     NaN,          ...
                'confidence',      'Unknown',    ...
                'alternatives',    '',           ...
                'streamAgreement', 'Unknown');

            if isempty(llmResponse), return; end
            text = char(llmResponse);

            % 1. Candidate number (primary) — line-anchored to avoid
            %    matching numbers inside ELIMINATED or REASON sections.
            parsed.candidateNumber = 0;
            lines_ = strsplit(text, {'\n', '\r\n', '\r'});
            for li_ = 1:numel(lines_)
                tok_ = regexp(strtrim(lines_{li_}), ...
                    '^\*{0,2}CANDIDATE\s+NUMBER\s*:\*{0,2}\s*#?\s*(\d+)', ...
                    'tokens', 'once', 'ignorecase');
                if ~isempty(tok_)
                    num = str2double(tok_{1});
                    if ~isnan(num) && num >= 1 && num <= nCandidates
                        parsed.candidateNumber = round(num);
                    end
                    break;
                end
            end

            % 2. Rock type (legacy fallback)
            match = regexp(text, '\*\*ROCK TYPE:\*\*\s*([^\n\r\*\[]+)', 'tokens','once');
            if ~isempty(match), parsed.rockType = strtrim(match{1}); end
            if strcmp(parsed.rockType, PARSE_FAILED)
                match = regexp(text, 'ROCK\s+TYPE[:\s]+([^\n\r\[\(\*]+)', ...
                    'tokens','once','ignorecase');
                if ~isempty(match), parsed.rockType = strtrim(match{1}); end
            end
            if ~strcmp(parsed.rockType, PARSE_FAILED)
                parsed.rockType = regexprep(parsed.rockType, '\s*[\(\[].*', '');
                parsed.rockType = regexprep(parsed.rockType, ...
                    '\s+(or|and|possibly|likely|vs\.?)\s+.*', '', 'ignorecase');
                parsed.rockType = regexprep(parsed.rockType, '[\*\.\,\;\:\-]+$', '');
                parsed.rockType = strtrim(parsed.rockType);
                if isempty(parsed.rockType), parsed.rockType = PARSE_FAILED; end
            end

            % 3. Probability
            match = regexp(text, '\*\*PROBABILITY:\*\*\s*([0-9]+(?:\.[0-9]+)?)\s*%', ...
                'tokens','once');
            if isempty(match)
                match = regexp(text, 'PROBABILITY[:\s]+([0-9]+(?:\.[0-9]+)?)\s*%', ...
                    'tokens','once','ignorecase');
            end
            if ~isempty(match)
                val = str2double(match{1});
                if ~isnan(val), parsed.probability = val / 100; end
            end

            % 4. Confidence
            match = regexp(text, '\*\*CONFIDENCE:\*\*\s*([^\n\r\*]+)', 'tokens','once');
            if isempty(match)
                match = regexp(text, 'CONFIDENCE[:\s]+([^\n\r\[\(\*]+)', ...
                    'tokens','once','ignorecase');
            end
            if ~isempty(match)
                raw = strtrim(regexprep(match{1}, '[\*\.\,\;]+$', ''));
                if ~isempty(raw), parsed.confidence = raw; end
            end

            % 5. Alternatives
            match = regexp(text, '\*\*ALTERNATIVES:\*\*\s*([^\n\r\*]+)', 'tokens','once');
            if isempty(match)
                match = regexp(text, 'ALTERNATIVES[:\s]+([^\n\r\[\(\*]+)', ...
                    'tokens','once','ignorecase');
            end
            if ~isempty(match)
                raw = strtrim(regexprep(match{1}, '[\*\.\,\;]+$', ''));
                if ~isempty(raw), parsed.alternatives = raw; end
            end
        end


    end % classifyRock

    function checkCloudEmbedConfig()
        if strcmp(fig.UserData.apiType, 'cloud')
            if ~contains(fig.UserData.cloudEmbedUrl, 'api.ollama.com')
                updateHistory('system', sprintf('⚠️  Cloud embed URL may be incorrect: %s', fig.UserData.cloudEmbedUrl));
            end
        end
    end

    function description = generateQueryDescription(imagePath)
        if strcmp(fig.UserData.apiType, 'cloud')
            fig.UserData.cloudChatUrl  = 'https://api.ollama.com/v1/chat/completions';
            fig.UserData.cloudEmbedUrl = 'https://api.ollama.com/api/embed';
        end

        prompt = sanitizeForJSON([ ...
            'You are an expert geologist describing an UNKNOWN rock sample. ' ...
            'Your description will be embedded and matched against a reference ' ...
            'database to identify the rock — so it must remain purely observational.\n\n' ...
            '=== REQUIRED OUTPUT FORMAT ===\n' ...
            'Begin your response with a structured header on a single line:\n' ...
            'COLOR: [choose: white / cream / beige / light grey / medium grey / dark grey / ' ...
            'black / pink / red / brown / dark brown / green / dark green / mixed light-dark] | ' ...
            'TEXTURE: [choose: granular-fine / granular-coarse / glassy / vesicular / foliated / ' ...
            'massive / porphyritic / banded / layered / crystalline] | ' ...
            'GRAIN SIZE: [choose: very fine / fine / medium / coarse / very coarse / mixed] | ' ...
            'PATTERN: [choose: uniform / speckled / banded / mottled / veined / layered / random]\n\n' ...
            'Then continue with a detailed free-text description (250 words target).\n\n' ...
            '=== ABSOLUTE RULES — VIOLATIONS WILL CORRUPT RETRIEVAL ===\n' ...
            '- DO NOT name or identify the rock type or geological category.\n' ...
            '- DO NOT use ANY rock name: granite, basalt, limestone, sandstone, ' ...
            'schist, marble, quartzite, obsidian, pumice, shale, gneiss, diorite, ' ...
            'rhyolite, or ANY other rock or mineral category name.\n' ...
            '- DO NOT label as igneous, sedimentary, or metamorphic.\n' ...
            '- DO NOT write phrases like "this appears to be", "this looks like", ' ...
            '"this is likely", "typical of", "characteristic of" — anything that ' ...
            'implies classification.\n' ...
            '- YOU MAY name individual minerals (quartz, feldspar, mica, calcite, ' ...
            'olivine, pyroxene, amphibole, etc.) — these are observable facts, ' ...
            'not classification conclusions.\n\n' ...
            '=== REQUIRED VISUAL OBSERVATIONS ===\n' ...
            '1. TEXTURE: Surface texture — granular, glassy, vesicular, foliated, ' ...
            'massive, porphyritic, etc. How coarse or fine?\n' ...
            '2. GRAIN SIZE & DISTRIBUTION: Estimate visible grain sizes. Uniform or ' ...
            'variable? Are large crystals embedded in a finer matrix?\n' ...
            '3. COLOR & PATTERN: List all visible colours and how they are distributed — ' ...
            'banding, mottling, spotting, gradients, contrast between minerals.\n' ...
            '4. VISIBLE MINERALS: Name and describe minerals you can identify — ' ...
            'colour, lustre, cleavage faces, crystal shape, approximate abundance.\n' ...
            '5. STRUCTURAL FEATURES: Note layering, foliation, fractures, veins, ' ...
            'vugs, fossils, or other macroscopic structures.\n' ...
            '6. SURFACE CONDITION: Weathering state, fresh vs altered surfaces, ' ...
            'coatings, staining, or secondary mineral growth.\n' ...
            '7. FORMATION PROCESS INDICATORS: Describe textures or structures that ' ...
            'reveal how this rock formed — interlocking crystals, phenocrysts in ' ...
            'fine groundmass, rounded sorted grains, pressure-aligned fabric, ' ...
            'vesicular voids, graded bedding. Infer ONLY from what is directly visible.\n' ...
            '8. MINERAL SPATIAL RELATIONSHIPS: How mineral components relate ' ...
            'spatially — dark minerals at grain boundaries, alternating bands, ' ...
            'large crystals in fine matrix, oriented elongated minerals.\n\n' ...
            'Target length: 250 words for the free-text portion. Be purely descriptive.\n' ...
            'End without any classification conclusion or rock type suggestion.']);

        [base64Img, mimeType] = fig.UserData.rockModule.preprocessForLLM(imagePath);

        if strcmp(fig.UserData.apiType, 'cloud')
            dataUrl = ['data:' mimeType ';base64,' base64Img];
            contentParts = { ...
                struct('type', 'text', 'text', prompt), ...
                struct('type', 'image_url', 'image_url', struct('url', dataUrl)) };
            msgCell = {struct('role', 'user', 'content', {contentParts})};

            data = struct( ...
                'model',       fig.UserData.model, ...
                'messages',    {msgCell}, ...
                'stream',      false, ...
                'temperature', 0.2, ...
                'max_tokens',  800);

            response    = callCloudAPI(data);
            description = sanitizeForJSON(char(response.message.content));
        else
            data = struct('model', fig.UserData.model, 'prompt', prompt, ...
                'images', {{base64Img}}, 'stream', false, ...
                'options', struct('temperature', 0.2, 'num_predict', 800));
            response    = webwrite(fig.UserData.apiUrl, data, fig.UserData.httpOptions);
            description = char(response.response);
        end
        description = strtrim(description);

        % Quality gate: check for leaked rock type names
        forbiddenTerms = {'granite', 'basalt', 'limestone', 'sandstone', 'schist', ...
            'marble', 'quartzite', 'obsidian', 'pumice', 'shale', 'gneiss', ...
            'diorite', 'rhyolite', 'andesite', 'gabbro', 'slate', 'phyllite', ...
            'igneous', 'sedimentary', 'metamorphic'};
        descLower = lower(description);
        leakedTerms = {};
        for ti = 1:length(forbiddenTerms)
            if ~isempty(regexp(descLower, ['\<' forbiddenTerms{ti} '\>'], 'once'))
                leakedTerms{end+1} = forbiddenTerms{ti}; %#ok<AGROW>
            end
        end
        if ~isempty(leakedTerms)
            updateHistory('system', sprintf([ ...
                '⚠️  Query description contains forbidden rock-type terms: %s. ' ...
                'Removing them before embedding.'], ...
                strjoin(leakedTerms, ', ')));

            for ti = 1:length(leakedTerms)
                description = regexprep( ...
                    description, ...
                    ['\<', regexptranslate('escape', leakedTerms{ti}), '\>'], ...
                    '[removed]', ...
                    'ignorecase');
            end
        end

        % Length check
        descWords = numel(strsplit(strtrim(description)));
        if descWords < 100
            updateHistory('system', sprintf( ...
                '⚠️  Query description unusually short (%d words). Semantic stream may be unreliable.', ...
                descWords));
        end
    end

    function isRock = performVisualSanityCheck(imagePath)
        isRock = false;
        visionModelName = fig.UserData.visionModel;

        % ── No vision model configured ────────────────────────────────────────────
        if isempty(visionModelName) || strcmp(visionModelName, '(no vision model found)')
            choice = uiconfirm(fig, ...
                ['No vision model is configured for the sanity check.' newline newline ...
                'Continue anyway?'], ...
                'No Vision Model', ...
                'Options', {'Continue Anyway', 'Cancel'}, ...
                'DefaultOption', 2, 'Icon', 'warning');
            isRock = strcmp(choice, 'Continue Anyway');
            if isRock
                updateHistory('system', '⚠️  Sanity check skipped — no vision model set.');
            end
            return;
        end

        try
            [base64Img, imgMimeType] = fig.UserData.rockModule.preprocessForLLM(imagePath);
            base64Img    = char(base64Img);
            sanityPrompt = ['Is the MAIN SUBJECT of this image a rock, mineral, stone, ' ...
                'gemstone, or geological sample?  ' ...
                'Answer with ONLY the word YES or NO. Do not add any other text.'];

            % ── API call ─────────────────────────────────────────────────────────
            if strcmp(fig.UserData.apiType, 'cloud')
                % Cloud: OpenAI-compatible vision endpoint
                dataUrl      = ['data:' imgMimeType ';base64,' base64Img];
                contentParts = { ...
                    struct('type', 'text', 'text', sanityPrompt), ...
                    struct('type', 'image_url', 'image_url', struct('url', dataUrl)) };
                msgCell  = {struct('role', 'user', 'content', {contentParts})};
                data     = struct('model', visionModelName, 'messages', {msgCell}, ...
                    'stream', false, ...
                    'options', struct('temperature', 0, 'num_predict', 5, 'seed', 0));
                response  = callCloudAPI(data);
                rawAnswer = char(response.message.content);

            else
                % ── Local mode ────────────────────────────────────────────────────
                % Build struct first WITHOUT images, then assign cell array.
                % struct('images', {base64Img}) unwraps the cell so images becomes
                % a plain string in JSON → Ollama returns 400 Bad Request.
                payload        = struct('model',  visionModelName, ...
                    'prompt', sanityPrompt, ...
                    'stream', false, ...
                    'options', struct('temperature', 0, 'num_predict', 5));
                payload.images = {base64Img};       % cell array → JSON array ["…"]

                opts         = fig.UserData.httpOptions;
                opts.Timeout = 60;
                try
                    resp      = webwrite(fig.UserData.apiUrl, payload, opts);
                    rawAnswer = char(resp.response);
                catch ME_w
                    if startsWith(ME_w.identifier, 'MATLAB:webservices:')
                        rawAnswer = 'ERROR';
                    else
                        rethrow(ME_w);
                    end
                end
            end

            % ── Parse answer ─────────────────────────────────────────────────────
            rawAnswer = strtrim(rawAnswer);
            updateHistory('system', sprintf('   🔍 Sanity check raw answer: "%s"', rawAnswer));

            firstWord = regexp(rawAnswer, '^[A-Za-z]+', 'match', 'once');
            if isempty(firstWord), firstWord = rawAnswer; end
            firstWord = lower(firstWord);

            if strcmp(firstWord, 'yes')
                % ── Confirmed rock ────────────────────────────────────────────────
                isRock = true;
                updateHistory('system', '   ✅ Vision model confirmed: IS A ROCK');

            elseif strcmp(firstWord, 'no')
                % ── Model says "No" → warn user, let them decide ──────────────────
                updateHistory('system', sprintf( ...
                    '   ⚠️  Vision model "%s" says: NOT A ROCK', visionModelName));
                choice = uiconfirm(fig, ...
                    sprintf(['The vision model "%s" indicates this image may NOT be a ' ...
                    'rock or mineral.\n\n' ...
                    'This can happen when:\n' ...
                    '  • Only part of the sample is visible\n' ...
                    '  • The background dominates the frame\n' ...
                    '  • Unusual lighting or close-up focus\n' ...
                    '  • The model is uncertain about geological samples\n\n' ...
                    'You can continue classification anyway, or cancel.'], ...
                    visionModelName), ...
                    'Sanity Check Warning: Possibly Not a Rock', ...
                    'Options', {'Continue Anyway', 'Cancel'}, ...
                    'DefaultOption', 1, ...
                    'Icon', 'warning');
                isRock = strcmp(choice, 'Continue Anyway');
                if isRock
                    updateHistory('system', ...
                        '   ⚠️  User chose to continue despite "not a rock" warning.');
                else
                    updateHistory('system', ...
                        '   🚫 User cancelled after sanity check warning.');
                end

            else
                % ── Ambiguous / unexpected response → let user decide ─────────────
                updateHistory('system', sprintf( ...
                    '   ⚠️  Ambiguous sanity-check response: "%s"', rawAnswer));
                choice = uiconfirm(fig, ...
                    sprintf(['The vision model gave an ambiguous response:\n' ...
                    '"%s"\n\n' ...
                    'Continue with classification anyway?'], rawAnswer), ...
                    'Sanity Check: Ambiguous Response', ...
                    'Options', {'Continue Anyway', 'Cancel'}, ...
                    'DefaultOption', 1, ...
                    'Icon', 'question');
                isRock = strcmp(choice, 'Continue Anyway');
                if isRock
                    updateHistory('system', ...
                        '   ⚠️  User chose to continue despite ambiguous sanity check.');
                else
                    updateHistory('system', ...
                        '   🚫 User cancelled after ambiguous sanity check.');
                end
            end

        catch ME
            updateHistory('system', sprintf( ...
                '⚠️  Sanity check call to "%s" failed:\n   %s', visionModelName, ME.message));
            choice = uiconfirm(fig, ...
                sprintf('Sanity check failed.\nError: %s\n\nContinue without check?', ME.message), ...
                'Sanity Check Failed', ...
                'Options', {'Continue Without Check', 'Cancel'}, ...
                'DefaultOption', 2, 'Icon', 'error');
            isRock = strcmp(choice, 'Continue Without Check');
        end
    end

    function ambiguous = checkAmbiguity(retrievedSamples, tolerance)
        if numel(retrievedSamples) < 2
            ambiguous = false;
            return;
        end
        scores    = cellfun(@(s) s.similarity, retrievedSamples);
        spread    = max(scores) - min(scores);
        ambiguous = (spread < tolerance);
    end

    function openRockDatabaseManager()
        dbFig = uifigure('Name', 'Rock Database Manager', 'Position', [200 200 950 650]);
        dbFig.Color = [0.97 0.97 0.98];
        movegui(dbFig, 'center');
        figure(dbFig);
        dbFig.UserData = struct( ...
            'refreshViewCallback', [], ...
            'isDirty',             false, ...   % ← track unsaved changes
            'dirtyReason',         '');         % ← human-readable reason

        % ── Close guard ─────────────────────────────────────────────────────────
        dbFig.CloseRequestFcn = @(src, ~) safeCloseDBFig(src);

        tabGroup = uitabgroup(dbFig, 'Position', [20 20 910 610]);
        addTab   = uitab(tabGroup, 'Title', '➕ Add Samples',   'BackgroundColor', [1 1 1]);
        viewTab  = uitab(tabGroup, 'Title', '📊 View Database', 'BackgroundColor', [1 1 1]);
        initTab  = uitab(tabGroup, 'Title', '⚙️ Manage',        'BackgroundColor', [1 1 1]);

        createViewDatabaseTab(viewTab);
        createAddSamplesTab(addTab);
        createInitTab(initTab);

        % Evaluation tab is research-only: created only when enabled in
        % Settings → Research (hidden from normal users by default).
        if researchShowEval()
            evalTab = uitab(tabGroup, 'Title', '📊 Evaluation', 'BackgroundColor', [1 1 1]);
            createEvaluationTab(evalTab);
        end

        % Cohesive light theme across the whole Database Manager and its tabs.
        fmApplyTheme(dbFig);

        % ── Helper: mark database as having unsaved changes ─────────────────────
        function markDirty(reason)
            dbFig.UserData.isDirty     = true;
            dbFig.UserData.dirtyReason = reason;
            dbFig.Name = ['Rock Database Manager  ●  Unsaved changes: ' reason];
        end

        % ── Helper: clear dirty flag after a successful save ────────────────────
        function markClean()
            dbFig.UserData.isDirty     = false;
            dbFig.UserData.dirtyReason = '';
            dbFig.Name = 'Rock Database Manager';
        end

        % ── Safe close: warn if there are unsaved changes ───────────────────────
        function safeCloseDBFig(src)
            if ~isvalid(src), return; end
            if src.UserData.isDirty
                choice = uiconfirm(src, ...
                    sprintf(['You have unsaved changes:\n"%s"\n\n' ...
                    'If you close now, all unprocessed/unbuilt data will be lost.\n\n' ...
                    'What would you like to do?'], ...
                    src.UserData.dirtyReason), ...
                    'Unsaved Changes', ...
                    'Options',       {'💾 Save Now', 'Discard & Close', 'Cancel'}, ...
                    'DefaultOption', 1, ...
                    'CancelOption',  3, ...
                    'Icon',          'warning');
                switch choice
                    case '💾 Save Now'
                        saveDatabaseFile();   % calls markClean() on success
                        if ~src.UserData.isDirty  % save succeeded
                            delete(src);
                        end
                        % if save was cancelled, do nothing (dialog stays open)
                    case 'Discard & Close'
                        delete(src);
                        % 'Cancel' → do nothing
                end
            else
                delete(src);
            end
        end

        % =================================================================
        function createAddSamplesTab(tab)
            mainGrid = uigridlayout(tab, [1 1]);
            mainGrid.Padding = [25 25 25 25];
            mainGrid.BackgroundColor = [1 1 1];

            outerGrid = uigridlayout(mainGrid, [3 1]);
            outerGrid.RowHeight  = {195, '1x', 38};
            outerGrid.RowSpacing = 12;
            outerGrid.BackgroundColor = [1 1 1];

            topGrid = uigridlayout(outerGrid, [1 2]);
            topGrid.Layout.Row    = 1;
            topGrid.ColumnWidth   = {'1x', 210};
            topGrid.ColumnSpacing = 20;
            topGrid.Padding       = [0 0 0 0];
            topGrid.BackgroundColor = [1 1 1];

            formGrid = uigridlayout(topGrid, [5 2]);
            formGrid.Layout.Column  = 1;
            formGrid.RowHeight      = {35, 10, 50, 15, 50};
            formGrid.ColumnWidth    = {160, '1x'};
            formGrid.RowSpacing     = 8;
            formGrid.ColumnSpacing  = 15;
            formGrid.Padding        = [0 0 0 0];
            formGrid.BackgroundColor = [1 1 1];

            titleLabel = uilabel(formGrid, 'Text', '📸 Add New Rock Sample', ...
                'FontSize', 18, 'FontWeight', 'bold', 'FontColor', [0.2 0.3 0.5]);
            titleLabel.Layout.Row    = 1;
            titleLabel.Layout.Column = [1 2];

            imgLabel = uilabel(formGrid, 'Text', 'Image File:', ...
                'FontSize', 13, 'FontWeight', 'bold', 'FontColor', [0.3 0.3 0.3]);
            imgLabel.Layout.Row    = 3;
            imgLabel.Layout.Column = 1;

            imageField = uieditfield(formGrid, 'text', 'Visible', 'off');
            imageField.Layout.Row    = 3;
            imageField.Layout.Column = 2;

            browseBtn = uibutton(formGrid, 'push', 'Text', '📁 Browse Image...', ...
                'FontSize', 11, 'FontWeight', 'bold', ...
                'BackgroundColor', [0.95 0.95 0.97], 'FontColor', [0.3 0.4 0.6], ...
                'ButtonPushedFcn', @(~,~) browseImage());
            browseBtn.Layout.Row    = 3;
            browseBtn.Layout.Column = 2;

            typeLabel = uilabel(formGrid, 'Text', 'Rock Type:', ...
                'FontSize', 13, 'FontWeight', 'bold', 'FontColor', [0.3 0.3 0.3]);
            typeLabel.Layout.Row    = 5;
            typeLabel.Layout.Column = 1;

            labelField = uieditfield(formGrid, 'text', ...
                'Placeholder', 'e.g., Granite, Basalt, Sandstone, Limestone...', ...
                'FontSize', 11, 'BackgroundColor', [0.98 0.98 0.99]);
            labelField.Layout.Row    = 5;
            labelField.Layout.Column = 2;

            previewPanel = uipanel(topGrid, 'Title', 'Preview', ...
                'FontSize', 11, 'FontWeight', 'bold', ...
                'BackgroundColor', [0.96 0.96 0.98], 'BorderType', 'line');
            previewPanel.Layout.Column = 2;

            previewGrid = uigridlayout(previewPanel, [2 1]);
            previewGrid.RowHeight       = {'1x', 22};
            previewGrid.RowSpacing      = 4;
            previewGrid.Padding         = [6 6 6 6];
            previewGrid.BackgroundColor = [0.96 0.96 0.98];

            previewAxes = uiaxes(previewGrid, 'XTick', [], 'YTick', [], ...
                'Box', 'on', 'Color', [0.93 0.93 0.95]);
            previewAxes.Layout.Row = 1;
            axtoolbar(previewAxes, {'zoomin', 'zoomout', 'pan', 'restoreview'});
            axis(previewAxes, 'image');
            title(previewAxes, 'No image selected', 'FontSize', 8, 'Color', [0.55 0.55 0.55]);

            fileNameLabel = uilabel(previewGrid, 'Text', '', 'FontSize', 8, ...
                'FontColor', [0.45 0.45 0.5], 'HorizontalAlignment', 'center', 'WordWrap', 'on');
            fileNameLabel.Layout.Row = 2;

            notesGrid = uigridlayout(outerGrid, [1 2]);
            notesGrid.Layout.Row    = 2;
            notesGrid.ColumnWidth   = {160, '1x'};
            notesGrid.ColumnSpacing = 15;
            notesGrid.Padding       = [0 0 0 0];
            notesGrid.BackgroundColor = [1 1 1];

            notesLabel = uilabel(notesGrid, 'Text', 'Geological Notes:', ...
                'FontSize', 13, 'FontWeight', 'bold', 'FontColor', [0.3 0.3 0.3], ...
                'VerticalAlignment', 'top');
            notesLabel.Layout.Column = 1;

            notesArea = uitextarea(notesGrid, ...
                'Placeholder', ['Detailed description: texture, grain size, color, ' ...
                'mineral composition, formation type, structural features...'], ...
                'FontSize', 11, 'BackgroundColor', [0.98 0.98 0.99]);
            notesArea.Layout.Column = 2;

            btnGrid = uigridlayout(outerGrid, [1 3]);
            btnGrid.Layout.Row    = 3;
            btnGrid.ColumnWidth   = {'1x', 200, 10};
            btnGrid.ColumnSpacing = 10;
            btnGrid.Padding       = [0 0 0 0];
            btnGrid.BackgroundColor = [1 1 1];

            statusLabel = uilabel(btnGrid, 'Text', '', 'FontSize', 11, ...
                'FontColor', [0.1 0.55 0.2], 'HorizontalAlignment', 'left');
            statusLabel.Layout.Column = 1;

            addBtn = uibutton(btnGrid, 'push', 'Text', '✓  Add to Database', ...
                'FontSize', 12, 'FontWeight', 'bold', ...
                'BackgroundColor', [0.18 0.64 0.38], 'FontColor', [1 1 1], ...
                'ButtonPushedFcn', @(~,~) addSample());
            addBtn.Layout.Column = 2;

            function browseImage()
                [file, path] = uigetfile(fmImageFileFilter());
                if isequal(file, 0), return; end
                figure(dbFig);
                fullPath = fullfile(path, file);
                imageField.Value = fullPath;
                [~, rawName, ~] = fileparts(file);
                prettyName = strtrim(regexprep(rawName, '[_\-]+', ' '));
                words = strsplit(prettyName);
                words = cellfun(@(w) [upper(w(1)) lower(w(2:end))], words, 'UniformOutput', false);
                labelField.Value = strjoin(words, ' ');
                try
                    img = fmReadImage(fullPath);
                    imshow(img(:, :, 1:min(3, size(img,3))), 'Parent', previewAxes);
                    axis(previewAxes, 'image');
                    title(previewAxes, '', 'FontSize', 8);
                    fileNameLabel.Text = file;
                catch
                    cla(previewAxes);
                    title(previewAxes, 'Cannot load image', 'FontSize', 8, 'Color', [0.7 0.3 0.3]);
                    fileNameLabel.Text = file;
                end
            end % browseImage

            function addSample()
                if isempty(imageField.Value) || isempty(labelField.Value)
                    uialert(dbFig, 'Please provide both an image and a rock type.', ...
                        'Missing Information');
                    return;
                end
                if isempty(fig.UserData.rockModule)
                    initializeRockModule();
                end

                % ── Duplicate check ───────────────────────────────────────────────────
                dupIdx = fig.UserData.rockModule.findDuplicateByPath(imageField.Value);
                if dupIdx > 0
                    existing = fig.UserData.rockModule.rockDatabase{dupIdx};
                    choice = uiconfirm(dbFig, ...
                        sprintf(['This image is already in the database:\n\n' ...
                        '  Slot:      #%d\n' ...
                        '  Label:     %s\n' ...
                        '  Added:     %s\n' ...
                        '  Path:      %s\n\n' ...
                        'What would you like to do?'], ...
                        dupIdx, existing.label, ...
                        char(existing.timestamp), existing.image_path), ...
                        'Duplicate Image Detected', ...
                        'Options',       {'Replace Existing', 'Keep Both', 'Cancel'}, ...
                        'DefaultOption', 'Replace Existing', ...
                        'CancelOption',  'Cancel', ...
                        'Icon',          'warning');

                    switch choice
                        case 'Replace Existing'
                            try
                                fig.UserData.rockModule.replaceRockSample( ...
                                    dupIdx, imageField.Value, labelField.Value, notesArea.Value);
                                statusLabel.Text      = sprintf( ...
                                    '✓  Slot #%d replaced with "%s".', dupIdx, labelField.Value);
                                statusLabel.FontColor = [0.7 0.45 0.0];
                            catch ME
                                uialert(dbFig, sprintf('Error: %s', ME.message), 'Error', 'Icon', 'error');
                                return;
                            end
                        case 'Keep Both'
                            try
                                fig.UserData.rockModule.addRockSample( ...
                                    imageField.Value, labelField.Value, notesArea.Value);
                                statusLabel.Text      = sprintf( ...
                                    '✓  "%s" added as a new entry (duplicate path kept).', labelField.Value);
                                statusLabel.FontColor = [0.1 0.55 0.2];
                            catch ME
                                uialert(dbFig, sprintf('Error: %s', ME.message), 'Error', 'Icon', 'error');
                                return;
                            end
                        case 'Cancel'
                            return;
                    end
                else
                    % ── No duplicate — normal add ─────────────────────────────────────
                    try
                        fig.UserData.rockModule.addRockSample( ...
                            imageField.Value, labelField.Value, notesArea.Value);
                        statusLabel.Text      = sprintf('✓  "%s" added successfully!', labelField.Value);
                        statusLabel.FontColor = [0.1 0.55 0.2];
                    catch ME
                        uialert(dbFig, sprintf('Error: %s', ME.message), 'Error', 'Icon', 'error');
                        return;
                    end
                end

                % ── Common post-add cleanup ───────────────────────────────────────────
                imageField.Value = '';
                labelField.Value = '';
                notesArea.Value  = '';
                cla(previewAxes);
                title(previewAxes, 'No image selected', 'FontSize', 8, 'Color', [0.55 0.55 0.55]);
                fileNameLabel.Text = '';
                updateRockStatus();
                updateSystemPromptWithDatabases();
                markDirty('sample added/replaced — index not yet built');
                if ~isempty(dbFig.UserData.refreshViewCallback)
                    dbFig.UserData.refreshViewCallback();
                end
            end % addSample

        end % createAddSamplesTab

        % =================================================================
        function createViewDatabaseTab(tab)
            mainGrid = uigridlayout(tab, [1 1]);
            mainGrid.Padding = [25 25 25 25];
            mainGrid.BackgroundColor = [1 1 1];

            grid = uigridlayout(mainGrid, [5 1]);
            grid.RowHeight  = {40, 100, 40, 8, '1x'};
            grid.RowSpacing = 8;
            grid.BackgroundColor = [1 1 1];

            % ── Row 1: Title + loaded-file indicator ─────────────────────────────────
            titleGrid = uigridlayout(grid, [1 2]);
            titleGrid.Layout.Row      = 1;
            titleGrid.ColumnWidth     = {'fit', '1x'};
            titleGrid.ColumnSpacing   = 15;
            titleGrid.Padding         = [0 0 0 0];
            titleGrid.BackgroundColor = [1 1 1];

            titleLbl = uilabel(titleGrid, 'Text', '📊 Database Overview', ...
                'FontSize', 18, 'FontWeight', 'bold', 'FontColor', [0.2 0.3 0.5]);
            titleLbl.Layout.Column = 1;

            dbFileLbl = uilabel(titleGrid, 'Text', '', ...
                'FontSize', 12, 'FontColor', [0.45 0.45 0.5], ...
                'HorizontalAlignment', 'right');
            dbFileLbl.Layout.Column = 2;

            % ── Row 2: Stats panel ────────────────────────────────────────────────────
            statsPanel = uipanel(grid, 'BackgroundColor', [0.95 0.97 1], 'BorderType', 'none');
            statsPanel.Layout.Row = 2;

            statsPanelGrid = uigridlayout(statsPanel, [3 2]);
            statsPanelGrid.Padding         = [14 6 14 6];
            statsPanelGrid.RowHeight       = {'fit', 'fit', 'fit'};
            statsPanelGrid.ColumnWidth     = {'1x', '1x'};
            statsPanelGrid.RowSpacing      = 5;
            statsPanelGrid.BackgroundColor = [0.95 0.97 1];

            statsLabel1 = uilabel(statsPanelGrid, ...
                'Text',        'Database Statistics: Loading...', ...
                'FontSize',    13, 'FontWeight', 'bold', 'FontColor', [0.2 0.4 0.7]);
            statsLabel1.Layout.Row    = 1;
            statsLabel1.Layout.Column = [1 2];

            statsLabel2 = uilabel(statsPanelGrid, 'Text', '', ...
                'FontSize', 11, 'FontColor', [0.1 0.5 0.2]);
            statsLabel2.Layout.Row    = 2;
            statsLabel2.Layout.Column = 1;

            statsLabel3 = uilabel(statsPanelGrid, 'Text', '', ...
                'FontSize', 11, 'FontColor', [0.45 0.2 0.7]);
            statsLabel3.Layout.Row    = 2;
            statsLabel3.Layout.Column = 2;

            statsLabel4 = uilabel(statsPanelGrid, 'Text', '', ...
                'FontSize', 10, 'FontColor', [0.5 0.4 0.1]);
            statsLabel4.Layout.Row    = 3;
            statsLabel4.Layout.Column = [1 2];

            % ── Row 3: Buttons ────────────────────────────────────────────────────────
            btnGrid = uigridlayout(grid, [1 3]);
            btnGrid.Layout.Row      = 3;
            btnGrid.ColumnWidth     = {220, 195, '1x'};
            btnGrid.ColumnSpacing   = 10;
            btnGrid.Padding         = [0 0 0 0];
            btnGrid.BackgroundColor = [1 1 1];

            uibutton(btnGrid, 'push', 'Text', '🔄  Refresh Database View', ...
                'FontSize', 12, 'FontWeight', 'bold', ...
                'BackgroundColor', [0.3 0.7 0.5], 'FontColor', [1 1 1], ...
                'ButtonPushedFcn', @(~,~) refreshDatabaseView());

            uibutton(btnGrid, 'push', 'Text', '📥  Export to Excel', ...
                'FontSize', 12, 'FontWeight', 'bold', ...
                'BackgroundColor', [0.1 0.48 0.22], 'FontColor', [1 1 1], ...
                'Tooltip', 'Export all sample metadata and processing status to an .xlsx file', ...
                'ButtonPushedFcn', @(~,~) exportToExcel());

            % ── Row 5: Table ──────────────────────────────────────────────────────────
            dbTable = uitable(grid, ...
                'ColumnName',  {'#', 'Rock Type', 'Source', 'Description', 'CNN Model(s)', 'Txt Emb', 'Image File', 'Timestamp'}, ...
                'ColumnWidth', {32, 115, 60, 185, 140, 55, 140, 125}, ...
                'FontSize',    10, ...
                'RowStriping', 'on', ...
                'BackgroundColor', [1 1 1; 0.97 0.97 1]);
            dbTable.Layout.Row = 5;

            refreshDatabaseView();
            dbFig.UserData.refreshViewCallback = @refreshDatabaseView;

            % ── Refresh ───────────────────────────────────────────────────────────────
            function refreshDatabaseView()
                % Show which database file is currently loaded (users keep
                % several .mat databases — the table alone doesn't tell them apart).
                if isfield(fig.UserData, 'loadedDatabaseName') && ...
                        ~isempty(fig.UserData.loadedDatabaseName)
                    dbFileLbl.Text = ['📁 File:  ' fig.UserData.loadedDatabaseName '.mat'];
                    if isfield(fig.UserData, 'loadedDatabasePath') && ...
                            ~isempty(fig.UserData.loadedDatabasePath)
                        dbFileLbl.Tooltip = fig.UserData.loadedDatabasePath;
                    else
                        dbFileLbl.Tooltip = '';
                    end
                else
                    dbFileLbl.Text    = '📁 No database file loaded (in-memory only)';
                    dbFileLbl.Tooltip = 'Load a .mat database in the Manage tab, or save the current one to give it a file.';
                end

                if isempty(fig.UserData.rockModule) || ...
                        isempty(fig.UserData.rockModule.rockDatabase)
                    statsLabel1.Text = '📊 Database Statistics: Empty — No samples yet';
                    statsLabel2.Text = '';
                    statsLabel3.Text = '';
                    statsLabel4.Text = '';
                    dbTable.Data     = {};
                    return;
                end

                db     = fig.UserData.rockModule.rockDatabase;
                nTotal = length(db);
                stats  = fig.UserData.rockModule.getDatabaseStats();

                nCNN  = sum(cellfun(@(s) isfield(s,'cnn_features')    && ~isempty(s.cnn_features),    db));
                nDesc = sum(cellfun(@(s) sampleDescriptionHas(s), db));
                nText = sum(cellfun(@(s) isfield(s,'text_embedding')  && ~isempty(s.text_embedding),  db));

                statsLabel1.Text = sprintf( ...
                    '📈 Total: %d samples   |   🪨 %d rock types   |   Index: %s', ...
                    nTotal, length(stats.rockTypes), ...
                    ternary(stats.isInitialized, '✅ Built', '⚠️  Not built'));

                statsLabel2.Text = sprintf('🔷 CNN Features: %d / %d  (%.0f%%)', ...
                    nCNN,  nTotal, 100 * nCNN  / max(nTotal, 1));

                statsLabel3.Text = sprintf('🔶 Descriptions: %d / %d  (%.0f%%)   (Manual = your notes · Batch = AI)', ...
                    nDesc, nTotal, 100 * nDesc / max(nTotal, 1));

                statsLabel4.Text = sprintf( ...
                    '🔹 Text Embeddings: %d / %d  (%.0f%%)     ⚠️  Unprocessed (no CNN): %d', ...
                    nText, nTotal, 100 * nText / max(nTotal, 1), nTotal - nCNN);

                % ── Build table rows ─────────────────────────────────────────────────
                tableData = cell(nTotal, 8);
                for i = 1:nTotal
                    s = db{i};
                    hasText = isfield(s,'text_embedding')  && ~isempty(s.text_embedding);

                    if isfield(s,'source') && strcmp(s.source,'manual')
                        srcStr = 'Manual';
                    else
                        srcStr = 'Batch';
                    end

                    descTxt = sampleDescription(s);
                    cnnStr  = sampleCNNModels(s);

                    [~, fname, fext] = fileparts(s.image_path);

                    tableData{i,1} = i;
                    tableData{i,2} = s.label;
                    tableData{i,3} = srcStr;
                    tableData{i,4} = descTxt;
                    tableData{i,5} = cnnStr;
                    tableData{i,6} = ternary(hasText, '✓', '✗');
                    tableData{i,7} = [fname fext];
                    tableData{i,8} = char(s.timestamp);
                end
                dbTable.Data = tableData;
            end % refreshDatabaseView

            % ── Export to Excel ───────────────────────────────────────────────────────
            function exportToExcel()
                if isempty(fig.UserData.rockModule) || ...
                        isempty(fig.UserData.rockModule.rockDatabase)
                    uialert(dbFig, 'No database to export.', 'Warning', 'Icon', 'warning');
                    return;
                end

                timestamp   = datestr(now, 'yyyymmdd_HHMMSS');
                defaultName = sprintf('rock_database_export_%s.xlsx', timestamp);
                [file, path] = uiputfile('*.xlsx', 'Export Database to Excel', defaultName);
                if isequal(file, 0), return; end
                figure(dbFig);

                try
                    progressDlg = uiprogressdlg(dbFig, ...
                        'Title', 'Exporting to Excel', ...
                        'Message', 'Writing data...', ...
                        'Indeterminate', 'on');
                    drawnow;

                    db     = fig.UserData.rockModule.rockDatabase;
                    nTotal = length(db);
                    stats  = fig.UserData.rockModule.getDatabaseStats();

                    nCNN  = sum(cellfun(@(s) isfield(s,'cnn_features')    && ~isempty(s.cnn_features),    db));
                    nLLM  = sum(cellfun(@(s) sampleDescriptionHas(s), db));
                    nText = sum(cellfun(@(s) isfield(s,'text_embedding')  && ~isempty(s.text_embedding),  db));

                    fullFilePath = fullfile(path, file);

                    % ── Sheet 1: Samples ─────────────────────────────────────────────
                    headers   = {'#', 'Rock Type', 'Source', 'CNN Model(s)', ...
                        'Text Embedding', 'Description', 'Image Path', 'Timestamp'};
                    sheetData = cell(nTotal, numel(headers));

                    for i = 1:nTotal
                        s = db{i};
                        hasText = isfield(s,'text_embedding')  && ~isempty(s.text_embedding);

                        if isfield(s,'source') && strcmp(s.source,'manual')
                            srcStr = 'Manual';
                        else
                            srcStr = 'Batch';
                        end

                        descTxt = sampleDescription(s);
                        cnnStr  = sampleCNNModels(s);

                        sheetData{i,1} = i;
                        sheetData{i,2} = s.label;
                        sheetData{i,3} = srcStr;
                        sheetData{i,4} = cnnStr;
                        sheetData{i,5} = ternary(hasText, 'Yes', 'No');
                        sheetData{i,6} = descTxt;
                        sheetData{i,7} = s.image_path;
                        sheetData{i,8} = char(s.timestamp);
                    end

                    writecell([headers; sheetData], fullFilePath, 'Sheet', 'Samples');

                    % ── Sheet 2: Summary ─────────────────────────────────────────────
                    summaryData = { ...
                        'Export Date',           datestr(now);              ...
                        'Total Samples',         nTotal;                    ...
                        'Unique Rock Types',     length(stats.rockTypes);   ...
                        'CNN Processed',         nCNN;                      ...
                        'Descriptions',          nLLM;                      ...
                        'Text Embeddings',       nText;                     ...
                        'Unprocessed (no CNN)',  nTotal - nCNN;             ...
                        'Index Built',           ternary(stats.isInitialized, 'Yes', 'No'); ...
                        'CNN Model',             fig.UserData.rockModule.modelName; ...
                        '',                      '';                        ...
                        'Rock Type',             'Sample Count'             };

                    for i = 1:length(stats.rockTypes)
                        t = stats.rockTypes{i};
                        c = stats.countsPerType(t);
                        nRow = size(summaryData, 1) + 1;
                        summaryData{nRow, 1} = t;
                        summaryData{nRow, 2} = c;
                    end

                    writecell(summaryData, fullFilePath, 'Sheet', 'Summary');

                    if isvalid(progressDlg), close(progressDlg); end

                    fileInfo   = dir(fullFilePath);
                    fileSizekB = fileInfo.bytes / 1024;

                    uialert(dbFig, sprintf( ...
                        ['Export complete!\n\n' ...
                        'File:    %s\n' ...
                        'Size:    %.1f kB\n\n' ...
                        'Sheets:\n' ...
                        '  • Samples  — %d rows with processing status\n' ...
                        '  • Summary  — stats + per-type counts\n\n' ...
                        'Tip: Filter column C (CNN) or D (LLM) in Excel\n' ...
                        'to quickly identify unprocessed samples.'], ...
                        file, fileSizekB, nTotal), ...
                        'Export Complete', 'Icon', 'success');

                catch ME
                    if exist('progressDlg','var') && isvalid(progressDlg)
                        close(progressDlg);
                    end
                    uialert(dbFig, sprintf('Export failed:\n%s', ME.message), ...
                        'Export Error', 'Icon', 'error');
                end
            end % exportToExcel

        end % createViewDatabaseTab
        % =================================================================
        function createInitTab(tab)
            mainGrid = uigridlayout(tab, [1 1]);
            mainGrid.Padding = [25 25 25 25];
            mainGrid.BackgroundColor = [1 1 1];

            % 13 rows: title|gap|init|gap|batch|gap|load|gap|save|gap|index|spacer|rebuild
            grid = uigridlayout(mainGrid, [13 1]);
            grid.RowHeight  = {40, 15, 55, 15, 55, 15, 55, 15, 55, 15, 55, '1x', 60};
            grid.RowSpacing = 6;
            grid.BackgroundColor = [1 1 1];

            uilabel(grid, 'Text', '⚙️ Database Management', ...
                'FontSize', 18, 'FontWeight', 'bold', ...
                'HorizontalAlignment', 'center', 'FontColor', [0.2 0.3 0.5]);

            % Row 3 – Initialize
            initBtn = uibutton(grid, 'push', 'Text', '🆕 Initialize New Database', ...
                'FontSize', 13, 'FontWeight', 'bold', ...
                'BackgroundColor', [0.2 0.5 0.8], 'FontColor', [1 1 1], ...
                'ButtonPushedFcn', @(~,~) initializeRockModule());
            initBtn.Layout.Row = 3;

            % Row 5 – Batch Import — research-only (Settings → Research).
            batchBtn = uibutton(grid, 'push', 'Text', '🗂️  Batch Import from Folder', ...
                'FontSize', 12, 'FontWeight', 'bold', ...
                'BackgroundColor', [0.12 0.62 0.35], 'FontColor', [1 1 1], ...
                'Tooltip', sprintf(['Root / A (Main Class) / B (Rock Type) / C (Subclass) / images\n' ...
                '  Title = B  |  Description = A + C']), ...
                'ButtonPushedFcn', @(~,~) batchImportFromFolder());
            batchBtn.Layout.Row = 5;
            if ~researchShowBatch()
                % Hide it from normal users and collapse its row (+ the spacer
                % above) so the surrounding buttons close up with no gap.
                batchBtn.Visible = 'off';
                rh = grid.RowHeight;  rh{4} = 0;  rh{5} = 0;  grid.RowHeight = rh;
            end

            % Row 7 – Load
            loadBtn = uibutton(grid, 'push', 'Text', '📂 Load Database from File', ...
                'FontSize', 13, 'FontWeight', 'bold', ...
                'BackgroundColor', [0.45 0.55 0.75], 'FontColor', [1 1 1], ...
                'ButtonPushedFcn', @(~,~) loadDatabaseFile());
            loadBtn.Layout.Row = 7;

            % Row 9 – Build index
            indexBtn = uibutton(grid, 'push', 'Text', '🔍 Build/Rebuild Search Index', ...
                'FontSize', 13, 'FontWeight', 'bold', ...
                'BackgroundColor', [0.8 0.4 0.2], 'FontColor', [1 1 1], ...
                'ButtonPushedFcn', @(~,~) buildSearchIndex());
            indexBtn.Layout.Row = 9;

            % Row 11 – Save
            saveBtn = uibutton(grid, 'push', 'Text', '💾 Save Database to File', ...
                'FontSize', 13, 'FontWeight', 'bold', ...
                'BackgroundColor', [0.5 0.6 0.7], 'FontColor', [1 1 1], ...
                'ButtonPushedFcn', @(~,~) saveDatabaseFile());
            saveBtn.Layout.Row = 11;

            % Row 13 – Rebuild text embeddings
            rebuildTextBtn = uibutton(grid, 'push', 'Text', '📝 Rebuild Text Embeddings', ...
                'FontSize', 13, 'FontWeight', 'bold', ...
                'BackgroundColor', [0.6 0.4 0.8], 'FontColor', [1 1 1], ...
                'ButtonPushedFcn', @(~,~) rebuildTextEmbeddings());
            rebuildTextBtn.Layout.Row = 13;

            function rebuildTextEmbeddings()
                if isempty(fig.UserData.rockModule) || ...
                        isempty(fig.UserData.rockModule.rockDatabase)
                    uialert(dbFig, 'Database is empty. Add samples first.', ...
                        'Warning', 'Icon', 'warning');
                    return;
                end
                rbDlg = uiprogressdlg(dbFig, ...
                    'Title',       'Rebuild Text Embeddings', ...
                    'Message',     'Preparing…', ...
                    'Value',       0, ...
                    'Cancelable',  'off');
                drawnow;
                try
                    fig.UserData.rockModule.rebuildTextEmbeddings( ...
                        @(frac, msg) rbProgress(rbDlg, frac, msg));
                    updateRockStatus();
                    markDirty('text embeddings rebuilt — not yet saved');
                    if ~isempty(dbFig.UserData.refreshViewCallback)
                        dbFig.UserData.refreshViewCallback();
                    end
                    if isvalid(rbDlg), close(rbDlg); end
                    uialert(dbFig, 'Text embeddings rebuilt successfully!\n\n💾 Remember to save the database.', ...
                        'Success', 'Icon', 'success');
                catch ME
                    if isvalid(rbDlg), close(rbDlg); end
                    uialert(dbFig, sprintf('Error: %s', ME.message), 'Error', 'Icon', 'error');
                end
            end

            function rbProgress(dlg, frac, msg)
                if ~isempty(dlg) && isvalid(dlg)
                    dlg.Value = max(0, min(1, frac));
                    if nargin > 2 && ~isempty(msg), dlg.Message = msg; end
                    drawnow limitrate;
                end
            end

            function loadDatabaseFile()
                [file, path] = uigetfile('*.mat', 'Select Rock Database File');
                if ~isequal(file, 0)
                    figure(dbFig);
                    loadDlg = [];
                    try
                        if isempty(fig.UserData.rockModule)
                            initializeRockModule();
                        end
                        if isempty(fig.UserData.rockModule)
                            return;   % init aborted (e.g. no embedding model)
                        end

                        % Progress dialog — created BEFORE the (blocking) file read
                        % and rendered now, so the user sees the system is working
                        % and the window blocks stray clicks. Starts indeterminate
                        % for the read, then switches to a determinate bar for the
                        % index rebuild (driven by loadDatabase's callback).
                        loadDlg = uiprogressdlg(dbFig, ...
                            'Title',         'Loading Database', ...
                            'Message',       sprintf('Reading "%s" …  (large files can take a while)', file), ...
                            'Indeterminate', 'on', ...
                            'Cancelable',    'off');
                        drawnow; pause(0.05);

                        fig.UserData.rockModule.loadDatabase(fullfile(path, file), ...
                            @(frac, msg) dbLoadProgress(loadDlg, frac, msg));

                        % Keep the current weight in effect for the freshly-loaded module
                        if isfield(fig.UserData, 'colorWeightSpinner') && isvalid(fig.UserData.colorWeightSpinner)
                            fig.UserData.rockModule.colorWeight = fig.UserData.colorWeightSpinner.Value;
                            try
                                dbLoadProgress(loadDlg, 1.0, 'Applying color weight …');
                                fig.UserData.rockModule.rebuildBlendedCache(false);
                            catch
                            end
                        end
                        % Remember the loaded database name so the evaluation
                        % tab can label its result folders by the dataset in use.
                        [~, loadedDbBase] = fileparts(file);
                        fig.UserData.loadedDatabaseName = loadedDbBase;
                        fig.UserData.loadedDatabasePath = fullfile(path, file);

                        updateRockStatus();
                        updateSystemPromptWithDatabases();
                        markClean();   % ← freshly loaded file has nothing unsaved yet
                        if ~isempty(dbFig.UserData.refreshViewCallback)
                            dbFig.UserData.refreshViewCallback();
                        end
                        if ~isempty(loadDlg) && isvalid(loadDlg), close(loadDlg); end

                        % Proactively warn if the loaded database's text embeddings
                        % don't match the current embedding model (otherwise semantic
                        % retrieval silently fails). Reset the once-warn signature so
                        % the run-time gate re-checks for this freshly-loaded DB.
                        fig.UserData.embedDimWarnSig = '';
                        ci_ = [];
                        try, ci_ = fig.UserData.rockModule.checkEmbeddingConsistency(); catch, end
                        if ~isempty(ci_) && ci_.checked && (~ci_.dimMatch || ~ci_.spaceMatch)
                            if ~ci_.dimMatch
                                why_ = sprintf(['its text embeddings are %d-dim while the current ' ...
                                    'embedding model produces %d-dim vectors'], ci_.storedDim, ci_.queryDim);
                            else
                                why_ = sprintf(['its text embeddings were built with a DIFFERENT ' ...
                                    'embedding model than the one now selected (re-embedding a stored ' ...
                                    'description reproduces only %.2f similarity, should be ~1.00)'], ...
                                    ci_.selfCosine);
                            end
                            uialert(dbFig, sprintf([ ...
                                'Database loaded — but %s.\n\n' ...
                                'Semantic / Dual-Stream / Pure-LLM retrieval will return GARBAGE ' ...
                                '(the same few samples for every query) until you:\n' ...
                                '   •  Rebuild Text Embeddings (Manage tab) with the current model, OR\n' ...
                                '   •  switch the Embedding Model (Settings → Connection) to the exact ' ...
                                'model used to build this database.'], why_), ...
                                'Loaded — Embedding Model Mismatch', 'Icon', 'warning');
                        else
                            uialert(dbFig, 'Database loaded successfully!', ...
                                'Success', 'Icon', 'success');
                        end
                    catch ME
                        if ~isempty(loadDlg) && isvalid(loadDlg), close(loadDlg); end
                        uialert(dbFig, sprintf('Error: %s', ME.message), ...
                            'Load Error', 'Icon', 'error');
                    end
                end
                figure(fig);
                figure(dbFig);
            end

            function dbLoadProgress(dlg, frac, msg)
                % Drives the database-load progress dialog. Switches it from the
                % initial indeterminate "reading" state to a determinate bar.
                if isempty(dlg) || ~isvalid(dlg), return; end
                dlg.Indeterminate = 'off';
                dlg.Value         = max(0, min(1, frac));
                if nargin > 2 && ~isempty(msg), dlg.Message = msg; end
                drawnow;
            end

            function buildSearchIndex()
                if isempty(fig.UserData.rockModule) || ...
                        isempty(fig.UserData.rockModule.rockDatabase)
                    uialert(dbFig, 'Database is empty. Import samples first.', ...
                        'Warning', 'Icon', 'warning');
                    return;
                end

                totalSamples = length(fig.UserData.rockModule.rockDatabase);

                % Detect legacy samples (fused embedding but no separated channels)
                % and count samples with any CNN data so we can detect a first-time build.
                hasLegacy      = false;
                nWithEmbedding = 0;
                nWithCNNOnly   = 0;
                nManual        = 0;   % added via Add Samples (notes = description)
                nBatch         = 0;   % imported from folder (LLM = description)
                nPendingText   = 0;   % has a description but no text embedding yet
                for li = 1:totalSamples
                    s = fig.UserData.rockModule.rockDatabase{li};
                    hasLegacyEmb = isfield(s,'embedding') && ~isempty(s.embedding);
                    hasNewCNN    = isfield(s,'cnn_only') && isstruct(s.cnn_only) && ...
                        ~isempty(fieldnames(s.cnn_only));
                    hasNewColor  = isfield(s,'color_only') && ~isempty(s.color_only);
                    if hasLegacyEmb && (~hasNewCNN || ~hasNewColor)
                        hasLegacy = true;
                    end
                    if hasLegacyEmb, nWithEmbedding = nWithEmbedding + 1; end
                    if hasNewCNN,    nWithCNNOnly   = nWithCNNOnly   + 1; end
                    if isfield(s,'source') && strcmp(s.source,'manual')
                        nManual = nManual + 1;
                    else
                        nBatch = nBatch + 1;
                    end
                    hasTextEmb = isfield(s,'text_embedding') && ~isempty(s.text_embedding);
                    if sampleDescriptionHas(s) && ~hasTextEmb
                        nPendingText = nPendingText + 1;
                    end
                end

                % An embedding model must be configured to build text embeddings.
                embedAvailable = ~isempty(fig.UserData.rockModule) && ...
                    ~isempty(fig.UserData.rockModule.embedFunction);

                % ── First-time-build detection ────────────────────────────────────────
                isFirstTimeBuild = (nWithEmbedding == 0 && nWithCNNOnly == 0);

                if isFirstTimeBuild
                    % Build a human-readable description of the pipeline + model(s)
                    % so the user knows exactly how the database will be processed.
                    if fig.UserData.multiCNNMode && ~isempty(fig.UserData.activeModels)
                        pipelineDesc = sprintf('Multi-CNN  (RRF fusion)\n   Models:    %s', ...
                            strjoin(fig.UserData.activeModels, '  +  '));
                        pipelineLog  = sprintf('Multi-CNN [%s]', ...
                            strjoin(fig.UserData.activeModels, '+'));
                    else
                        pipelineDesc = sprintf('Single CNN\n   Model:     %s', ...
                            fig.UserData.rockModule.modelName);
                        pipelineLog  = sprintf('Single-CNN [%s]', ...
                            fig.UserData.rockModule.modelName);
                    end

                    if nBatch == 0
                        % All samples are manually added — their typed Geological
                        % Notes are the descriptions, so the vision LLM is never
                        % called. No CNN+LLM vs CNN-only choice is needed.
                        msgText = sprintf([ ...
                            '🆕  First-time database build\n\n' ...
                            '%d manually-added sample(s) will be processed with:\n\n' ...
                            '   Pipeline:  %s\n\n' ...
                            'For each sample the CNN features + color histogram are extracted,\n' ...
                            'and your typed Geological Notes are used as the description\n' ...
                            '(embedded for semantic retrieval). No vision-LLM calls are made.\n\n' ...
                            'Proceed?'], totalSamples, pipelineDesc);

                        choice = uiconfirm(dbFig, msgText, 'First-Time Build', ...
                            'Options', {'Build', 'Cancel'}, ...
                            'DefaultOption', 1, 'CancelOption', 2, 'Icon', 'info');
                        figure(dbFig);
                        if ~strcmp(choice, 'Build')
                            updateHistory('system', '🚫 First-time build cancelled by user.');
                            return;
                        end
                        opts = struct('cancelled', false, ...
                            'cnn', false, 'color', false, 'llm', false, 'text', false, ...
                            'generateLLM', false);
                        modeLog = 'manual notes as descriptions (no LLM)';
                    else
                        % Mixed or all-batch: the LLM choice below applies to the
                        % folder-imported (batch) samples only; manual samples always
                        % use their typed notes regardless.
                        manualNote = '';
                        if nManual > 0
                            manualNote = sprintf([ ...
                                '%d manually-added sample(s) will use your typed Geological Notes\n' ...
                                'as their description (no LLM). The choice below applies to the\n' ...
                                '%d folder-imported sample(s).\n\n'], nManual, nBatch);
                        end

                        msgText = sprintf([ ...
                            '🆕  First-time database build\n\n' ...
                            '%d sample(s) have no embeddings yet. They will be processed with:\n\n' ...
                            '   Pipeline:  %s\n   Vision:    %s   (used only if LLM is enabled)\n\n' ...
                            '%s' ...
                            'Choose what to extract for folder-imported samples:\n\n' ...
                            '   • CNN + LLM  (recommended)\n' ...
                            '       Extracts CNN features, color histograms AND generates an\n' ...
                            '       LLM visual description for every batch sample. Enables both\n' ...
                            '       visual and semantic (dual-stream) classification.\n' ...
                            '       Slower — one LLM call per batch sample.\n\n' ...
                            '   • CNN only\n' ...
                            '       Extracts CNN features and color histograms only — no LLM calls.\n' ...
                            '       Much faster, but semantic / dual-stream classification will\n' ...
                            '       be unavailable for batch samples until descriptions are added.'], ...
                            totalSamples, pipelineDesc, fig.UserData.model, manualNote);

                        choice = uiconfirm(dbFig, msgText, 'First-Time Build', ...
                            'Options',       {'CNN + LLM (Recommended)', 'CNN only (Faster)', 'Cancel'}, ...
                            'DefaultOption', 1, ...
                            'CancelOption',  3, ...
                            'Icon',          'info');
                        figure(dbFig);

                        switch choice
                            case 'CNN + LLM (Recommended)'
                                opts = struct('cancelled', false, ...
                                    'cnn', false, 'color', false, 'llm', false, 'text', false, ...
                                    'generateLLM', true);
                                modeLog = 'CNN + LLM descriptions';
                            case 'CNN only (Faster)'
                                opts = struct('cancelled', false, ...
                                    'cnn', false, 'color', false, 'llm', false, 'text', false, ...
                                    'generateLLM', false);
                                modeLog = 'CNN only (no LLM)';
                            otherwise
                                updateHistory('system', '🚫 First-time build cancelled by user.');
                                return;
                        end
                    end

                    updateHistory('system', sprintf( ...
                        '🆕 First-time build  [%s]  ·  %s  ·  %d sample(s)', ...
                        pipelineLog, modeLog, totalSamples));
                else
                    % Existing data present — show the standard re-extract dialog
                    opts = askRebuildOptions(dbFig, totalSamples, hasLegacy, nManual, nBatch);
                    if opts.cancelled, return; end
                    figure(dbFig);
                end

                forceFlags = struct('cnn', opts.cnn, 'color', opts.color, ...
                    'llm', opts.llm, 'text', opts.text);
                generateLLM = opts.generateLLM;

                % Warn (non-blocking) if descriptions exist but no embedding model is
                % set — the Text Embedding column will stay ✗ until one is configured.
                if nPendingText > 0 && ~embedAvailable
                    uialert(dbFig, sprintf([ ...
                        '%d sample(s) have a description but no Embedding Model is configured, ' ...
                        'so their Text Embedding (semantic search) cannot be built.\n\n' ...
                        'Set an Embedding Model in Settings → Connection, then run ' ...
                        'Build/Rebuild Search Index again.\n\n' ...
                        'CNN (visual) search still works without it.'], nPendingText), ...
                        'No Embedding Model', 'Icon', 'warning');
                end

                % If nothing is ticked AND every sample already has separated channels,
                % skip image processing entirely and just rebuild the kd-trees.
                anyExtraction = forceFlags.cnn || forceFlags.color || forceFlags.llm || ...
                    forceFlags.text || generateLLM;

                % …but NOT if some samples still need a text embedding built from an
                % existing description (e.g. manual samples whose typed notes have not
                % been embedded yet). Those require the per-sample loop below.
                needTextWork = embedAvailable && (nPendingText > 0);

                if ~anyExtraction && ~needTextWork && ~hasLegacy && ~isFirstTimeBuild
                    try
                        [nU, ~, ~] = fig.UserData.rockModule.rebuildBlendedCache(true);
                        fig.UserData.rockModule.buildSearchIndex();
                        if fig.UserData.multiCNNMode && ~isempty(fig.UserData.activeModels)
                            try
                                fig.UserData.rockModule.buildMultiCNNIndex( ...
                                    fig.UserData.activeModels);
                            catch
                            end
                        end
                        updateRockStatus();
                        if ~isempty(dbFig.UserData.refreshViewCallback)
                            dbFig.UserData.refreshViewCallback();
                        end
                        markDirty(sprintf('kd-trees rebuilt (%d samples, weight=%.2f)', ...
                            nU, fig.UserData.rockModule.colorWeight));
                        uialert(dbFig, sprintf( ...
                            ['Fast rebuild done.\n\n%d sample(s) re-blended at color weight %.2f.\n\n' ...
                            '💾 Save the database to persist the refreshed cache.'], ...
                            nU, fig.UserData.rockModule.colorWeight), ...
                            'Indices Rebuilt', 'Icon', 'success');
                    catch ME
                        uialert(dbFig, sprintf('Fast rebuild failed:\n%s', ME.message), ...
                            'Error', 'Icon', 'error');
                    end
                    return;
                end

                % ── Slow path: full per-sample processing with progress UI ────────────
                progFig = uifigure('Name','Building Search Index', ...
                    'Position',[400 250 440 540],'Resize','off');
                movegui(progFig,'center');
                progFig.Color = [0.97 0.97 0.98];

                gl = uigridlayout(progFig,[7 1]);
                gl.RowHeight       = {30,26,'1x',26,22,22,44};
                gl.RowSpacing      = 6;
                gl.Padding         = [14 14 14 14];
                gl.BackgroundColor = [0.97 0.97 0.98];

                uilabel(gl,'Text','🔍  Building Search Index', ...
                    'FontSize',13,'FontWeight','bold', ...
                    'HorizontalAlignment','center','FontColor',[0.2 0.3 0.5]);

                sampleNameLbl = uilabel(gl,'Text','Preparing...', ...
                    'FontSize',10,'FontWeight','bold', ...
                    'HorizontalAlignment','center','FontColor',[0.25 0.25 0.25], ...
                    'WordWrap','on');

                previewAx = uiaxes(gl,'XTick',[],'YTick',[],'Box','on', ...
                    'Color',[0.91 0.91 0.93]);
                axtoolbar(previewAx,{});
                axis(previewAx,'image');
                title(previewAx,'Waiting for first image...', ...
                    'FontSize',9,'Color',[0.55 0.55 0.55]);

                stepLbl  = uilabel(gl,'Text','','FontSize',10, ...
                    'HorizontalAlignment','center','FontColor',[0.1 0.5 0.2], ...
                    'WordWrap','on');
                fracLbl  = uilabel(gl,'Text','0 / 0','FontSize',10, ...
                    'HorizontalAlignment','center','FontColor',[0.5 0.5 0.5]);
                skipLbl  = uilabel(gl,'Text','','FontSize',9, ...
                    'HorizontalAlignment','center','FontColor',[0.6 0.5 0.1]);

                cancelRequested = false;
                cancelBtn = uibutton(gl,'push','Text','Cancel', ...
                    'BackgroundColor',[0.85 0.3 0.3],'FontColor',[1 1 1], ...
                    'FontSize',12,'FontWeight','bold');
                cancelBtn.ButtonPushedFcn = @(~,~) requestCancel();
                function requestCancel()
                    cancelRequested = true;
                    cancelBtn.Text  = 'Cancelling…';
                    cancelBtn.Enable= 'off';
                    cancelBtn.BackgroundColor = [0.6 0.6 0.6];
                end
                drawnow;

                % Decide the model list to process (seed + multi-CNN extras)
                if fig.UserData.multiCNNMode && ~isempty(fig.UserData.activeModels)
                    allActiveLower = cellfun(@(m) lower(strtrim(m)), ...
                        fig.UserData.activeModels, 'UniformOutput', false);
                    seedModel    = lower(fig.UserData.rockModule.modelName);
                    extraModels  = allActiveLower(~strcmp(allActiveLower, seedModel));
                else
                    allActiveLower = {lower(fig.UserData.rockModule.modelName)};
                    extraModels    = {};
                end
                nExtra = numel(extraModels);

                processed = 0; touched = 0; skipped = 0; failed = 0;

                for i = 1:totalSamples
                    if ~isvalid(progFig) || cancelRequested
                        if isvalid(progFig), close(progFig); end
                        uialert(dbFig, sprintf( ...
                            'Build cancelled. Touched %d / %d.', touched, totalSamples), ...
                            'Cancelled', 'Icon', 'warning');
                        return;
                    end

                    sample = fig.UserData.rockModule.rockDatabase{i};
                    sampleNameLbl.Text = sprintf('[%d / %d]  %s', i, totalSamples, sample.label);
                    fracLbl.Text       = sprintf('%d of %d  •  touched: %d  •  failed: %d', ...
                        i, totalSamples, touched, failed);

                    % Preview image
                    try
                        pimg = fmReadImage(sample.image_path);
                        if     size(pimg,3) == 4, pimg = fig.UserData.rockModule.flattenAlpha(pimg);
                        elseif size(pimg,3) == 1, pimg = repmat(pimg,[1 1 3]);
                        end
                        pimg = fig.UserData.rockModule.ensureUint8(pimg);
                        imshow(pimg,'Parent',previewAx); axis(previewAx,'image');
                        title(previewAx, strrep(sample.label,'_',' '), ...
                            'FontSize',9,'Interpreter','none','Color',[0.2 0.3 0.5]);
                    catch
                        cla(previewAx);
                        title(previewAx,'Preview unavailable','FontSize',9,'Color',[0.7 0.3 0.3]);
                    end
                    drawnow;

                    % Check if anything is needed for this sample at all
                    needAny = forceFlags.cnn || forceFlags.color || forceFlags.llm || ...
                        forceFlags.text;
                    hasSeedCNN = isfield(sample,'cnn_only') && isstruct(sample.cnn_only) && ...
                        isfield(sample.cnn_only, allActiveLower{1}) && ...
                        ~isempty(sample.cnn_only.(allActiveLower{1}));
                    hasColor   = isfield(sample,'color_only') && ~isempty(sample.color_only);
                    hasLLMd    = isfield(sample,'llm_description') && ...
                        ~isempty(strtrim(sample.llm_description));
                    hasText    = isfield(sample,'text_embedding') && ~isempty(sample.text_embedding);
                    isManual   = isfield(sample,'source') && strcmp(sample.source,'manual');
                    hasNotes   = isfield(sample,'notes') && ~isempty(strtrim(char(sample.notes)));
                    hasAllExtra = true;
                    for ei = 1:nExtra
                        if ~(isfield(sample,'cnn_only') && isstruct(sample.cnn_only) && ...
                                isfield(sample.cnn_only, extraModels{ei}) && ...
                                ~isempty(sample.cnn_only.(extraModels{ei})))
                            hasAllExtra = false; break;
                        end
                    end

                    % Is the sample's DESCRIPTION already complete?
                    %  • Manual : description = the user's notes → "done" once those
                    %             notes have been embedded (or there are no notes).
                    %             The vision LLM is never used for manual samples.
                    %  • Batch  : depends on whether LLM descriptions were requested.
                    if isManual
                        descDone = ~hasNotes || hasText;
                    else
                        descDone = (~generateLLM || hasLLMd);
                    end

                    if ~needAny && hasSeedCNN && hasColor && hasAllExtra && descDone
                        skipped = skipped + 1;
                        skipLbl.Text = sprintf('(%d already complete — skipped)', skipped);
                        continue;
                    end

                    % Seed-model processing (handles cnn_only, color_only, LLM, text)
                    stepLbl.Text      = '⚙️ Seed model: components + descriptions';
                    stepLbl.FontColor = [0.25 0.25 0.25];
                    drawnow;
                    try
                        fig.UserData.rockModule.processRockSample(i, generateLLM, ...
                            fig.UserData.model, fig.UserData.apiType, ...
                            fig.UserData.apiUrl, fig.UserData.cloudChatUrl, ...
                            fig.UserData.apiKey, fig.UserData.httpOptions, ...
                            forceFlags);
                        touched   = touched + 1;
                        processed = processed + 1;
                    catch ME
                        failed = failed + 1;
                        stepLbl.Text = sprintf('⚠️ Failed: %s', ME.message);
                        stepLbl.FontColor = [0.75 0.3 0.1];
                        updateHistory('system', sprintf('⚠️  Sample %d (%s): %s', ...
                            i, sample.label, ME.message));
                        drawnow;
                        continue;
                    end

                    % Extra-model CNN (multi-CNN only). Color is reused from seed pass.
                    for ei = 1:nExtra
                        if ~isvalid(progFig) || cancelRequested, break; end
                        mdl = extraModels{ei};
                        s_  = fig.UserData.rockModule.rockDatabase{i};

                        alreadyHas = isfield(s_,'cnn_only') && isstruct(s_.cnn_only) && ...
                            isfield(s_.cnn_only, mdl) && ~isempty(s_.cnn_only.(mdl));
                        if alreadyHas && ~forceFlags.cnn, continue; end

                        stepLbl.Text = sprintf('🔬 Extra CNN: %s  (%d / %d models)', ...
                            mdl, ei+1, nExtra+1);
                        drawnow;
                        try
                            cnnExtra = fig.UserData.rockModule.extractCNNOnlyWithModel( ...
                                s_.image_path, mdl);
                            if ~isfield(s_,'cnn_only') || ~isstruct(s_.cnn_only)
                                s_.cnn_only = struct();
                            end
                            s_.cnn_only.(mdl) = cnnExtra;
                            if ~isfield(s_,'cnn_embeddings') || ~isstruct(s_.cnn_embeddings)
                                s_.cnn_embeddings = struct();
                            end
                            s_.cnn_embeddings.(mdl) = fig.UserData.rockModule.composeBlended( ...
                                cnnExtra, s_.color_only, fig.UserData.rockModule.colorWeight);
                            fig.UserData.rockModule.rockDatabase{i} = s_;
                        catch ME_e
                            updateHistory('system', sprintf( ...
                                '⚠️  Extra CNN [%s] sample %d: %s', mdl, i, ME_e.message));
                        end
                    end

                    stepLbl.Text      = '✅ Done';
                    stepLbl.FontColor = [0.1 0.55 0.2];
                    drawnow;
                end

                % Finalize: seed kd-tree and (if applicable) multi-CNN kd-trees
                if isvalid(progFig)
                    sampleNameLbl.Text = 'Building kd-tree indices…';
                    stepLbl.Text       = '📐 Finalising…';
                    stepLbl.FontColor  = [0.2 0.3 0.6];
                    cla(previewAx);
                    title(previewAx,'Processing complete','FontSize',10,'Color',[0.1 0.55 0.2]);
                    drawnow;
                end

                try
                    fig.UserData.rockModule.buildSearchIndex();
                catch ME
                    if isvalid(progFig), close(progFig); end
                    uialert(dbFig, sprintf('Error building seed index:\n%s', ME.message), ...
                        'Error', 'Icon', 'error');
                    return;
                end

                if fig.UserData.multiCNNMode && ~isempty(fig.UserData.activeModels)
                    if isvalid(progFig)
                        sampleNameLbl.Text = sprintf('Building multi-CNN indices (%s)…', ...
                            strjoin(fig.UserData.activeModels, ', '));
                        stepLbl.Text      = '📐 Multi-CNN kd-trees…';
                        stepLbl.FontColor = [0.2 0.3 0.6];
                        drawnow;
                    end
                    try
                        fig.UserData.rockModule.buildMultiCNNIndex(fig.UserData.activeModels);
                        updateHistory('system', sprintf('✅ Multi-CNN index built for: %s', ...
                            strjoin(fig.UserData.activeModels, ', ')));
                    catch ME_mc
                        updateHistory('system', sprintf( ...
                            '⚠️  Multi-CNN index build failed: %s', ME_mc.message));
                    end
                end

                if isvalid(progFig), close(progFig); end

                updateRockStatus();
                if ~isempty(dbFig.UserData.refreshViewCallback)
                    dbFig.UserData.refreshViewCallback();
                end
                markDirty(sprintf('build complete (%d touched, %d skipped) — not yet saved', ...
                    touched, skipped));

                uialert(dbFig, sprintf( ...
                    ['Build complete.\n\n' ...
                    '   Touched:        %d sample(s)\n' ...
                    '   Skipped:        %d (already complete)\n' ...
                    '   Failed:         %d\n' ...
                    '   Color weight:   %.2f\n\n' ...
                    '💾 Save the database to persist the new embeddings.'], ...
                    touched, skipped, failed, fig.UserData.rockModule.colorWeight), ...
                    'Build Done — Save Now', ...
                    'Icon', ternary(failed == 0, 'success', 'warning'));
            end

        end % createInitTab

        % =================================================================
        function batchImportFromFolder()
            % 0. Ensure module is ready
            if isempty(fig.UserData.rockModule)
                ans_ = uiconfirm(dbFig, ...
                    'Rock module not initialised. Initialise now?', ...
                    'Initialisation Required', ...
                    'Options', {'Initialise', 'Cancel'}, 'DefaultOption', 1);
                if strcmp(ans_, 'Cancel'), return; end
                initializeRockModule();
                if isempty(fig.UserData.rockModule), return; end
            end

            % 1. Pick root folder
            rootFolder = uigetdir('', ...
                'Select Root Folder  ( Root / A-Main Class / B-Rock Type / C-Subclass / images )');
            if isequal(rootFolder, 0), return; end
            figure(dbFig);   % restore focus to database window

            updateHistory('system', sprintf('🔍 Scanning: %s', rootFolder));
            drawnow;

            % 2. Walk A > B > C hierarchy
            validExts    = {'.jpg','.jpeg','.png','.bmp','.tif','.tiff','.gif', ...
                            '.webp','.avif','.heic','.heif','.jp2','.j2k'};
            imageEntries = {};   % each cell: {fullPath, label, description}

            aList = batchDirFolders(rootFolder);
            for ai = 1:length(aList)
                mainClass = aList(ai).name;
                aPath     = fullfile(rootFolder, mainClass);
                bList     = batchDirFolders(aPath);
                for bi = 1:length(bList)
                    rockType = bList(bi).name;
                    bPath    = fullfile(aPath, rockType);
                    cList    = batchDirFolders(bPath);
                    if isempty(cList)
                        imgs = batchListImages(bPath, validExts);
                        desc = mainClass;
                        for ii = 1:length(imgs)
                            imageEntries{end+1} = {imgs{ii}, batchCapWords(rockType), desc};
                        end
                    else
                        for ci = 1:length(cList)
                            subclass = cList(ci).name;
                            cPath    = fullfile(bPath, subclass);
                            desc     = sprintf('%s, %s', mainClass, subclass);
                            imgs     = batchListImages(cPath, validExts);
                            for ii = 1:length(imgs)
                                imageEntries{end+1} = {imgs{ii}, batchCapWords(rockType), desc};
                            end
                        end
                    end
                end
            end

            totalFound = length(imageEntries);
            if totalFound == 0
                uialert(dbFig, ...
                    sprintf(['No images found under:\n%s\n\n' ...
                    'Expected:  Root / A / B / C / images\n' ...
                    'Supported: %s'], rootFolder, strjoin(validExts,'  ')), ...
                    'No Images Found', 'Icon', 'warning');
                return;
            end

            % 3. Classify every entry as NEW or DUPLICATE
            newEntries  = {};   % {imgPath, label, desc}
            dupEntries  = {};   % {imgPath, label, desc, existingIdx, existingLabel}

            for i = 1:totalFound
                imgPath = imageEntries{i}{1};
                label_  = imageEntries{i}{2};
                desc_   = imageEntries{i}{3};
                dupIdx  = fig.UserData.rockModule.findDuplicateByPath(imgPath);
                if dupIdx > 0
                    existingLabel = fig.UserData.rockModule.rockDatabase{dupIdx}.label;
                    dupEntries{end+1}  = {imgPath, label_, desc_, dupIdx, existingLabel};
                else
                    newEntries{end+1}  = {imgPath, label_, desc_};
                end
            end

            nNew = length(newEntries);
            nDup = length(dupEntries);

            % 4. Per-rock-type summary for the confirm dialog
            titleCount = containers.Map('KeyType','char','ValueType','double');
            for i = 1:totalFound
                t = imageEntries{i}{2};
                if isKey(titleCount, t), titleCount(t) = titleCount(t) + 1;
                else, titleCount(t) = 1; end
            end
            tKeys  = titleCount.keys();
            tVals  = titleCount.values();
            lines  = cellfun(@(k,v) sprintf('  • %-35s %3d images', k, v), ...
                tKeys, tVals, 'UniformOutput', false);

            % 5. Decide duplicate policy ──────────────────────────────────────────
            dupPolicy = 'skip';   % default

            if nDup > 0
                % Build a short sample list of duplicates (max 8 shown)
                maxShow  = min(8, nDup);
                dupLines = cell(1, maxShow);
                for i = 1:maxShow
                    e = dupEntries{i};
                    [~, fname, fext] = fileparts(e{1});
                    dupLines{i} = sprintf('  • [#%d] %s  (was: %s → new: %s)', ...
                        e{4}, [fname fext], e{5}, e{2});
                end
                if nDup > maxShow
                    dupLines{end+1} = sprintf('  … and %d more', nDup - maxShow);
                end

                dupChoice = uiconfirm(dbFig, ...
                    sprintf(['Folder scan complete.\n\n' ...
                    '  New images:       %d\n' ...
                    '  Already in DB:    %d\n\n' ...
                    'Duplicates detected:\n%s\n\n' ...
                    'What should happen with the %d duplicate(s)?'], ...
                    nNew, nDup, strjoin(dupLines, newline), nDup), ...
                    'Duplicates Found', ...
                    'Options', { ...
                    sprintf('Replace All %d duplicates', nDup), ...
                    'Skip All Duplicates', ...
                    'Ask Me For Each', ...
                    'Cancel Import'}, ...
                    'DefaultOption', 2, ...
                    'CancelOption',  4, ...
                    'Icon',          'warning');

                switch dupChoice
                    case sprintf('Replace All %d duplicates', nDup)
                        dupPolicy = 'replace';
                    case 'Skip All Duplicates'
                        dupPolicy = 'skip';
                    case 'Ask Me For Each'
                        dupPolicy = 'ask';
                    case 'Cancel Import'
                        return;
                end
            end

            % 6. Show main confirmation ────────────────────────────────────────────
            if nDup == 0
                confirmMsg = sprintf( ...
                    ['Found %d images across %d rock types.\n\n' ...
                    'Naming rule:\n' ...
                    '  Title       = B (Rock Type folder)\n' ...
                    '  Description = A (Main Class) + C (Subclass)\n\n' ...
                    'Rock types detected:\n%s\n\n' ...
                    '⚡ LIGHTWEIGHT IMPORT: Only metadata stored now.\n' ...
                    'Run  🔍 Build/Rebuild Search Index  afterwards.\n\n' ...
                    'Proceed?'], ...
                    totalFound, length(tKeys), strjoin(lines, newline));
            else
                confirmMsg = sprintf( ...
                    ['Ready to import.\n\n' ...
                    '  New entries:     %d  (will be added)\n' ...
                    '  Duplicates:      %d  (policy: %s)\n' ...
                    '  Total in folder: %d\n\n' ...
                    'Rock types detected:\n%s\n\n' ...
                    '⚡ LIGHTWEIGHT IMPORT: Only metadata stored now.\n' ...
                    'Run  🔍 Build/Rebuild Search Index  afterwards.\n\n' ...
                    'Proceed?'], ...
                    nNew, nDup, upper(dupPolicy), totalFound, strjoin(lines, newline));
            end

            choice = uiconfirm(dbFig, confirmMsg, 'Confirm Batch Import', ...
                'Options', {'Import Metadata', 'Cancel'}, ...
                'DefaultOption', 1, 'Icon', 'question');
            if strcmp(choice, 'Cancel'), return; end

            % 7. Import loop ──────────────────────────────────────────────────────
            progressDlg = uiprogressdlg(dbFig, ...
                'Title',      'Batch Import', ...
                'Message',    'Adding metadata...', ...
                'Value',      0, ...
                'Cancelable', 'on');
            drawnow;

            imported  = 0;   % new entries added
            replaced  = 0;   % existing entries replaced
            skipped   = 0;   % duplicates skipped
            failed    = 0;
            failLog   = {};

            % ── 7a. Process NEW entries ───────────────────────────────────────────
            for i = 1:nNew
                if progressDlg.CancelRequested
                    updateHistory('system', sprintf( ...
                        '⚠️  Import cancelled after %d new + %d replaced entries.', ...
                        imported, replaced));
                    break;
                end
                imgPath = newEntries{i}{1};
                label_  = newEntries{i}{2};
                desc_   = newEntries{i}{3};

                progressDlg.Value   = i / totalFound;
                progressDlg.Message = sprintf('[New %d/%d]  %s', i, nNew, label_);
                drawnow;

                try
                    fig.UserData.rockModule.addRockSampleMetadata(imgPath, label_, desc_);
                    imported = imported + 1;
                catch ME
                    failed         = failed + 1;
                    failLog{end+1} = sprintf('%s  →  %s', imgPath, ME.message);
                end
            end

            % ── 7b. Process DUPLICATE entries ────────────────────────────────────
            for i = 1:nDup
                if progressDlg.CancelRequested
                    updateHistory('system', sprintf( ...
                        '⚠️  Import cancelled during duplicate processing (done %d/%d).', ...
                        i-1, nDup));
                    break;
                end

                imgPath       = dupEntries{i}{1};
                label_        = dupEntries{i}{2};
                desc_         = dupEntries{i}{3};
                dupIdx        = dupEntries{i}{4};
                existingLabel = dupEntries{i}{5};

                progressDlg.Value   = (nNew + i) / totalFound;
                progressDlg.Message = sprintf('[Dup %d/%d]  %s', i, nDup, label_);
                drawnow;

                % Resolve per-item policy
                resolvedAction = dupPolicy;
                if strcmp(dupPolicy, 'ask')
                    if isvalid(progressDlg), progressDlg.Value = (nNew+i)/totalFound; drawnow; end
                    [~, fname, fext] = fileparts(imgPath);
                    perChoice = uiconfirm(dbFig, ...
                        sprintf(['Duplicate image:\n\n' ...
                        '  File:          %s\n' ...
                        '  New label:     %s\n' ...
                        '  Existing (#%d): %s\n\n' ...
                        'What would you like to do?'], ...
                        [fname fext], label_, dupIdx, existingLabel), ...
                        sprintf('Duplicate %d of %d', i, nDup), ...
                        'Options',       {'Replace', 'Skip', 'Skip All Remaining', 'Replace All Remaining'}, ...
                        'DefaultOption', 'Skip', ...
                        'CancelOption',  'Skip', ...
                        'Icon',          'warning');
                    switch perChoice
                        case 'Replace',              resolvedAction = 'replace';
                        case 'Skip',                 resolvedAction = 'skip';
                        case 'Skip All Remaining'
                            dupPolicy      = 'skip';
                            resolvedAction = 'skip';
                        case 'Replace All Remaining'
                            dupPolicy      = 'replace';
                            resolvedAction = 'replace';
                    end
                end

                try
                    if strcmp(resolvedAction, 'replace')
                        fig.UserData.rockModule.replaceRockSampleMetadata( ...
                            dupIdx, imgPath, label_, desc_);
                        replaced = replaced + 1;
                    else
                        skipped = skipped + 1;
                    end
                catch ME
                    failed         = failed + 1;
                    failLog{end+1} = sprintf('%s  →  %s', imgPath, ME.message);
                end
            end

            if isvalid(progressDlg), close(progressDlg); end

            % 8. Update UI ─────────────────────────────────────────────────────────
            updateRockStatus();
            updateSystemPromptWithDatabases();
            if ~isempty(dbFig.UserData.refreshViewCallback)
                dbFig.UserData.refreshViewCallback();
            end

            dirtyMsg = sprintf('batch import: +%d new, %d replaced — index not yet built', ...
                imported, replaced);
            markDirty(dirtyMsg);

            summary = sprintf('✅ Import done — New: %d | Replaced: %d | Skipped: %d | Failed: %d', ...
                imported, replaced, skipped, failed);
            updateHistory('system', summary);
            if ~isempty(failLog)
                updateHistory('system', sprintf('Failed files (%d):\n%s', ...
                    length(failLog), strjoin(failLog, newline)));
            end

            % 9. Final dialog
            uialert(dbFig, sprintf( ...
                ['✓ Import complete!\n\n' ...
                '  New samples added:   %d\n' ...
                '  Existing replaced:   %d\n' ...
                '  Duplicates skipped:  %d\n' ...
                '  Failed:              %d\n\n' ...
                '═══════════════════════════════\n' ...
                '  RECOMMENDED NEXT STEPS\n' ...
                '═══════════════════════════════\n\n' ...
                '  1️⃣  🔍  Build / Rebuild Search Index\n' ...
                '  2️⃣  💾  Save Database to File\n\n' ...
                '⚠️  The window title shows "● Unsaved changes"\n' ...
                '    until you save.'], ...
                imported, replaced, skipped, failed), ...
                'Import Complete', ...
                'Icon', ternary(failed == 0, 'success', 'warning'));

        end % batchImportFromFolder

        % ── Shared save function — visible to safeCloseDBFig, createInitTab,
        %    batchImportFromFolder, and any other nested function in this scope ──
        function saveDatabaseFile()
            if isempty(fig.UserData.rockModule)
                uialert(dbFig, 'No database to save.', 'Warning', 'Icon', 'warning');
                return;
            end

            % Warn if index has not been built yet
            if ~isempty(fig.UserData.rockModule.rockDatabase)
                firstSample = fig.UserData.rockModule.rockDatabase{1};
                indexMissing = ~isfield(firstSample,'embedding') || ...
                    isempty(firstSample.embedding);
                if indexMissing
                    choice = uiconfirm(dbFig, ...
                        ['The search index has not been built yet.\n\n' ...
                        'Saving now will only preserve metadata (paths + labels).\n' ...
                        'CNN features, LLM descriptions and embeddings will NOT be saved.\n\n' ...
                        'It is strongly recommended to build the index first.\n\n' ...
                        'Save metadata-only anyway?'], ...
                        'Index Not Built', ...
                        'Options',       {'Save Metadata Only', 'Cancel — Build Index First'}, ...
                        'DefaultOption', 2, ...
                        'CancelOption',  2, ...
                        'Icon',          'warning');
                    if strcmp(choice, 'Cancel — Build Index First')
                        return;
                    end
                end
            end

            timestamp   = datestr(now, 'yyyymmdd_HHMMSS');
            defaultName = sprintf('rock_database_%s.mat', timestamp);
            [file, path] = uiputfile('*.mat', 'Save Rock Database', defaultName);
            if isequal(file, 0), return; end   % user cancelled the file dialog
            figure(dbFig);
            try
                progressDlg = uiprogressdlg(dbFig, ...
                    'Title',       'Saving Database', ...
                    'Message',     'Writing .mat file...', ...
                    'Indeterminate','on');
                drawnow;

                fig.UserData.rockModule.saveDatabase(fullfile(path, file));

                if isvalid(progressDlg), close(progressDlg); end

                markClean();   % clears dirty flag + resets window title

                % The freshly-saved file is now the database's file of record —
                % reflect it in the View tab's loaded-file indicator.
                [~, savedDbBase] = fileparts(file);
                fig.UserData.loadedDatabaseName = savedDbBase;
                fig.UserData.loadedDatabasePath = fullfile(path, file);
                if ~isempty(dbFig.UserData.refreshViewCallback)
                    dbFig.UserData.refreshViewCallback();
                end

                fileInfo   = dir(fullfile(path, file));
                fileSizeMB = fileInfo.bytes / (1024 * 1024);
                uialert(dbFig, sprintf( ...
                    'Database saved successfully!\n\nFile: %s\nSize: %.2f MB', ...
                    file, fileSizeMB), ...
                    'Saved', 'Icon', 'success');

            catch ME
                if exist('progressDlg','var') && isvalid(progressDlg)
                    close(progressDlg);
                end
                uialert(dbFig, sprintf('Error saving:\n%s', ME.message), ...
                    'Save Error', 'Icon', 'error');
            end
        end % saveDatabaseFile

        function createEvaluationTab(tab)

            mainGrid = uigridlayout(tab, [1 1]);
            mainGrid.Padding         = [25 25 25 25];
            mainGrid.BackgroundColor = [1 1 1];

            outerGrid = uigridlayout(mainGrid, [9 1]);
            outerGrid.RowHeight  = {40, 130, 130, 80, 35, '2x', 30, 10, 'fit'};
            outerGrid.RowSpacing = 10;
            outerGrid.BackgroundColor = [1 1 1];

            % ── Row 1: Title ──────────────────────────────────────────────────────
            uilabel(outerGrid, ...
                'Text',      '📊 Model Evaluation & Research', ...
                'FontSize',  18, 'FontWeight', 'bold', ...
                'FontColor', [0.2 0.3 0.5]);

            % ── Row 2: Test Dataset panel ─────────────────────────────────────────
            datasetPanel = uipanel(outerGrid, 'Title', 'Test Dataset', ...
                'BackgroundColor', [0.95 0.97 1], 'BorderType', 'line');

            % Three columns: label | field (stretch) | action button.
            % This keeps the browse / export-dir buttons compact instead of
            % stretching one button across the whole panel width.
            datasetGrid = uigridlayout(datasetPanel, [3 3]);
            datasetGrid.RowHeight    = {'fit', 'fit', 'fit'};
            datasetGrid.ColumnWidth  = {150, '1x', 175};
            datasetGrid.Padding      = [10 10 10 10];
            datasetGrid.RowSpacing   = 8;
            datasetGrid.BackgroundColor = [0.95 0.97 1];

            % ── Row 1 — test folder + (compact) browse button ─────────────────
            folderLbl = uilabel(datasetGrid, 'Text', 'Test Folder:', 'FontWeight', 'bold');
            folderLbl.Layout.Row = 1; folderLbl.Layout.Column = 1;

            testFolderField = uieditfield(datasetGrid, 'text', 'Editable', 'off', ...
                'Placeholder', 'Select a folder containing subfolders per rock type...');
            testFolderField.Layout.Row = 1; testFolderField.Layout.Column = 2;

            loadDatasetBtn = uibutton(datasetGrid, 'push', ...
                'Text', '📁  Browse…', ...
                'FontSize', 11, 'FontWeight', 'bold', ...
                'BackgroundColor', [0.3 0.6 0.9], 'FontColor', [1 1 1], ...
                'Tooltip', 'Select the test dataset folder (each subfolder = one rock type).', ...
                'ButtonPushedFcn', @(~,~) loadTestDatasetHandler());
            loadDatasetBtn.Layout.Row = 1; loadDatasetBtn.Layout.Column = 3;

            % ── Row 2 — loaded sample count ───────────────────────────────────
            samplesLbl = uilabel(datasetGrid, 'Text', 'Loaded Samples:', 'FontWeight', 'bold');
            samplesLbl.Layout.Row = 2; samplesLbl.Layout.Column = 1;

            testCountLabel = uilabel(datasetGrid, 'Text', '—', ...
                'FontColor', [0.5 0.5 0.5]);
            testCountLabel.Layout.Row = 2; testCountLabel.Layout.Column = [2 3];

            % ── Row 3 — export directory (defaults beside the test folder) ────
            exportLbl = uilabel(datasetGrid, 'Text', 'Export To:', 'FontWeight', 'bold');
            exportLbl.Layout.Row = 3; exportLbl.Layout.Column = 1;

            exportDirField = uieditfield(datasetGrid, 'text', 'Editable', 'off', ...
                'Placeholder', 'Defaults beside the test folder once loaded…', ...
                'Tooltip', 'Parent folder where this run''s results folder will be created.');
            exportDirField.Layout.Row = 3; exportDirField.Layout.Column = 2;

            exportDirBtn = uibutton(datasetGrid, 'push', ...
                'Text', '📂  Export Dir…', ...
                'FontSize', 11, 'FontWeight', 'bold', ...
                'BackgroundColor', [0.35 0.55 0.35], 'FontColor', [1 1 1], ...
                'Tooltip', 'Choose where the evaluation results folder will be saved.', ...
                'ButtonPushedFcn', @(~,~) chooseExportDirHandler());
            exportDirBtn.Layout.Row = 3; exportDirBtn.Layout.Column = 3;



            % ── Row 3: Evaluation Settings panel ──────────────────────────────────
            settingsPanel = uipanel(outerGrid, 'Title', 'Evaluation Settings', ...
                'BackgroundColor', [1 0.97 0.95], 'BorderType', 'line');

            settingsGrid = uigridlayout(settingsPanel, [3 4]);
            settingsGrid.RowHeight   = {'fit', 'fit', 'fit'};
            settingsGrid.ColumnWidth = {160, '1x', 160, '1x'};
            settingsGrid.Padding     = [10 10 10 10];
            settingsGrid.BackgroundColor = [1 0.97 0.95];

            mainK = fig.UserData.rockRetrievalK;
            stdK  = [1, 3, 5];
            defaultKVals = sort(unique([stdK(stdK <= mainK), mainK]));
            defaultKStr  = strjoin(arrayfun(@num2str, defaultKVals, 'UniformOutput', false), ',');

            uilabel(settingsGrid, 'Text', 'K Values (metrics):', 'FontWeight', 'bold', ...
                'Tooltip', 'Comma-separated K values for Top-K accuracy metrics only. Retrieval K is set in the main GUI.');
            kValuesField = uieditfield(settingsGrid, 'text', 'Value', defaultKStr, ...
                'Tooltip', sprintf(['Comma-separated K values for Top-K accuracy metrics.\n' ...
                'Retrieval K (CNN pool) is set in main GUI "Similar Samples (K)" = %d.'], mainK));

            uilabel(settingsGrid, 'Text', 'Classification Mode:', 'FontWeight', 'bold');
            searchModeDropdown = uidropdown(settingsGrid, ...
                'Items', { ...
                'Visual Only   (CNN retrieval + LLM classify)', ...
                'Dual-Stream   (CNN + Semantic retrieval + LLM classify)', ...
                'Pure CNN      (top-1 similarity, no LLM)', ...
                'Pure LLM      (vision model only, no retrieval)'}, ...
                'Value', 'Visual Only   (CNN retrieval + LLM classify)', ...
                'Tooltip', [ ...
                'Visual Only: CNN retrieves top-K, LLM gives final answer.' newline ...
                'Dual-Stream: CNN + semantic retrieval, LLM gives final answer.' newline ...
                'Pure CNN: top-1 CNN cosine similarity only — no LLM call.' newline ...
                'Pure LLM: LLM describes the query → semantic text retrieval → ' ...
                'LLM picks the winner. No CNN at all.'], ...
                'ValueChangedFcn', @(~,~) onModeOrModelChanged());

            uilabel(settingsGrid, 'Text', 'Export Format:', 'FontWeight', 'bold');
            exportFormatDropdown = uidropdown(settingsGrid, ...
                'Items', {'.mat only', '.xlsx only', 'Both (.mat + .xlsx)'}, ...
                'Value', 'Both (.mat + .xlsx)');

            % Read-only info: shows the main GUI parameters used at run time
            mainParamsInfoLabel = uilabel(settingsGrid, ...
                'Text',      buildEvalParamsStr(), ...
                'FontSize',  9, ...
                'FontColor', [0.35 0.35 0.55], ...
                'FontAngle', 'italic', ...
                'WordWrap',  'on', ...
                'Tooltip',   sprintf(['Pipeline parameters read from the main GUI at run time.\n' ...
                'K: CNN retrieval pool size (Similar Samples spinner)\n' ...
                'LLM Cand: max candidate images shown to the LLM\n' ...
                'MinSim: minimum CNN similarity threshold\n' ...
                'ColorW: CNN vs color-histogram blend weight\n' ...
                'CNN: active CNN model(s) for feature extraction\n' ...
                'Img: how images are delivered to the vision LLM\n\n' ...
                'Change these in the Rock Classification panel on the main window.']));
            mainParamsInfoLabel.Layout.Column = [3 4];

            includeVisualsCheckbox = uicheckbox(settingsGrid, ...
                'Text',  'Generate visualizations (confusion matrix, distributions)', ...
                'Value', true);
            includeVisualsCheckbox.Layout.Row    = 3;
            includeVisualsCheckbox.Layout.Column = [1 4];


            % ── Row 4: Model Selection panel ──────────────────────────────────────
            modelPanel = uipanel(outerGrid, 'Title', 'Model Selection', ...
                'BackgroundColor', [0.93 0.97 0.93], 'BorderType', 'line');

            modelGrid = uigridlayout(modelPanel, [2 4]);
            modelGrid.RowHeight   = {'fit', 'fit'};
            modelGrid.ColumnWidth = {200, '1x', 30, '2x'};
            modelGrid.Padding     = [10 8 10 8];
            modelGrid.RowSpacing  = 6;
            modelGrid.BackgroundColor = [0.93 0.97 0.93];

            lbl1 = uilabel(modelGrid, ...
                'Text',       '🏆  Decision Model  (LLM1):', ...
                'FontWeight', 'bold', 'FontSize', 11, ...
                'Tooltip',    'The model that makes the final rock type classification. Set in ⚙️ Settings.');
            lbl1.Layout.Row    = 1;
            lbl1.Layout.Column = 1;

            decisionModelLabel = uilabel(modelGrid, ...
                'Text',       fig.UserData.model, ...
                'FontWeight', 'bold', 'FontSize', 11, ...
                'FontColor',  [0.10 0.35 0.72], ...
                'Tooltip',    'Change this model in the main ⚙️ Settings → Connection → Chat Model');
            decisionModelLabel.Layout.Row    = 1;
            decisionModelLabel.Layout.Column = [2 4];

            lbl2 = uilabel(modelGrid, ...
                'Text',       '🔍  Description Model  (LLM2):', ...
                'FontWeight', 'bold', 'FontSize', 11, ...
                'Tooltip',    'Vision model used in Dual-Stream mode to generate visual descriptions.');
            lbl2.Layout.Row    = 2;
            lbl2.Layout.Column = 1;

            visionModels = fig.UserData.availableVisionModels;
            if isempty(visionModels) || ...
                    (iscell(visionModels) && strcmp(visionModels{1}, '(no vision model found)'))
                visionModels = {'(no vision model found)'};
            end
            currentVision = fig.UserData.model;
            if isempty(currentVision) || ~ismember(currentVision, visionModels)
                currentVision = visionModels{1};
            end

            descModelDropdown = uidropdown(modelGrid, ...
                'Items',   visionModels, ...
                'Value',   currentVision, ...
                'Tooltip', 'Select the vision-capable model for generating visual descriptions (Dual-Stream only).', ...
                'ValueChangedFcn', @(~,~) onModeOrModelChanged());
            descModelDropdown.Layout.Row    = 2;
            descModelDropdown.Layout.Column = 2;

            refreshDescBtn = uibutton(modelGrid, 'push', 'Text', '↻', ...
                'FontSize', 13, ...
                'Tooltip',  'Refresh vision model list', ...
                'ButtonPushedFcn', @(~,~) refreshDescModelList());
            refreshDescBtn.Layout.Row    = 2;
            refreshDescBtn.Layout.Column = 3;

            descModelHint = uilabel(modelGrid, ...
                'Text',      '(only used in Dual-Stream mode)', ...
                'FontSize',  9, ...
                'FontColor', [0.55 0.55 0.55], ...
                'FontAngle', 'italic');
            descModelHint.Layout.Row    = 2;
            descModelHint.Layout.Column = 4;

            % ── Row 5: Run button + pre-flight indicator ──────────────────────────
            runGrid = uigridlayout(outerGrid, [1 3]);
            runGrid.ColumnWidth   = {'1x', 170, 200};
            runGrid.ColumnSpacing = 10;
            runGrid.Padding       = [0 0 0 0];

            preflightLabel = uilabel(runGrid, ...
                'Text',     'Load a test dataset to begin.', ...
                'FontSize',  11, 'FontColor', [0.5 0.5 0.5], ...
                'WordWrap', 'on');
            preflightLabel.Layout.Column = 1;

            sweepBtn = uibutton(runGrid, 'push', ...
                'Text',            '🔬  Sweep Sem Min', ...
                'FontSize',        11, 'FontWeight', 'bold', ...
                'BackgroundColor', [0.45 0.35 0.7], 'FontColor', [1 1 1], ...
                'Enable',          'off', ...
                'Tooltip',         ['Run the evaluation at several Dual-Stream "Sem Min" ' ...
                'values and report Top-1 accuracy for each, to find the best setting. ' ...
                'Runs the full evaluation once PER value — use a small test set.'], ...
                'ButtonPushedFcn', @(~,~) sweepSemMinHandler());
            sweepBtn.Layout.Column = 2;

            runBtn = uibutton(runGrid, 'push', ...
                'Text',            '▶  Run Evaluation', ...
                'FontSize',        13, 'FontWeight', 'bold', ...
                'BackgroundColor', [0.2 0.6 0.9], 'FontColor', [1 1 1], ...
                'Enable',          'off', ...
                'ButtonPushedFcn', @(~,~) runEvaluationHandler());
            runBtn.Layout.Column = 3;

            % ── Row 6: Results text area ──────────────────────────────────────────
            resultsText = uitextarea(outerGrid, ...
                'Editable',    'off', ...
                'FontName',    'Courier New', ...
                'FontSize',    10, ...
                'Placeholder', 'Evaluation results will appear here...');

            % ── Row 7: Export buttons ─────────────────────────────────────────────
            exportGrid = uigridlayout(outerGrid, [1 2]);
            exportGrid.ColumnWidth   = {'1x', '1x'};
            exportGrid.ColumnSpacing = 10;
            exportGrid.Padding       = [0 0 0 0];

            viewDetailBtn = uibutton(exportGrid, 'push', ...
                'Text',            '📊  Charts & Tables', ...
                'FontSize',        11, ...
                'BackgroundColor', [0.5 0.6 0.8], 'FontColor', [1 1 1], ...
                'Enable',          'off', ...
                'Tooltip',         ['Open an interactive window for the last evaluation run: ' ...
                'a Tier-2 confusion-matrix heatmap, the similarity-score distribution ' ...
                '(with AUC and optimal threshold), per-class recall, and the error log. ' ...
                'Charts open first. (PNG copies are also saved in the run''s results folder.)'], ...
                'ButtonPushedFcn', @(~,~) viewDetailedResults());
            viewDetailBtn.Layout.Column = 1;

            exportBtn = uibutton(exportGrid, 'push', ...
                'Text',            '💾  Export Results', ...
                'FontSize',        11, ...
                'BackgroundColor', [0.35 0.55 0.35], 'FontColor', [1 1 1], ...
                'Enable',          'off', ...
                'ButtonPushedFcn', @(~,~) exportResultsHandler());
            exportBtn.Layout.Column = 2;

            % ── Row 9: Error log label ────────────────────────────────────────────
            errorLogLabel = uilabel(outerGrid, ...
                'Text',     '', ...
                'FontSize',  10, 'FontColor', [0.75 0.3 0.1], ...
                'WordWrap', 'on');

            % ── Store handles ─────────────────────────────────────────────────────
            tab.UserData = struct( ...
                'testFolderField',        testFolderField, ...
                'exportDirField',         exportDirField, ...
                'testCountLabel',         testCountLabel, ...
                'kValuesField',           kValuesField, ...
                'mainParamsInfoLabel',    mainParamsInfoLabel, ...
                'searchModeDropdown',     searchModeDropdown, ...
                'exportFormatDropdown',   exportFormatDropdown, ...
                'includeVisualsCheckbox', includeVisualsCheckbox, ...
                'descModelDropdown',      descModelDropdown, ...
                'decisionModelLabel',     decisionModelLabel, ...
                'resultsText',            resultsText, ...
                'preflightLabel',         preflightLabel, ...
                'runBtn',                 runBtn, ...
                'viewDetailBtn',          viewDetailBtn, ...
                'exportBtn',              exportBtn, ...
                'errorLogLabel',          errorLogLabel, ...
                'evaluator',              []);

            % =========================================================================
            %  LOCAL HELPERS
            % =========================================================================

            function refreshDescModelList()
                try
                    vModels = fig.UserData.availableVisionModels;
                    if isempty(vModels) || strcmp(vModels{1}, '(no vision model found)')
                        vModels = {'(no vision model found)'};
                    end
                    curVal = descModelDropdown.Value;
                    descModelDropdown.Items = vModels;
                    if ismember(curVal, vModels)
                        descModelDropdown.Value = curVal;
                    else
                        descModelDropdown.Value = vModels{1};
                    end
                    updateHistory('system', sprintf( ...
                        '🔄 Description model list refreshed: %d vision model(s) found.', ...
                        length(vModels)));
                catch ME
                    updateHistory('system', sprintf( ...
                        '⚠️  Could not refresh description models: %s', ME.message));
                end
            end

            % ── Update controls when mode or model changes ────────────────────────
            function onModeOrModelChanged()
                isDual    = contains(searchModeDropdown.Value, 'Dual-Stream');
                isPureCNN = contains(searchModeDropdown.Value, 'Pure CNN');

                if isDual
                    descModelDropdown.Enable = 'on';
                    descModelHint.FontColor  = [0.55 0.55 0.55];
                    descModelHint.Text       = '(used in Dual-Stream mode)';
                elseif isPureCNN
                    descModelDropdown.Enable = 'off';
                    descModelHint.FontColor  = [0.80 0.80 0.80];
                    descModelHint.Text       = '(not used — Pure CNN needs no LLM)';
                else
                    descModelDropdown.Enable = 'off';
                    descModelHint.FontColor  = [0.80 0.80 0.80];
                    descModelHint.Text       = '(only used in Dual-Stream mode)';
                end
                decisionModelLabel.Text = fig.UserData.model;
                updatePreflightLabel();
                updateSweepEnable();
            end

            % Sweep Sem Min is only meaningful in Dual-Stream mode (it tunes the
            % semantic-only admission threshold) and needs a loaded dataset.
            function updateSweepEnable()
                hasData = isfield(tab.UserData,'evaluator') && ~isempty(tab.UserData.evaluator);
                isDual  = contains(searchModeDropdown.Value, 'Dual-Stream');
                if hasData && isDual
                    sweepBtn.Enable  = 'on';
                    sweepBtn.Tooltip = ['Run the evaluation at several Dual-Stream "Sem Min" ' ...
                        'values and report Top-1 accuracy for each, to find the best setting. ' ...
                        'Runs the full evaluation once PER value — use a small test set.'];
                else
                    sweepBtn.Enable = 'off';
                    if ~isDual
                        sweepBtn.Tooltip = ['Sem Min only affects Dual-Stream. Select ' ...
                            '"Dual-Stream" as the Classification Mode to enable sweeping.'];
                    else
                        sweepBtn.Tooltip = 'Load a test dataset first to enable the Sem Min sweep.';
                    end
                end
            end

            % Trigger once at creation to set initial dim state
            onModeOrModelChanged();

            % =========================================================================
            function loadTestDatasetHandler()
                testFolder = uigetdir('', ...
                    'Select Test Dataset Folder  (subfolders = rock type names)');
                if isequal(testFolder, 0), return; end
                figure(dbFig);

                if isempty(fig.UserData.rockModule)
                    uialert(dbFig, ...
                        'Rock module not initialised. Please initialise it first (Manage tab).', ...
                        'Module Not Ready', 'Icon', 'error');
                    return;
                end

                try
                    tab.UserData.evaluator = RockEvaluationModule(fig.UserData.rockModule);
                    injectAPIConfig(tab.UserData.evaluator);
                    tab.UserData.evaluator.loadTestDataset(testFolder);

                    nSamples = length(tab.UserData.evaluator.testDataset);
                    testFolderField.Value    = testFolder;
                    testCountLabel.Text      = sprintf('%d samples loaded', nSamples);
                    testCountLabel.FontColor = [0 0.55 0.1];

                    % Default the export directory to the PARENT of the test
                    % folder (i.e. results land beside the dataset, not inside
                    % it). Only fill it in if the user hasn't picked one yet, so
                    % a manually chosen directory survives a dataset reload.
                    if isempty(strtrim(exportDirField.Value))
                        parentDir = fileparts(testFolder);
                        if isempty(parentDir), parentDir = testFolder; end
                        exportDirField.Value = parentDir;
                    end

                    updatePreflightLabel();
                    runBtn.Enable   = 'on';
                    updateSweepEnable();   % only enables if Dual-Stream is selected

                    updateHistory('system', sprintf( ...
                        '✓ Evaluation dataset loaded: %d samples from\n  %s', ...
                        nSamples, testFolder));

                catch ME
                    tab.UserData.evaluator   = [];
                    testCountLabel.Text      = '❌ Load failed';
                    testCountLabel.FontColor = [0.8 0.1 0.1];
                    runBtn.Enable            = 'off';
                    updateSweepEnable();     % evaluator is now empty → disables sweep
                    uialert(dbFig, sprintf('Failed to load test dataset:\n\n%s', ME.message), ...
                        'Load Error', 'Icon', 'error');
                end
            end

            % =========================================================================
            function chooseExportDirHandler()
                startDir = strtrim(exportDirField.Value);
                if isempty(startDir) || ~exist(startDir, 'dir')
                    startDir = pwd;
                end
                chosen = uigetdir(startDir, ...
                    'Select Export Directory  (a results folder is created inside it)');
                figure(dbFig);
                if isequal(chosen, 0), return; end
                exportDirField.Value = chosen;
                updateHistory('system', sprintf( ...
                    '📂 Evaluation export directory set to:\n  %s', chosen));
            end

            % =========================================================================
            function sweepSemMinHandler()
                % Run the evaluation at several Dual-Stream "Sem Min" values and
                % report Top-1 accuracy for each, to find the best setting.
                if isempty(tab.UserData.evaluator)
                    uialert(dbFig, 'Load a test dataset first.', 'No Dataset', 'Icon', 'warning');
                    return;
                end
                if ~contains(searchModeDropdown.Value, 'Dual-Stream')
                    uialert(dbFig, ['Sem Min only affects Dual-Stream retrieval. ' ...
                        'Set the Classification Mode to "Dual-Stream" before sweeping.'], ...
                        'Dual-Stream Required', 'Icon', 'warning');
                    return;
                end
                nSamp = numel(tab.UserData.evaluator.testDataset);
                answer = inputdlg( ...
                    {sprintf(['Dual-Stream "Sem Min" values to test (comma-separated, 0-1).\n\n' ...
                    'NOTE: runs the FULL evaluation once PER value (%d samples each) — ' ...
                    'use a SMALL test set for sweeps.'], nSamp)}, ...
                    'Sweep Sem Min', [1 64], {'0.40, 0.50, 0.60'});
                if isempty(answer), return; end
                vals = str2double(strsplit(strtrim(answer{1}), ','));
                vals = unique(vals(~isnan(vals) & vals >= 0 & vals <= 1));
                if isempty(vals)
                    uialert(dbFig, 'Enter valid values 0-1, e.g. 0.4, 0.5, 0.6', 'Bad Input', 'Icon', 'warning');
                    return;
                end
                ch = uiconfirm(dbFig, sprintf(['This runs the evaluation %d time(s) in ' ...
                    'DUAL-STREAM mode (%d samples each) — this can take a long time.\n\nProceed?'], ...
                    numel(vals), nSamp), 'Sweep Sem Min', ...
                    'Options', {'Run Sweep', 'Cancel'}, 'DefaultOption', 2, 'CancelOption', 2, 'Icon', 'question');
                if ~strcmp(ch, 'Run Sweep'), return; end

                injectAPIConfig(tab.UserData.evaluator);
                kStr     = strsplit(strtrim(kValuesField.Value), ',');
                K_values = sort(unique(round(str2double(kStr))));
                K_values = K_values(~isnan(K_values) & K_values >= 1);
                if isempty(K_values), K_values = [1 3 5]; end
                K_values = unique([1, K_values]);   % sweep reports Top-1 → guarantee Top1 exists

                origSemMin = [];
                if isprop(fig.UserData.rockModule, 'semanticOnlyMinSim')
                    origSemMin = fig.UserData.rockModule.semanticOnlyMinSim;
                end
                accs        = nan(1, numel(vals));
                nClassified = nan(1, numel(vals));
                nTotal      = nan(1, numel(vals));
                lines = {'🔬 SEM MIN SWEEP  —  Dual-Stream, end-to-end Top-1 accuracy', ''};
                runBtn.Enable = 'off';  sweepBtn.Enable = 'off';
                nVals     = numel(vals);
                cancelled = false;

                % Progress dialog so the user can watch the sweep: each value runs a
                % full evaluation, and the per-sample callback advances the bar.
                sweepDlg = uiprogressdlg(dbFig, ...
                    'Title',        '🔬 Sem Min Sweep (Dual-Stream)', ...
                    'Message',      'Starting…', ...
                    'Cancelable',   'on', ...
                    'Indeterminate','off', ...
                    'Value',        0);

                for vi = 1:nVals
                    if isvalid(sweepDlg) && sweepDlg.CancelRequested, cancelled = true; break; end
                    if isprop(fig.UserData.rockModule, 'semanticOnlyMinSim')
                        fig.UserData.rockModule.semanticOnlyMinSim = vals(vi);
                    end
                    updateHistory('system', sprintf('🔬 Sweep %d/%d: Sem Min = %.2f …', vi, nVals, vals(vi)));
                    resultsText.Value = [lines, {sprintf('  … running Sem Min = %.2f (%d/%d)', vals(vi), vi, nVals)}];
                    if isvalid(sweepDlg)
                        sweepDlg.Value   = (vi - 1) / nVals;
                        sweepDlg.Message = sprintf('Sem Min = %.2f  (value %d of %d)\nPreparing evaluation…', ...
                            vals(vi), vi, nVals);
                    end
                    drawnow;

                    % Map each value's per-sample progress onto its slice of the bar.
                    sweepProgress = @(idx, total, label, varargin) ...
                        updateSweepProgress(sweepDlg, vi, nVals, idx, total, label, vals(vi));
                    note = '';
                    try
                        res = tab.UserData.evaluator.runFullEvaluation(K_values, true, sweepProgress, false, false);
                        if isfield(res, 'topK') && isfield(res.topK, 'Top1')
                            accs(vi) = res.topK.Top1 * 100;
                        end
                        if isfield(res,'nSuccess'), nClassified(vi) = res.nSuccess; end
                        if isfield(res,'nTests'),   nTotal(vi)      = res.nTests;   end
                        if isfield(res,'nSuccess') && isfield(res,'nTests')
                            if res.nSuccess == 0
                                note = sprintf('   (0/%d classified — all skipped; check LLM/model & dataset)', res.nTests);
                            else
                                note = sprintf('   (%d/%d classified)', res.nSuccess, res.nTests);
                            end
                        end
                    catch ME
                        note = sprintf('   (error: %s)', ME.message);
                        updateHistory('system', sprintf('  ⚠️ Sem Min %.2f failed: %s', vals(vi), ME.message));
                    end
                    % If the user cancelled mid-evaluation, stop before recording a
                    % partial accuracy for this value.
                    if isvalid(sweepDlg) && sweepDlg.CancelRequested
                        cancelled = true; break;
                    end
                    lines{end+1} = sprintf('  Sem Min = %.2f   →   Top-1 = %s%s', vals(vi), ...
                        ternary(isnan(accs(vi)), '(n/a)', sprintf('%.1f%%', accs(vi))), note); %#ok<AGROW>
                    resultsText.Value = lines;
                    if isvalid(sweepDlg), sweepDlg.Value = vi / nVals; end
                    drawnow;
                end

                if isvalid(sweepDlg), close(sweepDlg); end
                if cancelled
                    lines{end+1} = '';
                    lines{end+1} = '⏹ Sweep cancelled by user.';
                    resultsText.Value = lines;
                end
                runBtn.Enable = 'on';
                updateSweepEnable();

                if any(~isnan(accs))
                    [bestAcc, bi] = max(accs);
                    lines{end+1} = '';
                    lines{end+1} = sprintf('★ Best: Sem Min = %.2f  (Top-1 = %.1f%%)', vals(bi), bestAcc);
                    lines{end+1} = '   → set this on the main panel "Sem Min" spinner.';
                elseif ~cancelled
                    lines{end+1} = '';
                    lines{end+1} = '⚠️ No value produced a usable Top-1 result.';
                    lines{end+1} = '   Likely causes: the vision/decision LLM was unreachable, the';
                    lines{end+1} = '   text search index is empty, or every sample was skipped.';
                    lines{end+1} = '   See the System log above and the per-value notes for details.';
                end
                if ~isempty(origSemMin) && isprop(fig.UserData.rockModule, 'semanticOnlyMinSim')
                    fig.UserData.rockModule.semanticOnlyMinSim = origSemMin;  % restore
                end

                % ── Export + visualise the sweep (same methodology as eval export:
                %    a timestamped results folder beside the dataset, writecell tables,
                %    and an exportgraphics PNG figure) ───────────────────────────────
                if any(~isnan(accs))
                    try
                        % Resolve the export base dir exactly like runEvaluationHandler.
                        exportBaseDir = strtrim(exportDirField.Value);
                        if isempty(exportBaseDir), exportBaseDir = fileparts(testFolderField.Value); end
                        if isempty(exportBaseDir), exportBaseDir = pwd; end
                        if ~exist(exportBaseDir, 'dir'), mkdir(exportBaseDir); end

                        modelLabel = regexprep(fig.UserData.model, '[\\/:*?"<>| ]', '_');
                        dsName = '';
                        if isfield(fig.UserData, 'loadedDatabaseName'), dsName = fig.UserData.loadedDatabaseName; end
                        dsLabel = regexprep(dsName, '[\\/:*?"<>| ]', '_');
                        stamp   = datestr(now, 'yyyymmdd_HHMMSS');
                        if isempty(dsLabel)
                            baseName = sprintf('sweep_SemMin_%s_DualStream_%s', modelLabel, stamp);
                        else
                            baseName = sprintf('sweep_SemMin_%s_%s_DualStream_%s', modelLabel, dsLabel, stamp);
                        end
                        outDir = fullfile(exportBaseDir, baseName);
                        cv = 2;
                        while exist(outDir, 'dir')
                            outDir = fullfile(exportBaseDir, sprintf('%s_v%d', baseName, cv)); cv = cv + 1;
                        end
                        if ~exist(outDir, 'dir'), mkdir(outDir); end

                        % Build the per-value table (Sem Min, Top-1 %, Classified, Total).
                        hdr  = {'Sem Min', 'Top-1 (%)', 'Classified', 'Total'};
                        data = cell(nVals, 4);
                        for vt = 1:nVals
                            data{vt,1} = vals(vt);
                            if isnan(accs(vt)), data{vt,2} = 'n/a'; else, data{vt,2} = round(accs(vt), 2); end
                            if isnan(nClassified(vt)), data{vt,3} = ''; else, data{vt,3} = nClassified(vt); end
                            if isnan(nTotal(vt)),      data{vt,4} = ''; else, data{vt,4} = nTotal(vt);      end
                        end
                        sheet = [hdr; data];
                        [bestAccX, biX] = max(accs);

                        % .xlsx (writecell — identical methodology to exportEvalToExcel).
                        xlsxPath = fullfile(outDir, sprintf('%s.xlsx', baseName));
                        csvPath  = fullfile(outDir, sprintf('%s.csv',  baseName));
                        pngPath  = fullfile(outDir, sprintf('%s.png',  baseName));
                        okXlsx = false;
                        try
                            writecell(sheet, xlsxPath, 'Sheet', 'Sem Min Sweep');
                            writecell({ ...
                                'Metric', 'Value'; ...
                                'Mode', 'Dual-Stream'; ...
                                'Best Sem Min', vals(biX); ...
                                'Best Top-1 (%)', round(bestAccX, 2); ...
                                'CNN weight (Dual-Stream)', fig.UserData.dualStreamWeight; ...
                                'Decision model', fig.UserData.model; ...
                                'K values', mat2str(K_values); ...
                                'Timestamp', stamp}, ...
                                xlsxPath, 'Sheet', 'Summary', 'WriteMode', 'overwritesheet');
                            okXlsx = true;
                        catch ME_x
                            updateHistory('system', sprintf('⚠️ Sweep .xlsx export failed: %s', ME_x.message));
                        end
                        try, writecell(sheet, csvPath); catch, end   % .csv companion

                        % Visualise (visible figure) + save .png (exportgraphics, 200 dpi).
                        try, plotSemMinSweepCurve(vals, accs, pngPath); catch, end

                        lines{end+1} = '';
                        lines{end+1} = '💾 Saved sweep results to:';
                        lines{end+1} = sprintf('   %s', outDir);
                        updateHistory('system', sprintf('💾 Sweep exported to: %s', outDir));
                        uialert(dbFig, sprintf(['Sweep results saved to:\n%s\n\n' ...
                            '• %s.xlsx%s\n• %s.csv\n• %s.png  (also shown on screen)'], ...
                            outDir, baseName, ternary(okXlsx, '', '  (failed)'), baseName, baseName), ...
                            'Sweep Exported', 'Icon', 'success');
                    catch ME_exp
                        updateHistory('system', sprintf('⚠️ Sweep export failed: %s', ME_exp.message));
                    end
                end

                resultsText.Value = lines;
                updateHistory('system', '🔬 Sem Min sweep complete.');
            end

            % Per-sample progress update for the Sem Min sweep dialog. Maps the
            % current value's sample progress onto its slice of the overall bar.
            % MUST return a logical: the evaluator captures it as a stop flag, so a
            % void function would make every callback attempt throw (callback never
            % runs). Returning true (on Cancel) stops the running evaluation at once.
            function stop = updateSweepProgress(dlg, vi, nVals, idx, total, label, semVal)
                stop = false;
                if isempty(dlg) || ~isvalid(dlg), return; end
                if dlg.CancelRequested, stop = true; end
                if nargin < 5 || isempty(total) || total <= 0, total = 1; end
                frac = max(0, min(1, idx / total));
                dlg.Value = max(0, min(1, ((vi - 1) + frac) / nVals));
                if nargin >= 6 && ~isempty(label)
                    dlg.Message = sprintf('Sem Min = %.2f  (value %d of %d)\nSample %d/%d:  %s', ...
                        semVal, vi, nVals, idx, total, char(label));
                else
                    dlg.Message = sprintf('Sem Min = %.2f  (value %d of %d)\nSample %d/%d', ...
                        semVal, vi, nVals, idx, total);
                end
                drawnow limitrate;
            end

            function runEvaluationHandler()
                if isempty(tab.UserData.evaluator)
                    uialert(dbFig, 'Load a test dataset first.', 'No Dataset', 'Icon', 'warning');
                    return;
                end

                try
                    decisionModelLabel.Text = fig.UserData.model;
                    injectAPIConfig(tab.UserData.evaluator);

                    % Refresh read-only info label with ALL current main GUI values
                    if isfield(tab.UserData, 'mainParamsInfoLabel') && ...
                            isvalid(tab.UserData.mainParamsInfoLabel)
                        tab.UserData.mainParamsInfoLabel.Text = buildEvalParamsStr();
                    end


                    % ── Parse K values ────────────────────────────────────────────
                    kStr     = strsplit(strtrim(kValuesField.Value), ',');
                    K_values = cellfun(@(s) round(str2double(strtrim(s))), kStr);
                    K_values = sort(unique(K_values(~isnan(K_values) & K_values >= 1)));
                    if isempty(K_values)
                        uialert(dbFig, ...
                            'Invalid K values. Enter comma-separated positive integers, e.g.  1,3,5', ...
                            'Bad Input', 'Icon', 'warning');
                        return;
                    end

                    useDualStream = contains(searchModeDropdown.Value, 'Dual-Stream');
                    usePureCNN    = contains(searchModeDropdown.Value, 'Pure CNN');
                    usePureLLM    = contains(searchModeDropdown.Value, 'Pure LLM');

                    % Block a semantic-mode batch when the embedding model doesn't
                    % match the database — otherwise Dual-Stream silently falls back
                    % to Visual-Only and the report would be mislabeled.
                    if useDualStream || usePureLLM
                        ciE_ = fig.UserData.rockModule.checkEmbeddingConsistency();
                        if ciE_.checked && (~ciE_.dimMatch || ~ciE_.spaceMatch)
                            if ~ciE_.dimMatch
                                whyE_ = sprintf(['the embedding model produces %d-dim vectors but ' ...
                                    'the database''s text index is %d-dim'], ciE_.queryDim, ciE_.storedDim);
                            else
                                whyE_ = sprintf(['the embedding model differs from the one used to ' ...
                                    'build the database (self-similarity %.2f, should be ~1.00) — ' ...
                                    'semantic retrieval would be garbage'], ciE_.selfCosine);
                            end
                            uialert(dbFig, sprintf([ ...
                                'Cannot run a %s evaluation: %s.\n\n' ...
                                'The semantic stream would be wrong on every sample (Dual-Stream would ' ...
                                'silently become Visual-Only, giving mislabeled results).\n\n' ...
                                'Fix it first: Manage tab → "Rebuild Text Embeddings" with the current ' ...
                                'model, or set the Embedding Model (Settings → Connection) to match.'], ...
                                ternary(usePureLLM,'Pure LLM','Dual-Stream'), whyE_), ...
                                'Embedding Model Mismatch', 'Icon', 'error');
                            return;
                        end
                    end

                    if usePureLLM
                        modeStr        = 'Pure LLM';
                        modeFolderName = 'PureLLM';
                    elseif useDualStream
                        modeStr        = 'Dual-Stream';
                        modeFolderName = 'DualStream';
                    elseif usePureCNN
                        modeStr        = 'Pure CNN';
                        modeFolderName = 'PureCNN';
                    else
                        modeStr        = 'Visual Only (CNN+LLM)';
                        modeFolderName = 'VisualOnly';
                    end

                    % Build output folder name from MODEL + (DATASET) + MODE +
                    % TIMESTAMP so each run is uniquely identifiable. The dataset
                    % component is the name of the loaded rock database and is only
                    % included when a database .mat file was loaded — if the
                    % database was built in-session it is omitted. Sanitize every
                    % component: replace characters invalid in folder names with
                    % underscores.
                    modelLabel   = regexprep(fig.UserData.model, '[\\/:*?"<>| ]', '_');
                    if isempty(modelLabel), modelLabel = 'NoLLM'; end   % offline / no model selected
                    testFolder   = testFolderField.Value;
                    dsName       = '';
                    if isfield(fig.UserData, 'loadedDatabaseName')
                        dsName = fig.UserData.loadedDatabaseName;
                    end
                    datasetLabel = regexprep(dsName, '[\\/:*?"<>| ]', '_');

                    stamp = datestr(now, 'yyyymmdd_HHMMSS');
                    if isempty(datasetLabel)
                        baseName = sprintf('result_%s_%s_%s', ...
                            modelLabel, modeFolderName, stamp);
                    else
                        baseName = sprintf('result_%s_%s_%s_%s', ...
                            modelLabel, datasetLabel, modeFolderName, stamp);
                    end

                    % Resolve the export base directory: user selection first,
                    % else the parent of the test folder (beside it), else pwd.
                    exportBaseDir = strtrim(exportDirField.Value);
                    if isempty(exportBaseDir)
                        exportBaseDir = fileparts(testFolder);
                    end
                    if isempty(exportBaseDir)
                        exportBaseDir = pwd;
                    end
                    if ~exist(exportBaseDir, 'dir')
                        mkdir(exportBaseDir);
                    end
                    exportDirField.Value = exportBaseDir;

                    % If a folder with this exact name already exists, append _v2, _v3, …
                    outDir  = fullfile(exportBaseDir, baseName);
                    counter = 2;
                    while exist(outDir, 'dir')
                        outDir  = fullfile(exportBaseDir, sprintf('%s_v%d', baseName, counter));
                        counter = counter + 1;
                    end
                    if ~exist(outDir, 'dir'), mkdir(outDir); end

                    tab.UserData.lastOutputDir = outDir;


                    colorW_ = 0.30;
                    if isfield(fig.UserData, 'colorWeightSpinner') && ...
                            isvalid(fig.UserData.colorWeightSpinner)
                        colorW_ = fig.UserData.colorWeightSpinner.Value;
                    end
                    if fig.UserData.multiCNNMode && ~isempty(fig.UserData.activeModels)
                        cnnLogStr_ = sprintf('Multi-CNN [%s]', ...
                            strjoin(fig.UserData.activeModels, '+'));
                    else
                        cnnLogStr_ = sprintf('Single CNN [%s]', ...
                            fig.UserData.cnnDropdown.Value);
                    end

                    updateHistory('system', sprintf( ...
                        ['🚀 Starting evaluation [%s]\n' ...
                        '   🏆 Decision Model  (LLM1): %s  [%s]\n' ...
                        '   🔍 Description Model (LLM2): %s\n' ...
                        '   🔷 CNN Pipeline: %s  |  Color Weight: %.2f\n' ...
                        '   🖼️  Image Delivery: %s  |  K=%d  |  LLM Cand=%d  |  MinSim=%.2f'], ...
                        modeStr, fig.UserData.model, upper(fig.UserData.apiType), ...
                        ternary(useDualStream, descModelDropdown.Value, ...
                        '(not used — Visual/Pure CNN mode)'), ...
                        cnnLogStr_, colorW_, ...
                        fig.UserData.visionImageMode, ...
                        fig.UserData.rockRetrievalK, ...
                        fig.UserData.rockReferenceImageCount, ...
                        fig.UserData.rockSimilarityThreshold));

                    % ── Dump every run parameter to a .txt in the output dir ──────
                    try
                        writeEvalParamsTxt( ...
                            fullfile(outDir, 'evaluation_parameters.txt'), ...
                            testFolder, datasetLabel, modeStr, cnnLogStr_, ...
                            colorW_, K_values, useDualStream, usePureCNN, outDir);
                    catch ME_param
                        updateHistory('system', sprintf( ...
                            '⚠️  Could not write parameters .txt: %s', ME_param.message));
                    end

                    runBtn.Enable        = 'off';
                    runBtn.Text          = '⏳ Running...';
                    viewDetailBtn.Enable = 'off';
                    exportBtn.Enable     = 'off';
                    drawnow;


                    % ── Progress figure ───────────────────────────────────────
                    progFig = uifigure('Name', 'Evaluation Progress', ...
                        'Position', [400 250 1100 580], 'Resize', 'on');
                    movegui(progFig, 'center');
                    progFig.Color = [0.13 0.13 0.15];

                    pg_outer = uigridlayout(progFig, [1 1]);
                    pg_outer.Padding         = [12 12 12 12];
                    pg_outer.BackgroundColor = [0.13 0.13 0.15];

                    % ── Optimized 7-row layout (removed redundant row 2) ─────────────
                    % Rows: title | model_info | sample_name | lbl_row1 | axes_row1 |
                    %       fraction | cancel
                    pg_inner = uigridlayout(pg_outer, [7 1]);
                    pg_inner.RowHeight       = {30, 22, 22, 18, '1x', 22, 46};
                    pg_inner.RowSpacing      = 4;
                    pg_inner.Padding         = [0 0 0 0];
                    pg_inner.BackgroundColor = [0.13 0.13 0.15];

                    % Row 1 – Title
                    pg_titleLbl = uilabel(pg_inner, ...
                        'Text', '📊  Evaluation in Progress', ...
                        'FontSize', 14, 'FontWeight', 'bold', ...
                        'HorizontalAlignment', 'center', ...
                        'FontColor', [0.85 0.9 1], ...
                        'BackgroundColor', [0.13 0.13 0.15]);
                    pg_titleLbl.Layout.Row = 1;

                    % Row 2 – Model info
                    modelInfoStr = sprintf( ...
                        '🏆 LLM1 (Decision): %s     🔍 LLM2 (Description): %s', ...
                        fig.UserData.model, ...
                        ternaryHelper(useDualStream, descModelDropdown.Value, ...
                        ternaryHelper(usePureCNN, 'N/A — Pure CNN (no LLM)', 'N/A — Visual Only')));
                    pg_modelLbl = uilabel(pg_inner, ...
                        'Text', modelInfoStr, ...
                        'FontSize', 9, 'HorizontalAlignment', 'center', ...
                        'FontColor', [0.6 0.75 1], ...
                        'BackgroundColor', [0.13 0.13 0.15]);
                    pg_modelLbl.Layout.Row = 2;

                    % Row 3 – Sample name
                    pg_sampleLbl = uilabel(pg_inner, ...
                        'Text', 'Preparing...', ...
                        'FontSize', 10, 'FontWeight', 'bold', ...
                        'HorizontalAlignment', 'center', ...
                        'FontColor', [0.85 0.85 0.9], ...
                        'WordWrap', 'on', ...
                        'BackgroundColor', [0.13 0.13 0.15]);
                    pg_sampleLbl.Layout.Row = 3;

                    % Row 4 – Label for retrieval results
                    pg_lblRow1 = uilabel(pg_inner, ...
                        'Text', 'CNN retrieval order  (green border = LLM winner)', ...
                        'FontSize', 9, 'FontWeight', 'bold', ...
                        'FontColor', [0.5 0.6 0.9], ...
                        'HorizontalAlignment', 'center', ...
                        'BackgroundColor', [0.13 0.13 0.15]);
                    pg_lblRow1.Layout.Row = 4;

                    % Row 5 – Retrieval composite axes
                    pg_row1CompositeAx = uiaxes(pg_inner, ...
                        'XTick', [], 'YTick', [], 'Box', 'on', ...
                        'Color',  [0.18 0.18 0.22], ...
                        'XColor', [0.3 0.35 0.5], ...
                        'YColor', [0.3 0.35 0.5]);
                    pg_row1CompositeAx.Layout.Row = 5;
                    axtoolbar(pg_row1CompositeAx, {});
                    title(pg_row1CompositeAx, 'Waiting for first image...', ...
                        'FontSize', 9, 'Color', [0.45 0.52 0.75]);

                    % Row 6 – Fraction label
                    pg_fracLbl = uilabel(pg_inner, ...
                        'Text', '0 / 0', ...
                        'FontSize', 10, 'HorizontalAlignment', 'center', ...
                        'FontColor', [0.55 0.55 0.6], ...
                        'BackgroundColor', [0.13 0.13 0.15]);
                    pg_fracLbl.Layout.Row = 6;

                    % Row 7 – Cancel button
                    cancelRequested = false;
                    cancelBtn = uibutton(pg_inner, 'push', 'Text', 'Cancel', ...
                        'BackgroundColor', [0.7 0.25 0.25], 'FontColor', [1 1 1], ...
                        'FontSize', 12, 'FontWeight', 'bold');
                    cancelBtn.Layout.Row      = 7;
                    cancelBtn.ButtonPushedFcn = @(~,~) requestCancel();

                    drawnow;

                    progressCallback = @(idx, total, label, queryImg, origImgs, llmImgs, winnerImg, compositeImg) ...
                        updateEvalProgressWithImages(idx, total, label, queryImg, origImgs, llmImgs, winnerImg, compositeImg);

                    % Apply the current Dual-Stream tuning to the module.
                    if ~isempty(fig.UserData.rockModule)
                        if isfield(fig.UserData,'semanticOnlyMinSim') && ...
                                isprop(fig.UserData.rockModule,'semanticOnlyMinSim')
                            fig.UserData.rockModule.semanticOnlyMinSim = fig.UserData.semanticOnlyMinSim;
                        end
                        if isfield(fig.UserData,'dualStreamWeight') && ...
                                isprop(fig.UserData.rockModule,'dualStreamWeight')
                            fig.UserData.rockModule.dualStreamWeight = fig.UserData.dualStreamWeight;
                        end
                    end

                    % ── Run evaluation ────────────────────────────────────────────
                    results = tab.UserData.evaluator.runFullEvaluation(...
                        K_values, useDualStream, progressCallback, usePureCNN, usePureLLM);

                    if isvalid(progFig), close(progFig); end

                    report = tab.UserData.evaluator.generateTextReport();
                    resultsText.Value    = report;
                    viewDetailBtn.Enable = 'on';
                    exportBtn.Enable     = 'on';

                    % ── Auto-export the Excel workbook into the results folder ────
                    try
                        [~, runLabel_] = fileparts(outDir);
                        autoXlsxPath = fullfile(outDir, ...
                            sprintf('eval_results_%s.xlsx', runLabel_));
                        exportEvalToExcel(tab.UserData.evaluator.evaluationResults, ...
                            runLabel_, outDir, autoXlsxPath);
                    catch ME_xlsx
                        updateHistory('system', sprintf( ...
                            '⚠️  Could not auto-export Excel: %s', ME_xlsx.message));
                    end

                    if includeVisualsCheckbox.Value
                        tab.UserData.evaluator.generateAllVisualizations(outDir);
                        uialert(dbFig, sprintf('All figures saved to:\n%s', outDir), ...
                            'Visualizations Complete', 'Icon', 'success');
                    end
                    tab.UserData.evaluator.generateDashboardFigure();

                    if results.nSkipped > 0
                        uialert(dbFig, ...
                            sprintf(['%d of %d samples were skipped or failed.\n\n' ...
                            'Reasons include: below similarity threshold, LLM parse failed,\n' ...
                            'or file missing.\n\nSee results text for details.'], ...
                            results.nSkipped, results.nTests), ...
                            'Partial Results', 'Icon', 'warning');
                    end

                    pg_topKFlds = fieldnames(results.topK);
                    if ~isempty(pg_topKFlds)
                        pg_fld    = pg_topKFlds{1};
                        pg_kNum   = str2double(regexp(pg_fld, '\d+', 'match', 'once'));
                        pg_accStr = sprintf('Top-%d=%.2f%%', pg_kNum, results.topK.(pg_fld)*100);
                    else
                        pg_accStr = 'N/A';
                    end
                    updateHistory('system', sprintf( ...
                        ['✓ Evaluation done [%s]\n' ...
                        '   🏆 LLM1 (Decision):     %s\n' ...
                        '   🔍 LLM2 (Description):  %s\n' ...
                        '   %d/%d samples  |  MAP=%.4f  |  %s'], ...
                        modeStr, fig.UserData.model, ...
                        ternary(useDualStream, descModelDropdown.Value, '(not used)'), ...
                        results.nSuccess, results.nTests, results.MAP, pg_accStr));

                catch ME
                    if exist('progFig','var') && isvalid(progFig), close(progFig); end
                    uialert(dbFig, sprintf('Evaluation failed:\n\n%s', ME.message), ...
                        'Error', 'Icon', 'error');
                    errorLogLabel.Text = sprintf('Error: %s', ME.message);
                end

                runBtn.Enable = 'on';
                runBtn.Text   = '▶  Run Evaluation';

                % =====================================================================
                %  NESTED HELPERS (inside runEvaluationHandler)
                % =====================================================================

                function requestCancel()
                    cancelRequested           = true;
                    cancelBtn.Text            = 'Cancelling...';
                    cancelBtn.Enable          = 'off';
                    cancelBtn.BackgroundColor = [0.6 0.6 0.6];
                end

                % ── Main progress callback ────────────────────────────────────────────
                % row2LabelInit, useDualStream, usePureCNN captured from enclosing scope.

                function shouldCancel = updateEvalProgressWithImages( ...
                        idx, total, label, queryImg, origImgs, llmImgs, winnerImg, compositeImg)

                    shouldCancel = false;
                    if ~isvalid(progFig), shouldCancel = true; return; end
                    if cancelRequested,   shouldCancel = true; return; end

                    if nargin < 6, llmImgs    = {};  end
                    if nargin < 7, winnerImg  = [];  end
                    if nargin < 8, compositeImg = []; end

                    isPhase1 = isempty(llmImgs);

                    % ── Update text labels ─────────────────────────────────────────
                    pg_sampleLbl.Text = sprintf('[%d / %d]  %s', idx, total, label);
                    pg_fracLbl.Text   = sprintf('%d of %d samples', idx, total);

                    % ── Display pre-built composite (same visual as single classification) ──
                    if isvalid(pg_row1CompositeAx) && ~isempty(compositeImg)
                        try
                            imshow(compositeImg, 'Parent', pg_row1CompositeAx);
                            axis(pg_row1CompositeAx, 'image');

                            if isPhase1
                                topSim = 0;
                                if ~isempty(origImgs), topSim = origImgs{1}.similarity; end
                                title(pg_row1CompositeAx, ...
                                    sprintf('CNN retrieval  (top sim=%.3f)', topSim), ...
                                    'FontSize', 8, 'Color', [0.5 0.6 0.9]);
                                pg_lblRow1.Text      = 'CNN retrieval order  (amber bracket = LLM window)';
                                pg_lblRow1.FontColor = [0.5 0.6 0.9];
                            else
                                % Determine winner label
                                winnerLabel = '';
                                if ~isempty(llmImgs), winnerLabel = llmImgs{1}.label; end

                                % Find winner rank in origImgs for the title
                                winnerIdx = 0;
                                for ci_ = 1:numel(origImgs)
                                    if strcmpi(strtrim(origImgs{ci_}.label), strtrim(winnerLabel)) || ...
                                            contains(lower(strtrim(origImgs{ci_}.label)), lower(strtrim(winnerLabel))) || ...
                                            contains(lower(strtrim(winnerLabel)), lower(strtrim(origImgs{ci_}.label)))
                                        winnerIdx = ci_;
                                        break;
                                    end
                                end
                                topSim = 0;
                                if ~isempty(origImgs), topSim = origImgs{1}.similarity; end

                                if winnerIdx > 0
                                    title(pg_row1CompositeAx, ...
                                        sprintf('✓  Winner: %s  (rank #%d, sim=%.3f)', ...
                                        winnerLabel, winnerIdx, topSim), ...
                                        'FontSize', 8, 'Color', [0.25 0.95 0.4]);
                                    pg_lblRow1.Text      = sprintf('✓  LLM Decision: %s', winnerLabel);
                                    pg_lblRow1.FontColor = [0.3 0.92 0.4];
                                else
                                    title(pg_row1CompositeAx, ...
                                        sprintf('Winner: %s  (not in retrieval preview)', winnerLabel), ...
                                        'FontSize', 8, 'Color', [1.0 0.7 0.1]);
                                    pg_lblRow1.Text      = sprintf('⚠  Winner: %s  (not shown in tiles)', winnerLabel);
                                    pg_lblRow1.FontColor = [1.0 0.7 0.1];
                                end
                            end
                        catch
                        end
                    end

                    drawnow limitrate;
                end

                % ── Build side-by-side composite for the progress window ─────────────
                % Query (red border) on the left, candidates (blue/green) to the right.
                % winnerIdx: index in candImgs that gets a GREEN border (0 = none).


            end  % runEvaluationHandler
            % =========================================================================
            function exportResultsHandler()
                if isempty(tab.UserData.evaluator) || ...
                        isempty(tab.UserData.evaluator.evaluationResults) || ...
                        ~isfield(tab.UserData.evaluator.evaluationResults, 'topK')
                    uialert(dbFig, 'No results to export. Run evaluation first.', ...
                        'Nothing to Export', 'Icon', 'warning');
                    return;
                end

                % Use the same parameter-based label as the output folder so
                % exported files are immediately identifiable.
                apiLabel_  = upper(fig.UserData.apiType);
                modelLabel_= regexprep(fig.UserData.model, '[\\/:*?"<>| ]', '_');
                if isfield(tab.UserData, 'lastOutputDir') && ~isempty(tab.UserData.lastOutputDir)
                    [~, runLabel] = fileparts(tab.UserData.lastOutputDir);
                else
                    runLabel = sprintf('%s_%s', apiLabel_, modelLabel_);
                end
                fmt = exportFormatDropdown.Value;


                % Use the folder created during evaluation so all files stay together.
                % Falls back to current directory if user presses Export without running first.
                if isfield(tab.UserData, 'lastOutputDir') && ~isempty(tab.UserData.lastOutputDir)
                    exportDir = tab.UserData.lastOutputDir;
                else
                    exportDir = pwd;
                end
                if ~exist(exportDir, 'dir'), mkdir(exportDir); end

                try
                    if strcmp(fmt, '.mat only')
                        defaultMatPath = fullfile(exportDir, sprintf('eval_results_%s.mat', runLabel));
                        [file, path] = uiputfile('*.mat', 'Save Evaluation Results', defaultMatPath);
                        if ~isequal(file, 0)
                            figure(dbFig);
                            tab.UserData.evaluator.exportResults(fullfile(path, file));
                            updateHistory('system', sprintf('✓ Saved .mat: %s', fullfile(path, file)));
                            uialert(dbFig, sprintf('Saved successfully:\n%s', fullfile(path, file)), ...
                                'Exported', 'Icon', 'success');
                        end

                    elseif strcmp(fmt, '.xlsx only')
                        exportEvalToExcel(tab.UserData.evaluator.evaluationResults, runLabel, exportDir);
                    else  % Both (.mat + .xlsx)
                        defaultMatPath = fullfile(exportDir, sprintf('eval_results_%s.mat', runLabel));
                        [file, path] = uiputfile('*.mat', 'Save .mat Results', defaultMatPath);
                        if ~isequal(file, 0)
                            figure(dbFig);
                            tab.UserData.evaluator.exportResults(fullfile(path, file));
                            updateHistory('system', sprintf('✓ Saved .mat: %s', fullfile(path, file)));
                        end
                        exportEvalToExcel(tab.UserData.evaluator.evaluationResults, runLabel, exportDir);
                    end

                catch ME
                    uialert(dbFig, sprintf('Export failed:\n%s', ME.message), ...
                        'Export Error', 'Icon', 'error');
                end
            end
            % =========================================================================
            function injectAPIConfig(evaluator)
                if isempty(evaluator), return; end

                % LLM2 (description model): use the dedicated Evaluation tab dropdown.
                % This allows a different vision model for Dual-Stream description generation
                % independent of the decision model — mirrors the single-image classifier
                % which uses fig.UserData.visionModel for the sanity check model.
                selectedDescModel = descModelDropdown.Value;
                if isempty(selectedDescModel) || ...
                        strcmp(selectedDescModel, '(no vision model found)')
                    selectedDescModel = fig.UserData.visionModel;
                end
                if isempty(selectedDescModel) || ...
                        strcmp(selectedDescModel, '(no vision model found)')
                    selectedDescModel = fig.UserData.model;
                end

                decisionModel = fig.UserData.model;

                evaluator.setAPIConfig( ...
                    fig.UserData.apiType, ...
                    fig.UserData.apiUrl, ...
                    fig.UserData.cloudChatUrl, ...
                    fig.UserData.apiKey, ...
                    selectedDescModel, ...              % LLM2: description model from dropdown
                    fig.UserData.httpOptions, ...
                    decisionModel, ...                  % LLM1: decision model (chat model)
                    fig.UserData.modelOptions, ...
                    fig.UserData.rockSimilarityThreshold, ...
                    fig.UserData.rockAmbiguityTolerance, ...
                    fig.UserData.rockReferenceImageCount, ...
                    fig.UserData.rockRetrievalK, ...
                    fig.UserData.multiCNNMode, ...      % ← was missing: multi-CNN pipeline flag
                    fig.UserData.visionImageMode);      % ← was missing: image delivery mode
            end
            % =========================================================================
            function updatePreflightLabel()
                decisionModelLabel.Text = fig.UserData.model;

                if isempty(tab.UserData.evaluator)
                    preflightLabel.Text      = 'Load a test dataset to begin.';
                    preflightLabel.FontColor = [0.5 0.5 0.5];
                    return;
                end

                isPureCNN_now     = contains(searchModeDropdown.Value, 'Pure CNN');
                isPureLLM_now     = contains(searchModeDropdown.Value, 'Pure LLM');
                useDualStream_now = contains(searchModeDropdown.Value, 'Dual-Stream');

                % Pure LLM relies on the SEMANTIC stream (LLM descriptions + text
                % index), so its preflight requirements match Dual-Stream.
                [passed, report] = tab.UserData.evaluator.runPreflightChecks( ...
                    useDualStream_now || isPureLLM_now);

                % No-LLM runs — Pure CNN, and Visual-Only with LLM Candidates = 0
                % (the engine skips the LLM decision step, mirroring the main GUI) —
                % must not be blocked by missing models: remove LLM-related errors.
                noLLMRun_ = isPureCNN_now || (~isPureLLM_now && ~useDualStream_now && ...
                    fig.UserData.rockReferenceImageCount < 1);
                if noLLMRun_
                    llmRelated = cellfun(@(e) ...
                        contains(lower(e), 'vision model') || ...
                        contains(lower(e), 'chat model')   || ...
                        contains(lower(e), 'api key')       || ...
                        contains(lower(e), 'llm')           || ...
                        contains(lower(e), 'text search index') || ...
                        contains(lower(e), 'llm description'), ...
                        report.errors);
                    report.errors = report.errors(~llmRelated);
                    passed = isempty(report.errors);
                end

                if passed && isempty(report.warnings)
                    preflightLabel.Text      = '✅  All checks passed — ready to run.';
                    preflightLabel.FontColor = [0 0.55 0.1];
                elseif passed
                    preflightLabel.Text      = sprintf('⚠️  Ready (with %d warning(s)).', ...
                        length(report.warnings));
                    preflightLabel.FontColor = [0.75 0.5 0];
                else
                    preflightLabel.Text      = sprintf('❌  Not ready: %s', report.errors{1});
                    preflightLabel.FontColor = [0.8 0.1 0.1];
                end
            end

            % =========================================================================
            function viewDetailedResults()
                if isempty(tab.UserData.evaluator) || ...
                        isempty(tab.UserData.evaluator.evaluationResults) || ...
                        ~isfield(tab.UserData.evaluator.evaluationResults, 'topK')
                    uialert(dbFig, 'No results to show. Run evaluation first.', ...
                        'No Results', 'Icon', 'warning');
                    return;
                end

                detailFig = uifigure('Name', 'Evaluation Charts & Tables — last run', ...
                    'Position', [100 100 1200 800]);
                movegui(detailFig, 'center');
                vd_tg = uitabgroup(detailFig, 'Position', [10 10 1180 780]);
                vd_r  = tab.UserData.evaluator.evaluationResults;

                % Lead with the chart tabs so a plot is visible immediately, then the
                % tables and the error log.
                vd_createConfusionTab(vd_tg,  vd_r);
                vd_createSimilarityTab(vd_tg, vd_r);
                vd_createPerClassTab(vd_tg,   vd_r);
                if isfield(vd_r,'errorLog') && ~isempty(vd_r.errorLog)
                    vd_createErrorLogTab(vd_tg, vd_r);
                end

                fmApplyTheme(detailFig);   % cohesive light theme

                function vd_createPerClassTab(tg_, r_)
                    t_ = uitab(tg_, 'Title', 'Per-Class Metrics');
                    pc_flds = fieldnames(r_.perClassRecall);
                    if isempty(pc_flds)
                        uilabel(t_, 'Text', 'No per-class data available.', ...
                            'Position', [20 20 400 30], 'FontSize', 12);
                        return;
                    end
                    pc_rm     = r_.perClassRecall.(pc_flds{1});
                    pc_cls    = keys(pc_rm);
                    pc_nCols  = 1 + length(pc_flds);
                    pc_hdrs   = [{'Rock Type'}, ...
                        cellfun(@(f) [f ' Recall'], pc_flds, 'UniformOutput', false)];
                    pc_data   = cell(length(pc_cls), pc_nCols);
                    for pc_ci = 1:length(pc_cls)
                        pc_data{pc_ci, 1} = pc_cls{pc_ci};
                        for pc_fi = 1:length(pc_flds)
                            pc_m = r_.perClassRecall.(pc_flds{pc_fi});
                            pc_data{pc_ci, pc_fi+1} = ternary( ...
                                isKey(pc_m, pc_cls{pc_ci}), ...
                                sprintf('%.2f%%', pc_m(pc_cls{pc_ci}) * 100), '—');
                        end
                    end
                    uitable(t_, 'Data', pc_data, 'ColumnName', pc_hdrs, ...
                        'ColumnWidth', repmat({130}, 1, pc_nCols), ...
                        'RowName', [], 'Position', [20 20 1140 740]);
                end

                function vd_createConfusionTab(tg_, r_)
                    t_  = uitab(tg_, 'Title', 'Confusion Matrix');
                    ax_ = uiaxes(t_, 'Position', [50 50 1100 700]);
                    if isempty(r_.confusionTier2.categories)
                        title(ax_, 'No Tier 2 data available.', 'FontSize', 12); return;
                    end
                    imagesc(ax_, r_.confusionTier2.normalizedMatrix);
                    colorbar(ax_); colormap(ax_, flipud(hot));
                    cm_cats = r_.confusionTier2.categories;
                    ax_.XTick = 1:length(cm_cats); ax_.XTickLabel = cm_cats;
                    ax_.YTick = 1:length(cm_cats); ax_.YTickLabel = cm_cats;
                    xlabel(ax_, 'Predicted'); ylabel(ax_, 'True');
                    title(ax_, 'Tier 2 Confusion Matrix (Normalised)', 'FontSize', 14);
                end

                function vd_createSimilarityTab(tg_, r_)
                    t_  = uitab(tg_, 'Title', 'Similarity Analysis');
                    ax_ = uiaxes(t_, 'Position', [50 50 1100 700]);
                    hasCorrect   = isfield(r_,'similarityDist') && ~isempty(r_.similarityDist.correctScores);
                    hasIncorrect = isfield(r_,'similarityDist') && ~isempty(r_.similarityDist.incorrectScores);
                    if ~hasCorrect && ~hasIncorrect
                        title(ax_, ['No similarity data — retrieval produced no scored matches ' ...
                            '(e.g. Pure-LLM mode, or too few samples).'], 'FontSize', 12);
                        return;
                    end
                    hold(ax_, 'on');
                    leg_ = {};
                    if hasCorrect
                        histogram(ax_, r_.similarityDist.correctScores, 40, ...
                            'FaceColor', [0.2 0.7 0.3], 'FaceAlpha', 0.65, 'EdgeColor', 'none');
                        leg_{end+1} = 'Correct';
                    end
                    if hasIncorrect
                        histogram(ax_, r_.similarityDist.incorrectScores, 40, ...
                            'FaceColor', [0.8 0.2 0.2], 'FaceAlpha', 0.65, 'EdgeColor', 'none');
                        leg_{end+1} = 'Incorrect';
                    end
                    xline(ax_, r_.similarityDist.optimalThreshold, '--k', 'LineWidth', 2);
                    leg_{end+1} = 'Optimal Threshold';
                    legend(ax_, leg_);
                    xlabel(ax_, 'Similarity Score'); ylabel(ax_, 'Frequency');
                    title(ax_, sprintf( ...
                        'Similarity Distribution  |  AUC=%.3f  |  Threshold=%.3f  (F1=%.3f)', ...
                        r_.similarityDist.AUC, ...
                        r_.similarityDist.optimalThreshold, ...
                        r_.similarityDist.maxF1), 'FontSize', 12);
                end

                function vd_createErrorLogTab(tg_, r_)
                    t_    = uitab(tg_, 'Title', sprintf('Error Log (%d)', length(r_.errorLog)));
                    area_ = uitextarea(t_, 'Editable', 'off', ...
                        'FontName', 'Courier New', 'FontSize', 10, ...
                        'Position', [20 20 1140 740]);
                    area_.Value = r_.errorLog(:);
                end
            end

            % =========================================================================
            function generateEvalVisualizations(results, outDir)
                if isempty(results) || ~isfield(results, 'topK')
                    uialert(dbFig, 'No evaluation results to visualize.', 'No Data');
                    return;
                end

                % outDir is passed in from runEvaluationHandler (named by API + model + mode).
                % Fall back to the legacy name if called without an argument.
                if nargin < 2 || isempty(outDir)
                    outDir = 'evaluation_figures';
                end
                if ~exist(outDir, 'dir'), mkdir(outDir); end

                if isfield(results,'fineGrainedConfusion') && ~isempty(results.fineGrainedConfusion)
                    plotFineGrainedConfusion(results.fineGrainedConfusion, ...
                        'Confusion Matrix (Rock Types) – Normalised Recall', ...
                        fullfile(outDir,'fig1_confusion_rock_type.png'));
                end
                if isfield(results,'confusionTier2') && ~isempty(results.confusionTier2)
                    plotFineGrainedConfusion(results.confusionTier2, ...
                        'Confusion Matrix (Igneous / Sedimentary / Metamorphic)', ...
                        fullfile(outDir,'fig2_confusion_tier2.png'));
                end
                if isfield(results,'classificationMetrics') && ~isempty(results.classificationMetrics)
                    plotPerClassBarChart(results.classificationMetrics, ...
                        fullfile(outDir,'fig3_per_class_performance.png'));
                end
                if isfield(results,'topK') && ~isempty(results.topK)
                    plotTopKCurve(results, fullfile(outDir,'fig4_topK_accuracy.png'));
                end
                if isfield(results,'retrievalMetrics') && ~isempty(results.retrievalMetrics)
                    plotRetrievalCurves(results.retrievalMetrics, ...
                        fullfile(outDir,'fig5_retrieval_hit_rate.png'));
                end
                if isfield(results,'similarityDist') && ~isempty(results.similarityDist)
                    plotSimilarityHistograms(results.similarityDist, ...
                        fullfile(outDir,'fig6_similarity_histogram.png'));
                    plotROCCurve(results.similarityDist, ...
                        fullfile(outDir,'fig7_roc_curve.png'));
                    plotPrecisionRecallCurve(results.similarityDist, ...
                        fullfile(outDir,'fig8_pr_curve.png'));
                end
                if isfield(results,'classificationMetrics') && ...
                        length(results.classificationMetrics.classes) <= 30
                    plotSimilarityBoxplot(results, fullfile(outDir,'fig9_similarity_boxplot.png'));
                end
                if isfield(results,'llmProbabilities') && sum(~isnan(results.llmProbabilities)) > 10
                    plotCalibrationCurve(results, fullfile(outDir,'fig10_llm_calibration.png'));
                end


            end

            % =========================================================================
            % =========================================================================
            function exportEvalToExcel(results, timestamp, exportDir, directPath)
                % directPath (optional): when supplied, the workbook is written
                % straight to that file with no save dialog and no success popup
                % (used for the automatic export at the end of a run).
                if nargin < 4, directPath = ''; end
                silent = ~isempty(directPath);

                if isempty(results) || ~isfield(results, 'topK')
                    if ~silent
                        uialert(dbFig, 'No results to export.', 'No Data');
                    end
                    return;
                end

                if silent
                    fullPath = directPath;
                    pdir = fileparts(fullPath);
                    if ~isempty(pdir) && ~exist(pdir, 'dir'), mkdir(pdir); end
                else
                    % Default the save dialog to the evaluation output folder.
                    if nargin < 3 || isempty(exportDir)
                        exportDir = pwd;
                    end
                    if ~exist(exportDir, 'dir'), mkdir(exportDir); end

                    defaultXlsxPath = fullfile(exportDir, sprintf('eval_results_%s.xlsx', timestamp));
                    [file, path] = uiputfile('*.xlsx', 'Save Evaluation Results to Excel', defaultXlsxPath);
                    if isequal(file, 0), return; end
                    figure(dbFig);

                    fullPath = fullfile(path, file);
                end

                % Determine mode string for the Summary sheet
                if isfield(results,'usePureCNN') && results.usePureCNN
                    modeStr = 'Pure CNN (top-1 similarity, no LLM)';
                elseif isfield(results,'useDualStream') && results.useDualStream
                    modeStr = 'Dual-Stream';
                else
                    modeStr = 'Visual Only';
                end

                summaryData = { ...
                    'Field', 'Value'; ...
                    'Timestamp', char(results.timestamp); ...
                    'Mode', modeStr; ...
                    'Decision Model (LLM1)', results.chatModel; ...
                    'Description Model (LLM2)', results.visionModel; ...
                    'API Type', results.apiType; ...
                    'Test Samples', results.nTests; ...
                    'Successfully Evaluated', results.nSuccess; ...
                    'Skipped/Failed', results.nSkipped; ...
                    'CNN Pool Size (K)', results.cnnPoolSize; ...
                    '', ''; ...
                    '--- END-TO-END ACCURACY ---', ''};
                fn = fieldnames(results.topK);
                for i = 1:length(fn)
                    summaryData(end+1,:) = {[fn{i} ' Accuracy (%)'], results.topK.(fn{i})*100};
                end
                summaryData(end+1,:) = {'', ''};
                summaryData(end+1,:) = {'--- IR METRICS ---', ''};
                summaryData(end+1,:) = {'MAP', results.MAP};
                if isfield(results, 'retrievalMetrics')
                    summaryData(end+1,:) = {'MRR', results.retrievalMetrics.MRR};
                    summaryData(end+1,:) = {'R-Precision', results.retrievalMetrics.RPrecision};
                    for ki = 1:length(results.retrievalMetrics.K_values)
                        summaryData(end+1,:) = {sprintf('NDCG@%d', results.retrievalMetrics.K_values(ki)), ...
                            results.retrievalMetrics.NDCG(ki)};
                    end
                end
                if isfield(results, 'classificationMetrics')
                    cm = results.classificationMetrics;
                    summaryData(end+1,:) = {'', ''};
                    summaryData(end+1,:) = {'--- CLASSIFICATION QUALITY ---', ''};
                    summaryData(end+1,:) = {'Overall Accuracy', cm.accuracy};
                    summaryData(end+1,:) = {'Cohen Kappa', cm.cohenKappa};
                    summaryData(end+1,:) = {'Macro F1', cm.macro_f1};
                    summaryData(end+1,:) = {'Weighted F1', cm.weighted_f1};
                    summaryData(end+1,:) = {'Micro F1', cm.micro_f1};
                end
                writecell(summaryData, fullPath, 'Sheet', 'Summary');

                if isfield(results, 'ragMetrics')
                    rm = results.ragMetrics;
                    ragData = {'Stage', 'Metric', 'Value'};
                    for ki = 1:length(rm.K_values)
                        ragData(end+1,:) = {'Stage-1 Retrieval', sprintf('Hit@%d', rm.K_values(ki)), rm.stage1.hitAtK(ki)};
                    end
                    ragData(end+1,:) = {'Stage-1 Retrieval', 'MRR', rm.stage1.MRR};
                    ragData(end+1,:) = {'Stage-1 Retrieval', 'NDCG', rm.stage1.NDCG};
                    ragData(end+1,:) = {'Stage-1 Retrieval', 'R-Precision', rm.stage1.RPrecision};
                    ragData(end+1,:) = {'Stage-2 Reader', 'Accuracy | Retrieved', rm.stage2.precisionGivenRetrieved};
                    ragData(end+1,:) = {'Stage-2 Reader', 'Accuracy | Not Retrieved', rm.stage2.precisionGivenNotRetrieved};
                    ragData(end+1,:) = {'Stage-2 Reader', 'Faithfulness', rm.stage2.faithfulness};
                    cFn = fieldnames(rm.retrievalCeiling);
                    for i = 1:length(cFn)
                        ragData(end+1,:) = {'Retrieval Ceiling', cFn{i}, rm.retrievalCeiling.(cFn{i})};
                    end
                    writecell(ragData, fullPath, 'Sheet', 'RAG Pipeline', 'WriteMode', 'overwritesheet');
                end

                if isfield(results, 'classificationMetrics')
                    cm = results.classificationMetrics;
                    [~, sortIdx] = sort(cm.f1, 'descend');
                    pcHdr  = {'Rock Type', 'Precision', 'Recall', 'F1-Score', 'Support'};
                    pcData = cell(length(cm.classes), 5);
                    for i = 1:length(sortIdx)
                        c = sortIdx(i);
                        pcData{i,1} = cm.classes{c};
                        pcData{i,2} = cm.precision(c);
                        pcData{i,3} = cm.recall(c);
                        pcData{i,4} = cm.f1(c);
                        pcData{i,5} = cm.support(c);
                    end
                    writecell([pcHdr; pcData], fullPath, 'Sheet', 'Per-Class Metrics', 'WriteMode', 'overwritesheet');
                end

                if isfield(results,'fineGrainedConfusion') && ~isempty(results.fineGrainedConfusion) && ...
                        isfield(results.fineGrainedConfusion,'categories')
                    cats = results.fineGrainedConfusion.categories;
                    mat  = results.fineGrainedConfusion.matrix;
                    hdr  = [{'True \\ Predicted'}, cats(:)'];
                    rows2 = cell(length(cats)+1, length(cats)+1);
                    rows2(1,:) = hdr;
                    for ri = 1:length(cats)
                        rows2{ri+1,1} = cats{ri};
                        for ci = 1:length(cats)
                            rows2{ri+1,ci+1} = mat(ri,ci);
                        end
                    end
                    writecell(rows2, fullPath, 'Sheet', 'Confusion (Rock Type)', 'WriteMode', 'overwritesheet');
                end

                if isfield(results,'confusionTier2') && ~isempty(results.confusionTier2) && ...
                        ~isempty(results.confusionTier2.categories)
                    t2cats = results.confusionTier2.categories;
                    t2norm = results.confusionTier2.normalizedMatrix;
                    t2hdr  = [{'True \\ Predicted'}, t2cats(:)'];
                    t2rows = cell(length(t2cats)+1, length(t2cats)+1);
                    t2rows(1,:) = t2hdr;
                    for ri = 1:length(t2cats)
                        t2rows{ri+1,1} = t2cats{ri};
                        for ci = 1:length(t2cats)
                            t2rows{ri+1,ci+1} = t2norm(ri,ci);
                        end
                    end
                    writecell(t2rows, fullPath, 'Sheet', 'Confusion (Tier2)', 'WriteMode', 'overwritesheet');
                end

                if isfield(results, 'retrievalMetrics')
                    rm3 = results.retrievalMetrics;
                    retData = {'K', 'Hit@K', 'Precision@K', 'NDCG@K'};
                    for ki = 1:length(rm3.K_values)
                        retData(end+1,:) = {rm3.K_values(ki), rm3.hit_rate(ki), rm3.precisionAtK(ki), rm3.NDCG(ki)};
                    end
                    writecell(retData, fullPath, 'Sheet', 'Retrieval Metrics', 'WriteMode', 'overwritesheet');
                end

                sd     = results.similarityDist;
                maxLen = max(length(sd.correctScores), length(sd.incorrectScores));
                simData = cell(maxLen, 2);
                for i = 1:length(sd.correctScores),   simData{i,1} = sd.correctScores(i);   end
                for i = 1:length(sd.incorrectScores), simData{i,2} = sd.incorrectScores(i); end
                writecell([{'Correct','Incorrect'}; simData], fullPath, 'Sheet', 'Similarity', 'WriteMode', 'overwritesheet');

                n     = length(results.groundTruths);
                sHdr  = {'#','Ground Truth','LLM Prediction','Correct','Probability(%)','Confidence','Top-1 Retrieved','Top Sim'};
                sData = cell(n, 8);
                for i = 1:n
                    gt_i   = results.groundTruths{i};
                    pred_i = '';
                    if size(results.predictions,1) >= i && ~isempty(results.predictions{i,1})
                        pred_i = results.predictions{i,1};
                    end
                    isCorrect = ~isempty(gt_i) && ~isempty(pred_i) && strcmpi(pred_i, gt_i);
                    sData{i,1} = i;
                    sData{i,2} = gt_i;
                    sData{i,3} = pred_i;
                    sData{i,4} = ternary(isempty(gt_i), '', ternary(isCorrect, '✓', '✗'));
                    sData{i,5} = ternary(isnan(results.llmProbabilities(i)), '', results.llmProbabilities(i)*100);
                    sData{i,6} = ternary(isempty(results.llmConfidences{i}), '', results.llmConfidences{i});
                    sData{i,7} = pred_i;
                    sData{i,8} = results.similarities(i,1);
                end
                writecell([sHdr; sData], fullPath, 'Sheet', 'Per-Sample Log', 'WriteMode', 'overwritesheet');

                if isfield(results, 'errorLog') && ~isempty(results.errorLog)
                    errData = [{'Error/Skip Log'}; results.errorLog(:)];
                    writecell(errData, fullPath, 'Sheet', 'Error Log', 'WriteMode', 'overwritesheet');
                end

                if silent
                    updateHistory('system', sprintf('✓ Evaluation Excel auto-saved: %s', fullPath));
                else
                    updateHistory('system', sprintf('✓ Evaluation exported to Excel: %s', fullPath));
                    uialert(dbFig, sprintf('Exported successfully to:\n%s', fullPath), ...
                        'Export Complete', 'Icon', 'success');
                end
            end

            function writeEvalParamsTxt(txtPath, testFolder, datasetLabel, ...
                    modeStr, cnnStr, colorW, K_values, useDualStream, usePureCNN, outDir)
                % Write every parameter that affects this evaluation run to a
                % plain-text file in the output directory, so each results folder
                % is self-documenting.
                fid = fopen(txtPath, 'w');
                if fid == -1
                    error('Cannot open parameters file for writing: %s', txtPath);
                end
                closeFid = onCleanup(@() fclose(fid));

                [~, testFolderName] = fileparts(testFolder);
                loadedDB = '';
                if isfield(fig.UserData, 'loadedDatabaseName')
                    loadedDB = fig.UserData.loadedDatabaseName;
                end
                if isempty(loadedDB), loadedDB = '(built in session / not loaded from file)'; end

                nSamples = 0;
                if ~isempty(tab.UserData.evaluator)
                    nSamples = numel(tab.UserData.evaluator.testDataset);
                end

                % Image delivery mode (individual vs composite image).
                imgMode = fig.UserData.visionImageMode;
                if isempty(imgMode), imgMode = 'Individual images'; end

                % LLM2 description model is only used in Dual-Stream mode.
                if useDualStream
                    descModel = descModelDropdown.Value;
                elseif usePureCNN
                    descModel = '(not used — Pure CNN, no LLM)';
                else
                    descModel = '(not used — Visual Only mode)';
                end

                if includeVisualsCheckbox.Value, visYN = 'yes'; else, visYN = 'no'; end

                kStr = strjoin(arrayfun(@num2str, K_values, ...
                    'UniformOutput', false), ', ');

                fprintf(fid, '================================================================\n');
                fprintf(fid, '  ROCK CLASSIFICATION — EVALUATION RUN PARAMETERS\n');
                fprintf(fid, '================================================================\n');
                fprintf(fid, 'Generated            : %s\n\n', datestr(now, 'yyyy-mm-dd HH:MM:SS'));

                slugDisp = datasetLabel;
                if isempty(slugDisp), slugDisp = '(omitted — no .mat database loaded)'; end

                fprintf(fid, '---- Dataset ---------------------------------------------------\n');
                fprintf(fid, 'Loaded database      : %s\n',  loadedDB);
                fprintf(fid, 'Dataset label (slug) : %s\n',  slugDisp);
                fprintf(fid, 'Test folder          : %s\n',  testFolder);
                fprintf(fid, 'Test folder name     : %s\n',  testFolderName);
                fprintf(fid, 'Samples loaded       : %d\n\n', nSamples);

                fprintf(fid, '---- Models ----------------------------------------------------\n');
                fprintf(fid, 'API type             : %s\n',  upper(fig.UserData.apiType));
                fprintf(fid, 'Decision model (LLM1): %s\n',  fig.UserData.model);
                fprintf(fid, 'Descript. model(LLM2): %s\n\n', descModel);

                fprintf(fid, '---- Classification --------------------------------------------\n');
                fprintf(fid, 'Classification mode  : %s\n',  modeStr);
                fprintf(fid, 'CNN type             : %s\n',  cnnStr);
                fprintf(fid, 'Image delivery       : %s\n\n', imgMode);

                fprintf(fid, '---- Retrieval / Scoring ---------------------------------------\n');
                fprintf(fid, 'MinSim (threshold)   : %.3f\n', fig.UserData.rockSimilarityThreshold);
                fprintf(fid, 'ColorW (color blend) : %.3f\n', colorW);
                fprintf(fid, 'Retrieval K (pool)   : %d\n',  fig.UserData.rockRetrievalK);
                fprintf(fid, 'LLM candidate count  : %d\n',  fig.UserData.rockReferenceImageCount);
                fprintf(fid, 'Ambiguity tolerance  : %.3f\n\n', fig.UserData.rockAmbiguityTolerance);

                fprintf(fid, '---- Metrics / Output ------------------------------------------\n');
                fprintf(fid, 'Top-K metric values  : %s\n', kStr);
                fprintf(fid, 'Export format        : %s\n', exportFormatDropdown.Value);
                fprintf(fid, 'Generate visuals     : %s\n', visYN);
                fprintf(fid, 'Output directory     : %s\n', outDir);
                fprintf(fid, '================================================================\n');
            end

            % =========================================================================
            function s = buildEvalParamsStr()
                % Builds the info string for the Evaluation Settings panel showing
                % ALL parameters that affect single-image classification so the user
                % knows exactly what the batch evaluation will use.
                colorW = 0.30;
                if isfield(fig.UserData, 'colorWeightSpinner') && ...
                        isvalid(fig.UserData.colorWeightSpinner)
                    colorW = fig.UserData.colorWeightSpinner.Value;
                end
                if fig.UserData.multiCNNMode && ~isempty(fig.UserData.activeModels)
                    cnnStr = sprintf('Multi-CNN [%s]', ...
                        strjoin(fig.UserData.activeModels, '+'));
                else
                    cnnModel = '';
                    if isfield(fig.UserData, 'cnnDropdown') && isvalid(fig.UserData.cnnDropdown)
                        cnnModel = fig.UserData.cnnDropdown.Value;
                    elseif ~isempty(fig.UserData.rockModule)
                        cnnModel = fig.UserData.rockModule.modelName;
                    end
                    cnnStr = sprintf('Single [%s]', cnnModel);
                end
                imgMode = fig.UserData.visionImageMode;
                if isempty(imgMode), imgMode = 'Individual images'; end
                semMin = 0.70;
                if isfield(fig.UserData, 'semanticOnlyMinSim') && ...
                        ~isempty(fig.UserData.semanticOnlyMinSim)
                    semMin = fig.UserData.semanticOnlyMinSim;
                end
                dsw = 0.50;
                if isfield(fig.UserData, 'dualStreamWeight') && ...
                        ~isempty(fig.UserData.dualStreamWeight)
                    dsw = fig.UserData.dualStreamWeight;
                end
                s = sprintf(['▶ K=%d  |  LLM: %s  |  CNN MinSim=%.2f  |  Sem Min=%.2f  |  '...
                    'Stream(CNN)=%.2f  |  ColorW=%.2f  |  CNN: %s  |  Img: %s'], ...
                    fig.UserData.rockRetrievalK, ...
                    fig.UserData.model, ...
                    fig.UserData.rockSimilarityThreshold, ...
                    semMin, dsw, ...
                    colorW, cnnStr, imgMode);
            end


        end  % createEvaluationTab

        function createPerClassTab(tabGroup, results)
            perClassTab = uitab(tabGroup, 'Title', 'Per-Class Metrics');

            % Create table
            recallMap = results.perClassRecall.Top1;
            classes = keys(recallMap);
            nClasses = length(classes);

            tableData = cell(nClasses, 4);
            for i = 1:nClasses
                className = classes{i};
                tableData{i, 1} = className;
                tableData{i, 2} = recallMap(className);
                if isfield(results.perClassRecall, 'Top3')
                    tableData{i, 3} = results.perClassRecall.Top3(className);
                end
                if isfield(results.perClassRecall, 'Top5')
                    tableData{i, 4} = results.perClassRecall.Top5(className);
                end
            end

            uitable(perClassTab, 'Data', tableData, ...
                'ColumnName', {'Rock Type', 'Top-1 Recall', 'Top-3 Recall', 'Top-5 Recall'}, ...
                'ColumnWidth', {200, 120, 120, 120}, ...
                'RowName', [], ...
                'Position', [20 20 1140 740]);
        end

        function createConfusionTab(tabGroup, results)
            confTab = uitab(tabGroup, 'Title', 'Confusion Matrix');

            ax = uiaxes(confTab, 'Position', [50 50 1100 700]);
            imagesc(ax, results.confusionTier2.normalizedMatrix);
            colorbar(ax);
            colormap(ax, flipud(hot));
            title(ax, 'Tier 2 Confusion Matrix (Normalized)', 'FontSize', 14);
            ax.XTick = 1:length(results.confusionTier2.categories);
            ax.XTickLabel = results.confusionTier2.categories;
            ax.YTick = 1:length(results.confusionTier2.categories);
            ax.YTickLabel = results.confusionTier2.categories;
            xlabel(ax, 'Predicted Class');
            ylabel(ax, 'True Class');
        end

        function createSimilarityTab(tabGroup, results)
            simTab = uitab(tabGroup, 'Title', 'Similarity Analysis');

            ax = uiaxes(simTab, 'Position', [50 50 1100 700]);
            hold(ax, 'on');
            histogram(ax, results.similarityDist.correctScores, 40, ...
                'FaceColor', [0.2 0.7 0.3], 'FaceAlpha', 0.6);
            histogram(ax, results.similarityDist.incorrectScores, 40, ...
                'FaceColor', [0.8 0.2 0.2], 'FaceAlpha', 0.6);
            xline(ax, results.similarityDist.optimalThreshold, '--k', 'LineWidth', 2);
            legend(ax, 'Correct', 'Incorrect', 'Optimal Threshold');
            xlabel(ax, 'Similarity Score');
            ylabel(ax, 'Frequency');
            title(ax, sprintf('Similarity Distribution (AUC=%.3f)', ...
                results.similarityDist.AUC), 'FontSize', 14);
            grid(ax, 'on');
        end


    end % openRockDatabaseManager

    function initializeRockModule()
        try
            if strcmp(fig.UserData.apiType, 'cloud') && isempty(fig.UserData.apiKey)
                error('API key is empty. Go to Settings → Connection and enter your Ollama Cloud API key.');
            end
            validateAndFixCloudUrls();

            % ── Pick the seed model based on pipeline mode ────────────────
            % In Multi-CNN mode the cnnDropdown is disabled and irrelevant.
            % Use the first active model as the module's seed model; all
            % remaining active models are handled by extractFeatureWithModel
            % during Build Index (Phase 1 of the multi-CNN build step).
            if fig.UserData.multiCNNMode && ~isempty(fig.UserData.activeModels)
                modelName   = lower(strtrim(fig.UserData.activeModels{1}));
                modeLabel   = sprintf('Multi-CNN  [%s]', ...
                    strjoin(fig.UserData.activeModels, ' + '));
            else
                modelName   = fig.UserData.cnnDropdown.Value;
                modeLabel   = modelName;
            end

            % ── Check for an installed embedding model (NON-FATAL) ────────────
            % Embeddings are only needed for the text / RAG features. Image-based
            % rock retrieval and loading a prebuilt database work WITHOUT one, so
            % a missing model is a warning + guide — never an abort. The module is
            % always created so downstream callers (load / import) keep working.
            haveEmbed = ~isNoEmbeddingModel(fig.UserData.embedModel);
            if ~haveEmbed
                refreshEmbeddingModels();   % re-discover in case one was just pulled
                haveEmbed = ~isNoEmbeddingModel(fig.UserData.embedModel);
            end

            fig.UserData.rockModule = RockClassificationModule(modelName, []);
            % A brand-new module starts with no file of record; loadDatabaseFile /
            % saveDatabaseFile set these again once a .mat is associated.
            fig.UserData.loadedDatabaseName = '';
            fig.UserData.loadedDatabasePath = '';
            % Preserve user's chosen color weight across (re-)initializations
            if isfield(fig.UserData, 'colorWeightSpinner') && isvalid(fig.UserData.colorWeightSpinner)
                fig.UserData.rockModule.colorWeight = fig.UserData.colorWeightSpinner.Value;
            end
            fig.UserData.rockModule.setEmbedFunction(@(text) generateEmbedding(text));

            if haveEmbed
                updateHistory('system', sprintf('Testing embedding "%s" (API: %s)...', ...
                    fig.UserData.embedModel, fig.UserData.apiType));
                try
                    testEmbed = generateEmbedding('granite rock sample');
                    updateHistory('system', sprintf('✓ Embedding verified (dim: %d)', length(testEmbed)));
                catch embErr
                    % Non-fatal: keep the module; only text/RAG features are affected.
                    if contains(lower(embErr.message), 'not found') || ...
                            contains(lower(embErr.message), '404')
                        updateHistory('system', sprintf( ...
                            '⚠️  Embedding model "%s" is not installed — text/RAG features disabled.', ...
                            fig.UserData.embedModel));
                        setEmbeddingControlsNone();
                        uialert(fig, embeddingInstallGuideText(), ...
                            'Embedding Model Not Installed', 'Icon', 'warning');
                    else
                        updateHistory('system', sprintf('⚠️  Embedding test failed: %s', embErr.message));
                    end
                end
            else
                % No embedding model at all — image classification still works.
                updateHistory('system', ['⚠️  No embedding model installed. Image-based rock ' ...
                    'classification will work; text / RAG features need one (see guide).']);
                uialert(fig, embeddingInstallGuideText(), ...
                    'No Embedding Model Installed', 'Icon', 'warning');
            end

            updateHistory('system', sprintf('✓ Rock module initialized: %s', modeLabel));
            updateRockStatus();
        catch ME
            updateHistory('system', sprintf('❌ Rock module init failed: %s', ME.message));
            uialert(fig, sprintf('Initialization failed:\n\n%s\n\nCheck:\n• API key is set\n• Deep Learning Toolbox installed', ME.message), 'Error', 'Icon', 'error');
        end
    end

% function embedding = generateEmbedding(text)
%     if strcmp(fig.UserData.apiType, 'cloud')
%         fig.UserData.cloudChatUrl  = 'https://api.ollama.com/v1/chat/completions';
%         fig.UserData.cloudEmbedUrl = 'https://api.ollama.com/api/embed';
%         embedding = computeLocalTextEmbedding(text);
%     else
%         data     = struct('model', fig.UserData.embedModel, 'input', text);
%         response = webwrite(fig.UserData.embedUrl, data, fig.UserData.httpOptions);
%         if isfield(response, 'embeddings')
%             embedding = double(response.embeddings(1,:));
%         elseif isfield(response, 'embedding')
%             embedding = double(response.embedding);
%         else
%             error('No embedding found in response');
%         end
%     end
% end

    function tf = isBuiltinEmbedModel(name)
        % The built-in, offline, Ollama-independent embedding is the default and
        % is used whenever no real embedding model is selected.
        tf = isempty(name) || contains(lower(char(name)), 'built-in');
    end

    function embedding = generateEmbedding(text)
        % Built-in offline embedding (deterministic, Ollama-independent) — used by
        % default. Build-time and query-time vectors are therefore always identical.
        if isBuiltinEmbedModel(fig.UserData.embedModel)
            embedding = fmTextEmbed(text);
            return;
        end
        if strcmp(fig.UserData.apiType, 'cloud')
            fig.UserData.cloudChatUrl  = 'https://api.ollama.com/v1/chat/completions';
            fig.UserData.cloudEmbedUrl = 'https://api.ollama.com/api/embed';
            try
                data     = struct('model', fig.UserData.embedModel, 'input', text);
                response = callCloudEmbeddingAPI(data);
                if isfield(response, 'embeddings') && ~isempty(response.embeddings)
                    embedding = double(response.embeddings(1,:));
                elseif isfield(response, 'embedding') && ~isempty(response.embedding)
                    embedding = double(response.embedding);
                elseif isfield(response, 'data') && ~isempty(response.data) ...
                        && isfield(response.data(1), 'embedding')
                    embedding = double(response.data(1).embedding);
                else
                    error('no valid field');
                end
            catch
                embedding = computeLocalTextEmbedding(text);
            end
        else
            data     = struct('model', fig.UserData.embedModel, 'input', text);
            response = webwrite(fig.UserData.embedUrl, data, fig.UserData.httpOptions);
            if isfield(response, 'embeddings') && ~isempty(response.embeddings)
                embedding = double(response.embeddings(1,:));
            elseif isfield(response, 'embedding') && ~isempty(response.embedding)
                embedding = double(response.embedding);
            else
                error('No embedding found in local response.');
            end
        end
    end

    function updateRetrievalK(value)
        fig.UserData.rockRetrievalK = value;
    end

    function onSemMinChanged(value)
        % Dual-Stream semantic-only admission threshold (text similarity).
        fig.UserData.semanticOnlyMinSim = value;
        if ~isempty(fig.UserData.rockModule) && ...
                isprop(fig.UserData.rockModule, 'semanticOnlyMinSim')
            fig.UserData.rockModule.semanticOnlyMinSim = value;
        end
        updateHistory('system', sprintf( ...
            '⚙️  Dual-Stream semantic min similarity set to %.2f.', value));
    end

    function onColorWeightPending(~)
        % Lightweight — runs on every spinner tick, no heavy work.
        % Delegates to the single source of truth for the control states.
        updateColorWeightControls();
    end

    function updateColorWeightControls()
        % Single source of truth for the Color Weight spinner + Apply button.
        %   • Both stay DISABLED until a rock database is loaded/initialized
        %     (i.e. the module exists and holds at least one sample).
        %   • Once a database is present the spinner is enabled.
        %   • Apply is enabled only when the spinner differs from the weight that
        %     was last applied (re-blended); otherwise it is disabled and grey.
        sp  = [];  btn = [];
        if isfield(fig.UserData, 'colorWeightSpinner'),  sp  = fig.UserData.colorWeightSpinner;  end
        if isfield(fig.UserData, 'colorWeightApplyBtn'), btn = fig.UserData.colorWeightApplyBtn; end
        haveSp  = ~isempty(sp)  && isvalid(sp);
        haveBtn = ~isempty(btn) && isvalid(btn);

        % "Ready" = a database with at least one sample is present.
        ready = ~isempty(fig.UserData.rockModule) && ...
            isprop(fig.UserData.rockModule, 'rockDatabase') && ...
            ~isempty(fig.UserData.rockModule.rockDatabase);

        if ~ready
            if haveSp,  sp.Enable = 'off';  end
            if haveBtn
                btn.Enable          = 'off';
                btn.BackgroundColor = [0.60 0.60 0.60];
                btn.Text            = '↻ Apply';
            end
            return;
        end

        % Database loaded → spinner is active.
        if haveSp, sp.Enable = 'on'; end

        % Apply is active only while there is a pending (unapplied) change.
        if haveBtn
            hasDiff = haveSp && ...
                abs(fig.UserData.rockModule.colorWeight - sp.Value) > 1e-6;
            if hasDiff
                btn.Enable          = 'on';
                btn.BackgroundColor = [0.85 0.50 0.10];  % amber = pending change
                btn.Text            = '↻ Apply *';
            else
                btn.Enable          = 'off';
                btn.BackgroundColor = [0.60 0.60 0.60];  % grey  = nothing to apply
                btn.Text            = '↻ Apply';
            end
        end
    end

    function applyColorWeight()
        % Resets the button immediately (Phase A of onColorWeightChanged
        % will show the ⏳ indicator; freezeAllInteractives will disable
        % the button while the timer runs).
        btn = fig.UserData.colorWeightApplyBtn;
        if isvalid(btn)
            btn.BackgroundColor = [0.60 0.60 0.60];
            btn.Text            = '↻ Apply';
        end
        onColorWeightChanged(fig.UserData.colorWeightSpinner.Value);
    end

    function updateReferenceImageCount(value)
        fig.UserData.rockReferenceImageCount = value;
        if value == 0
            updateHistory('system', '⚙️  LLM Candidates = 0: LLM step will be skipped — top CNN result returned directly.');
        elseif value == 1
            updateHistory('system', '⚙️  LLM Candidates = 1: LLM will validate (not rank) the top CNN hit — probability and confidence are still reported.');
        elseif value > 5
            updateHistory('system', sprintf(['⚠️  LLM Candidates = %d: Composite tiles will be very narrow (<180 px each). ' ...
                'Local vision models may struggle to distinguish candidates. ' ...
                'Recommended range is 2–5.'], value));
        end
    end


    function updateRockStatus()
        if isempty(fig.UserData.rockModule)
            fig.UserData.rockStatus.Text      = 'Rock Database: Not initialized';
            fig.UserData.rockStatus.FontColor = [0.5 0.5 0.5];
        else
            stats = fig.UserData.rockModule.getDatabaseStats();
            if stats.totalSamples == 0
                fig.UserData.rockStatus.Text      = sprintf('Rock Database: Empty (%s)', stats.modelName);
                fig.UserData.rockStatus.FontColor = [0.7 0.5 0.5];
            else
                fig.UserData.rockStatus.Text = sprintf('Rock Database: %d samples, %d types (%s) %s', ...
                    stats.totalSamples, length(stats.rockTypes), stats.modelName, ...
                    ternary(stats.isInitialized, '✓', '⚠ Index not built'));
                fig.UserData.rockStatus.FontColor = ternary(stats.isInitialized, [0 0.6 0], [0.8 0.5 0]);
            end
        end

        % Gate the Color Weight spinner + Apply button on database readiness.
        updateColorWeightControls();
    end

    function embedding = computeLocalTextEmbedding(text)
        EMBED_DIM = 768;
        embedding = zeros(1, EMBED_DIM);
        if isempty(text), return; end

        text = lower(text);
        text = regexprep(text, '[^a-z0-9 ]', ' ');
        text = strtrim(regexprep(text, '\s+', ' '));
        if isempty(text), return; end

        words = strsplit(text, ' ');
        words = words(~cellfun('isempty', words));
        for i = 1:length(words)
            w = words{i};
            if length(w) >= 2
                h   = fnv1a_hash(w);
                idx = mod(h, EMBED_DIM) + 1;
                embedding(idx) = embedding(idx) + 3.0;
            end
        end

        noBlanks = strrep(text, ' ', '_');
        for i = 1:(length(noBlanks)-1)
            h   = fnv1a_hash(noBlanks(i:i+1));
            idx = mod(h, EMBED_DIM) + 1;
            embedding(idx) = embedding(idx) + 1.5;
        end
        for i = 1:(length(noBlanks)-2)
            h   = fnv1a_hash(noBlanks(i:i+2));
            idx = mod(h, EMBED_DIM) + 1;
            embedding(idx) = embedding(idx) + 2.0;
        end
        for i = 1:(length(words)-1)
            h   = fnv1a_hash([words{i} '_' words{i+1}]);
            idx = mod(h, EMBED_DIM) + 1;
            embedding(idx) = embedding(idx) + 2.0;
        end

        n = norm(embedding);
        if n > 1e-12, embedding = embedding / n; end
    end

    function h = fnv1a_hash(str)
        h = uint32(2166136261);
        fnv_prime = uint32(16777619);
        for i = 1:length(str)
            h = bitxor(h, uint32(str(i)));
            h = uint32(mod(double(h) * double(fnv_prime), 2^32));
        end
        h = double(h);
    end

    function updateModelIndicator()
        if ~isfield(fig.UserData, 'modelIndicator') || ~isvalid(fig.UserData.modelIndicator)
            return;
        end
        if strcmp(fig.UserData.apiType, 'cloud')
            modeStr  = '☁️  Cloud';
            txtColor = [0.10 0.30 0.72];
        else
            modeStr  = '🔒🌐Local';
            txtColor = [0.08 0.48 0.18];
        end
        modelStr = fig.UserData.model;
        if isempty(modelStr), modelStr = '(no model selected)'; end
        fig.UserData.modelIndicator.Text      = sprintf('🦙  %s  ·  %s', modeStr, modelStr);
        fig.UserData.modelIndicator.FontColor = txtColor;
    end

    function initializeConnection()
        if strcmp(fig.UserData.apiType, 'cloud')
            fig.UserData.cloudChatUrl  = 'https://api.ollama.com/v1/chat/completions';
            fig.UserData.cloudEmbedUrl = 'https://api.ollama.com/api/embed';
        end

        updateHistory('system', 'Initializing connection...');
        [isConnected, availableModels, errorMsg] = testOllamaConnection();

        if isConnected && ~isempty(availableModels)
            fig.UserData.connectionStatus = 'connected';
            fig.UserData.availableModels  = availableModels;
            if isempty(fig.UserData.model) || ~ismember(fig.UserData.model, availableModels)
                selectedModel = selectBestModel(availableModels, fig.UserData.apiType);
                fig.UserData.model = selectedModel;
            else
                selectedModel = fig.UserData.model;
            end
            sendButton.Enable = 'on';
            updateHistory('system', sprintf('✓ Connected! %d models available. Using: %s', length(availableModels), selectedModel));
            refreshEmbeddingModels();
            refreshVisionModels();
        elseif isConnected
            fig.UserData.connectionStatus = 'connected';
            fig.UserData.model = '';
            sendButton.Enable = 'off';
            if strcmp(fig.UserData.apiType, 'local')
                guideMsg = ['Connected to Ollama, but no models are installed. ' ...
                    'Install one in a terminal, then click ↻:  ' ...
                    'ollama pull llava   (chat/vision)  ·  ' ...
                    'ollama pull nomic-embed-text   (embeddings for the rock DB).'];
            else
                guideMsg = ['Connected, but no models are available on your account. ' ...
                    'Check your API key / plan at https://ollama.com/settings'];
            end
            updateHistory('system', sprintf('⚠️  %s %s', guideMsg, errorMsg));
            refreshEmbeddingModels();
            refreshVisionModels();
        else
            fig.UserData.connectionStatus = 'disconnected';
            sendButton.Enable = 'off';
            updateHistory('system', sprintf('❌ Connection failed: %s', errorMsg));
            % Wipe any stale model list so the Sanity Check dropdown shows
            % "no model found" instead of names from the previous mode.
            fig.UserData.availableModels       = {};
            fig.UserData.availableVisionModels = {};
            refreshVisionModels();
        end
        updateModelIndicator();
    end

    function validateAndFixCloudUrls()
        if ~strcmp(fig.UserData.apiType, 'cloud'), return; end
        fig.UserData.cloudChatUrl  = 'https://api.ollama.com/v1/chat/completions';
        fig.UserData.cloudEmbedUrl = 'https://api.ollama.com/api/embed';
    end

    function refreshEmbeddingModels()
        % Discover embedding models that are ACTUALLY available on the running
        % Ollama — never advertise a name that is not installed. Every candidate
        % is probed with testEmbeddingModel(); only models that genuinely return
        % an embedding vector are listed. If none are usable, the dropdown shows
        % a clear placeholder and the user is guided to install one.
        updateHistory('system', 'Refreshing embedding models...');
        try
            % ── Collect candidate model names from the live source ──────────
            if strcmp(fig.UserData.apiType, 'cloud')
                % Cloud models are not "installed" locally; candidates come from
                % the verified cloud catalogue. The service's standard embedding
                % names are added only as PROBE candidates (shown solely if the
                % probe below confirms they actually respond — not assumed).
                candidates = filterEmbeddingNames(fig.UserData.verifiedCloudModels);
                for nm = {'nomic-embed-text','mxbai-embed-large','all-minilm'}
                    if ~ismember(nm{1}, candidates), candidates{end+1} = nm{1}; end %#ok<AGROW>
                end
            else
                % Local: /api/tags lists ONLY installed models.
                testOptions = weboptions('RequestMethod', 'get', 'Timeout', 10);
                apiUrl      = strrep(char(fig.UserData.apiUrl), '/api/generate', '/api/tags');
                response    = webread(apiUrl, testOptions);
                candidates  = filterEmbeddingNames(extractModelNames(response));
            end

            % ── Keep only candidates that genuinely produce an embedding ────
            embeddingModels = {};
            for i = 1:numel(candidates)
                if testEmbeddingModel(candidates{i})
                    embeddingModels{end+1} = candidates{i}; %#ok<AGROW>
                end
            end
            embeddingModels = unique(embeddingModels, 'stable');

            if isempty(embeddingModels)
                % Nothing usable → guide the user; do NOT inject fake names.
                setEmbeddingControlsNone();
                updateHistory('system', ['⚠️  No embedding model installed. ' ...
                    'Run "ollama pull nomic-embed-text" (or mxbai-embed-large / all-minilm), then click ↻.']);
                return;
            end

            fig.UserData.availableEmbedModels  = embeddingModels;   % Ollama models only
            % Always offer the built-in offline embedding (default).
            builtinEmbedLabel_ = 'Built-in (offline, no Ollama) — recommended';
            fig.UserData.embedModelField.Items = [{builtinEmbedLabel_}, embeddingModels(:)'];
            if isempty(fig.UserData.embedModel) || contains(lower(char(fig.UserData.embedModel)),'built-in')
                fig.UserData.embedModel            = builtinEmbedLabel_;
                fig.UserData.embedModelField.Value = builtinEmbedLabel_;
            elseif ismember(fig.UserData.embedModel, embeddingModels)
                fig.UserData.embedModelField.Value = fig.UserData.embedModel;
            else
                fig.UserData.embedModel            = builtinEmbedLabel_;
                fig.UserData.embedModelField.Value = builtinEmbedLabel_;
            end
            updateHistory('system', sprintf('Found %d installed embedding model(s): %s', ...
                numel(embeddingModels), strjoin(embeddingModels, ', ')));

        catch ME
            % Discovery itself failed (e.g. Ollama unreachable) — guide, no fakes.
            updateHistory('system', sprintf('⚠️  Could not query embedding models: %s', ME.message));
            setEmbeddingControlsNone();
        end
    end

    function names = extractModelNames(response)
        % Pull the model-name list out of an /api/tags response, tolerating
        % both struct-array and cell-array shapes returned by webread.
        names = {};
        if isfield(response, 'models') && ~isempty(response.models)
            if iscell(response.models)
                names = cellfun(@(m) char(m.name), response.models, 'UniformOutput', false);
            else
                names = arrayfun(@(m) char(m.name), response.models, 'UniformOutput', false);
            end
            names = names(~cellfun('isempty', names));
        end
    end

    function out = filterEmbeddingNames(modelNames)
        % Keep only names that look like text-embedding models. Used to avoid
        % probing/offering chat models (which can also reply to /api/embed).
        out = {};
        if isempty(modelNames), return; end
        kw = {'embed','sentence','minilm','bge','gte','e5','nomic','mxbai'};
        for i = 1:numel(modelNames)
            mn = lower(modelNames{i});
            for k = 1:numel(kw)
                if contains(mn, kw{k}), out{end+1} = modelNames{i}; break; end %#ok<AGROW>
            end
        end
        out = unique(out, 'stable');
    end

    function setEmbeddingControlsNone()
        % Put the embedding dropdown into an explicit "none installed" state so
        % nothing downstream selects a model that does not exist.
        noneLabel = '(no embedding model installed)';
        if isfield(fig.UserData, 'embedModelField') && isvalid(fig.UserData.embedModelField)
            fig.UserData.embedModelField.Items = {noneLabel};
            fig.UserData.embedModelField.Value = noneLabel;
        end
        fig.UserData.availableEmbedModels = {};
        fig.UserData.embedModel           = '';
    end

    function tf = isNoEmbeddingModel(s)
        % True when no real embedding model is selected (empty or a placeholder).
        s  = strtrim(char(s));
        tf = isempty(s) || startsWith(s, '(');
    end

    function txt = embeddingInstallGuideText()
        txt = sprintf([ ...
            'No text-embedding model is installed in Ollama.\n', ...
            'The Rock Database / RAG needs one to embed descriptions and queries.\n\n', ...
            'Install one in a terminal, then click  ↻  (refresh):\n\n', ...
            '    ollama pull nomic-embed-text      (recommended, ~274 MB)\n', ...
            '    ollama pull mxbai-embed-large     (higher quality, ~670 MB)\n', ...
            '    ollama pull all-minilm            (smallest, ~46 MB)\n\n', ...
            'The chat / vision model you already have does not provide embeddings.']);
    end

    function refreshVisionModels()
        updateHistory('system', 'Detecting vision-capable models...');

        knownVisionKeywords = {'llava','vision','bakllava','moondream', ...
            'llama3.2-vision','minicpm-v','cogvlm','phi3-vision', ...
            'qwen-vl','qwen2-vl','qwen3-vl','internvl','idefics', ...
            'deepseek-v3','gemini','glm-4','glm-5', ...
            'gpt-4-vision','gpt-4o','gpt-4-turbo','claude-3','claude-opus','claude-sonnet', ...
            'pixtral','molmo','cogito'};
        excludeKeywords = {'gemma','coder','code-','devstral','codestral', ...
            'mistral-large','ministral','qwen3.5','qwen3-next','qwen3-coder'};

        % ── Local: always re-query Ollama /api/tags for a fresh model list ────────
        if strcmp(fig.UserData.apiType, 'local')
            try
                tagOpts  = weboptions('RequestMethod','get','Timeout',10,'ContentType','json');
                tagsUrl  = strrep(char(fig.UserData.apiUrl), '/api/generate', '/api/tags');
                response = webread(tagsUrl, tagOpts);

                freshModels = {};
                if isfield(response,'models') && ~isempty(response.models)
                    if iscell(response.models)
                        freshModels = cellfun(@(m) char(m.name), response.models, ...
                            'UniformOutput', false);
                    else
                        freshModels = arrayfun(@(m) char(m.name), response.models, ...
                            'UniformOutput', false);
                    end
                    freshModels = freshModels(~cellfun('isempty', freshModels));
                    % Strip cloud-deployment tags (e.g. 'qwen:72b-cloud')
                    isCloudTag  = ~cellfun('isempty', ...
                        regexp(lower(freshModels), '[-:]cloud$'));
                    freshModels = freshModels(~isCloudTag);
                    freshModels = unique(freshModels, 'stable');
                end

                if ~isempty(freshModels)
                    fig.UserData.availableModels = freshModels;
                    updateHistory('system', sprintf( ...
                        '↻ Fetched %d model(s) from Ollama.', numel(freshModels)));
                else
                    updateHistory('system', '⚠️  No models returned from Ollama /api/tags.');
                end
            catch ME
                updateHistory('system', sprintf( ...
                    '⚠️  Could not reach Ollama for model refresh: %s', ME.message));
                % Fall through — will filter whatever is already in availableModels
            end
            allModels = fig.UserData.availableModels;

            % ── Cloud: use verified catalogue (already fetched during connection) ─────
        elseif strcmp(fig.UserData.apiType, 'cloud') && ~isempty(fig.UserData.verifiedCloudModels)
            allModels = fig.UserData.verifiedCloudModels;
        else
            allModels = fig.UserData.availableModels;
        end

        % ── Filter for vision-capable models ──────────────────────────────────────
        visionModels = {};
        for i = 1:length(allModels)
            mn = lower(allModels{i});
            isExcluded = false;
            for k = 1:length(excludeKeywords)
                if contains(mn, excludeKeywords{k}), isExcluded = true; break; end
            end
            if isExcluded, continue; end
            for k = 1:length(knownVisionKeywords)
                if contains(mn, knownVisionKeywords{k})
                    visionModels{end+1} = allModels{i}; break;
                end
            end
        end

        if isempty(visionModels)
            visionModels = {'(no vision model found)'};
            fig.UserData.availableVisionModels       = {};
            fig.UserData.visionModelDropdown.Items   = visionModels;
            fig.UserData.visionModelDropdown.Value   = visionModels{1};
            fig.UserData.visionModel                 = '';
            fig.UserData.visionStatusBadge.Text      = '● None found';
            fig.UserData.visionStatusBadge.FontColor = [0.8 0.4 0];
            updateHistory('system', ['⚠️  No vision model detected. ' ...
                'Install one with e.g. "ollama pull llava:7b" then click ↻.']);
        else
            fig.UserData.availableVisionModels       = visionModels;
            fig.UserData.visionModelDropdown.Items   = visionModels;
            bestVision                               = selectBestVisionModel(visionModels);
            fig.UserData.visionModel                 = bestVision;
            fig.UserData.visionModelDropdown.Value   = bestVision;
            fig.UserData.visionStatusBadge.Text      = '● Not tested';
            fig.UserData.visionStatusBadge.FontColor = [0.5 0.5 0.5];
            updateHistory('system', sprintf( ...
                'Vision models found (%d): %s  →  selected: %s', ...
                length(visionModels), strjoin(visionModels,', '), bestVision));
        end
    end

    function best = selectBestVisionModel(models)
        preferred = {'llava:34b','llava:13b','llama3.2-vision:latest','llava:7b','llava:latest','bakllava:latest','moondream:latest'};
        for i = 1:length(preferred)
            if ismember(preferred{i}, models)
                best = preferred{i}; return;
            end
        end
        for i = 1:length(preferred)
            base = regexp(preferred{i}, '^[^:]+', 'match', 'once');
            for j = 1:length(models)
                if startsWith(lower(models{j}), lower(base))
                    best = models{j}; return;
                end
            end
        end
        best = models{1};
    end

    function onVisionModelChanged(newModel)
        fig.UserData.visionModel                 = newModel;
        fig.UserData.visionStatusBadge.Text      = '● Not tested';
        fig.UserData.visionStatusBadge.FontColor = [0.5 0.5 0.5];
        updateHistory('system', sprintf('Vision model changed to: %s', newModel));
    end

    function testVisionModel()
        modelName = fig.UserData.visionModel;
        if isempty(modelName) || strcmp(modelName, '(no vision model found)')
            uialert(fig, 'No vision model selected.', 'No Model', 'Icon', 'warning');
            return;
        end

        fig.UserData.visionStatusBadge.Text      = '● Testing...';
        fig.UserData.visionStatusBadge.FontColor = [0.6 0.6 0];
        drawnow;

        useCloud = strcmp(fig.UserData.apiType, 'cloud');

        if useCloud && isempty(fig.UserData.apiKey)
            fig.UserData.visionStatusBadge.Text      = '● No API key';
            fig.UserData.visionStatusBadge.FontColor = [0.8 0.4 0];
            updateHistory('system', ...
                '⚠️  Cloud mode requires an API key in Settings → Connection.');
            return;
        end

        % Build minimal gradient test image
        testImg  = uint8(repmat(linspace(80, 200, 224)', 1, 224, 3));
        tmpFile  = [tempname '.jpg'];
        imwrite(testImg, tmpFile, 'JPEG', 'Quality', 85);
        fid      = fopen(tmpFile, 'rb');
        rawBytes = fread(fid, inf, '*uint8');
        fclose(fid); delete(tmpFile);
        b64 = char(matlab.net.base64encode(rawBytes));

        cloudOpts = weboptions('MediaType', 'application/json', ...
            'RequestMethod', 'post', 'ArrayFormat', 'json', ...
            'HeaderFields', {'Authorization', ['Bearer ' fig.UserData.apiKey]}, ...
            'Timeout', 30);

        % ── Step 1: text-only probe ───────────────────────────────────────────────
        textOK  = false;
        textMsg = '';
        try
            if useCloud
                msgCell = {struct('role','user','content','Reply with one word: Hello')};
                req     = struct('model', modelName, 'messages', {msgCell}, ...
                    'stream', false, 'max_tokens', 5);
                resp    = webwrite('https://api.ollama.com/v1/chat/completions', req, cloudOpts);
                textMsg = strtrim(char(resp.choices(1).message.content));
            else
                payload = struct('model', modelName, ...
                    'prompt', 'Reply with one word: Hello', ...
                    'stream', false, 'options', struct('num_predict', 5));
                opts    = fig.UserData.httpOptions; opts.Timeout = 30;
                resp    = webwrite(fig.UserData.apiUrl, payload, opts);
                textMsg = strtrim(char(resp.response));
            end
            textOK = ~isempty(textMsg);
        catch
            textOK = false;
        end

        if ~textOK
            fig.UserData.visionStatusBadge.Text      = '● Unreachable ✗';
            fig.UserData.visionStatusBadge.FontColor = [0.8 0 0];
            updateHistory('system', sprintf( ...
                ['❌  "%s" did not respond even to a text prompt.\n' ...
                '    Check model name, API key, and connection.'], modelName));
            return;
        end

        % ── Step 2: vision probe (with image) ────────────────────────────────────
        visionOK  = false;
        visionMsg = '';
        try
            if useCloud
                dataUrl      = ['data:image/jpeg;base64,' b64];
                contentParts = { ...
                    struct('type','text','text','Describe this image in one sentence.'), ...
                    struct('type','image_url','image_url',struct('url',dataUrl)) };
                msgCell  = {struct('role','user','content',{contentParts})};
                req      = struct('model', modelName, 'messages', {msgCell}, ...
                    'stream', false, 'max_tokens', 60);
                resp      = webwrite('https://api.ollama.com/v1/chat/completions', req, cloudOpts);
                visionMsg = strtrim(char(resp.choices(1).message.content));
            else
                payload        = struct('model', modelName, ...
                    'prompt', 'Describe this image in one sentence.', ...
                    'stream', false, ...
                    'options', struct('temperature', 0, 'num_predict', 30));
                payload.images = {b64};
                opts           = fig.UserData.httpOptions; opts.Timeout = 30;
                resp           = webwrite(fig.UserData.apiUrl, payload, opts);
                visionMsg      = strtrim(char(resp.response));
            end
            visionOK = ~isempty(visionMsg);
        catch
            visionOK = false;
        end

        % ── Report ────────────────────────────────────────────────────────────────
        if visionOK
            fig.UserData.visionStatusBadge.Text      = '● OK ✓';
            fig.UserData.visionStatusBadge.FontColor = [0 0.6 0];
            updateHistory('system', sprintf( ...
                '✅  "%s" — vision confirmed.\n    Response: "%s"', modelName, visionMsg));
        else
            fig.UserData.visionStatusBadge.Text      = '● Text-only ⚠';
            fig.UserData.visionStatusBadge.FontColor = [0.8 0.5 0];
            updateHistory('system', sprintf( ...
                ['⚠️   "%s" responds to text (got: "%s")\n' ...
                '    but does NOT accept image input through this API.\n' ...
                '    Use a native vision model: llava, qwen3-vl, llama3.2-vision...'], ...
                modelName, textMsg));

            % Auto-switch to first native vision model
            nativeKw = {'llava','qwen','llama3.2-vision','minicpm', ...
                'moondream','bakllava','cogvlm','internvl','pixtral','molmo'};
            for ci = 1:length(fig.UserData.availableVisionModels)
                candidate = fig.UserData.availableVisionModels{ci};
                if ~strcmp(candidate, modelName) && ...
                        any(cellfun(@(k) contains(lower(candidate),k), nativeKw))
                    fig.UserData.visionModel = candidate;
                    if isvalid(fig.UserData.visionModelDropdown) && ...
                            ismember(candidate, fig.UserData.visionModelDropdown.Items)
                        fig.UserData.visionModelDropdown.Value   = candidate;
                        fig.UserData.visionStatusBadge.Text      = '● Not tested';
                        fig.UserData.visionStatusBadge.FontColor = [0.5 0.5 0.5];
                    end
                    updateHistory('system', sprintf( ...
                        '   Auto-switched sanity-check model to: %s', candidate));
                    break;
                end
            end
        end
    end

    function isValid = testEmbeddingModel(modelName)
        % Probe a candidate embedding model. Returns true only if the model
        % responds with a usable embedding vector. Accepts both Ollama-style
        % and OpenAI-style response shapes in cloud mode.
        isValid = false;
        try
            if strcmp(fig.UserData.apiType, 'cloud')
                data     = struct('model', modelName, 'input', 'test');
                response = callCloudEmbeddingAPI(data);
                isValid  = (isfield(response,'embeddings') && ~isempty(response.embeddings)) || ...
                    (isfield(response,'embedding')  && ~isempty(response.embedding))  || ...
                    (isfield(response,'data')       && ~isempty(response.data) && ...
                    isfield(response.data(1),'embedding') && ~isempty(response.data(1).embedding));
            else
                data     = struct('model', modelName, 'input', 'test');
                response = webwrite(fig.UserData.embedUrl, data, ...
                    weboptions('MediaType','application/json','RequestMethod','post','Timeout',10));
                hasEmb1 = isfield(response,'embeddings') && ~isempty(response.embeddings);
                hasEmb2 = isfield(response,'embedding')  && ~isempty(response.embedding);
                isValid = hasEmb1 || hasEmb2;
            end
        catch
            isValid = false;
        end
    end
    function onEmbedModelChanged()
        sel = char(fig.UserData.embedModelField.Value);
        if contains(lower(sel), 'built-in')
            fig.UserData.embedModel = sel;
            updateHistory('system', ['✓ Using the built-in offline embedding (deterministic, ' ...
                'no Ollama needed). If you switch FROM an Ollama model, rebuild text embeddings.']);
            return;
        end
        if isNoEmbeddingModel(sel)
            % User is on the "(no embedding model installed)" placeholder.
            fig.UserData.embedModel = '';
            updateHistory('system', '⚠️  No embedding model installed — pull one, then click ↻.');
            return;
        end
        fig.UserData.embedModel = sel;
        updateHistory('system', sprintf('Embedding model changed to: %s', fig.UserData.embedModel));
        testEmbeddings();
    end

    function [isConnected, models, errorMsg] = testOllamaConnection()
        isConnected = false;
        models      = {};
        errorMsg    = '';

        if strcmp(fig.UserData.apiType, 'cloud')
            try
                if isempty(fig.UserData.apiKey)
                    error('API key not set. Create one at https://api.ollama.com/settings/api-keys');
                end

                catalogOpts = weboptions('RequestMethod', 'get', 'Timeout', 15, ...
                    'HeaderFields', {'Authorization', ['Bearer ' fig.UserData.apiKey]});

                % ── Fast path: reuse verified list, just ping the catalogue ──────
                if ~isempty(fig.UserData.verifiedCloudModels)
                    try
                        webread('https://api.ollama.com/v1/models', catalogOpts);
                        isConnected = true;
                        models      = fig.UserData.verifiedCloudModels;
                        updateHistory('system', sprintf( ...
                            '✓ Cloud connected (cached list: %d models).', length(models)));
                        return;
                    catch ME_ping
                        updateHistory('system', sprintf( ...
                            '⚠️  Cloud ping failed (%s) — refreshing catalogue...', ME_ping.message));
                        % fall through to slow path
                    end
                end

                % ── Slow path: fetch catalogue, trust it — NO per-model probing ──
                updateHistory('system', 'Fetching cloud model catalogue...');
                response = webread('https://api.ollama.com/v1/models', catalogOpts);

                if isfield(response, 'data') && ~isempty(response.data)
                    isConnected   = true;
                    catalogModels = {};
                    for i = 1:length(response.data)
                        if isfield(response.data(i), 'id') && ~isempty(response.data(i).id)
                            catalogModels{end+1} = char(response.data(i).id);
                        end
                    end
                    models = unique(catalogModels, 'stable');
                    % Cache so the fast path works on the next call
                    fig.UserData.verifiedCloudModels = models;
                    updateHistory('system', sprintf( ...
                        '✓ Cloud connected. %d models available.', length(models)));
                else
                    isConnected = true;
                    models      = {};   % catalogue empty — do not invent model names
                    fig.UserData.verifiedCloudModels = models;
                    updateHistory('system', ['Cloud connected, but the catalogue returned no models. ' ...
                        'Check your API key / plan at https://ollama.com/settings']);
                end

            catch ME
                errorMsg = ME.message;
                updateHistory('system', sprintf('❌ Cloud connection error: %s', errorMsg));
            end

        else
            % ── Local Ollama ──────────────────────────────────────────────────────
            try
                testOptions = weboptions('RequestMethod', 'get', 'Timeout', 10, 'ContentType', 'json');
                apiUrlBase  = char(fig.UserData.apiUrl);
                baseUrl     = strrep(apiUrlBase, '/api/generate', '');
                apiUrl      = [baseUrl '/api/tags'];
                updateHistory('system', sprintf('Testing local connection to: %s', apiUrl));
                response    = webread(apiUrl, testOptions);
                isConnected = true;
                if isfield(response, 'models') && ~isempty(response.models)
                    if iscell(response.models)
                        models = cellfun(@(m) char(m.name), response.models, 'UniformOutput', false);
                    else
                        models = arrayfun(@(m) char(m.name), response.models, 'UniformOutput', false);
                    end
                    models = models(~cellfun('isempty', models));
                    if ~isempty(models), models = unique(models, 'stable'); end
                end
                % Exclude cloud-deployment model variants whose Ollama tag ends
                % in '-cloud' or ':cloud'  (e.g. 'qwen-vl:235b-cloud',
                % 'qwen-coder:180b-cloud').  These are cloud-optimised variants
                % that confuse users into thinking remote cloud models are listed
                % when they are in local mode.
                if ~isempty(models)
                    isCloudTag = ~cellfun('isempty', regexp(lower(models), '[-:]cloud$'));
                    models = models(~isCloudTag);
                end
                % Always clear stale cloud cache when connecting locally
                fig.UserData.verifiedCloudModels    = {};
                fig.UserData.failedCloudModels      = {};
                fig.UserData.availableVisionModels  = {};   % ← prevent cloud vision bleed
            catch ME
                errorMsg = ME.message;
            end
        end
    end

    function selectedModel = selectBestModel(models, apiType)
        if nargin < 2, apiType = 'local'; end
        if isempty(models), selectedModel = ''; return; end

        if strcmp(apiType, 'cloud')
            preferredModels = {
                'qwen3-vl:235b', 'qwen3-vl:235b-cloud', ...
                'qwen3-vl:72b',  'qwen3-vl:72b-cloud',  ...
                'qwen3-vl:7b',   'qwen3-vl:7b-cloud',   ...
                'llava:34b', 'llava:13b', 'llava:7b', ...
                'llama3.2-vision:latest', 'llama3.2:latest', ...
                'llama3.1:latest', 'mistral:latest'};
        else
            preferredModels = {
                'llava:v1.6', 'llava:34b', 'llava:13b', 'llava:7b', ...
                'qwen3-coder:480b-cloud', 'llama3.2-vision:latest', ...
                'llama3.2:latest', 'llama3.1:latest', 'llama3:latest', ...
                'llama2:latest', 'mistral:latest', 'codellama:latest'};
        end

        % This app classifies images, so a usable VISION model is the smart
        % default. Split the preference list into vision-capable vs text-only
        % entries and try them in an order that always prefers vision:
        %   1) preferred vision models, 2) ANY other installed vision model,
        %   3) preferred text models (chat-only setups), 4) first installed model.
        % This is what makes the default self-heal when the qwen-VL default is
        % retired upstream — it drops to the best remaining VL model, not models{1}.
        isVis      = cellfun(@(m) isModelVisionCapable(m), preferredModels);
        prefVision = preferredModels(isVis);
        prefText   = preferredModels(~isVis);

        % 1) Preferred vision models (exact, then prefix).
        selectedModel = matchPreferredModel(prefVision, models);
        if ~isempty(selectedModel), return; end

        % 2) Any other vision-capable model actually installed — pick the best one.
        visionModels = models(cellfun(@(m) isModelVisionCapable(m), models));
        if ~isempty(visionModels)
            selectedModel = pickStrongestVisionModel(visionModels); return;
        end

        % 3) Preferred text models — only when no vision model exists at all.
        selectedModel = matchPreferredModel(prefText, models);
        if ~isempty(selectedModel), return; end

        % 4) Last resort: first installed model (caller may surface "(no model)").
        selectedModel = models{1};
    end

    function hit = matchPreferredModel(prefList, models)
        % Exact match first, then prefix match (e.g. "qwen3-vl:235b" matches an
        % installed "qwen3-vl:235b-cloud"). Returns '' when nothing matches.
        hit = '';
        for i = 1:numel(prefList)
            if ismember(prefList{i}, models), hit = prefList{i}; return; end
        end
        for i = 1:numel(prefList)
            baseModel = regexp(prefList{i}, '^[^:]+', 'match', 'once');
            for j = 1:numel(models)
                if startsWith(lower(models{j}), lower(baseModel))
                    hit = models{j}; return;
                end
            end
        end
    end

    function best = pickStrongestVisionModel(visionModels)
        % Choose the strongest available vision model when no explicitly-preferred
        % one is installed. Ranks by model family (best-supported first) and then by
        % parameter size, so the default stays sensible as model catalogues change.
        familyRank = {'qwen3-vl','qwen2-vl','qwen-vl','llava','llama3.2-vision', ...
            'minicpm-v','internvl','pixtral','molmo','glm-4v','cogvlm','idefics', ...
            'gemini','claude-3','claude-sonnet','claude-opus','gpt-4o','bakllava','moondream'};
        nFam      = numel(familyRank);
        best      = visionModels{1};
        bestScore = -inf;
        for j = 1:numel(visionModels)
            mn = lower(visionModels{j});
            % Family score: earlier in familyRank = higher (0 if unknown family).
            fScore = 0;
            for r = 1:nFam
                if contains(mn, familyRank{r})
                    fScore = nFam - r + 1; break;
                end
            end
            % Size score from a parameter tag like ":235b", ":72b", ":7b".
            sTok = regexp(mn, ':(\d+(?:\.\d+)?)b', 'tokens', 'once');
            if ~isempty(sTok), sScore = str2double(sTok{1}); else, sScore = 0; end
            % Family dominates; parameter size breaks ties within a family.
            score = fScore * 1000 + sScore;
            if score > bestScore
                bestScore = score;
                best      = visionModels{j};
            end
        end
    end

    function testEmbeddings()
        % Probe the configured embedding model with a short test string.
        % Accepts both Ollama-style ({embeddings:[[...]]}) and OpenAI-style
        % ({data:[{embedding:[...]}]}) response shapes in cloud mode.
        try
            if strcmp(fig.UserData.apiType, 'cloud')
                data     = struct('model', fig.UserData.embedModel, 'input', 'test embedding');
                response = callCloudEmbeddingAPI(data);
                isOK = (isfield(response,'embeddings') && ~isempty(response.embeddings)) || ...
                    (isfield(response,'embedding')  && ~isempty(response.embedding))  || ...
                    (isfield(response,'data')       && ~isempty(response.data) && ...
                    isfield(response.data(1),'embedding') && ~isempty(response.data(1).embedding));
                if isOK
                    updateHistory('system', sprintf('✓ Embedding model "%s" is working!', fig.UserData.embedModel));
                else
                    error('Invalid embedding response (no embeddings/embedding/data field).');
                end
            else
                data     = struct('model', fig.UserData.embedModel, 'input', 'test embedding');
                response = webwrite(fig.UserData.embedUrl, data, fig.UserData.httpOptions);
                if (isfield(response,'embeddings') && ~isempty(response.embeddings)) || ...
                        (isfield(response,'embedding') && ~isempty(response.embedding))
                    updateHistory('system', sprintf('✓ Embedding model "%s" is working!', fig.UserData.embedModel));
                else
                    error('Invalid embedding response (no embeddings/embedding field).');
                end
            end
        catch ME
            updateHistory('system', sprintf('✗ Embedding test failed: %s', ME.message));
            if strcmp(fig.UserData.apiType, 'local')
                updateHistory('system', sprintf('Suggestion: Install with "ollama pull %s"', fig.UserData.embedModel));
            else
                updateHistory('system', 'Suggestion: Verify your API key and that the model is available on the cloud provider.');
            end
        end
    end

    function addDocuments()
        [files, path] = uigetfile(...
            {'*.txt;*.pdf;*.docx','Document Files (*.txt, *.pdf, *.docx)'},...
            'MultiSelect','on','Select documents to add to knowledge base');
        if ~isequal(files, 0)
            figure(fig);
            if ischar(files), files = {files}; end
            updateHistory('system', sprintf('Processing %d document(s)...', length(files)));
            for i = 1:length(files)
                processDocument(fullfile(path, files{i}));
            end
            updateKnowledgeBaseDisplay();
            updateSystemPromptWithDatabases();
            updateHistory('system', sprintf('Knowledge base updated: %d chunks total', length(fig.UserData.documentChunks)));
        end
    end

    function processDocument(filePath)
        try
            [~, filename, ~] = fileparts(filePath);
            textContent = extractDocumentText(filePath);
            if contains(textContent, 'Error:')
                updateHistory('system', sprintf('Failed to process %s: %s', filename, textContent));
                return;
            end
            chunks = splitTextIntoChunks(textContent, fig.UserData.chunkSize);
            updateHistory('system', sprintf('Processing %s: %d chunks', filename, length(chunks)));
            for i = 1:length(chunks)
                try
                    embedding = generateEmbedding(chunks{i});
                    fig.UserData.documentChunks{end+1} = chunks{i};
                    if isempty(fig.UserData.chunkEmbeddings)
                        fig.UserData.chunkEmbeddings = embedding;
                    else
                        fig.UserData.chunkEmbeddings(end+1,:) = embedding;
                    end
                    fig.UserData.chunkMetadata{end+1} = struct('filename', filename, 'chunk_id', i, 'file_path', filePath);
                catch ME
                    updateHistory('system', sprintf('Failed to embed chunk %d from %s: %s', i, filename, ME.message));
                end
            end
        catch ME
            updateHistory('system', sprintf('Error processing document %s: %s', filePath, ME.message));
        end
    end

    function chunks = splitTextIntoChunks(text, chunkSize)
        chunks = {};
        if isempty(text) || length(text) <= chunkSize
            chunks{1} = text; return;
        end
        sentences    = regexp(text, '[.!?]+\s+', 'split');
        currentChunk = '';
        for i = 1:length(sentences)
            testChunk = [currentChunk ' ' sentences{i}];
            if length(testChunk) > chunkSize && ~isempty(currentChunk)
                chunks{end+1} = strtrim(currentChunk);
                currentChunk  = sentences{i};
            else
                currentChunk = testChunk;
            end
        end
        if ~isempty(currentChunk), chunks{end+1} = strtrim(currentChunk); end
    end


    function relevantChunks = retrieveRelevantChunks(query)
        relevantChunks = {};
        if isempty(fig.UserData.documentChunks), return; end
        try
            queryEmbedding = generateEmbedding(query);
            similarities   = zeros(size(fig.UserData.chunkEmbeddings,1),1);
            for i = 1:size(fig.UserData.chunkEmbeddings,1)
                similarities(i) = cosineSimilarity(queryEmbedding, fig.UserData.chunkEmbeddings(i,:));
            end
            [~, sortedIndices] = sort(similarities,'descend');
            maxRetrievals      = min(fig.UserData.maxRetrievals, length(sortedIndices));
            threshold          = fig.UserData.similarityThreshold;
            for i = 1:maxRetrievals
                idx = sortedIndices(i);
                if similarities(idx) > threshold
                    relevantChunks{end+1} = struct('content', fig.UserData.documentChunks{idx},...
                        'metadata', fig.UserData.chunkMetadata{idx}, 'similarity', similarities(idx));
                end
            end
        catch ME
            updateHistory('system', sprintf('Retrieval error: %s', ME.message));
        end
    end

    function similarity = cosineSimilarity(vec1, vec2)
        dp = dot(vec1,vec2); n1 = norm(vec1); n2 = norm(vec2);
        if n1==0 || n2==0, similarity = 0; else, similarity = dp/(n1*n2); end
    end

    function clearKnowledgeBase()
        fig.UserData.documentChunks  = {};
        fig.UserData.chunkEmbeddings = [];
        fig.UserData.chunkMetadata   = {};
        updateKnowledgeBaseDisplay();
        updateSystemPromptWithDatabases();
        updateHistory('system', 'Knowledge base cleared');
    end

    function updateKnowledgeBaseDisplay()
        if isempty(fig.UserData.documentChunks)
            fig.UserData.kbList.Items   = {};
            fig.UserData.ragStatus.Text = 'Knowledge Base: Empty';
        else
            docs = {};
            for i = 1:length(fig.UserData.chunkMetadata)
                fn = fig.UserData.chunkMetadata{i}.filename;
                if ~ismember(fn, docs), docs{end+1} = fn; end
            end
            items = {};
            for i = 1:length(docs)
                cnt = sum(cellfun(@(x) strcmp(x.filename, docs{i}), fig.UserData.chunkMetadata));
                items{end+1} = sprintf('%s (%d chunks)', docs{i}, cnt);
            end
            fig.UserData.kbList.Items   = items;
            fig.UserData.ragStatus.Text = sprintf('Knowledge Base: %d documents, %d chunks', ...
                length(docs), length(fig.UserData.documentChunks));
        end
    end

    function browseFiles()
        [files, path] = uigetfile({'*.png;*.jpg;*.jpeg;*.pdf;*.docx;*.txt','Supported Files'}, 'MultiSelect','on');
        if ~isequal(files,0)
            figure(fig);
            if ischar(files), files = {files}; end
            fig.UserData.currentFiles    = fullfile(path, files);
            fig.UserData.fileList.Items  = cellstr(files);
        end
    end

    function sendMessage()
        if strcmp(fig.UserData.connectionStatus,'disconnected')
            uialert(fig,'Cannot send message: Ollama not connected','Connection Error');
            return;
        end
        prompt = inputField.Value;
        files  = fig.UserData.currentFiles;
        if isempty(prompt) && isempty(files), return; end

        sendButton.Enable = 'off';
        busyLabel = uilabel(inputPanel,'Text','Processing...',...
            'Position',[220 40 115 20],'FontSize',12,'FontColor',[1 0 0],'HorizontalAlignment','center');
        if ~isempty(prompt), updateHistory('user', prompt); end
        if ~isempty(files)
            for i = 1:length(files)
                updateHistory('system', ['Uploaded file: ' files{i}]);
            end
        end
        inputField.Value          = '';
        fig.UserData.currentFiles = {};
        fig.UserData.fileList.Items = {};
        drawnow;
        processRequest(prompt, files, @() onRequestComplete(busyLabel));
    end

    function processRequest(prompt, files, completionCallback)
        try
            fullPrompt     = '';
            imageEncodings = {};
            imageMimeTypes = {};

            if ~isempty(files)
                for i = 1:length(files)
                    [~,~,ext] = fileparts(files{i});
                    if ismember(lower(ext), {'.png','.jpg','.jpeg','.bmp'})
                        imageEncodings{end+1} = encode_image(files{i});
                        imageMimeTypes{end+1} = getImageMimeType(ext);
                    else
                        textContent = extractDocumentText(files{i});
                        fullPrompt  = [fullPrompt ' [Document: ' textContent '] '];
                    end
                end
            end

            if strcmp(fig.UserData.apiType, 'cloud')
                fig.UserData.cloudChatUrl  = 'https://api.ollama.com/v1/chat/completions';
                fig.UserData.cloudEmbedUrl = 'https://api.ollama.com/api/embed';
            end

            contextPrompt = '';
            if fig.UserData.ragToggle.Value && ~isempty(fig.UserData.documentChunks)
                relevantChunks = retrieveRelevantChunks(prompt);
                if ~isempty(relevantChunks)
                    contextPrompt = 'RELEVANT CONTEXT FROM DOCUMENTS: ';
                    for i = 1:length(relevantChunks)
                        chunk = relevantChunks{i};
                        contextPrompt = sprintf('%s [From %s (sim:%.2f): %s]', ...
                            contextPrompt, chunk.metadata.filename, chunk.similarity, chunk.content);
                    end
                    contextPrompt = [contextPrompt ' END CONTEXT. '];
                    updateHistory('system', sprintf('Retrieved %d relevant document chunks', length(relevantChunks)));
                end
            end

            if fig.UserData.ragToggle.Value && ~isempty(fig.UserData.rockModule) && ...
                    ~isempty(fig.UserData.rockModule.rockDatabase)
                rockContext = retrieveRockContext(prompt);
                if ~isempty(rockContext)
                    contextPrompt = [contextPrompt rockContext];
                end
            end

            fullPrompt = [contextPrompt fullPrompt prompt];

            if ~strcmp(fig.UserData.messages(1).content, fig.UserData.systemPrompt)
                fig.UserData.messages(1).content = fig.UserData.systemPrompt;
            end
            fig.UserData.messages(end+1) = struct('role', 'user', 'content', fullPrompt);

            if strcmp(fig.UserData.apiType, 'cloud')
                msgs    = fig.UserData.messages;
                msgCell = cell(1, length(msgs));
                for i = 1:length(msgs)
                    if ~isempty(imageEncodings) && i == length(msgs)
                        safeContent  = sanitizeForJSON(msgs(i).content);
                        contentParts = {struct('type', 'text', 'text', safeContent)};
                        for k = 1:length(imageEncodings)
                            dataUrl = ['data:' imageMimeTypes{k} ';base64,' imageEncodings{k}];
                            contentParts{end+1} = struct('type', 'image_url', 'image_url', struct('url', dataUrl));
                        end
                        msgCell{i} = struct('role', msgs(i).role, 'content', {contentParts});
                    else
                        safeContent = sanitizeForJSON(msgs(i).content);
                        msgCell{i}  = struct('role', msgs(i).role, 'content', safeContent);
                    end
                end

                data = struct('model', fig.UserData.model, 'messages', {msgCell}, 'stream', false, ...
                    'options', struct(...
                    'temperature', fig.UserData.modelOptions.temperature, ...
                    'top_p',       fig.UserData.modelOptions.top_p, ...
                    'top_k',       fig.UserData.modelOptions.top_k, ...
                    'num_ctx',     fig.UserData.modelOptions.num_ctx, ...
                    'num_predict', fig.UserData.modelOptions.num_predict, ...
                    'seed',        fig.UserData.modelOptions.seed));

                response   = callCloudAPI(data);
                aiResponse = char(response.message.content);
            else
                data = struct('model', fig.UserData.model, 'prompt', buildPrompt(fig.UserData.messages), ...
                    'stream', false, 'options', fig.UserData.modelOptions);
                if ~isempty(imageEncodings), data.images = imageEncodings; end
                response   = webwrite(fig.UserData.apiUrl, data, fig.UserData.httpOptions);
                aiResponse = char(response.response);
            end

            updateHistory('assistant', aiResponse);
            fig.UserData.messages(end+1) = struct('role', 'assistant', 'content', char(aiResponse));

        catch ME
            updateHistory('system', ['Error: ' ME.message]);
        end
        completionCallback();
    end

    function rockContext = retrieveRockContext(prompt)
        rockContext = '';
        if isempty(fig.UserData.rockModule) || isempty(fig.UserData.rockModule.rockDatabase)
            return;
        end

        rockKeywords = {'rock','mineral','stone','sample','specimen','geology','geological',...
            'granite','basalt','gabbro','diorite','andesite','rhyolite','obsidian','pumice','scoria','tuff','igneous',...
            'limestone','sandstone','shale','mudstone','siltstone','conglomerate','breccia','chalk','coal','dolomite','sedimentary',...
            'marble','quartzite','schist','gneiss','slate','phyllite','amphibolite','migmatite','hornfels','metamorphic',...
            'quartz','feldspar','mica','calcite','olivine','pyroxene','amphibole',...
            'texture','grain','crystalline','foliation','layering','weathering',...
            'formation','magma','lava','sediment','metamorphism',...
            'classify','identify','determine type','what type','which rock'};

        queryLower   = lower(prompt);
        isRockQuery  = any(cellfun(@(k) contains(queryLower, k), rockKeywords));
        if ~isRockQuery, return; end

        try
            numSamples = min(3, length(fig.UserData.rockModule.rockDatabase));

            canDoSemantic = false;
            if ~isempty(fig.UserData.rockModule.textSearchIndex) && ...
                    ~isempty(fig.UserData.rockModule.embedFunction)
                try
                    testEmbed    = fig.UserData.rockModule.embedFunction('test');
                    storedSample = fig.UserData.rockModule.rockDatabase{1};
                    storedDim    = 0;
                    if isfield(storedSample, 'text_embedding') && ~isempty(storedSample.text_embedding)
                        storedDim = length(storedSample.text_embedding);
                    end
                    if storedDim > 0 && length(testEmbed) == storedDim
                        canDoSemantic = true;
                    else
                        updateHistory('system', sprintf('⚠️  Rock text embedding dimension mismatch (stored: %d, current: %d). Falling back to keyword search.', storedDim, length(testEmbed)));
                    end
                catch
                    canDoSemantic = false;
                end
            end

            if canDoSemantic
                try
                    rockResults = fig.UserData.rockModule.retrieveSimilarByText(prompt, numSamples);
                    highConfResults = {};
                    for i = 1:length(rockResults)
                        if rockResults{i}.similarity >= 0.15
                            highConfResults{end+1} = rockResults{i};
                        end
                    end
                    if ~isempty(highConfResults)
                        rockContext = buildRockContextString(highConfResults, 'semantic');
                        updateHistory('system', sprintf('🪨 Retrieved %d relevant rock samples (semantic search)', length(highConfResults)));
                        return;
                    end
                catch ME
                    updateHistory('system', sprintf('Semantic rock search failed: %s', ME.message));
                end
            end

            stats = fig.UserData.rockModule.getDatabaseStats();
            mentionedTypes = {};
            for i = 1:length(stats.rockTypes)
                if contains(queryLower, lower(stats.rockTypes{i}))
                    mentionedTypes{end+1} = stats.rockTypes{i};
                end
            end

            if ~isempty(mentionedTypes)
                rockContext = sprintf('\n\n--- ROCK DATABASE INFORMATION ---\nYou have samples of the following rock types mentioned in the query:\n\n');
                for i = 1:length(mentionedTypes)
                    rockType = mentionedTypes{i};
                    count    = ternary(isKey(stats.countsPerType, rockType), stats.countsPerType(rockType), 1);
                    sampleIdx = [];
                    for si = 1:length(fig.UserData.rockModule.rockDatabase)
                        if strcmpi(fig.UserData.rockModule.rockDatabase{si}.label, rockType)
                            sampleIdx = si; break;
                        end
                    end
                    if ~isempty(sampleIdx)
                        sample      = fig.UserData.rockModule.rockDatabase{sampleIdx};
                        rockContext = sprintf('%s**%s** (%d sample%s):\n', rockContext, rockType, count, ternary(count > 1, 's', ''));
                        if ~isempty(sample.notes)
                            rockContext = sprintf('%s  Notes: %s\n', rockContext, sample.notes);
                        end
                        if isfield(sample, 'llm_description') && ~isempty(sample.llm_description)
                            desc = sample.llm_description;
                            if length(desc) > 300, desc = [desc(1:297) '...']; end
                            rockContext = sprintf('%s  Description: %s\n', rockContext, desc);
                        end
                        rockContext = sprintf('%s\n', rockContext);
                    end
                end
                rockContext = sprintf('%s--- END ROCK DATABASE ---\n\n', rockContext);
                updateHistory('system', sprintf('🪨 Provided info for %d rock type(s)', length(mentionedTypes)));
                return;
            end

            rockContext = sprintf('\n\n--- ROCK DATABASE SUMMARY ---\nTotal samples: %d\nAvailable rock types: %s\n--- END SUMMARY ---\n\n', ...
                stats.totalSamples, strjoin(stats.rockTypes, ', '));
            updateHistory('system', '🪨 Provided rock database summary');

        catch ME
            updateHistory('system', sprintf('Rock context retrieval skipped: %s', ME.message));
            rockContext = '';
        end
    end

    function contextStr = buildRockContextString(rockResults, searchType)
        if nargin < 2, searchType = 'semantic'; end
        contextStr = sprintf('\n\n--- RELEVANT ROCK SAMPLES (%s search) ---\n\n', upper(searchType));
        for i = 1:length(rockResults)
            try
                sample     = rockResults{i}.sample;
                similarity = rockResults{i}.similarity;
                contextStr = sprintf('%s**Sample %d: %s** (similarity: %.3f)\n', contextStr, i, sample.label, similarity);
                if isfield(sample, 'notes') && ~isempty(sample.notes)
                    contextStr = sprintf('%s  Field Notes: %s\n', contextStr, sample.notes);
                end
                if isfield(sample, 'llm_description') && ~isempty(sample.llm_description)
                    desc = sample.llm_description;
                    if length(desc) > 400, desc = [desc(1:397) '...']; end
                    contextStr = sprintf('%s  Geological Description: %s\n', contextStr, desc);
                end
                if isfield(sample, 'timestamp')
                    contextStr = sprintf('%s  Added: %s\n', contextStr, char(sample.timestamp));
                end
                contextStr = sprintf('%s\n', contextStr);
            catch
            end
        end
        contextStr = [sprintf('%s--- END ROCK SAMPLES ---\n\n', contextStr) ...
            'Note: Use this geological information to answer the query accurately.\n\n'];
    end

    function response = callCloudAPI(data)
        if isempty(fig.UserData.apiKey)
            error('API key not set. Create one at https://api.ollama.com/settings/api-keys');
        end
        chatUrl     = 'https://api.ollama.com/v1/chat/completions';
        requestData = struct('model', data.model, 'messages', {data.messages}, 'stream', false);

        % Primary path: read generation params from the 'options' sub-struct.
        % This is the format used by all main classification and chat calls.
        if isfield(data, 'options')
            opts = data.options;
            if isfield(opts, 'temperature'),  requestData.temperature = opts.temperature; end
            if isfield(opts, 'top_p'),        requestData.top_p       = opts.top_p;       end
            if isfield(opts, 'num_predict') && opts.num_predict > 0
                requestData.max_tokens = opts.num_predict;
            end
        end

        % Top-level values override the options sub-struct when both are present,
        % which lets callers use either format without silent failures.
        if isfield(data, 'temperature')
            requestData.temperature = data.temperature;
        end
        if isfield(data, 'top_p')
            requestData.top_p = data.top_p;
        end
        if isfield(data, 'max_tokens') && data.max_tokens > 0
            requestData.max_tokens = data.max_tokens;
        end

        httpOpts = weboptions('MediaType', 'application/json', 'RequestMethod', 'post', ...
            'ArrayFormat', 'json', ...
            'HeaderFields', {'Authorization', ['Bearer ' fig.UserData.apiKey]}, 'Timeout', 300);
        try
            response = webwriteWithRetry(chatUrl, requestData, httpOpts, 3, 2);
        catch ME
            if contains(ME.message, '400')
                error('Cloud API returned 400 Bad Request. Check model "%s" is available and API key is valid.\nOriginal error: %s', data.model, ME.message);
            elseif contains(ME.message, '401')
                error('Cloud API authentication failed (401). Verify your API key at https://api.ollama.com/settings/api-keys\nOriginal error: %s', ME.message);
            else
                rethrow(ME);
            end
        end
        if isfield(response, 'choices') && ~isempty(response.choices)
            msg = response.choices(1).message;
            if iscell(msg.content)
                textParts   = cellfun(@(p) ternary(isfield(p,'text') && strcmp(p.type,'text'), p.text, ''), msg.content, 'UniformOutput', false);
                msg.content = strjoin(textParts(~cellfun('isempty', textParts)), ' ');
            end
            response.message = msg;
        end
    end

    function response = callCloudEmbeddingAPI(data)
        if isempty(fig.UserData.apiKey)
            error('API key not set. Create one at https://api.ollama.com/settings/api-keys');
        end
        embedUrl    = 'https://api.ollama.com/api/embed';
        httpOpts    = weboptions('MediaType', 'application/json', 'RequestMethod', 'post', ...
            'ArrayFormat', 'json', ...
            'HeaderFields', {'Authorization', ['Bearer ' fig.UserData.apiKey]; 'Content-Type', 'application/json'}, ...
            'Timeout', 300);
        requestData = struct('model', data.model, 'input', data.input);
        try
            response = webwrite(embedUrl, requestData, httpOpts);
        catch ME
            if contains(ME.message, '301') || contains(ME.message, 'MovedPermanently')
                error('Embed URL redirected (301). Check API status at https://api.ollama.com');
            end
            rethrow(ME);
        end
    end

    function handleNewChat()
        fig.UserData.messages = struct('role',{'system'},'content',{fig.UserData.systemPrompt});
        historyBox.HTMLSource = '<html><body style="font-family: Arial; font-size: 12px; background-color: white; padding: 10px;"></body></html>';
        fig.UserData.currentFiles       = {};
        fig.UserData.fileList.Items     = {};
        updateHistory('system', sprintf('New chat session started with RAG %s', ternary(fig.UserData.ragToggle.Value,'enabled','disabled')));
    end

    function onRequestComplete(busyLabel)
        sendButton.Enable = 'on';
        delete(busyLabel);
        drawnow;
    end

    function updateSystemPromptWithDatabases()
        basePrompt = ['You are a helpful geological and research assistant with access to: ' ...
            '(1) uploaded text documents, and (2) a rock classification database.'];
        dbInfo = '';

        if ~isempty(fig.UserData.documentChunks)
            docs = {};
            for i = 1:length(fig.UserData.chunkMetadata)
                fn = fig.UserData.chunkMetadata{i}.filename;
                if ~ismember(fn, docs), docs{end+1} = fn; end
            end
            dbInfo = sprintf('%s Loaded documents (%d): %s.', dbInfo, length(docs), strjoin(docs, ', '));
        end

        if ~isempty(fig.UserData.rockModule) && ~isempty(fig.UserData.rockModule.rockDatabase)
            stats      = fig.UserData.rockModule.getDatabaseStats();
            safeTypes  = cellfun(@(t) sanitizeForJSON(t), stats.rockTypes, 'UniformOutput', false);
            dbInfo     = sprintf('%s Rock database (%d samples, %d types): %s.', ...
                dbInfo, stats.totalSamples, length(stats.rockTypes), strjoin(safeTypes, ', '));
            if stats.hasTextEmbeddings
                dbInfo = [dbInfo ' Semantic search enabled.'];
            end
        end

        newPrompt = ternary(isempty(dbInfo), ...
            [basePrompt ' Provide scientifically accurate responses.'], ...
            [basePrompt dbInfo ' Provide scientifically accurate responses.']);

        fig.UserData.systemPrompt = sanitizeForJSON(newPrompt);
        if ~isempty(fig.UserData.messages)
            fig.UserData.messages(1).content = fig.UserData.systemPrompt;
        end
    end

    function updateHistory(role, content)
        currentHTML  = historyBox.HTMLSource;
        bodyStart    = strfind(currentHTML,'<body');
        bodyEnd      = strfind(currentHTML,'</body>');
        if ~isempty(bodyStart) && ~isempty(bodyEnd)
            bodyTagEnd       = strfind(currentHTML(bodyStart:end),'>');
            bodyContentStart = bodyStart + bodyTagEnd(1);
            bodyContent      = currentHTML(bodyContentStart:bodyEnd-1);
        else
            bodyContent = '';
        end
        esc = @(s) strrep(strrep(s,'<','&lt;'),'>','&gt;');
        switch role
            case 'user'
                newEntry = sprintf('<div style="color:red;font-weight:bold;margin:5px 0;">You: %s</div>', esc(content));
            case 'assistant'
                sep      = '<hr style="border:1px solid #ccc;margin:10px 0;">';
                newEntry = sprintf('%s<div style="color:blue;margin:5px 0;"><strong>Assistant:</strong> %s</div>%s', sep, esc(content), sep);
            case 'system'
                newEntry = sprintf('<div style="color:gray;font-style:italic;margin:5px 0;">System: %s</div>', esc(content));
        end
        newHTML = sprintf('<html><body style="font-family:Arial;font-size:12px;background-color:white;padding:10px;">%s%s</body></html>', bodyContent, newEntry);
        historyBox.HTMLSource = newHTML;
        historyBox.HTMLSource = strrep(historyBox.HTMLSource,'</body>','<script>window.scrollTo(0,document.body.scrollHeight);</script></body>');
    end

    function openSettings(parentFig)
        settingsFig = uifigure('Name','LLM Settings','Position',[400 200 600 600]);
        movegui(settingsFig,'center');
        figure(settingsFig);
        tabGroup = uitabgroup(settingsFig,'Position',[10 10 580 580]);

        connectionTab = uitab(tabGroup,'Title','Connection');
        modelTab      = uitab(tabGroup,'Title','Model Parameters');
        ragTab        = uitab(tabGroup,'Title','RAG Settings');
        promptTab     = uitab(tabGroup,'Title','System Prompt');
        researchTab   = uitab(tabGroup,'Title','Research');

        createConnectionSettings(connectionTab, parentFig);
        createModelSettings(modelTab, parentFig);
        createRAGSettings(ragTab, parentFig);
        createPromptSettings(promptTab, parentFig);
        createResearchSettings(researchTab, parentFig);

        uibutton(settingsFig,'push','Text','Save All Settings',...
            'Position',[220 13 100 30],'FontSize',12,'FontWeight','bold',...
            'BackgroundColor',[0.2 0.7 0.2],'FontColor',[1 1 1],...
            'ButtonPushedFcn',@(~,~) saveAllSettings());

        uibutton(settingsFig,'push','Text','Cancel',...
            'Position',[360 13 100 30],'FontSize',12,...
            'ButtonPushedFcn',@(~,~) close(settingsFig));

        % Cohesive light theme across the Settings window and all its tabs.
        fmApplyTheme(settingsFig);

        function createConnectionSettings(tab, pFig)
            grid = uigridlayout(tab, [11 2]);
            grid.RowHeight   = repmat({'fit'}, 1, 11);
            grid.ColumnWidth = [150 400];

            uilabel(grid, 'Text', 'API Type:', 'FontWeight', 'bold');
            apiTypeDropdown = uidropdown(grid, 'Items', {'local', 'cloud'}, ...
                'Value', pFig.UserData.apiType);

            uilabel(grid, 'Text', 'Local API URL:', 'FontWeight', 'bold');
            apiField = uieditfield(grid, 'text', 'Value', pFig.UserData.apiUrl, ...
                'Enable', strcmp(pFig.UserData.apiType, 'local'));

            uilabel(grid, 'Text', 'Local Embed URL:', 'FontWeight', 'bold');
            embedField = uieditfield(grid, 'text', 'Value', pFig.UserData.embedUrl, ...
                'Enable', strcmp(pFig.UserData.apiType, 'local'));

            uilabel(grid, 'Text', 'Cloud Chat URL:', 'FontWeight', 'bold');
            cloudApiField = uieditfield(grid, 'text', 'Value', pFig.UserData.cloudChatUrl, ...
                'Enable', strcmp(pFig.UserData.apiType, 'cloud'), ...
                'Placeholder', 'https://api.ollama.com/v1/chat/completions');

            uilabel(grid, 'Text', 'Cloud Embed URL:', 'FontWeight', 'bold');
            cloudEmbedField = uieditfield(grid, 'text', 'Value', pFig.UserData.cloudEmbedUrl, ...
                'Enable', strcmp(pFig.UserData.apiType, 'cloud'), ...
                'Placeholder', 'https://api.ollama.com/api/embed');

            uilabel(grid, 'Text', 'API Key:', 'FontWeight', 'bold');
            apiKeyField = uieditfield(grid, 'text', 'Value', pFig.UserData.apiKey, ...
                'Enable', strcmp(pFig.UserData.apiType, 'cloud'), ...
                'Placeholder', 'Enter your Ollama Cloud API key');

            refreshModelsBtn = uibutton(grid, 'push', 'Text', '↻  Fetch / Refresh Model Lists', ...
                'FontWeight', 'bold', 'BackgroundColor', [0.2 0.5 0.8], 'FontColor', [1 1 1], ...
                'ButtonPushedFcn', @(~,~) refreshModelsFromCurrentSettings());
            refreshModelsBtn.Layout.Column = [1 2];

            % ── Chat Model: use verified cloud list when in cloud mode ─────────────
            uilabel(grid, 'Text', 'Chat Model:', 'FontWeight', 'bold');
            if strcmp(pFig.UserData.apiType, 'cloud') && ~isempty(pFig.UserData.verifiedCloudModels)
                chatModels = filterOutEmbeddingModels(pFig.UserData.verifiedCloudModels);
            else
                chatModels = filterOutEmbeddingModels(pFig.UserData.availableModels);
            end
            if isempty(chatModels)
                % No installed/available chat models — show a guide, never a fake name.
                chatModels = {'(no chat model — run: ollama pull llava)'};
            end
            if ~isempty(pFig.UserData.model) && ~ismember(pFig.UserData.model, chatModels)
                chatModels = [{pFig.UserData.model}, chatModels];
            end
            currentChatModel = pFig.UserData.model;
            if isempty(currentChatModel) || ~ismember(currentChatModel, chatModels)
                currentChatModel = chatModels{1};
            end
            modelField = uidropdown(grid, 'Items', chatModels, 'Value', currentChatModel);

            % ── Embedding Model ───────────────────────────────────────────────────
            uilabel(grid, 'Text', 'Embedding Model:', 'FontWeight', 'bold');
            embedModels = pFig.UserData.availableEmbedModels;
            if isempty(embedModels) || (iscell(embedModels) && strcmp(embedModels{1}, 'Loading...'))
                embedModels = {};
            end
            % The built-in, offline, Ollama-independent embedding is ALWAYS offered
            % and is the recommended default — it cannot mismatch and needs no setup.
            builtinEmbedLabel = 'Built-in (offline, no Ollama) — recommended';
            embedModels = [{builtinEmbedLabel}, embedModels(:)'];
            currentEmbed = pFig.UserData.embedModel;
            if isempty(currentEmbed) || contains(lower(char(currentEmbed)),'built-in') || ...
                    ~ismember(currentEmbed, embedModels)
                currentEmbed = builtinEmbedLabel;   % default to built-in
            end
            embedModelField = uidropdown(grid, 'Items', embedModels, 'Value', currentEmbed, ...
                'Tooltip', sprintf(['Built-in: a deterministic, offline embedding tuned for rock ' ...
                'descriptions — no Ollama, no downloads, and it can never silently mismatch ' ...
                'the database.\nOr pick an installed Ollama embedding model for neural ' ...
                'semantic matching (then keep that model fixed and rebuild text embeddings ' ...
                'if you change it).']));

            % ── Vision Model ──────────────────────────────────────────────────────

            connectionDirty = false;

            apiField.ValueChangedFcn    = @(~,~) markDirty();
            apiKeyField.ValueChangedFcn = @(~,~) markDirty();

            function markDirty(), connectionDirty = true; end

        tab.UserData.isConnectionDirty = @() connectionDirty;
        tab.UserData.apiTypeDropdown   = apiTypeDropdown;
        tab.UserData.apiField          = apiField;
        tab.UserData.embedField        = embedField;
        tab.UserData.cloudApiField     = cloudApiField;
        tab.UserData.cloudEmbedField   = cloudEmbedField;
        tab.UserData.apiKeyField       = apiKeyField;
        tab.UserData.modelField        = modelField;
        tab.UserData.embedModelField   = embedModelField;

        apiTypeDropdown.ValueChangedFcn = @(~,~) onApiTypeChanged();
        % If Settings opened while already in cloud mode with no cached
        % list (e.g. first launch), auto-populate now.
        if strcmp(pFig.UserData.apiType, 'cloud') && ...
                isempty(pFig.UserData.verifiedCloudModels)
            fetchCatalogForDisplay();
        end

        % -----------------------------------------------------------------
            function onApiTypeChanged()
                markDirty();
                isLocal = strcmp(apiTypeDropdown.Value, 'local');
                apiField.Enable        = isLocal;
                embedField.Enable      = isLocal;
                cloudApiField.Enable   = ~isLocal;
                cloudEmbedField.Enable = ~isLocal;
                apiKeyField.Enable     = ~isLocal;

                if isLocal
                    % Clear stale cloud model cache so it cannot bleed into local lists
                    pFig.UserData.verifiedCloudModels = {};
                    pFig.UserData.failedCloudModels   = {};
                    refreshModelsFromCurrentSettings();
                else
                    % Switching to cloud — populate from cache if available,
                    % otherwise auto-fetch the catalogue (no probing needed).
                    if ~isempty(pFig.UserData.verifiedCloudModels)
                        cloudChatMods = filterOutEmbeddingModels(pFig.UserData.verifiedCloudModels);
                        if ~isempty(cloudChatMods)
                            modelField.Items = cloudChatMods;
                            modelField.Value = selectBestModel(cloudChatMods, 'cloud');
                        end
                        refreshVisionEmbedDropdowns(pFig.UserData.verifiedCloudModels);
                    else
                        fetchCatalogForDisplay();   % auto — no button press required
                    end
                end
            end

            % -----------------------------------------------------------------
            function refreshVisionEmbedDropdowns(sourceModels)
                % Update the embed-model dropdown from a given model list.
                % Vision model is managed exclusively by the main-GUI panel.
                embedMods = {};
                for ii = 1:length(sourceModels)
                    mn = lower(sourceModels{ii});
                    if contains(mn,'embed')||contains(mn,'minilm')||contains(mn,'bge')|| ...
                            contains(mn,'gte')||contains(mn,'nomic')||contains(mn,'mxbai')
                        embedMods{end+1} = sourceModels{ii};
                    end
                end
                if ~isempty(embedMods)
                    embedModelField.Items = embedMods;
                    if ismember(pFig.UserData.embedModel, embedMods)
                        embedModelField.Value = pFig.UserData.embedModel;
                    else
                        embedModelField.Value = embedMods{1};
                    end
                end
            end

            function fetchCatalogForDisplay()
                % Fetch the full cloud catalogue (no per-model probing) and
                % populate all dropdowns immediately. Fast — one HTTP GET only.
                key = strtrim(char(apiKeyField.Value));
                if isempty(key)
                    modelField.Items = {'Enter API key above, then click ↻ Fetch'};
                    modelField.Value = modelField.Items{1};
                    return;
                end
                try
                    httpOpts = weboptions('RequestMethod','get','Timeout',15,...
                        'HeaderFields',{'Authorization',['Bearer ' key]});
                    resp = webread('https://api.ollama.com/v1/models', httpOpts);
                    catalogModels = {};
                    if isfield(resp,'data') && ~isempty(resp.data)
                        for ii = 1:length(resp.data)
                            if isfield(resp.data(ii),'id') && ~isempty(resp.data(ii).id)
                                catalogModels{end+1} = char(resp.data(ii).id);
                            end
                        end
                        catalogModels = unique(catalogModels,'stable');
                    end
                    if isempty(catalogModels)
                        modelField.Items = {'No models returned — check API key'};
                        modelField.Value = modelField.Items{1};
                        return;
                    end
                    pFig.UserData.verifiedCloudModels = catalogModels;   % cache
                    % Main-panel vision models are updated only when settings are saved,
                    % not while the user is still browsing the Settings dialog.
                    chatMods = filterOutEmbeddingModels(catalogModels);
                    if isempty(chatMods), chatMods = catalogModels; end
                    modelField.Items = chatMods;
                    modelField.Value = selectBestModel(chatMods, 'cloud');
                    refreshVisionEmbedDropdowns(catalogModels);
                catch ME
                    modelField.Items = {sprintf('Fetch failed (%s) — click ↻', ME.message)};
                    modelField.Value = modelField.Items{1};
                end
            end

            % -----------------------------------------------------------------
            function refreshModelsFromCurrentSettings()

                knownVisionKeywords = {'llava','vision','bakllava','moondream', ...
                    'llama3.2-vision','minicpm-v','cogvlm','phi3-vision','qwen-vl', ...
                    'qwen2-vl','qwen3-vl','internvl','idefics','deepseek-vl','gemma3'};

                try
                    if strcmp(apiTypeDropdown.Value, 'local')
                        % ── Local: query /api/tags — no probing needed ────────────
                        testOpts     = weboptions('RequestMethod', 'get', 'Timeout', 10, 'ContentType', 'json');
                        localTagsUrl = strrep(apiField.Value, '/api/generate', '/api/tags');
                        resp         = webread(localTagsUrl, testOpts);
                        allModels    = {};
                        if isfield(resp, 'models') && ~isempty(resp.models)
                            if iscell(resp.models)
                                allModels = cellfun(@(m) char(m.name), resp.models, 'UniformOutput', false);
                            else
                                allModels = arrayfun(@(m) char(m.name), resp.models, 'UniformOutput', false);
                            end
                            allModels = unique(allModels(~cellfun('isempty', allModels)), 'stable');
                        end
                        accessibleModels = allModels;
                        % Exclude cloud-deployment model variants from local-mode
                        % Settings dropdowns (same filter as testOllamaConnection).
                        if ~isempty(accessibleModels)
                            isCloudTag_ = ~cellfun('isempty', ...
                                regexp(lower(accessibleModels), '[-:]cloud$'));
                            accessibleModels = accessibleModels(~isCloudTag_);
                        end
                        % Clear any lingering cloud cache — we are now on local
                        pFig.UserData.verifiedCloudModels = {};
                        pFig.UserData.failedCloudModels   = {};
                        % Sync main-figure UserData so the next Settings open is clean
                        pFig.UserData.availableModels     = accessibleModels;

                    else
                        % ── Cloud: fetch catalogue then probe (user explicitly requested) ──
                        key = apiKeyField.Value;
                        if isempty(key)
                            uialert(settingsFig, ...
                                'Please enter your API key first, then click Fetch / Refresh Model Lists.', ...
                                'API Key Required', 'Icon', 'warning');
                            return;
                        end
                        httpOpts = weboptions('RequestMethod', 'get', 'Timeout', 30, ...
                            'HeaderFields', {'Authorization', ['Bearer ' key]});
                        resp     = webread('https://api.ollama.com/v1/models', httpOpts);
                        allModels = {};
                        if isfield(resp, 'data') && ~isempty(resp.data)
                            for ii = 1:length(resp.data)
                                if isfield(resp.data(ii), 'id') && ~isempty(resp.data(ii).id)
                                    allModels{end+1} = char(resp.data(ii).id);
                                end
                            end
                            allModels = unique(allModels, 'stable');
                        end

                        % Probe with forceAll=true (explicit user action)
                        [accessibleModels, nCatalog] = probeCloudModels(allModels, key, settingsFig, true);
                        figure(settingsFig);

                        if isempty(accessibleModels)
                            uialert(settingsFig, ...
                                sprintf(['No accessible models found (catalogue had %d).\n\n' ...
                                'Check your API key and plan at https://ollama.com/settings'], nCatalog), ...
                                'No Accessible Models', 'Icon', 'warning');
                            return;
                        end
                        uialert(settingsFig, ...
                            sprintf('%d / %d models accessible with your API key.', ...
                            length(accessibleModels), nCatalog), ...
                            'Probe Complete', 'Icon', 'success');
                        figure(settingsFig);
                    end

                    if isempty(accessibleModels)
                        uialert(settingsFig, 'No models found. Check your connection / API key.', ...
                            'No Models', 'Icon', 'warning');
                        return;
                    end

                    % ── Populate Chat Model dropdown ──────────────────────────────
                    chatMods = filterOutEmbeddingModels(accessibleModels);
                    if isempty(chatMods), chatMods = accessibleModels; end
                    modelField.Items = chatMods;
                    if ismember(pFig.UserData.model, chatMods)
                        modelField.Value = pFig.UserData.model;
                    else
                        modelField.Value = selectBestModel(chatMods, apiTypeDropdown.Value);
                    end

                    % ── Populate Embedding Model dropdown ─────────────────────────
                    embedMods = {};
                    for ii = 1:length(accessibleModels)
                        mn = lower(accessibleModels{ii});
                        if contains(mn,'embed') || contains(mn,'minilm') || contains(mn,'bge') || ...
                                contains(mn,'gte')   || contains(mn,'nomic')  || contains(mn,'mxbai')
                            embedMods{end+1} = accessibleModels{ii};
                        end
                    end
                    if isempty(embedMods)
                        % None found among accessible models — guide, never fake.
                        embedMods = {'(no embedding model — run: ollama pull nomic-embed-text)'};
                    end
                    embedModelField.Items = embedMods;
                    if ismember(pFig.UserData.embedModel, embedMods)
                        embedModelField.Value = pFig.UserData.embedModel;
                    else
                        embedModelField.Value = embedMods{1};
                    end


                catch ME
                    if strcmp(apiTypeDropdown.Value, 'local')
                        % Wipe all three dropdowns so no stale cloud names remain visible
                        noOllama = '(Ollama not reachable — is it running?)';
                        modelField.Items       = {noOllama};
                        modelField.Value       = noOllama;
                        embedModelField.Items  = {noOllama};
                        embedModelField.Value  = noOllama;
                        visionModelField.Items = {noOllama};
                        visionModelField.Value = noOllama;
                        uialert(settingsFig, ...
                            sprintf(['Could not reach local Ollama:\n%s\n\n' ...
                            'Make sure Ollama is running (ollama serve).'], ...
                            ME.message), ...
                            'Local Ollama Not Reachable', 'Icon', 'warning');
                    else
                        uialert(settingsFig, ...
                            sprintf('Could not fetch models:\n%s', ME.message), ...
                            'Fetch Error', 'Icon', 'error');
                    end
                end
            end % refreshModelsFromCurrentSettings


        end % createConnectionSettings

        function createModelSettings(tab, pFig)
            grid = uigridlayout(tab,[12 2]);
            grid.RowHeight   = repmat({'fit'},1,12);
            grid.ColumnWidth = [200 350];

            uilabel(grid,'Text','Temperature (0-2):','FontWeight','bold');
            tempSp = uispinner(grid,'Limits',[0 2],'Step',0.1,'Value',pFig.UserData.modelOptions.temperature,'ValueDisplayFormat','%.2f');
            uilabel(grid,'Text','Top P (0-1):','FontWeight','bold');
            topPSp = uispinner(grid,'Limits',[0 1],'Step',0.05,'Value',pFig.UserData.modelOptions.top_p,'ValueDisplayFormat','%.2f');
            uilabel(grid,'Text','Top K (1-100):','FontWeight','bold');
            topKSp = uispinner(grid,'Limits',[1 100],'Step',1,'Value',pFig.UserData.modelOptions.top_k);
            uilabel(grid,'Text','Context Length:','FontWeight','bold');
            ctxSp  = uispinner(grid,'Limits',[512 32768],'Step',256,'Value',pFig.UserData.modelOptions.num_ctx);
            uilabel(grid,'Text','Max Tokens (-1=unlimited):','FontWeight','bold');
            predSp = uispinner(grid,'Limits',[-1 16384],'Step',64,'Value',pFig.UserData.modelOptions.num_predict);
            uilabel(grid,'Text','Seed (0=random):','FontWeight','bold');
            seedSp = uispinner(grid,'Limits',[0 2147483647],'Step',1,'Value',pFig.UserData.modelOptions.seed);
            uilabel(grid,'Text','Repeat Penalty:','FontWeight','bold');
            repSp  = uispinner(grid,'Limits',[0 2],'Step',0.05,'Value',getOptVal(pFig,'repeat_penalty',1.1),'ValueDisplayFormat','%.2f');
            uilabel(grid,'Text','Presence Penalty:','FontWeight','bold');
            preSp  = uispinner(grid,'Limits',[-2 2],'Step',0.1,'Value',getOptVal(pFig,'presence_penalty',0),'ValueDisplayFormat','%.2f');
            uilabel(grid,'Text','Frequency Penalty:','FontWeight','bold');
            frqSp  = uispinner(grid,'Limits',[-2 2],'Step',0.1,'Value',getOptVal(pFig,'frequency_penalty',0),'ValueDisplayFormat','%.2f');
            uilabel(grid,'Text','TFS Z:','FontWeight','bold');
            tfsSp  = uispinner(grid,'Limits',[0 1],'Step',0.05,'Value',getOptVal(pFig,'tfs_z',1),'ValueDisplayFormat','%.2f');
            uilabel(grid,'Text','Mirostat (0/1/2):','FontWeight','bold');
            mirSp  = uispinner(grid,'Limits',[0 2],'Step',1,'Value',getOptVal(pFig,'mirostat',0));

            resetBtn = uibutton(grid,'push','Text','Reset to Defaults','ButtonPushedFcn',@(~,~) resetDef());
            resetBtn.Layout.Column = [1 2];

            tab.UserData.tempSp = tempSp; tab.UserData.topPSp = topPSp;
            tab.UserData.topKSp = topKSp; tab.UserData.ctxSp  = ctxSp;
            tab.UserData.predSp = predSp; tab.UserData.seedSp = seedSp;
            tab.UserData.repSp  = repSp;  tab.UserData.preSp  = preSp;
            tab.UserData.frqSp  = frqSp;  tab.UserData.tfsSp  = tfsSp;
            tab.UserData.mirSp  = mirSp;

            function resetDef()
                tempSp.Value=0.7; topPSp.Value=0.9; topKSp.Value=40; ctxSp.Value=2048;
                predSp.Value=256; seedSp.Value=0;   repSp.Value=1.1; preSp.Value=0;
                frqSp.Value=0;    tfsSp.Value=1;    mirSp.Value=0;
            end
        end

        function createRAGSettings(tab, pFig)
            grid = uigridlayout(tab,[8 2]);
            grid.RowHeight   = repmat({'fit'},1,8);
            grid.ColumnWidth = [220 330];

            uilabel(grid,'Text','Max Retrievals (1-10):','FontWeight','bold');
            mrSp  = uispinner(grid,'Limits',[1 10],'Step',1,'Value',pFig.UserData.maxRetrievals);
            uilabel(grid,'Text','Chunk Size (100-2000):','FontWeight','bold');
            chSp  = uispinner(grid,'Limits',[100 2000],'Step',50,'Value',pFig.UserData.chunkSize);
            uilabel(grid,'Text','Similarity Threshold (0-1):','FontWeight','bold');
            stSp  = uispinner(grid,'Limits',[0 1],'Step',0.05,'Value',pFig.UserData.similarityThreshold,'ValueDisplayFormat','%.2f');
            uilabel(grid,'Text','Chunk Overlap (0-500):','FontWeight','bold');
            ovSp  = uispinner(grid,'Limits',[0 500],'Step',25,'Value',getOptVal(pFig,'chunk_overlap',50));
            uilabel(grid,'Text','RAG Context Window:','FontWeight','bold');
            rcSp  = uispinner(grid,'Limits',[512 8192],'Step',256,'Value',getOptVal(pFig,'rag_context_window',2048));
            uilabel(grid,'Text','Rock Similarity Threshold (0-1):','FontWeight','bold');
            rstSp = uispinner(grid,'Limits',[0 1],'Step',0.05,'Value',pFig.UserData.rockSimilarityThreshold,'ValueDisplayFormat','%.2f');
            uilabel(grid,'Text','Rock Ambiguity Tolerance (0-0.5):','FontWeight','bold');
            ratSp = uispinner(grid,'Limits',[0 0.5],'Step',0.01,'Value',pFig.UserData.rockAmbiguityTolerance,'ValueDisplayFormat','%.2f');

            dswDefault = 0.50;
            if isfield(pFig.UserData,'dualStreamWeight') && ~isempty(pFig.UserData.dualStreamWeight)
                dswDefault = pFig.UserData.dualStreamWeight;
            end
            uilabel(grid,'Text','Dual-Stream Balance (CNN weight 0-1):','FontWeight','bold', ...
                'Tooltip', sprintf(['How the CNN (visual) and semantic (text) rankings are ' ...
                'fused in Dual-Stream.\n  1.0 = CNN ranking only\n  0.5 = equal (default)\n' ...
                '  0.0 = semantic ranking only']));
            dswSp = uispinner(grid,'Limits',[0 1],'Step',0.05,'Value',dswDefault,'ValueDisplayFormat','%.2f');

            tab.UserData.mrSp  = mrSp;  tab.UserData.chSp  = chSp;
            tab.UserData.stSp  = stSp;  tab.UserData.ovSp  = ovSp;
            tab.UserData.rcSp  = rcSp;  tab.UserData.rstSp = rstSp;
            tab.UserData.ratSp = ratSp; tab.UserData.dswSp = dswSp;
        end

        function createPromptSettings(tab, pFig)
            contentPanel = uipanel(tab,'Units','pixels',...
                'Position',[0 45 tab.Position(3) tab.Position(4)-45],'BorderType','none');
            contentPanel.Units = 'normalized';

            grid = uigridlayout(contentPanel,[3 1]);
            grid.RowHeight  = {'fit','1x',100};
            grid.RowSpacing = 8;
            grid.Padding    = [10 10 10 5];

            uilabel(grid,'Text','System Prompt:','FontWeight','bold','FontSize',14);
            sysField = uitextarea(grid,'Value',pFig.UserData.systemPrompt,'FontSize',14);

            templatePanel = uipanel(grid,'Title','Quick Templates','FontSize',14,'BorderType','line');
            tg = uigridlayout(templatePanel,[2 3]);
            tg.RowHeight    = {28,28}; tg.ColumnWidth  = {'1x','1x','1x'};
            tg.RowSpacing   = 5; tg.ColumnSpacing = 5; tg.Padding = [3 3 3 3];

            uibutton(tg,'push','Text','Default','FontSize',12,...
                'ButtonPushedFcn',@(~,~) setT('You are a helpful assistant with access to uploaded documents.'));
            uibutton(tg,'push','Text','Code Expert','FontSize',12,...
                'ButtonPushedFcn',@(~,~) setT('You are an expert programmer and code reviewer.'));
            uibutton(tg,'push','Text','Research','FontSize',12,...
                'ButtonPushedFcn',@(~,~) setT('You are a research assistant. Analyse documents thoroughly.'));
            uibutton(tg,'push','Text','Tech Writer','FontSize',12,...
                'ButtonPushedFcn',@(~,~) setT('You are a technical writer. Create clear documentation.'));
            uibutton(tg,'push','Text','Data Analyst','FontSize',12,...
                'ButtonPushedFcn',@(~,~) setT('You are a data analyst. Extract insights from data.'));
            uibutton(tg,'push','Text','Custom','FontSize',12,...
                'ButtonPushedFcn',@(~,~) customT());

            tab.UserData.sysField = sysField;

            function setT(t), sysField.Value = t; end
            function customT()
                cur = sysField.Value;
                if isstring(cur), cur = char(cur); end
                if ischar(cur), cur = {cur}; end
                ans2 = inputdlg('Enter custom system prompt:','Custom Template',[5 50],cur);
                if ~isempty(ans2), sysField.Value = ans2{1}; end
            end
        end

        function createResearchSettings(tab, ~)
            grid = uigridlayout(tab,[5 1]);
            grid.RowHeight   = {'fit','fit','fit','fit','1x'};
            grid.ColumnWidth = {'1x'};
            grid.RowSpacing  = 12;
            grid.Padding     = [18 18 18 18];

            uilabel(grid,'Text','🔬  Research / Developer Tools', ...
                'FontSize',15,'FontWeight','bold','FontColor',[0.2 0.3 0.5]);

            uilabel(grid, ...
                'Text', sprintf([ ...
                'These tools are intended for model evaluation and research. Keep them ' ...
                'OFF for normal users.\n\n' ...
                'Changes take effect the next time you open the Rock Database Manager.']), ...
                'WordWrap','on','FontColor',[0.35 0.35 0.35]);

            evalCB = uicheckbox(grid, ...
                'Text','Show the "Evaluation" tab in the Rock Database Manager', ...
                'Value', researchShowEval(), ...
                'Tooltip','Model evaluation / benchmarking tab. Hidden from normal users by default.');

            batchCB = uicheckbox(grid, ...
                'Text','Show the "Batch Import from Folder" button (Manage tab)', ...
                'Value', researchShowBatch(), ...
                'Tooltip','Bulk-import a structured folder tree into the database. Hidden from normal users by default.');

            tab.UserData.evalCB  = evalCB;
            tab.UserData.batchCB = batchCB;
        end

        function saveAllSettings()
            try
                tabs = tabGroup.Children;

                ct = findTabByTitle(tabs, 'Connection');
                if ~isempty(ct)
                    oldApiType = parentFig.UserData.apiType;   % capture BEFORE overwriting
                    newApiType = ct.UserData.apiTypeDropdown.Value;
                    parentFig.UserData.apiType  = newApiType;

                    % vision-model dropdown stays populated.
                    if strcmp(newApiType, 'local')
                        parentFig.UserData.verifiedCloudModels  = {};
                        parentFig.UserData.failedCloudModels    = {};
                        if ~strcmp(oldApiType, 'local')
                            % Actually switching cloud → local: purge cloud model names.
                            parentFig.UserData.availableModels       = {};
                            parentFig.UserData.availableVisionModels = {};
                        end
                    end

                    parentFig.UserData.apiUrl   = ct.UserData.apiField.Value;
                    parentFig.UserData.embedUrl = ct.UserData.embedField.Value;
                    parentFig.UserData.apiKey   = strtrim(char(ct.UserData.apiKeyField.Value));
                    candidateModel              = char(ct.UserData.modelField.Value);
                    % A placeholder ("(no chat model …)") means nothing is installed.
                    if startsWith(strtrim(candidateModel), '(')
                        candidateModel = '';
                    end

                    if strcmp(newApiType,'cloud')
                        parentFig.UserData.cloudChatUrl  = 'https://api.ollama.com/v1/chat/completions';
                        parentFig.UserData.cloudEmbedUrl = 'https://api.ollama.com/api/embed';
                        if isempty(parentFig.UserData.apiKey)
                            uialert(settingsFig, ...
                                ['Cloud mode requires an API key.' newline ...
                                'Get one at https://ollama.com/settings/api-keys'], ...
                                'API Key Required','Icon','warning');
                        end
                        updateHistory('system','✓ Switched to Cloud mode.');
                    else
                        parentFig.UserData.cloudChatUrl  = ct.UserData.cloudApiField.Value;
                        parentFig.UserData.cloudEmbedUrl = ct.UserData.cloudEmbedField.Value;
                        updateHistory('system','✓ Switched to Local mode.');
                    end

                    % Persist the embedding choice, but never store a placeholder
                    % ("(no embedding model …)") as if it were a real model.
                    embedSel = char(ct.UserData.embedModelField.Value);
                    if startsWith(strtrim(embedSel), '(')
                        parentFig.UserData.embedModel = '';
                    else
                        parentFig.UserData.embedModel = embedSel;
                    end
                    % Vision model is managed exclusively via the main-GUI panel;
                    % reset its test badge so the user knows to re-test after any settings change.
                    if isfield(parentFig.UserData,'visionStatusBadge') && ...
                            isvalid(parentFig.UserData.visionStatusBadge)
                        parentFig.UserData.visionStatusBadge.Text      = '● Not tested';
                        parentFig.UserData.visionStatusBadge.FontColor = [0.5 0.5 0.5];
                    end
                end

                mt = findTabByTitle(tabs, 'Model Parameters');
                if ~isempty(mt)
                    o                   = parentFig.UserData.modelOptions;
                    o.temperature       = mt.UserData.tempSp.Value;
                    o.top_p             = mt.UserData.topPSp.Value;
                    o.top_k             = mt.UserData.topKSp.Value;
                    o.num_ctx           = mt.UserData.ctxSp.Value;
                    o.num_predict       = mt.UserData.predSp.Value;
                    o.seed              = mt.UserData.seedSp.Value;
                    o.repeat_penalty    = mt.UserData.repSp.Value;
                    o.presence_penalty  = mt.UserData.preSp.Value;
                    o.frequency_penalty = mt.UserData.frqSp.Value;
                    o.tfs_z             = mt.UserData.tfsSp.Value;
                    o.mirostat          = mt.UserData.mirSp.Value;
                    parentFig.UserData.modelOptions = o;
                end

                rt = findTabByTitle(tabs, 'RAG Settings');
                if ~isempty(rt)
                    parentFig.UserData.maxRetrievals                   = rt.UserData.mrSp.Value;
                    parentFig.UserData.chunkSize                       = rt.UserData.chSp.Value;
                    parentFig.UserData.similarityThreshold             = rt.UserData.stSp.Value;
                    parentFig.UserData.modelOptions.chunk_overlap      = rt.UserData.ovSp.Value;
                    parentFig.UserData.modelOptions.rag_context_window = rt.UserData.rcSp.Value;
                    parentFig.UserData.rockSimilarityThreshold         = rt.UserData.rstSp.Value;
                    parentFig.UserData.rockAmbiguityTolerance          = rt.UserData.ratSp.Value;
                    if isfield(rt.UserData,'dswSp') && isvalid(rt.UserData.dswSp)
                        parentFig.UserData.dualStreamWeight = rt.UserData.dswSp.Value;
                        if ~isempty(parentFig.UserData.rockModule) && ...
                                isprop(parentFig.UserData.rockModule,'dualStreamWeight')
                            parentFig.UserData.rockModule.dualStreamWeight = rt.UserData.dswSp.Value;
                        end
                    end
                    simThreshSpinner.Value = parentFig.UserData.rockSimilarityThreshold;
                end

                pt = findTabByTitle(tabs, 'System Prompt');
                if ~isempty(pt)
                    parentFig.UserData.systemPrompt = pt.UserData.sysField.Value;
                end

                rsT = findTabByTitle(tabs, 'Research');
                if ~isempty(rsT) && isfield(rsT.UserData,'evalCB')
                    setResearchFlag('showEvaluationTab', rsT.UserData.evalCB.Value);
                    setResearchFlag('showBatchImport',   rsT.UserData.batchCB.Value);
                end

                if isfield(parentFig.UserData,'embedModelField') && ...
                        isvalid(parentFig.UserData.embedModelField)
                    items = parentFig.UserData.embedModelField.Items;
                    if ismember(parentFig.UserData.embedModel, items)
                        parentFig.UserData.embedModelField.Value = parentFig.UserData.embedModel;
                    elseif ~isempty(items)
                        parentFig.UserData.embedModelField.Value = items{1};
                        parentFig.UserData.embedModel            = items{1};
                    end
                end

                if ~isempty(parentFig.UserData.rockModule)
                    parentFig.UserData.rockModule.setEmbedFunction(@(text) generateEmbedding(text));
                    updateHistory('system','✓ Rock module embedding function updated.');
                end

                parentFig.UserData.model = candidateModel;

                % ── Update indicator NOW, before any probe or dialog ──────────────────
                % This makes the Cloud/Local badge flip instantly on the main window.
                updateModelIndicator();

                % Detect dirty flag BEFORE closing the figure
                connectionChanged = false;
                if ~isempty(ct) && isfield(ct.UserData,'isConnectionDirty')
                    connectionChanged = ct.UserData.isConnectionDirty();
                end

                uialert(settingsFig,'All settings saved successfully!','Settings Saved','Icon','success');
                close(settingsFig);   % settingsFig is gone after this line

            catch ME
                % Settings-save error — figure may or may not still be open
                if isvalid(settingsFig)
                    uialert(settingsFig, sprintf('Error saving settings:\n%s', ME.message), ...
                        'Save Error','Icon','error');
                else
                    uialert(fig, sprintf('Error saving settings:\n%s', ME.message), ...
                        'Save Error','Icon','error');
                end
                return;   % abort; do not attempt reconnection
            end

            % ── Post-close: reconnect with a fresh try/catch on the main fig ──────────
            % settingsFig is now deleted; any alerts must go to fig (main window).
            try
                if connectionChanged
                    if strcmp(parentFig.UserData.apiType,'cloud') && ...
                            ~isempty(parentFig.UserData.verifiedCloudModels)
                        % Reuse cached probed list — fast path (one ping).
                        initializeConnection();
                    elseif strcmp(parentFig.UserData.apiType,'local')
                        % Local: instant tag query, no slow probe needed.
                        initializeConnection();
                    else
                        % Cloud with no cache: full probe required.
                        updateHistory('system','🔄 No cached model list — probing cloud...');
                        initializeConnection();
                    end
                else
                    updateHistory('system', sprintf( ...
                        '✓ Settings applied. Model: %s  (no reconnection needed)', ...
                        parentFig.UserData.model));
                    % Refresh Sanity Check even without a full reconnect so it
                    % always reflects the just-saved apiType and model lists.
                    refreshVisionModels();
                end
            catch ME
                updateHistory('system', sprintf( ...
                    '⚠️ Reconnection error after settings save: %s', ME.message));
                refreshVisionModels();   % best-effort; at minimum reset the dropdown
            end
        end
    end

    function value = getOptVal(pFig, fieldName, defaultValue)
        if isfield(pFig.UserData.modelOptions, fieldName)
            value = pFig.UserData.modelOptions.(fieldName);
        else
            value = defaultValue;
        end
    end

    function tab = findTabByTitle(tabs, title)
        tab = [];
        for i = 1:length(tabs)
            if strcmp(tabs(i).Title, title), tab = tabs(i); return; end
        end
    end

    function filteredModels = filterOutEmbeddingModels(models)
        filteredModels = {};
        for i = 1:length(models)
            mn = lower(models{i});
            if ~(contains(mn,'embed') || contains(mn,'sentence') || contains(mn,'minilm') || ...
                    contains(mn,'bge')   || contains(mn,'gte')       || contains(mn,'e5')    || ...
                    contains(mn,'nomic-embed') || contains(mn,'mxbai-embed'))
                filteredModels{end+1} = models{i};
            end
        end
        if isempty(filteredModels), filteredModels = models; end
    end

    function isVision = isModelVisionCapable(modelName)
        visionKeywords = {'llava','vision','bakllava','moondream','llama3.2-vision','minicpm-v','cogvlm',...
            'phi3-vision','qwen-vl','qwen2-vl','qwen3-vl','internvl','idefics','deepseek-v3',...
            'gemini','glm-4','glm-5','gpt-4-vision','gpt-4o','gpt-4-turbo',...
            'claude-3','claude-opus','claude-sonnet','pixtral','molmo','cogito'};
        excludeKeywords = {'gemma','coder','code-','devstral','codestral','mistral-large','ministral',...
            'qwen3.5','qwen3-next','qwen3-coder'};
        mn = lower(modelName);
        for i = 1:length(excludeKeywords)
            if contains(mn, excludeKeywords{i})
                isVision = false; return;
            end
        end
        isVision = false;
        for i = 1:length(visionKeywords)
            if contains(mn, visionKeywords{i})
                isVision = true; return;
            end
        end
    end

    function contextStr = buildDocumentContextString(relevantChunks)
        contextStr = ['=== RELEVANT KNOWLEDGE BASE CONTEXT ===\n' ...
            'The following passages from your uploaded documents are relevant ' ...
            'to this rock classification. Use them to enrich your analysis.\n\n'];
        for i = 1:length(relevantChunks)
            chunk      = relevantChunks{i};
            contextStr = sprintf('%s[Document: %s | Relevance: %.2f]\n%s\n\n', ...
                contextStr, chunk.metadata.filename, chunk.similarity, chunk.content);
        end
        contextStr = [contextStr '=== END KNOWLEDGE BASE CONTEXT ===\n\n'];
    end

    function plotFineGrainedConfusion(confStruct, titleStr, savePath)
        cats = confStruct.categories;
        normMat = confStruct.normalizedMatrix;
        rawMat = confStruct.matrix;
        nCats = length(cats);
        fh = figure('Visible', 'off', 'Position', [50 50 800 800]);
        imagesc(normMat, [0 1]); colormap(flipud(parula)); colorbar;
        set(gca, 'XTick', 1:nCats, 'XTickLabel', cats, 'YTick', 1:nCats, 'YTickLabel', cats);
        xtickangle(45);
        xlabel('Predicted Class'); ylabel('True Class');
        title(titleStr, 'Interpreter', 'none');
        for i = 1:nCats
            for j = 1:nCats
                if rawMat(i,j) > 0
                    text(j, i, sprintf('%.2f\n(%d)', normMat(i,j), rawMat(i,j)), ...
                        'HorizontalAlignment', 'center', 'Color', ternaryHelper(normMat(i,j)>0.5,'w','k'));
                end
            end
        end
        exportgraphics(fh, savePath, 'Resolution', 200);
        close(fh);
    end

    function plotPerClassBarChart(classMetrics, savePath)
        classes = classMetrics.classes;
        prec = classMetrics.precision;
        rec = classMetrics.recall;
        f1 = classMetrics.f1;
        fh = figure('Visible', 'off', 'Position', [50 50 800 500]);
        bar([prec, rec, f1]);
        set(gca, 'XTickLabel', classes, 'XTick', 1:length(classes));
        xtickangle(45); ylabel('Score'); ylim([0 1]);
        legend('Precision', 'Recall', 'F1', 'Location', 'best');
        title('Per-class Classification Performance');
        exportgraphics(fh, savePath, 'Resolution', 200);
        close(fh);
    end

    function plotTopKCurve(results, savePath)
        fn = fieldnames(results.topK);
        Ks = cellfun(@(f) str2double(regexp(f, '\d+', 'match', 'once')), fn);
        acc = cellfun(@(f) results.topK.(f)*100, fn);
        fh = figure('Visible', 'off', 'Position', [50 50 600 450]);
        errorbar(Ks, acc, repmat(5, size(acc)), 'o-', 'LineWidth', 2, 'MarkerSize', 8);
        xlabel('K (number of retrieved candidates)'); ylabel('Accuracy (%)');
        title('End-to-End Top-K Accuracy'); grid on; ylim([0 105]);
        exportgraphics(fh, savePath, 'Resolution', 200);
        close(fh);
    end

    function fh = plotSemMinSweepCurve(vals, accs, savePath)
        % Top-1 accuracy vs Sem Min, best point highlighted. Shown on screen AND
        % exported to PNG using the same exportgraphics methodology as the other
        % evaluation figures (200 dpi).
        valid = ~isnan(accs);
        fh = figure('Name', 'Sem Min Sweep', 'NumberTitle', 'off', ...
            'Color', 'w', 'Position', [60 60 640 460]);
        plot(vals(valid), accs(valid), 'o-', 'LineWidth', 2, 'MarkerSize', 8, ...
            'Color', [0.45 0.35 0.70], 'MarkerFaceColor', [0.45 0.35 0.70]);
        hold on;
        [bestAcc, bi] = max(accs);
        if ~isnan(bestAcc)
            plot(vals(bi), bestAcc, 'p', 'MarkerSize', 18, ...
                'MarkerFaceColor', [0.95 0.75 0.10], 'MarkerEdgeColor', [0.40 0.30 0]);
            text(vals(bi), bestAcc, sprintf('  best: %.2f \\rightarrow %.1f%%', vals(bi), bestAcc), ...
                'VerticalAlignment', 'bottom', 'FontWeight', 'bold');
        end
        xlabel('Sem Min  (semantic-only admission threshold)');
        ylabel('Top-1 Accuracy (%)');
        title('Dual-Stream  —  Sem Min Sweep'); grid on; ylim([0 105]);
        if numel(vals) > 1
            xlim([min(vals) - 0.02, max(vals) + 0.02]);
        end
        if nargin >= 3 && ~isempty(savePath)
            try, exportgraphics(fh, savePath, 'Resolution', 200); catch, end
        end
    end

    function plotRetrievalCurves(retrievalMetrics, savePath)
        fh = figure('Visible', 'off', 'Position', [50 50 600 450]);
        plot(retrievalMetrics.K_values, retrievalMetrics.hit_rate*100, 'o-', 'LineWidth', 2);
        xlabel('K'); ylabel('Hit Rate (%)'); title('Retrieval Hit Rate @K'); grid on;
        exportgraphics(fh, savePath, 'Resolution', 200);
        close(fh);
    end

    function plotSimilarityHistograms(simDist, savePath)
        fh = figure('Visible', 'off', 'Position', [50 50 700 500]);
        histogram(simDist.correctScores, 'BinWidth', 0.05, 'FaceColor', 'g', 'FaceAlpha', 0.6); hold on;
        histogram(simDist.incorrectScores, 'BinWidth', 0.05, 'FaceColor', 'r', 'FaceAlpha', 0.6);
        xline(simDist.optimalThreshold, '--k', 'LineWidth', 2);
        xlabel('Similarity Score'); ylabel('Frequency');
        legend('Correct', 'Incorrect', 'Optimal Threshold');
        title(sprintf('Similarity Distribution (AUC=%.3f)', simDist.AUC));
        exportgraphics(fh, savePath, 'Resolution', 200);
        close(fh);
    end

    function plotROCCurve(simDist, savePath)
        scores = [simDist.correctScores(:); simDist.incorrectScores(:)];
        labels = [ones(length(simDist.correctScores),1); zeros(length(simDist.incorrectScores),1)];
        if length(unique(labels)) < 2, return; end
        [X,Y,~,AUC] = perfcurve(labels, scores, 1);
        fh = figure('Visible', 'off', 'Position', [50 50 600 450]);
        plot(X, Y, 'b-', 'LineWidth', 2); hold on; plot([0 1], [0 1], '--k');
        xlabel('False Positive Rate'); ylabel('True Positive Rate');
        title(sprintf('ROC Curve (AUC = %.4f)', AUC)); grid on;
        exportgraphics(fh, savePath, 'Resolution', 200);
        close(fh);
    end

    function plotPrecisionRecallCurve(simDist, savePath)
        scores = [simDist.correctScores(:); simDist.incorrectScores(:)];
        labels = [ones(length(simDist.correctScores),1); zeros(length(simDist.incorrectScores),1)];
        if length(unique(labels)) < 2, return; end
        [rec, prec, ~, AUC_PR] = perfcurve(labels, scores, 1, 'XCrit', 'reca', 'YCrit', 'prec');
        fh = figure('Visible', 'off', 'Position', [50 50 600 450]);
        plot(rec, prec, 'g-', 'LineWidth', 2);
        xlabel('Recall'); ylabel('Precision');
        title(sprintf('Precision-Recall Curve (AUC-PR = %.4f)', AUC_PR)); grid on;
        exportgraphics(fh, savePath, 'Resolution', 200);
        close(fh);
    end

    function plotSimilarityBoxplot(results, savePath)
        gt = results.groundTruths;
        pred = results.predictions(:,1);
        sim = results.similarities(:,1);
        valid = ~cellfun('isempty', gt) & ~cellfun('isempty', pred);
        gt = gt(valid); pred = pred(valid); sim = sim(valid);
        classes = unique(gt);
        nC = length(classes);
        corrSims = cell(nC,1); wrongSims = cell(nC,1);
        for i = 1:nC
            idx = strcmp(gt, classes{i});
            corrSims{i} = sim(idx & strcmp(pred, classes{i}));
            wrongSims{i} = sim(idx & ~strcmp(pred, classes{i}));
        end
        fh = figure('Visible', 'off', 'Position', [50 50 800 600]);
        hold on;
        for i = 1:nC
            yPos = i;
            if ~isempty(corrSims{i})
                q = quantile(corrSims{i}, [0.25 0.5 0.75]);
                rectangle('Position', [q(1) yPos-0.18 q(3)-q(1) 0.36], 'FaceColor', 'b', 'EdgeColor', 'b');
                plot([min(corrSims{i}) q(1)], [yPos yPos], 'b');
                plot([q(3) max(corrSims{i})], [yPos yPos], 'b');
                plot(q(2), yPos, '|b', 'MarkerSize', 12);
            end
            if ~isempty(wrongSims{i})
                q = quantile(wrongSims{i}, [0.25 0.5 0.75]);
                rectangle('Position', [q(1) yPos-0.36 q(3)-q(1) 0.18], 'FaceColor', 'r', 'EdgeColor', 'r');
                plot([min(wrongSims{i}) q(1)], [yPos-0.27 yPos-0.27], 'r');
                plot([q(3) max(wrongSims{i})], [yPos-0.27 yPos-0.27], 'r');
                plot(q(2), yPos-0.27, '|r', 'MarkerSize', 10);
            end
        end
        set(gca, 'YTick', 1:nC, 'YTickLabel', classes);
        xlabel('Similarity Score'); ylabel('Rock Type');
        title('Per-Class Similarity Distributions (blue=correct, red=incorrect)');
        ylim([0 nC+1]); xlim([0 1]);
        exportgraphics(fh, savePath, 'Resolution', 200);
        close(fh);
    end

    function plotCalibrationCurve(results, savePath)
        probs = results.llmProbabilities;
        gt    = results.groundTruths;
        pred  = results.predictions(:,1);
        valid = ~isnan(probs) & ~cellfun('isempty', gt) & ~cellfun('isempty', pred);
        if sum(valid) < 10, return; end

        p       = probs(valid);
        correct = cellfun(@(g,p_) strcmpi(p_,g), gt(valid), pred(valid));

        edges    = linspace(0, 1, 11);
        binConf  = zeros(10, 1);
        binAcc   = zeros(10, 1);
        binCount = zeros(10, 1);
        ECE      = 0;

        for b = 1:10
            idx = p >= edges(b) & p < edges(b+1);
            if b == 10
                idx = p >= edges(b) & p <= edges(b+1);
            end
            if sum(idx) > 0
                binConf(b)  = mean(p(idx));
                binAcc(b)   = mean(correct(idx));
                binCount(b) = sum(idx);
                ECE = ECE + (binCount(b) / sum(valid)) * abs(binAcc(b) - binConf(b));
            end
        end

        fh = figure('Visible', 'off', 'Position', [50 50 600 500]);
        plot([0 1], [0 1], '--k');
        hold on;
        scatter(binConf(binCount > 0), binAcc(binCount > 0), 40, 'b', 'filled');
        xlabel('LLM Confidence');
        ylabel('Empirical Accuracy');
        title(sprintf('Calibration Curve (ECE = %.4f)', ECE));
        xlim([0 1]); ylim([0 1]);
        grid on;
        exportgraphics(fh, savePath, 'Resolution', 200);
        close(fh);
    end

    function result = ternaryHelper(cond, t, f)
        if cond, result = t; else, result = f; end
    end

    function [accessible, nCatalog] = probeCloudModels(catalogModels, apiKey, parentFig, forceAll)
        if nargin < 4, forceAll = false; end

        nCatalog   = length(catalogModels);
        accessible = {};
        if nCatalog == 0 || isempty(apiKey), return; end

        % Skip models that definitively failed last time (unless forcing a full re-probe)
        if ~forceAll && isfield(fig.UserData, 'failedCloudModels') && ...
                ~isempty(fig.UserData.failedCloudModels)
            knownBad = fig.UserData.failedCloudModels;
        else
            knownBad = {};
        end

        % Models that are permanently excluded from probing — either known
        % to be unavailable or too slow to probe reliably.  They will not
        % appear in the accessible list even when forceAll = true.
        permanentlyExcluded = {'glm-4.7'};

        toProbe  = catalogModels(~ismember(catalogModels, knownBad) & ...
            ~ismember(catalogModels, permanentlyExcluded));
        nToProbe = length(toProbe);

        if nToProbe == 0
            if isfield(fig.UserData, 'verifiedCloudModels')
                accessible = fig.UserData.verifiedCloudModels;
            end
            return;
        end

        skipMsg = '';
        if ~isempty(knownBad)
            skipMsg = sprintf('  (%d previously unavailable skipped)', length(knownBad));
        end

        progDlg = uiprogressdlg(parentFig, ...
            'Title',      'Probing Model Accessibility', ...
            'Message',    sprintf('Checking 0 / %d models...%s', nToProbe, skipMsg), ...
            'Value',      0, ...
            'Cancelable', 'on');
        drawnow;

        % Timeout: 20 s — large vision/MoE models need more than 3 s on a cold start.
        probeOpts = weboptions('MediaType', 'application/json', ...
            'RequestMethod', 'post', 'ArrayFormat', 'json', ...
            'HeaderFields', {'Authorization', ['Bearer ' apiKey]}, ...
            'Timeout', 20);
        probeMsg    = {struct('role', 'user', 'content', 'Hi')};
        newlyFailed = {};

        for i = 1:nToProbe
            if ~isvalid(progDlg) || progDlg.CancelRequested, break; end
            progDlg.Value   = i / nToProbe;
            progDlg.Message = sprintf('Checking %d / %d:  %s%s', ...
                i, nToProbe, toProbe{i}, skipMsg);
            drawnow;
            try
                pd = struct('model', toProbe{i}, 'messages', {probeMsg}, ...
                    'stream', false, 'max_tokens', 1);
                webwrite('https://api.ollama.com/v1/chat/completions', pd, probeOpts);
                accessible{end+1} = toProbe{i};
            catch
                % Every failure — timeout, 4xx, 5xx, network error — means
                % the model is not accessible with the current key/plan.
                % Only a genuine HTTP 200 response proves accessibility.
                newlyFailed{end+1} = toProbe{i};
            end
        end

        if isvalid(progDlg), close(progDlg); end

        % Update caches
        if forceAll
            fig.UserData.failedCloudModels = newlyFailed;
        else
            fig.UserData.failedCloudModels = unique([knownBad, newlyFailed]);
        end
        fig.UserData.verifiedCloudModels = accessible;
    end

end % end main function

%% =========================================================
%  MODULE-LEVEL HELPERS
%% =========================================================

function prompt = buildPrompt(messages)
parts = cell(1, numel(messages));
for i = 1:numel(messages)
    content = messages(i).content;
    if iscell(content)
        textFragments = {};
        for k = 1:length(content)
            part = content{k};
            if isstruct(part) && isfield(part,'type') && strcmp(part.type,'text') && isfield(part,'text')
                textFragments{end+1} = char(part.text);
            elseif ischar(part) || isstring(part)
                textFragments{end+1} = char(part);
            end
        end
        content = strjoin(textFragments, ' ');
    elseif isstring(content)
        content = char(content);
    end
    switch lower(messages(i).role)
        case 'system',    parts{i} = sprintf('System: %s',    content);
        case 'user',      parts{i} = sprintf('User: %s',      content);
        case 'assistant', parts{i} = sprintf('Assistant: %s', content);
        otherwise,        parts{i} = content;
    end
end
prompt = strjoin(string(parts), newline);
end

function base64Image = encode_image(image_path)
fid = fopen(image_path, 'rb');
imageData = fread(fid, inf, '*uint8');
fclose(fid);
base64Image = matlab.net.base64encode(imageData);
end

function textContent = extractDocumentText(filePath)
[~,~,ext] = fileparts(filePath);
textContent = 'Unsupported document format';
try
    if strcmpi(ext,'.pdf') || strcmpi(ext,'.txt')
        textContent = char(extractFileText(filePath));
    elseif strcmpi(ext,'.docx')
        textContent = extractDocxText(filePath);
    end
catch ME
    textContent = ['Error: ' ME.message];
end
end

function text = extractDocxText(docxPath)
tmpDir = tempname; mkdir(tmpDir);
try
    unzip(docxPath, tmpDir);
    xmlText = fileread(fullfile(tmpDir,'word','document.xml'));
    tokens  = regexp(xmlText,'<w:t[^>]*>([^<]*)</w:t>','tokens');
    text    = strjoin([tokens{:}],' ');
    rmdir(tmpDir,'s');
catch ME
    text = ['DOCX Error: ' ME.message];
    try, rmdir(tmpDir,'s'); catch, end
end
end

function result = ternary(condition, trueValue, falseValue)
if condition, result = trueValue; else, result = falseValue; end
end

function c = localEvidenceConfidence(selSim, margin)
%LOCALEVIDENCECONFIDENCE  Confidence label from retrieval EVIDENCE, not the LLM.
%   selSim : best similarity of the selected rock type among the candidates.
%   margin : selSim minus the best similarity of any DIFFERENT type (NaN if the
%            selected type was the only one among the candidates).
%   A weak absolute match, or a near-tie with a different rock type, yields LOW
%   confidence regardless of what the LLM claimed.
if isnan(selSim)
    c = 'Unknown';
    return;
end
if selSim < 0.50
    c = 'Low (weak match)';
elseif ~isnan(margin) && margin < 0.03
    c = 'Low (near-tie with another type)';
elseif selSim >= 0.70 && (isnan(margin) || margin >= 0.08)
    c = 'High';
elseif selSim >= 0.60 && (isnan(margin) || margin >= 0.05)
    c = 'Medium';
else
    c = 'Low';
end
end

function c = localSemanticConfidence(selSim, otherBest)
%LOCALSEMANTICCONFIDENCE  Confidence for SEMANTIC (text) retrieval.
%   Text-embedding cosine similarities sit on a different, generally lower scale
%   than CNN visual cosine, so absolute thresholds don't transfer. Judge by the
%   RELATIVE separation between the selected type and the best different type.
if isnan(selSim) || selSim <= 0
    c = 'Unknown';
    return;
end
if isnan(otherBest)
    c = 'Medium (only one type retrieved)';
    return;
end
relMargin = (selSim - otherBest) / max(selSim, 1e-6);
if relMargin < 0.05
    c = 'Low (near-tie with another type)';
elseif relMargin < 0.20
    c = 'Medium';
else
    c = 'High';
end
end

function baseUrl = extractBaseUrl(anyApiUrl)
url = char(anyApiUrl);
if contains(lower(url), 'ollama.com')
    baseUrl = 'https://api.ollama.com';
    return;
end
suffixes = {'/api/generate','/api/chat','/api/embed','/api/embeddings','/api/tags',...
    '/v1/chat/completions','/v1/embeddings','/v1/models'};
for i = 1:length(suffixes)
    idx = strfind(url, suffixes{i});
    if ~isempty(idx)
        baseUrl = url(1:idx(1)-1);
        return;
    end
end
baseUrl = ternary(~isempty(url) && url(end)=='/', url(1:end-1), url);
end

function mimeType = getImageMimeType(ext)
switch lower(ext)
    case {'.jpg','.jpeg'}, mimeType = 'image/jpeg';
    case '.png',           mimeType = 'image/png';
    case '.bmp',           mimeType = 'image/bmp';
    case '.gif',           mimeType = 'image/gif';
    case '.webp',          mimeType = 'image/webp';
    otherwise,             mimeType = 'image/jpeg';
end
end

function isSingleImage = isSingleImageModel(modelName)
singleImageKeywords = {'llama3.2-vision','llama-3.2-vision','moondream'};
mn = lower(modelName);
isSingleImage = false;
for i = 1:length(singleImageKeywords)
    if contains(mn, singleImageKeywords{i})
        isSingleImage = true; return;
    end
end
end

function safe = sanitizeForJSON(str)
if isempty(str), safe = ''; return; end
if isstring(str),  str = char(str); end
if iscell(str),    str = strjoin(str, ' '); end
str(str < 32) = ' ';
safe = strtrim(regexprep(str, ' {2,}', ' '));
end

function files = listImageFiles(folderPath, validExts)
% Return full paths of all image files in folderPath (non-recursive).
files    = {};
allFiles = dir(folderPath);
allFiles = allFiles(~[allFiles.isdir]);
for i = 1:length(allFiles)
    [~, ~, ext] = fileparts(allFiles(i).name);
    if ismember(lower(ext), validExts)
        files{end+1} = fullfile(folderPath, allFiles(i).name); %#ok<AGROW>
    end
end
end

function str = capitalizeWords(str)
% Capitalise the first letter of every word  ("typical granite" → "Typical Granite")
words = strsplit(str, ' ');
for i = 1:length(words)
    w = strtrim(words{i});
    if length(w) >= 1
        words{i} = [upper(w(1)) lower(w(2:end))];
    end
end
str = strjoin(words, ' ');
end

function subDirs = batchDirFolders(parentPath)
%BATCHDIRFOLDERS  Return dir structs for visible subdirectories only.
all_    = dir(parentPath);
all_    = all_([all_.isdir]);
names_  = {all_.name};
keep    = ~startsWith(names_, '.') & ...   % hidden / . / ..
    ~startsWith(names_, '$') & ...   % Windows system folders
    ~startsWith(names_, '__');        % __MACOSX etc.
subDirs = all_(keep);
end

function files = batchListImages(folderPath, validExts)
%BATCHLISTIMAGES  Return full paths of image files in folderPath (non-recursive).
files    = {};
allFiles = dir(folderPath);
allFiles = allFiles(~[allFiles.isdir]);
for i = 1:length(allFiles)
    [~, ~, ext] = fileparts(allFiles(i).name);
    if ismember(lower(ext), validExts)
        files{end+1} = fullfile(folderPath, allFiles(i).name); %#ok<AGROW>
    end
end
end

function str = batchCapWords(str)
%BATCHCAPWORDS  "typical granite" → "Typical Granite"
words = strsplit(strtrim(str), ' ');
for i = 1:length(words)
    w = strtrim(words{i});
    if length(w) >= 1
        words{i} = [upper(w(1)) lower(w(2:end))];
    end
end
str = strjoin(words, ' ');
end

function response = webwriteWithRetry(url, data, httpOpts, maxAttempts, baseDelay)
%WEBWRITEWITHRETRY  Wrapper around webwrite that retries on transient errors.
%
%   Retries are issued only for:
%     - HTTP 429 (rate-limited)
%     - HTTP 503 / 502 (transient server errors)
%     - Connection timeouts / network failures
%
%   Permanent errors (400, 401, 403, 404) are re-thrown immediately
%   without retry — no point hammering an unfixable misconfiguration.
%
%   Inputs
%     url         – endpoint URL
%     data        – request body struct
%     httpOpts    – weboptions object
%     maxAttempts – total attempts including the first (default 3)
%     baseDelay   – seconds to wait before attempt #2 (default 2)
%                   doubles each subsequent attempt (exponential backoff).
%
%   Output
%     response    – the parsed JSON response from webwrite.
%
%   This function is intended for batch operations (database build,
%   evaluation runs) where a transient failure should not kill the
%   entire run. For interactive calls (single classification) the plain
%   webwrite is still fine.

if nargin < 4 || isempty(maxAttempts), maxAttempts = 3;  end
if nargin < 5 || isempty(baseDelay),   baseDelay   = 2;  end

lastErr = [];
for attempt = 1 : maxAttempts
    try
        response = webwrite(url, data, httpOpts);
        return;   % success — no further retries needed
    catch ME
        lastErr = ME;
        msg = ME.message;

        % Permanent failures — re-throw immediately, no retry.
        isPermanent = contains(msg, '400') || ...
            contains(msg, '401') || ...
            contains(msg, '403') || ...
            contains(msg, '404') || ...
            contains(msg, '422');
        if isPermanent
            rethrow(ME);
        end

        % Transient failures — retry if attempts remain.
        isTransient = contains(msg, '429') || ...
            contains(msg, '500') || ...
            contains(msg, '502') || ...
            contains(msg, '503') || ...
            contains(msg, '504') || ...
            contains(lower(msg), 'timeout') || ...
            contains(lower(msg), 'timed out') || ...
            contains(lower(msg), 'connection');

        if ~isTransient
            % Unknown failure mode — do not retry, surface immediately.
            rethrow(ME);
        end

        if attempt < maxAttempts
            delaySec = baseDelay * 2^(attempt - 1);
            % Use the longer of (delaySec, value advertised by Retry-After
            % if visible in the error message — best-effort parse only).
            retryAfterTok = regexp(msg, 'retry[-\s_]?after[:\s]+(\d+)', 'tokens', 'once', 'ignorecase');
            if ~isempty(retryAfterTok)
                advertised = str2double(retryAfterTok{1});
                if ~isnan(advertised) && advertised > 0
                    delaySec = max(delaySec, advertised);
                end
            end
            pause(delaySec);
        end
    end
end

% All attempts exhausted — rethrow the last error with context.
if ~isempty(lastErr)
    error('webwriteWithRetry:exhausted', ...
        'All %d attempts to %s failed. Last error: %s', ...
        maxAttempts, url, lastErr.message);
else
    error('webwriteWithRetry:exhausted', ...
        'All %d attempts to %s failed (no error captured).', ...
        maxAttempts, url);
end
end