classdef RockEvaluationModule < handle
    % ROCKEVALUATIONMODULE
    %   Batch evaluation harness for the RAG rock classification pipeline.
    %
    %   This module uses EXACTLY the same classification pipeline as single-image
    %   classification by delegating every per-sample decision to
    %   RockClassificationModule.classifyRockImage().  There is no separate LLM
    %   call path, no separate prompt builder, and no separate vision-API wrapper
    %   inside this module.  The evaluation loop simply calls classifyRockImage()
    %   for each test image and accumulates the results for metric computation.
    %
    %   GUI COMPATIBILITY
    %   -----------------
    %   The public interface (constructor, setAPIConfig, loadTestDataset,
    %   runPreflightChecks, runFullEvaluation, generateTextReport,
    %   exportResults, exportResultsToExcel, generateAllVisualizations,
    %   generateDashboardFigure) is identical to the version expected by
    %   createEvaluationTab() in LocalOllamaRAGChat_RockClassification.
    %
    %   USAGE
    %   -----
    %     evalMod = RockEvaluationModule(rockModule);
    %     injectAPIConfig(evalMod);               % done by the GUI
    %     evalMod.loadTestDataset(testFolder);
    %     results = evalMod.runFullEvaluation([1 3 5], useDualStream, ...
    %                   progressCallback, usePureCNN);
    %     report  = evalMod.generateTextReport();
    %     evalMod.exportResultsToExcel(excelPath);
    %     evalMod.generateAllVisualizations(outDir);
    %     evalMod.generateDashboardFigure();

    % =========================================================================
    properties
        rockModule
        testDataset
        evaluationResults
        tierMapping

        apiType
        localApiUrl
        cloudApiUrl
        apiKey
        visionModel
        chatModel
        httpOptions

        modelOptions
        similarityThreshold
        ambiguityTolerance
        rockReferenceImageCount
        retrievalK
        useMultiCNN
        visionImageMode        % ← new: 'Individual images' | 'Composite grid'
    end

    % =========================================================================
    methods

        % ---------------------------------------------------------------------
        function obj = RockEvaluationModule(rockModule)
            if nargin < 1 || isempty(rockModule)
                error('RockEvaluationModule:missingArg', ...
                    'A RockClassificationModule instance is required.');
            end
            if ~isa(rockModule, 'RockClassificationModule')
                error('RockEvaluationModule:wrongType', ...
                    'Argument must be a RockClassificationModule instance.');
            end

            obj.rockModule        = rockModule;
            obj.testDataset       = {};
            obj.evaluationResults = struct();
            obj.tierMapping       = containers.Map();
            obj.chatModel         = '';

            obj.apiType     = 'local';
            obj.localApiUrl = 'http://localhost:11434/api/generate';
            obj.cloudApiUrl = '';
            obj.apiKey      = '';
            obj.visionModel = '';
            obj.httpOptions = weboptions( ...
                'MediaType',    'application/json', ...
                'RequestMethod','post', ...
                'ArrayFormat',  'json', ...
                'Timeout',       300);

            obj.modelOptions = struct( ...
                'temperature', 0.5, 'top_p', 0.5, 'top_k', 40, ...
                'num_ctx', 2048, 'seed', 0, 'num_predict', -1);
            obj.similarityThreshold     = 0.5;
            obj.ambiguityTolerance      = 0.05;
            obj.rockReferenceImageCount = 0;
            obj.retrievalK              = 3;
            obj.useMultiCNN             = false;

            obj.initializeTierMapping();

            obj.visionImageMode = 'Individual images';
        end

        % ---------------------------------------------------------------------
        function setAPIConfig(obj, apiType, localApiUrl, cloudApiUrl, ...
                apiKey, visionModel, httpOptions, chatModel, modelOptions, ...
                similarityThreshold, ambiguityTolerance, rockReferenceImageCount, ...
                retrievalK, useMultiCNN, visionImageMode)

            if nargin < 2 || isempty(apiType)
                error('RockEvaluationModule:setAPIConfig', ...
                    'apiType is required (''local'' or ''cloud'').');
            end
            if ~ismember(lower(char(apiType)), {'local','cloud'})
                error('RockEvaluationModule:setAPIConfig', ...
                    'apiType must be ''local'' or ''cloud''.');
            end
            obj.apiType = lower(char(apiType));
            if nargin >= 3  && ~isempty(localApiUrl),  obj.localApiUrl = char(localApiUrl);  end
            if nargin >= 4  && ~isempty(cloudApiUrl),  obj.cloudApiUrl = char(cloudApiUrl);  end
            if nargin >= 5,                            obj.apiKey      = char(apiKey);       end
            if nargin >= 6  && ~isempty(visionModel),  obj.visionModel = char(visionModel);  end
            if nargin >= 7  && ~isempty(httpOptions)
                if ~isa(httpOptions,'weboptions')
                    error('RockEvaluationModule:setAPIConfig', ...
                        'httpOptions must be a weboptions object.');
                end
                obj.httpOptions = httpOptions;
            end
            if nargin >= 8 && ~isempty(chatModel)
                obj.chatModel = char(chatModel);
            elseif ~isempty(obj.visionModel) && ...
                    ~strcmp(obj.visionModel,'(no vision model found)')
                obj.chatModel = obj.visionModel;
            end
            if nargin >= 9  && ~isempty(modelOptions) && isstruct(modelOptions)
                obj.modelOptions = modelOptions;
            end
            if nargin >= 10 && ~isempty(similarityThreshold)
                obj.similarityThreshold = similarityThreshold;
            end
            if nargin >= 11 && ~isempty(ambiguityTolerance)
                obj.ambiguityTolerance = ambiguityTolerance;
            end
            if nargin >= 12 && ~isempty(rockReferenceImageCount)
                obj.rockReferenceImageCount = rockReferenceImageCount;
            end
            if nargin >= 13 && ~isempty(retrievalK) && retrievalK >= 1
                obj.retrievalK = round(retrievalK);
            end
            if nargin >= 14 && ~isempty(useMultiCNN)
                obj.useMultiCNN = logical(useMultiCNN);
            end
            if nargin >= 15 && ~isempty(visionImageMode)
                obj.visionImageMode = char(visionImageMode);
            else
                obj.visionImageMode = 'Individual images';
            end

            if strcmp(obj.apiType,'cloud') && isempty(obj.apiKey)
                warning('RockEvaluationModule:noApiKey', ...
                    'Cloud mode but API key is empty — LLM calls will fail.');
            end
        end

        % ---------------------------------------------------------------------
        function initializeTierMapping(obj)
            obj.tierMapping = containers.Map('KeyType','char','ValueType','char');
            igneous = { ...
                'granite','granodiorite','diorite','gabbro','norite','anorthosite', ...
                'basalt','andesite','rhyolite','obsidian','pumice','tuff','scoria', ...
                'pegmatite','syenite','monzonite','monzodiorite','peridotite', ...
                'dunite','pyroxenite','komatiite','phonolite','dacite','latite', ...
                'tonalite','trondhjemite','kimberlite','carbonatite', ...
                'volcanic breccia','ignimbrite','tephra'};
            sedimentary = { ...
                'sandstone','limestone','shale','mudstone','conglomerate','breccia', ...
                'chalk','siltstone','dolomite','coal','evaporite','chert', ...
                'travertine','coquina','turbidite','greywacke','graywacke','arkose', ...
                'calcarenite','marl','ironstone','phosphorite','diatomite','radiolarite'};
            metamorphic = { ...
                'marble','quartzite','schist','gneiss','slate','phyllite', ...
                'amphibolite','migmatite','hornfels','eclogite','blueschist', ...
                'greenschist','mylonite','granulite','cataclasite','serpentinite', ...
                'skarn','calc silicate','leptite','garnet schist','garnet'};
            for i = 1:length(igneous)
                obj.tierMapping(lower(igneous{i})) = 'Igneous';
            end
            for i = 1:length(sedimentary)
                obj.tierMapping(lower(sedimentary{i})) = 'Sedimentary';
            end
            for i = 1:length(metamorphic)
                obj.tierMapping(lower(metamorphic{i})) = 'Metamorphic';
            end
        end

        % ---------------------------------------------------------------------
        function tier2 = mapToTier2(obj, rockType, storedTier2)
            if nargin >= 3 && ~isempty(storedTier2)
                tier2 = char(storedTier2);
                return;
            end
            key = lower(strtrim(char(rockType)));
            key = strrep(key, '_', ' ');
            key = regexprep(key, '\s+', ' ');
            if isKey(obj.tierMapping, key)
                tier2 = obj.tierMapping(key);
                return;
            end
            allKeys = obj.tierMapping.keys();
            for i = 1:length(allKeys)
                if contains(key, allKeys{i}) || contains(allKeys{i}, key)
                    tier2 = obj.tierMapping(allKeys{i});
                    return;
                end
            end
            warning('RockEvaluationModule:unmappedLabel', ...
                'No tier mapping for: "%s" — assigned Unknown', rockType);
            tier2 = 'Unknown';
        end

        % ---------------------------------------------------------------------
        function loadTestDataset(obj, testFolder, groundTruthFile)
            % Loads test images from a folder hierarchy or a CSV ground-truth file.
            %
            % Supported folder layouts:
            %   Flat:     testFolder / RockType / images.*
            %   2-level:  testFolder / Category / RockType / images.*
            %   3-level:  testFolder / Category / RockType / SubClass / images.*
            obj.testDataset = {};
            if nargin > 2 && ~isempty(groundTruthFile) && exist(groundTruthFile,'file')
                data = readtable(groundTruthFile);
                for i = 1:height(data)
                    imgPath = char(data.filepath(i));
                    label   = lower(strtrim(char(data.label(i))));
                    if exist(imgPath,'file')
                        obj.testDataset{end+1} = obj.makeEntry(imgPath, label, '', '');
                    else
                        warning('RockEvaluationModule:loadTestDataset','Image not found: %s', imgPath);
                    end
                end
                if isempty(obj.testDataset)
                    error('No test samples loaded from CSV: %s', groundTruthFile);
                end
                fprintf('Test dataset loaded from CSV: %d samples\n', length(obj.testDataset));
                return;
            end

            if ~exist(testFolder,'dir')
                error('Test folder does not exist:\n  %s', testFolder);
            end
            validExts = {'.jpg','.jpeg','.png','.bmp','.tif','.tiff','.gif', ...
                         '.webp','.avif','.heic','.heif','.jp2','.j2k'};
            aList     = obj.safeSubfolders(testFolder);
            if isempty(aList)
                error(['No subfolders found in:\n  %s\n\n' ...
                    'Expected: testFolder / RockType / images (flat) or ' ...
                    'testFolder / Category / RockType / images (hierarchical).'], testFolder);
            end
            firstA       = fullfile(testFolder, aList(1).name);
            imgsInA      = obj.listImages(firstA, validExts);
            bListInFirst = obj.safeSubfolders(firstA);
            isFlat = ~isempty(imgsInA) && isempty(bListInFirst);

            if isFlat
                for bi = 1:length(aList)
                    rockType = aList(bi).name;
                    bPath    = fullfile(testFolder, rockType);
                    imgs     = obj.listImages(bPath, validExts);
                    for ii = 1:length(imgs)
                        obj.testDataset{end+1} = obj.makeEntry( ...
                            imgs{ii}, lower(strtrim(rockType)), '', '');
                    end
                end
            else
                for ai = 1:length(aList)
                    mainClass = aList(ai).name;
                    aPath     = fullfile(testFolder, mainClass);
                    bList     = obj.safeSubfolders(aPath);
                    tier2     = obj.normalizeTier2Category(mainClass);
                    if isempty(bList)
                        imgs = obj.listImages(aPath, validExts);
                        for ii = 1:length(imgs)
                            obj.testDataset{end+1} = obj.makeEntry( ...
                                imgs{ii}, lower(strtrim(mainClass)), '', '');
                        end
                        continue;
                    end
                    for bi = 1:length(bList)
                        rockType = bList(bi).name;
                        bPath    = fullfile(aPath, rockType);
                        cList    = obj.safeSubfolders(bPath);
                        if isempty(cList)
                            imgs = obj.listImages(bPath, validExts);
                            for ii = 1:length(imgs)
                                obj.testDataset{end+1} = obj.makeEntry( ...
                                    imgs{ii}, lower(strtrim(rockType)), tier2, '');
                            end
                        else
                            for ci = 1:length(cList)
                                subclass = cList(ci).name;
                                cPath    = fullfile(bPath, subclass);
                                imgs     = obj.listImages(cPath, validExts);
                                for ii = 1:length(imgs)
                                    obj.testDataset{end+1} = obj.makeEntry( ...
                                        imgs{ii}, lower(strtrim(rockType)), tier2, subclass);
                                end
                            end
                        end
                    end
                end
            end

            if isempty(obj.testDataset)
                error(['No test samples loaded. Check folder structure.\n\n' ...
                    'Test folder: %s\n' ...
                    'Supported image types: %s'], testFolder, strjoin(validExts,', '));
            end

            labels       = cellfun(@(s) s.groundTruth, obj.testDataset, 'UniformOutput', false);
            uniqueLabels = unique(labels);
            fprintf('Test dataset loaded: %d images  |  %d rock types  |  structure: %s\n', ...
                length(obj.testDataset), length(uniqueLabels), ...
                ternaryHelper(isFlat,'flat','hierarchical'));
            for i = 1:length(uniqueLabels)
                cnt = sum(strcmp(labels, uniqueLabels{i}));
                fprintf('  %-35s : %d images\n', uniqueLabels{i}, cnt);
            end
        end

        % ---------------------------------------------------------------------
        function [passed, report] = runPreflightChecks(obj, useDualStream)
            % Validates that everything required to run runFullEvaluation is in place.
            if nargin < 2, useDualStream = false; end
            errors_   = {};
            warnings_ = {};

            % Test dataset
            if isempty(obj.testDataset)
                errors_{end+1} = 'Test dataset not loaded. Call loadTestDataset() first.';
            else
                nMissing = sum(cellfun(@(s) ~isfile(s.imagePath), obj.testDataset));
                if nMissing == length(obj.testDataset)
                    errors_{end+1} = sprintf('ALL %d test images missing from disk.', nMissing);
                elseif nMissing > 0
                    warnings_{end+1} = sprintf('%d of %d test images missing — will be skipped.', ...
                        nMissing, length(obj.testDataset));
                end
            end

            % Rock module and search index
            if isempty(obj.rockModule) || ~isa(obj.rockModule, 'RockClassificationModule')
                errors_{end+1} = 'rockModule is invalid or missing.';
            else
                if isempty(obj.rockModule.rockDatabase)
                    errors_{end+1} = 'Rock database is empty.';
                elseif ~obj.rockModule.isInitialized
                    errors_{end+1} = 'Search index not built. Run Build/Rebuild Search Index first.';
                end
                % Verify classifyRockImage is available
                if ~ismethod(obj.rockModule, 'classifyRockImage')
                    errors_{end+1} = ['classifyRockImage() method not found in RockClassificationModule. ' ...
                        'Update RockClassificationModule to the latest version.'];
                end
                % CNN smoke-test
                if ~isempty(obj.rockModule.featureExtractor)
                    try
                        dummy = uint8(zeros(224, 224, 3));
                        inSz  = obj.rockModule.featureExtractor.Layers(1).InputSize(1:2);
                        dummy = imresize(dummy, inSz);
                        activations(obj.rockModule.featureExtractor, dummy, ...
                            obj.rockModule.featureLayer, 'OutputAs', 'rows');
                    catch ME
                        errors_{end+1} = sprintf('CNN smoke-test failed: %s', ME.message);
                    end
                else
                    errors_{end+1} = 'CNN feature extractor not loaded.';
                end
            end

            % LLM models
            if isempty(obj.visionModel) || strcmp(obj.visionModel, '(no vision model found)')
                errors_{end+1} = 'Vision model not set. Required for LLM classification calls.';
            end
            if isempty(obj.chatModel) || strcmp(obj.chatModel, '(no vision model found)')
                errors_{end+1} = 'Chat model not set. Required for LLM classification calls.';
            end
            if strcmp(obj.apiType, 'cloud') && isempty(obj.apiKey)
                errors_{end+1} = 'Cloud API key not set.';
            end

            % Dual-stream extras
            if useDualStream
                if isempty(obj.rockModule) || isempty(obj.rockModule.textSearchIndex)
                    errors_{end+1} = ...
                        'Text search index not built. Rebuild index with LLM descriptions enabled.';
                end
                nWithDesc = sum(cellfun(@(s) ...
                    isfield(s, 'llm_description') && ~isempty(s.llm_description), ...
                    obj.rockModule.rockDatabase));
                if nWithDesc == 0
                    errors_{end+1} = ...
                        'No LLM descriptions in database. Run Build Index with Full Index option.';
                elseif nWithDesc < length(obj.rockModule.rockDatabase)
                    warnings_{end+1} = sprintf( ...
                        'Only %d of %d samples have LLM descriptions.', ...
                        nWithDesc, length(obj.rockModule.rockDatabase));
                end
            end

            % Multi-CNN readiness check
            if obj.useMultiCNN
                if isempty(obj.rockModule) || isempty(obj.rockModule.searchIndices) || ...
                        obj.rockModule.searchIndices.Count == 0
                    warnings_{end+1} = ['Multi-CNN mode is enabled but no multi-CNN index is found. ' ...
                        'Evaluation will fall back to single-CNN automatically. ' ...
                        'To use multi-model fusion, build the index in Multi-CNN mode first.'];
                end
                % If index IS found, it is informational only — no warning needed.
            end

            passed = isempty(errors_);
            report = struct('errors', {errors_}, 'warnings', {warnings_});
        end

        % ---------------------------------------------------------------------
        function precomputeTestFeatures(obj, generateLLMDescriptions, progressCallback)
            % Optional pre-computation step.  Since classifyRockImage() re-extracts
            % features internally, calling this is not strictly necessary.  It can
            % however save time when running the same evaluation multiple times.
            if nargin < 2, generateLLMDescriptions = false; end
            if nargin < 3, progressCallback = []; end
            if isempty(obj.testDataset)
                error('RockEvaluationModule:precomputeTestFeatures','No test dataset loaded.');
            end
            nTests = length(obj.testDataset);
            processed = 0; skipped = 0; failed = 0;

            for i = 1:nTests
                if ~isempty(progressCallback)
                    try
                        if isequal(progressCallback(i, nTests, obj.testDataset{i}.groundTruth), true)
                            break;
                        end
                    catch; end
                end
                entry   = obj.testDataset{i};
                imgPath = entry.imagePath;
                if ~isfile(imgPath)
                    failed = failed + 1;
                    warning('RockEvaluationModule:precomputeTestFeatures', ...
                        'File not found (skipping): %s', imgPath);
                    continue;
                end
                hasCNN  = ~isempty(entry.cnnFeature);
                hasDesc = ~isempty(entry.llmDescription);
                hasEmb  = ~isempty(entry.textEmbedding);
                if hasCNN && (~generateLLMDescriptions || (hasDesc && hasEmb))
                    skipped = skipped + 1;
                    continue;
                end
                try
                    if ~hasCNN
                        obj.testDataset{i}.cnnFeature = obj.rockModule.extractFeature(imgPath);
                    end
                    if generateLLMDescriptions && ~hasDesc
                        obj.testDataset{i}.llmDescription = ...
                            obj.generateQueryDescriptionViaModule(imgPath);
                    end
                    if generateLLMDescriptions && ~hasEmb && ...
                            ~isempty(obj.testDataset{i}.llmDescription) && ...
                            ~isempty(obj.rockModule.embedFunction)
                        obj.testDataset{i}.textEmbedding = ...
                            obj.rockModule.embedFunction(obj.testDataset{i}.llmDescription);
                    end
                    processed = processed + 1;
                catch ME
                    failed = failed + 1;
                    warning('RockEvaluationModule:precomputeTestFeatures', ...
                        'Sample %d (%s): %s', i, entry.groundTruth, ME.message);
                end
            end
            fprintf('Pre-computation: Processed=%d | Skipped=%d | Failed=%d\n', ...
                processed, skipped, failed);
        end

        % =====================================================================
        %  CORE EVALUATION — delegates to classifyRockImage()
        % =====================================================================
        function results = runFullEvaluation(obj, K_values, useDualStream, progressCallback, usePureCNN, usePureLLM)
            % RUNFULLEVALUATION
            %   Runs the complete RAG classification pipeline over the loaded test
            %   dataset and computes a comprehensive suite of evaluation metrics.
            %
            %   The per-sample classification is performed by:
            %     RockClassificationModule.classifyRockImage()
            %   which is IDENTICAL to what the interactive single-image classifier
            %   uses.  This guarantees that evaluation accuracy reflects real-world
            %   classification performance with no implementation divergence.
            %
            %   Parameters
            %   ----------
            %   K_values       – numeric vector, e.g. [1 3 5] (Top-K metric targets)
            %   useDualStream  – logical: enable CNN + semantic retrieval (default false)
            %   progressCallback – function handle (8-arg) or [] for no display
            %   usePureCNN     – logical: skip LLM, use CNN top-1 only (default false)
            %
            %   Returns a results struct stored in obj.evaluationResults.

            if nargin < 2 || isempty(K_values),      K_values      = [1 3 5]; end
            if nargin < 3 || isempty(useDualStream), useDualStream = false;   end
            if nargin < 4,                           progressCallback = [];    end
            if nargin < 5 || isempty(usePureCNN),    usePureCNN    = false;   end
            if nargin < 6 || isempty(usePureLLM),    usePureLLM    = false;   end

            if usePureCNN, useDualStream = false; end
            if usePureLLM, usePureCNN = false; useDualStream = false; end   % Pure LLM: no retrieval

            if isempty(obj.testDataset)
                error('RockEvaluationModule:runFullEvaluation', ...
                    'Test dataset not loaded. Call loadTestDataset() first.');
            end
            if ~obj.rockModule.isInitialized
                error('RockEvaluationModule:runFullEvaluation', ...
                    'Rock module search index not built. Run Build/Rebuild Search Index first.');
            end
            if ~ismethod(obj.rockModule, 'classifyRockImage')
                error('RockEvaluationModule:runFullEvaluation', ...
                    ['classifyRockImage() not found in RockClassificationModule.\n' ...
                    'Update RockClassificationModule to the version that includes this method.']);
            end

            nTests   = length(obj.testDataset);
            maxK     = max(K_values);

            % Pre-allocate result arrays
            groundTruths     = cell(nTests, 1);
            tier2Cats        = cell(nTests, 1);
            predictions      = cell(nTests, maxK);   % col 1 = LLM decision, cols 2..K = retrieval order
            similarities     = zeros(nTests, maxK);
            llmProbabilities = nan(nTests, 1);
            llmConfidences   = cell(nTests, 1);
            streamAgreements = cell(nTests, 1);
            errorLog         = {};
            nSkipped         = 0;
            successCount     = 0;
            wasCancelled     = false;

            % ── Determine LLM window size for the progress grid ────────────────
            llmWindowSize = obj.rockReferenceImageCount;
            if usePureCNN, llmWindowSize = 0; end   % Pure LLM still shows retrieved candidates

            fprintf('Starting evaluation: %d samples | K=%s | mode=%s | multiCNN=%d\n', ...
                nTests, mat2str(K_values), ...
                ternaryHelper(usePureLLM, 'Pure LLM', ...
                ternaryHelper(usePureCNN, 'Pure CNN', ...
                ternaryHelper(useDualStream, 'Dual-Stream', 'Visual Only'))), ...
                obj.useMultiCNN);

            % ── Main evaluation loop ─────────────────────────────────────────
            for i = 1:nTests
                sample = obj.testDataset{i};
                groundTruths{i} = sample.groundTruth;
                tier2Cats{i}    = sample.tier2Category;

                % ── File existence check ───────────────────────────────────────
                if ~isfile(sample.imagePath)
                    nSkipped = nSkipped + 1;
                    errorLog{end+1} = sprintf('[%d] SKIP — file missing: %s  (%s)', ...
                        i, sample.groundTruth, sample.imagePath); %#ok<AGROW>
                    continue;
                end

                try
                    % ── Load query preview image (for progress display) ────────────
                    queryImg = [];
                    if ~isempty(progressCallback)
                        try, queryImg = obj.loadImageForPreview(sample.imagePath); catch, end
                    end

                    % ─────────────────────────────────────────────────────────────
                    %  CLASSIFICATION — identical pipeline to single-image mode
                    % ─────────────────────────────────────────────────────────────
                    result = obj.rockModule.classifyRockImage( ...
                        sample.imagePath, ...       % query image
                        obj.retrievalK, ...          % retrieval depth (K for CNN pool)
                        useDualStream, ...           % dual-stream flag
                        usePureCNN, ...              % pure CNN flag
                        obj.apiType, ...             % 'local' | 'cloud'
                        obj.localApiUrl, ...         % Ollama endpoint
                        obj.cloudApiUrl, ...         % cloud endpoint
                        obj.apiKey, ...              % API key ('' for local)
                        obj.visionModel, ...         % LLM2: description model
                        obj.chatModel, ...           % LLM1: decision model
                        obj.httpOptions, ...         % weboptions
                        obj.modelOptions, ...        % temperature, top_p, …
                        obj.rockReferenceImageCount, ... % max candidates shown to LLM
                        obj.similarityThreshold, ... % min CNN similarity threshold
                        obj.useMultiCNN, ...            % multi-CNN RRF retrieval flag
                        obj.visionImageMode, ...        % image delivery mode
                        usePureLLM);                    % pure-LLM (no retrieval) flag

                    % ── Phase-1 progress: retrieval grid (no winner yet) ──────────
                    if ~isempty(progressCallback)
                        origImgs   = result.previewImgs;
                        phase1Grid = [];
                        if ~isempty(queryImg) && ~isempty(origImgs)
                            try
                                phase1Grid = obj.buildComparisonGrid( ...
                                    queryImg, origImgs, '', llmWindowSize);
                            catch; end
                        end
                        obj.fireProgressCallback(progressCallback, ...
                            i, nTests, sample.groundTruth, ...
                            queryImg, origImgs, {}, [], phase1Grid);
                    end

                    % ── Store predictions from result ─────────────────────────────
                    predictions{i,1}    = lower(strtrim(result.rockType));
                    llmProbabilities(i) = result.probability;
                    llmConfidences{i}   = result.confidence;
                    streamAgreements{i} = result.streamAgreement;

                    % Retrieval-based fields exist only when there IS retrieval.
                    % Pure LLM produces no fusedResults → leave similarities NaN and
                    % no retrieval-order predictions (Top-K metrics will be N/A).
                    if isfield(result,'fusedResults') && ~isempty(result.fusedResults)
                        similarities(i,1) = result.fusedResults{1}.similarity;
                        nCands = length(result.fusedResults);
                        for k = 2 : min(maxK, nCands)
                            lbl = lower(strtrim(char(result.fusedResults{k}.sample.label)));
                            predictions{i,k}  = lbl;
                            similarities(i,k) = result.fusedResults{k}.similarity;
                        end
                    else
                        similarities(i,1) = NaN;
                    end

                    % ── Phase-2 progress: grid with LLM winner highlighted ─────────
                    if ~isempty(progressCallback)
                        origImgs   = result.previewImgs;
                        winnerImg  = result.winnerImg;
                        phase2Grid = [];
                        if ~isempty(queryImg) && ~isempty(origImgs)
                            try
                                phase2Grid = obj.buildComparisonGrid( ...
                                    queryImg, origImgs, result.rockType, llmWindowSize);
                            catch; end
                        end
                        stop = obj.fireProgressCallback(progressCallback, ...
                            i, nTests, sample.groundTruth, ...
                            queryImg, origImgs, result.llmOrderedImgs, winnerImg, phase2Grid);
                        if isequal(stop, true)
                            wasCancelled = true;
                            break;
                        end
                    end

                    successCount = successCount + 1;

                catch ME
                    nSkipped = nSkipped + 1;
                    errorLog{end+1} = sprintf('[%d] ERROR — %s — %s\n       %s', ...  %#ok<AGROW>
                        i, sample.groundTruth, sample.imagePath, ME.message);
                    warning('RockEvaluationModule:runFullEvaluation', ...
                        'Sample %d (%s) failed: %s', i, sample.groundTruth, ME.message);
                end
            end % for i

            fprintf('Classification complete: %d success | %d skipped/failed | cancelled=%d\n', ...
                successCount, nSkipped, wasCancelled);

            % ── Build valid-sample mask ────────────────────────────────────────
            validMask = false(nTests, 1);
            for i = 1:nTests
                validMask(i) = ~isempty(groundTruths{i}) && ~isempty(predictions{i,1});
            end
            nValid = sum(validMask);

            if nValid == 0
                errMsg = 'Evaluation failed: no samples produced valid predictions.';
                if ~isempty(errorLog)
                    errMsg = sprintf('%s\n\nFirst error:\n%s', errMsg, errorLog{1});
                end
                error('RockEvaluationModule:runFullEvaluation', '%s', errMsg);
            end

            % ── Extract valid subsets ──────────────────────────────────────────
            validIdx   = find(validMask);
            gt_valid   = groundTruths(validIdx);
            t2_valid   = tier2Cats(validIdx);
            pred_valid = predictions(validIdx, :);
            sim_valid  = similarities(validIdx, :);
            nV         = length(validIdx);

            % Build ranked-list cells (used by IR metrics)
            rankings = cell(nV, 1);
            simCells = cell(nV, 1);
            for i = 1:nV
                row  = pred_valid(i, :);
                srow = sim_valid(i, :);
                keep        = ~cellfun('isempty', row);
                rankings{i} = row(keep);
                simCells{i} = srow(keep);
            end

            % ── Package core results struct ────────────────────────────────────
            results = struct();
            results.timestamp     = datetime('now');
            results.nTests        = nTests;
            results.nSuccess      = successCount;
            results.nSkipped      = nSkipped;
            results.wasCancelled  = wasCancelled;
            results.errorLog      = errorLog;
            results.useDualStream = useDualStream;
            results.usePureCNN    = usePureCNN;
            results.usePureLLM    = usePureLLM;
            results.K_values      = K_values;
            results.cnnPoolSize   = obj.retrievalK;
            results.visionModel   = obj.visionModel;
            results.chatModel     = ternaryHelper(usePureCNN, 'N/A (Pure CNN)', obj.chatModel);
            results.apiType       = obj.apiType;

            cnnModelName = 'unknown';
            try
                if isprop(obj.rockModule,'modelName') && ~isempty(obj.rockModule.modelName)
                    cnnModelName = obj.rockModule.modelName;
                end
            catch; end
            results.cnnModel     = cnnModelName;
            results.useMultiCNN  = obj.useMultiCNN;
            % Record which CNN models contributed to retrieval
            if obj.useMultiCNN && ~isempty(obj.rockModule.searchIndices) && ...
                    obj.rockModule.searchIndices.Count > 0
                results.multiCNNModels = obj.rockModule.searchIndices.keys();
            else
                results.multiCNNModels = {cnnModelName};
            end

            % ── Retrieval / ranking metrics ────────────────────────────────────
            results.topK           = obj.computeTopKAccuracyFromRankings(gt_valid, rankings, K_values);
            results.MAP            = obj.computeMAPFromRankings(gt_valid, rankings, simCells);
            results.perClassRecall = obj.computePerClassRecallFromRankings(gt_valid, rankings, K_values);
            results.confusionTier2 = obj.computeTier2Confusion(gt_valid, pred_valid(:,1), t2_valid);
            results.similarityDist = obj.analyzeSimilarityDistributionFromRankings(gt_valid, rankings, simCells);

            % ── LLM probability stats ──────────────────────────────────────────
            results.llmProbabilities = llmProbabilities;
            results.llmConfidences   = llmConfidences;
            results.streamAgreements = streamAgreements;
            validProbs               = llmProbabilities(validIdx);
            validProbs               = validProbs(~isnan(validProbs));
            results.llmProbMean      = ternaryHelper(~isempty(validProbs), mean(validProbs), NaN);
            results.llmProbStd       = ternaryHelper(~isempty(validProbs), std(validProbs),  NaN);
            results.llmProbParsed    = length(validProbs);

            % ── Dual-stream agreement stats ────────────────────────────────────
            if useDualStream
                validAgreements = streamAgreements(validIdx);
                validAgreements = validAgreements(~cellfun('isempty', validAgreements));
                agreementTypes  = {'Both Agree','Visual Stronger','Semantic Stronger','Conflicting'};
                agreementCounts = struct();
                for ai = 1:length(agreementTypes)
                    key = strrep(agreementTypes{ai}, ' ', '_');
                    agreementCounts.(key) = sum(cellfun( ...
                        @(s) contains(lower(char(s)), lower(agreementTypes{ai})), validAgreements));
                end
                results.streamAgreementCounts = agreementCounts;
            end

            results.groundTruths = groundTruths;
            results.predictions  = predictions;
            results.similarities = similarities;

            % ── Comprehensive classification / retrieval metrics ───────────────
            try
                llmPreds_valid = pred_valid(:, 1);
                [classMetrics, fgConf] = obj.computeClassificationMetrics(gt_valid, llmPreds_valid);

                sqMat      = double(fgConf.matrix);
                totalPred  = sum(sqMat(:));
                classMetrics.accuracy = ternaryHelper(totalPred > 0, ...
                    sum(diag(sqMat)) / totalPred, 0);

                perClassTP  = diag(sqMat);
                perClassSum = max(sum(sqMat, 2), 1);
                classMetrics.balancedAccuracy = mean(perClassTP ./ perClassSum);
                classMetrics.cohenKappa       = obj.computeCohenKappa(sqMat);
                classMetrics.matthewsCC       = obj.computeMulticlassMCC(sqMat);

                classSupport = sum(sqMat, 2);
                totalSup     = max(sum(classSupport), 1);
                weights      = classSupport / totalSup;
                nC           = length(weights);
                prec_w = classMetrics.precision(1:nC);
                rec_w  = classMetrics.recall(1:nC);
                f1_w   = classMetrics.f1(1:nC);
                classMetrics.weighted_precision = dot(weights, prec_w(:));
                classMetrics.weighted_recall    = dot(weights, rec_w(:));
                classMetrics.weighted_f1        = dot(weights, f1_w(:));
                classMetrics.support            = classSupport;

                results.classificationMetrics = classMetrics;

                rowSums = max(sum(sqMat, 2), 1);
                normFG  = bsxfun(@rdivide, sqMat, rowSums);
                results.fineGrainedConfusion = struct( ...
                    'categories',      {fgConf.labels}, ...
                    'matrix',           sqMat,          ...
                    'normalizedMatrix', normFG);
                results.unmatchedPredictions = sum(fgConf.unmatchedCol);

                results.retrievalMetrics = obj.computeRetrievalMetrics( ...
                    gt_valid, rankings, K_values);

                % RAG decomposition — pure retrieval rankings (without LLM prepended)
                pureCNNRankings = cell(nTests, 1);
                llmPreds_all    = cell(nTests, 1);
                for vi = 1:nV
                    origIdx = validIdx(vi);
                    % Retrieval order: positions 2..K from predictions matrix
                    fullRow  = predictions(origIdx, :);
                    keep_    = ~cellfun('isempty', fullRow);
                    allPreds = fullRow(keep_);
                    % Reorder so retrieval candidates come first (col 2 onwards)
                    % followed by the LLM decision at end if not already present
                    if numel(allPreds) >= 2
                        retrievalOnly = allPreds(2:end);
                    else
                        retrievalOnly = {};
                    end
                    pureCNNRankings{origIdx} = retrievalOnly;
                    llmPreds_all{origIdx}    = allPreds{1};   % LLM decision
                end
                results.ragMetrics = obj.computeRAGMetrics( ...
                    groundTruths, pureCNNRankings, llmPreds_all, K_values);

            catch ME_extra
                warning('RockEvaluationModule:runFullEvaluation', ...
                    'Comprehensive metric computation failed — basic metrics intact.\n  Error: %s', ...
                    ME_extra.message);
                if ~isfield(results,'classificationMetrics')
                    results.classificationMetrics = struct( ...
                        'accuracy',0,'balancedAccuracy',0,'cohenKappa',0, ...
                        'matthewsCC',0,'macro_f1',0,'weighted_f1',0,'micro_f1',0, ...
                        'classes',{{}},'precision',[],'recall',[],'f1',[],'support',[]);
                end
                if ~isfield(results,'fineGrainedConfusion')
                    results.fineGrainedConfusion = struct( ...
                        'categories',{{}},'matrix',[],'normalizedMatrix',[]);
                end
                if ~isfield(results,'retrievalMetrics'), results.retrievalMetrics = struct(); end
                if ~isfield(results,'ragMetrics'),        results.ragMetrics       = struct(); end
            end

            obj.evaluationResults = results;
        end

        % =====================================================================
        %  METRIC COMPUTATION
        % =====================================================================

        function [classMetrics, confMatrix] = computeClassificationMetrics(obj, groundTruths, predictions)
            allLabels     = [groundTruths(~cellfun('isempty', groundTruths)); ...
                predictions(~cellfun('isempty', predictions))];
            uniqueClasses = unique(allLabels);
            nClasses      = length(uniqueClasses);
            if nClasses == 0
                classMetrics = struct('classes',{{}},'precision',[],'recall',[],'f1',[], ...
                    'support',[],'macro_precision',0,'macro_recall',0,'macro_f1',0, ...
                    'micro_precision',0,'micro_recall',0,'micro_f1',0, ...
                    'accuracy',0,'balancedAccuracy',0,'cohenKappa',0,'matthewsCC',0);
                confMatrix = struct('labels',{{}},'matrix',[],'unmatchedCol',[], ...
                    'plotLabels',{{}},'plotMatrix',[]);
                return;
            end

            classMap     = containers.Map(uniqueClasses, 1:nClasses);
            squareMat    = zeros(nClasses, nClasses);
            unmatchedCol = zeros(nClasses, 1);

            for i = 1:length(groundTruths)
                gt   = groundTruths{i};
                pred = predictions{i};
                if isempty(pred) || isempty(gt) || ~isKey(classMap, gt), continue; end
                gtIdx = classMap(gt);

                if isKey(classMap, pred)
                    predIdx = classMap(pred);
                    squareMat(gtIdx, predIdx) = squareMat(gtIdx, predIdx) + 1;
                else
                    predIdx = 0;
                    for ci = 1:nClasses
                        if obj.labelsMatch(pred, uniqueClasses{ci})
                            predIdx = ci; break;
                        end
                    end
                    if predIdx > 0
                        squareMat(gtIdx, predIdx) = squareMat(gtIdx, predIdx) + 1;
                    else
                        unmatchedCol(gtIdx) = unmatchedCol(gtIdx) + 1;
                    end
                end
            end

            precision = zeros(nClasses, 1);
            recall    = zeros(nClasses, 1);
            f1        = zeros(nClasses, 1);
            support   = zeros(nClasses, 1);
            for c = 1:nClasses
                tp = squareMat(c, c);
                fp = sum(squareMat(:, c)) - tp;
                fn = sum(squareMat(c, :)) - tp + unmatchedCol(c);
                support(c)   = sum(squareMat(c, :)) + unmatchedCol(c);
                precision(c) = tp / max(tp + fp, 1);
                recall(c)    = tp / max(tp + fn, 1);
                f1(c) = 2 * precision(c) * recall(c) / max(precision(c) + recall(c), 1e-9);
            end

            total_tp        = sum(diag(squareMat));
            total_fp        = sum(squareMat(:)) - total_tp;
            total_fn        = total_fp + sum(unmatchedCol);
            micro_precision = total_tp / max(total_tp + total_fp, 1);
            micro_recall    = total_tp / max(total_tp + total_fn, 1);
            micro_f1 = 2 * micro_precision * micro_recall / max(micro_precision + micro_recall, 1e-9);

            classMetrics = struct( ...
                'classes',         {uniqueClasses}, ...
                'precision',        precision,       ...
                'recall',           recall,          ...
                'f1',               f1,              ...
                'support',          support,         ...
                'macro_precision',  mean(precision), ...
                'macro_recall',     mean(recall),    ...
                'macro_f1',         mean(f1),        ...
                'micro_precision',  micro_precision, ...
                'micro_recall',     micro_recall,    ...
                'micro_f1',         micro_f1,        ...
                'accuracy',         0,               ...
                'balancedAccuracy', 0,               ...
                'cohenKappa',       0,               ...
                'matthewsCC',       0);

            if any(unmatchedCol > 0)
                plotMatrix = [squareMat, unmatchedCol];
                plotLabels = [uniqueClasses(:)', {'Unmatched'}];
            else
                plotMatrix = squareMat;
                plotLabels = uniqueClasses(:)';
            end

            confMatrix = struct( ...
                'labels',       {uniqueClasses}, ...
                'matrix',        squareMat,      ...
                'unmatchedCol',  unmatchedCol,   ...
                'plotLabels',   {plotLabels},   ...
                'plotMatrix',    plotMatrix);
        end

        % ---------------------------------------------------------------------
        function retrievalMetrics = computeRetrievalMetrics(obj, groundTruths, rankingsList, K_values)
            if nargin < 4 || isempty(K_values), K_values = [1 3 5]; end
            nQueries    = length(groundTruths);
            maxK        = max(K_values);
            nK          = length(K_values);
            hits        = zeros(nK, 1);
            precAtK     = zeros(nK, 1);
            recipRanks  = zeros(nQueries, 1);
            ndcgMat     = zeros(nK, nQueries);
            rPrecVec    = zeros(nQueries, 1);
            valid_n     = 0;

            for i = 1:nQueries
                gt      = groundTruths{i};
                ranking = rankingsList{i};
                if isempty(gt) || isempty(ranking), continue; end
                valid_n = valid_n + 1;
                rankLen = min(length(ranking), maxK);
                relVec  = zeros(rankLen, 1);
                for k = 1:rankLen
                    if obj.labelsMatch(char(ranking{k}), gt), relVec(k) = 1; end
                end
                firstHit = find(relVec, 1);
                if ~isempty(firstHit)
                    recipRanks(i) = 1 / firstHit;
                    rPrecVec(i)   = double(firstHit == 1);
                end
                for ki = 1:nK
                    K     = K_values(ki);
                    kLen  = min(K, rankLen);
                    kSlice = relVec(1:kLen);
                    if any(kSlice), hits(ki) = hits(ki) + 1; end
                    precAtK(ki) = precAtK(ki) + sum(kSlice) / K;
                    if kLen > 0
                        pos      = (1:kLen)';
                        dcg      = sum(kSlice ./ log2(pos + 1));
                        idealDCG = sum(sort(kSlice,'descend') ./ log2(pos + 1));
                        ndcgMat(ki, i) = dcg / max(idealDCG, 1e-12);
                    end
                end
            end

            if valid_n == 0
                retrievalMetrics = struct('K_values',K_values,'nEvaluated',0, ...
                    'hit_rate',zeros(nK,1),'precisionAtK',zeros(nK,1), ...
                    'MRR',0,'NDCG',zeros(nK,1),'RPrecision',0,'reciprocal_ranks',[]);
                return;
            end
            validRR = recipRanks(recipRanks > 0);
            retrievalMetrics = struct();
            retrievalMetrics.K_values         = K_values;
            retrievalMetrics.nEvaluated       = valid_n;
            retrievalMetrics.hit_rate         = hits / valid_n;
            retrievalMetrics.precisionAtK     = precAtK / valid_n;
            retrievalMetrics.MRR              = ternaryHelper(~isempty(validRR), mean(validRR), 0);
            retrievalMetrics.NDCG             = mean(ndcgMat(:, 1:nQueries), 2);
            retrievalMetrics.RPrecision       = mean(rPrecVec);
            retrievalMetrics.reciprocal_ranks = recipRanks;
        end

        % ---------------------------------------------------------------------
        function topK = computeTopKAccuracyFromRankings(obj, groundTruths, rankings, K_values)
            nTests = length(groundTruths);
            topK   = struct();
            for ki = 1:length(K_values)
                K = K_values(ki);
                correct = 0; valid = 0;
                for i = 1:nTests
                    if isempty(groundTruths{i}) || isempty(rankings{i}), continue; end
                    valid = valid + 1;
                    for k = 1:min(K, length(rankings{i}))
                        if obj.labelsMatch(rankings{i}{k}, groundTruths{i})
                            correct = correct + 1; break;
                        end
                    end
                end
                topK.(sprintf('Top%d', K)) = correct / max(valid, 1);
            end
        end

        % ---------------------------------------------------------------------
        function MAP = computeMAPFromRankings(obj, groundTruths, rankings, ~)
            nTests        = length(groundTruths);
            avgPrecisions = zeros(nTests, 1);
            counted       = false(nTests, 1);
            for i = 1:nTests
                gt      = groundTruths{i};
                ranking = rankings{i};
                if isempty(gt) || isempty(ranking), continue; end
                counted(i) = true;
                rel = 0; precSum = 0;
                for k = 1:length(ranking)
                    if obj.labelsMatch(ranking{k}, gt)
                        rel = rel + 1; precSum = precSum + rel / k;
                    end
                end
                avgPrecisions(i) = ternaryHelper(rel > 0, precSum / rel, 0);
            end
            nCounted = sum(counted);
            MAP = ternaryHelper(nCounted > 0, sum(avgPrecisions(counted)) / nCounted, 0);
        end

        % ---------------------------------------------------------------------
        function perClassRecall = computePerClassRecallFromRankings(obj, groundTruths, rankingsList, K_values)
            normFn = @(s) regexprep(lower(strtrim(strrep(char(s),'_',' '))),'\s+',' ');
            valid  = ~cellfun('isempty', groundTruths) & ~cellfun('isempty', rankingsList);
            gt     = groundTruths(valid);
            rnk    = rankingsList(valid);
            normGT    = cellfun(normFn, gt, 'UniformOutput', false);
            uniqueCls = unique(normGT);
            perClassRecall = struct();
            for ki = 1:length(K_values)
                K = K_values(ki);
                classRecalls = containers.Map('KeyType','char','ValueType','double');
                for ci = 1:length(uniqueCls)
                    className = uniqueCls{ci};
                    classIdx  = find(strcmp(normGT, className));
                    nSamples  = length(classIdx);
                    if nSamples == 0, continue; end
                    correct = 0;
                    for si = 1:nSamples
                        idx   = classIdx(si);
                        thisR = rnk{idx};
                        for k = 1:min(K, length(thisR))
                            if obj.labelsMatch(char(thisR{k}), className)
                                correct = correct + 1; break;
                            end
                        end
                    end
                    classRecalls(className) = correct / nSamples;
                end
                perClassRecall.(sprintf('Top%d', K)) = classRecalls;
            end
        end

        % ---------------------------------------------------------------------
        function simDist = analyzeSimilarityDistributionFromRankings(obj, groundTruths, rankingsList, simCellList)
            correctScores = []; incorrectScores = [];
            for i = 1:length(groundTruths)
                gt      = groundTruths{i};
                ranking = rankingsList{i};
                sims    = simCellList{i};
                if isempty(gt) || isempty(ranking), continue; end
                for k = 1:min(length(ranking), length(sims))
                    score = sims(k);
                    if score == 0, continue; end
                    if obj.labelsMatch(char(ranking{k}), gt)
                        correctScores(end+1)   = score; %#ok<AGROW>
                    else
                        incorrectScores(end+1) = score; %#ok<AGROW>
                    end
                end
            end
            simDist.correctScores   = correctScores(:);
            simDist.incorrectScores = incorrectScores(:);
            simDist.correctMean     = ternaryHelper(~isempty(correctScores),   mean(correctScores),   NaN);
            simDist.correctStd      = ternaryHelper(~isempty(correctScores),   std(correctScores),    NaN);
            simDist.incorrectMean   = ternaryHelper(~isempty(incorrectScores), mean(incorrectScores), NaN);
            simDist.incorrectStd    = ternaryHelper(~isempty(incorrectScores), std(incorrectScores),  NaN);
            allScores = [correctScores(:); incorrectScores(:)];
            labels    = [ones(length(correctScores),1); zeros(length(incorrectScores),1)];
            if isempty(allScores) || length(unique(labels)) < 2
                simDist.AUC = NaN; simDist.optimalThreshold = 0.5;
                simDist.maxF1 = NaN; simDist.youdenJ = NaN; simDist.youdenThreshold = 0.5;
                return;
            end
            try
                [X, Y, T, AUC]         = perfcurve(labels, allScores, 1);
                simDist.AUC             = AUC;
                youdenVals              = Y + (1 - X) - 1;
                [maxJ, jIdx]            = max(youdenVals);
                simDist.youdenJ         = maxJ;
                simDist.youdenThreshold = T(jIdx);
            catch
                simDist.AUC = NaN; simDist.youdenJ = NaN; simDist.youdenThreshold = 0.5;
            end
            thresholds = linspace(0, 1, 200);
            f1Scores   = zeros(size(thresholds));
            for ti = 1:length(thresholds)
                th = thresholds(ti);
                TP = sum(correctScores   >= th);
                FP = sum(incorrectScores >= th);
                FN = sum(correctScores   <  th);
                pr = TP / max(TP+FP, 1); rc = TP / max(TP+FN, 1);
                f1Scores(ti) = 2*pr*rc / max(pr+rc, 1e-9);
            end
            [maxF1, maxIdx]          = max(f1Scores);
            simDist.optimalThreshold = thresholds(maxIdx);
            simDist.maxF1            = maxF1;
        end

        % ---------------------------------------------------------------------
        function confMatrix = computeTier2Confusion(obj, groundTruths, predictions, tier2Categories)
            nTests    = length(groundTruths);
            gtTier2   = cell(nTests, 1);
            predTier2 = cell(nTests, 1);
            for i = 1:nTests
                if isempty(groundTruths{i}), continue; end
                storedTier2 = '';
                if ~isempty(tier2Categories) && i <= length(tier2Categories) && ...
                        ~isempty(tier2Categories{i})
                    storedTier2 = tier2Categories{i};
                end
                gtTier2{i} = obj.mapToTier2(groundTruths{i}, storedTier2);
                if ~isempty(predictions{i})
                    predTier2{i} = obj.mapToTier2(predictions{i}, '');
                end
            end
            validMask = ~cellfun('isempty', gtTier2) & ~cellfun('isempty', predTier2);
            gtValid   = gtTier2(validMask);
            prValid   = predTier2(validMask);
            if isempty(gtValid)
                confMatrix = struct('categories',{{}},'matrix',[],'normalizedMatrix',[]);
                return;
            end
            allCats   = unique([gtValid; prValid]);
            allCats   = allCats(~strcmp(allCats, 'Unknown'));
            preferred = {'Igneous','Metamorphic','Sedimentary'};
            ordered   = preferred(ismember(preferred, allCats));
            remaining = allCats(~ismember(allCats, preferred));
            allCats   = [ordered(:); remaining(:)];
            n      = length(allCats);
            catMap = containers.Map(allCats, 1:n);
            mat    = zeros(n, n);
            for i = 1:length(gtValid)
                gt2 = gtValid{i}; pr2 = prValid{i};
                if isKey(catMap, gt2) && isKey(catMap, pr2)
                    mat(catMap(gt2), catMap(pr2)) = mat(catMap(gt2), catMap(pr2)) + 1;
                end
            end
            rowSums = sum(mat, 2);
            normMat = mat ./ max(rowSums, 1);
            confMatrix = struct('categories',{allCats},'matrix',mat,'normalizedMatrix',normMat);
        end

        % ---------------------------------------------------------------------
        function ragMetrics = computeRAGMetrics(obj, groundTruths, rankingsList, llmPredictions, K_values)
            if nargin < 5 || isempty(K_values), K_values = [1 3 5]; end
            nTests = length(groundTruths);
            nK     = length(K_values);
            maxK   = max(K_values);

            stage1_hits  = zeros(nK, 1);
            stage1_mrr   = zeros(nTests, 1);
            stage1_ndcg  = zeros(nTests, 1);
            stage1_rprec = zeros(nTests, 1);
            faith        = zeros(nTests, 1);
            faith_cnt    = false(nTests, 1);
            e2e_correct  = zeros(nK, 1);
            s2_cr = 0; s2_tr = 0; s2_cn = 0; s2_tn = 0;
            valid_n = 0;

            for i = 1:nTests
                gt      = groundTruths{i};
                ranking = rankingsList{i};
                llmPred = llmPredictions{i};
                if isempty(gt) || isempty(ranking), continue; end
                valid_n = valid_n + 1;

                firstHit = 0;
                for k = 1:length(ranking)
                    if obj.labelsMatch(char(ranking{k}), gt)
                        firstHit = k; break;
                    end
                end
                for ki = 1:nK
                    if firstHit > 0 && firstHit <= K_values(ki)
                        stage1_hits(ki) = stage1_hits(ki) + 1;
                    end
                end
                if firstHit > 0
                    stage1_mrr(i)  = 1 / firstHit;
                    if firstHit <= maxK
                        stage1_ndcg(i) = 1 / log2(firstHit + 1);
                    end
                    stage1_rprec(i) = double(firstHit == 1);
                end

                llmCorrect = ~isempty(llmPred) && obj.labelsMatch(char(llmPred), gt);
                inTopK     = firstHit > 0 && firstHit <= maxK;
                if inTopK
                    s2_tr = s2_tr + 1;
                    if llmCorrect, s2_cr = s2_cr + 1; end
                else
                    s2_tn = s2_tn + 1;
                    if llmCorrect, s2_cn = s2_cn + 1; end
                end

                if ~isempty(ranking)
                    faith_cnt(i) = true;
                    faith(i) = double(~isempty(llmPred) && ...
                        obj.labelsMatch(char(llmPred), char(ranking{1})));
                end
                for ki = 1:nK
                    if llmCorrect && firstHit > 0 && firstHit <= K_values(ki)
                        e2e_correct(ki) = e2e_correct(ki) + 1;
                    end
                end
            end

            if valid_n == 0
                ragMetrics = struct('K_values',K_values,'nEvaluated',0, ...
                    'stage1',struct('hitAtK',zeros(1,nK),'MRR',0,'NDCG',0,'RPrecision',0,'K_values',K_values), ...
                    'stage2',struct('precisionGivenRetrieved',0,'precisionGivenNotRetrieved',0, ...
                    'faithfulness',0,'totalRetrieved',0,'totalNotRetrieved',0), ...
                    'endToEnd',struct(),'retrievalCeiling',struct());
                return;
            end

            validMRR   = stage1_mrr(stage1_mrr > 0);
            validFaith = faith(faith_cnt);
            ragMetrics = struct();
            ragMetrics.K_values   = K_values;
            ragMetrics.nEvaluated = valid_n;
            ragMetrics.stage1.K_values   = K_values;
            ragMetrics.stage1.hitAtK     = (stage1_hits / valid_n)';
            ragMetrics.stage1.MRR        = ternaryHelper(~isempty(validMRR), mean(validMRR), 0);
            ragMetrics.stage1.NDCG       = ternaryHelper(any(stage1_ndcg>0), mean(stage1_ndcg(stage1_ndcg>0)), 0);
            ragMetrics.stage1.RPrecision = mean(stage1_rprec);
            ragMetrics.stage2.precisionGivenRetrieved    = s2_cr / max(s2_tr, 1);
            ragMetrics.stage2.precisionGivenNotRetrieved = s2_cn / max(s2_tn, 1);
            ragMetrics.stage2.totalRetrieved             = s2_tr;
            ragMetrics.stage2.totalNotRetrieved          = s2_tn;
            ragMetrics.stage2.faithfulness = ternaryHelper(~isempty(validFaith), mean(validFaith), 0);
            e2eMap = struct(); ceilMap = struct();
            for ki = 1:nK
                e2eMap.( sprintf('Top%d', K_values(ki))) = e2e_correct(ki) / valid_n;
                ceilMap.(sprintf('Top%d', K_values(ki))) = stage1_hits(ki) / valid_n;
            end
            ragMetrics.endToEnd         = e2eMap;
            ragMetrics.retrievalCeiling = ceilMap;
        end

        % =====================================================================
        %  TEXT REPORT
        % =====================================================================
        function report = generateTextReport(obj)
            if isempty(obj.evaluationResults) || ~isfield(obj.evaluationResults, 'topK')
                error('RockEvaluationModule:generateTextReport', ...
                    'No results available. Run runFullEvaluation() first.');
            end
            r    = obj.evaluationResults;
            rows = {};
            SEP  = '═══════════════════════════════════════════════════════════';
            SEP2 = '───────────────────────────────────────────────────────────';
            safeN = @(s, f) ternaryHelper(isfield(s,f)&&~isempty(s.(f))&&isnumeric(s.(f))&&~isnan(s.(f)), s.(f), NaN);
            safeS = @(s, f, def) ternaryHelper(isfield(s,f)&&~isempty(s.(f)), s.(f), def);

            rows{end+1} = SEP;
            rows{end+1} = '  RAG ROCK CLASSIFICATION — EVALUATION REPORT';
            rows{end+1} = SEP;
            rows{end+1} = sprintf('  Generated   : %s', char(datetime('now')));
            rows{end+1} = sprintf('  Test images : %d  |  Evaluated: %d  |  Skipped/failed: %d', ...
                r.nTests, r.nSuccess, r.nSkipped);

            isPureCNN = isfield(r,'usePureCNN') && r.usePureCNN;
            isPureLLM = isfield(r,'usePureLLM') && r.usePureLLM;
            if isPureLLM
                modeStr = 'Pure LLM  (LLM description → semantic text retrieval → LLM, no CNN)';
            elseif isPureCNN
                modeStr = 'Pure CNN  (top-1 cosine similarity, no LLM)';
            elseif r.useDualStream
                modeStr = 'Dual-Stream RAG  (CNN + Semantic → LLM)';
            else
                modeStr = 'Single-Stream RAG  (CNN → LLM)';
            end
            rows{end+1} = sprintf('  Pipeline    : %s', modeStr);
            if isPureLLM
                rows{end+1} = ['  NOTE        : Pure LLM retrieves by SEMANTIC (text) similarity only ' ...
                    '— similarities shown are text-embedding scores, not CNN.'];
            end
            rows{end+1} = sprintf('  LLM1 (Decision)    : %s  [%s]', r.chatModel, r.apiType);
            rows{end+1} = sprintf('  LLM2 (Description) : %s', r.visionModel);
            if isfield(r,'cnnModel')
                cnnLabel = r.cnnModel;
                if isfield(r,'useMultiCNN') && r.useMultiCNN && ...
                        isfield(r,'multiCNNModels') && numel(r.multiCNNModels) > 1
                    cnnLabel = sprintf('Multi-CNN [%s]', strjoin(r.multiCNNModels, ', '));
                end
                rows{end+1} = sprintf('  CNN Backbone       : %s', cnnLabel);
            end
            if isfield(r,'unmatchedPredictions') && r.unmatchedPredictions > 0
                rows{end+1} = sprintf('  ⚠  Unmatched predictions (LLM used parametric knowledge): %d', ...
                    r.unmatchedPredictions);
            end
            rows{end+1} = '';

            % Section 1: End-to-end accuracy
            rows{end+1} = SEP2;
            rows{end+1} = '  SECTION 1 — END-TO-END CLASSIFICATION ACCURACY';
            rows{end+1} = SEP2;
            fn = fieldnames(r.topK);
            for i = 1:length(fn)
                acc = r.topK.(fn{i});
                ci  = obj.computeBootstrapCI_scalar(acc, r.nSuccess);
                rows{end+1} = sprintf('  %-12s  %6.2f %%   [95%% CI: %.2f – %.2f]', ...
                    fn{i}, acc*100, ci(1)*100, ci(2)*100);
            end
            rows{end+1} = '';

            % Section 2: Classification quality
            rows{end+1} = SEP2;
            rows{end+1} = '  SECTION 2 — CLASSIFICATION QUALITY';
            rows{end+1} = SEP2;
            if isfield(r,'classificationMetrics') && ~isempty(fieldnames(r.classificationMetrics))
                cm = r.classificationMetrics;
                acc_v = safeN(cm,'accuracy');  ba_v = safeN(cm,'balancedAccuracy');
                kap_v = safeN(cm,'cohenKappa'); mcc_v = safeN(cm,'matthewsCC');
                mf1_v = safeN(cm,'macro_f1');  wf1_v = safeN(cm,'weighted_f1');
                rows{end+1} = sprintf('  Overall Accuracy       : %.4f  (%.2f %%)', acc_v, acc_v*100);
                if ~isnan(ba_v)
                    rows{end+1} = sprintf('  Balanced Accuracy      : %.4f  (%.2f %%)', ba_v, ba_v*100);
                end
                rows{end+1} = sprintf('  Cohen''s Kappa          : %.4f  %s', kap_v, obj.kappaInterpretation(kap_v));
                if ~isnan(mcc_v), rows{end+1} = sprintf('  Matthews CC            : %.4f', mcc_v); end
                rows{end+1} = '';
                rows{end+1} = sprintf('  %-12s  %-10s  %-10s  %-10s','Average','Precision','Recall','F1-Score');
                rows{end+1} = sprintf('  %s', repmat('-',1,48));
                rows{end+1} = sprintf('  %-12s  %9.4f  %9.4f  %9.4f', 'Macro', ...
                    safeN(cm,'macro_precision'), safeN(cm,'macro_recall'), mf1_v);
                if isfield(cm,'weighted_precision')
                    rows{end+1} = sprintf('  %-12s  %9.4f  %9.4f  %9.4f', 'Weighted', ...
                        safeN(cm,'weighted_precision'), safeN(cm,'weighted_recall'), wf1_v);
                end
                rows{end+1} = sprintf('  %-12s  %9.4f  %9.4f  %9.4f', 'Micro', ...
                    safeN(cm,'micro_precision'), safeN(cm,'micro_recall'), safeN(cm,'micro_f1'));
                rows{end+1} = '';
                if isfield(cm,'classes') && ~isempty(cm.classes) && length(cm.classes)==length(cm.f1)
                    [~, sortIdx] = sort(cm.f1(:),'descend');
                    rows{end+1} = '  Per-class (top 15 by F1):';
                    rows{end+1} = sprintf('  %-32s  %-9s  %-9s  %-9s  %-7s', ...
                        'Rock Type','Precision','Recall','F1-Score','Support');
                    rows{end+1} = sprintf('  %s', repmat('-',1,72));
                    for si = 1:min(15, length(sortIdx))
                        c = sortIdx(si);
                        rows{end+1} = sprintf('  %-32s  %9.4f  %9.4f  %9.4f  %7d', ...
                            cm.classes{c}, cm.precision(c), cm.recall(c), cm.f1(c), cm.support(c));
                    end
                end
            else
                rows{end+1} = '  (Classification metrics not available)';
            end
            rows{end+1} = '';

            % Section 3: RAG decomposition
            if isfield(r,'ragMetrics') && isfield(r.ragMetrics,'stage1') && ...
                    isfield(r.ragMetrics.stage1,'K_values')
                rm = r.ragMetrics;
                rows{end+1} = SEP2;
                rows{end+1} = '  SECTION 3 — RAG PIPELINE DECOMPOSITION';
                rows{end+1} = SEP2;
                rows{end+1} = '  Stage-1  (Retrieval)';
                hitAtK = safeS(rm.stage1,'hitAtK',zeros(1,length(rm.K_values)));
                for ki = 1:length(rm.K_values)
                    rows{end+1} = sprintf('    Hit@%-3d           : %.4f  (%.1f %%)', ...
                        rm.K_values(ki), hitAtK(ki), hitAtK(ki)*100);
                end
                rows{end+1} = sprintf('    MRR              : %.4f', safeS(rm.stage1,'MRR',0));
                rows{end+1} = sprintf('    NDCG             : %.4f', safeS(rm.stage1,'NDCG',0));
                rows{end+1} = sprintf('    R-Precision      : %.4f', safeS(rm.stage1,'RPrecision',0));
                rows{end+1} = '';
                rows{end+1} = '  Stage-2  (LLM Reader)';
                rows{end+1} = sprintf('    Acc | Retrieved     : %.4f', safeS(rm.stage2,'precisionGivenRetrieved',0));
                rows{end+1} = sprintf('    Acc | Not Retrieved : %.4f', safeS(rm.stage2,'precisionGivenNotRetrieved',0));
                rows{end+1} = sprintf('    Faithfulness         : %.4f', safeS(rm.stage2,'faithfulness',0));
                rows{end+1} = '';
                if isfield(rm,'retrievalCeiling')
                    rows{end+1} = '  Retrieval Ceiling';
                    cFn = fieldnames(rm.retrievalCeiling);
                    for i = 1:length(cFn)
                        rows{end+1} = sprintf('    %-12s  %.4f', cFn{i}, rm.retrievalCeiling.(cFn{i}));
                    end
                end
                rows{end+1} = '';
            end

            % Section 4: IR metrics
            rows{end+1} = SEP2;
            rows{end+1} = '  SECTION 4 — INFORMATION RETRIEVAL METRICS';
            rows{end+1} = SEP2;
            rows{end+1} = sprintf('  MAP (Mean Average Precision) : %.4f', r.MAP);
            if isfield(r,'retrievalMetrics') && isfield(r.retrievalMetrics,'K_values') && ...
                    ~isempty(r.retrievalMetrics.K_values)
                rm2 = r.retrievalMetrics;
                rows{end+1} = sprintf('  MRR (Mean Reciprocal Rank)   : %.4f', safeS(rm2,'MRR',0));
                rows{end+1} = sprintf('  R-Precision                  : %.4f', safeS(rm2,'RPrecision',0));
                ndcgVec = safeS(rm2,'NDCG',zeros(length(rm2.K_values),1));
                precVec = safeS(rm2,'precisionAtK',zeros(length(rm2.K_values),1));
                for ki = 1:length(rm2.K_values)
                    rows{end+1} = sprintf('  NDCG@%-3d                     : %.4f  | Precision@%-3d : %.4f', ...
                        rm2.K_values(ki), ndcgVec(ki), rm2.K_values(ki), precVec(ki));
                end
            end
            rows{end+1} = '';

            % Section 5: Similarity
            rows{end+1} = SEP2;
            rows{end+1} = '  SECTION 5 — SIMILARITY SCORE ANALYSIS';
            rows{end+1} = SEP2;
            sd = r.similarityDist;
            rows{end+1} = sprintf('  Correct   : μ=%.4f  σ=%.4f  (n=%d)', ...
                ternaryHelper(isnan(sd.correctMean),0,sd.correctMean), ...
                ternaryHelper(isnan(sd.correctStd),0,sd.correctStd), length(sd.correctScores));
            rows{end+1} = sprintf('  Incorrect : μ=%.4f  σ=%.4f  (n=%d)', ...
                ternaryHelper(isnan(sd.incorrectMean),0,sd.incorrectMean), ...
                ternaryHelper(isnan(sd.incorrectStd),0,sd.incorrectStd), length(sd.incorrectScores));
            if ~isnan(sd.AUC)
                rows{end+1} = sprintf('  ROC-AUC            : %.4f', sd.AUC);
                rows{end+1} = sprintf('  Optimal threshold  : %.4f  (max F1 = %.4f)', ...
                    sd.optimalThreshold, sd.maxF1);
                if isfield(sd,'youdenJ') && ~isnan(sd.youdenJ)
                    rows{end+1} = sprintf('  Youden-J threshold : %.4f  (J = %.4f)', ...
                        sd.youdenThreshold, sd.youdenJ);
                end
            else
                rows{end+1} = '  ROC-AUC : N/A';
            end
            rows{end+1} = '';

            % Section 6: LLM calibration
            rows{end+1} = SEP2;
            rows{end+1} = '  SECTION 6 — MATCH STRENGTH (evidence-based, not LLM self-report)';
            rows{end+1} = SEP2;
            if isfield(r,'llmProbParsed') && r.llmProbParsed > 0 && ~isnan(r.llmProbMean)
                rows{end+1} = sprintf('  Mean match strength : %.1f %%  (σ = %.1f %%)', ...
                    r.llmProbMean*100, r.llmProbStd*100);
                rows{end+1} = ['  (= top retrieval similarity of the chosen type; ' ...
                    'not the LLM''s self-rated probability)'];
            else
                rows{end+1} = '  No match-strength data available.';
            end
            rows{end+1} = '';

            % Section 7: Error log
            if isfield(r,'errorLog') && ~isempty(r.errorLog)
                rows{end+1} = SEP2;
                rows{end+1} = sprintf('  SECTION 7 — SKIPPED / FAILED (%d entries)', length(r.errorLog));
                rows{end+1} = SEP2;
                for i = 1:min(15, length(r.errorLog))
                    rows{end+1} = ['  ' r.errorLog{i}];
                end
                if length(r.errorLog) > 15
                    rows{end+1} = sprintf('  … and %d more (see Excel export)', length(r.errorLog)-15);
                end
                rows{end+1} = '';
            end

            rows{end+1} = SEP;
            rows{end+1} = '  END OF REPORT';
            rows{end+1} = SEP;
            report = strjoin(rows, newline);
        end

        % =====================================================================
        %  EXPORT
        % =====================================================================
        function exportResults(obj, filepath)
            if isempty(obj.evaluationResults) || ~isfield(obj.evaluationResults, 'topK')
                error('RockEvaluationModule:exportResults', ...
                    'No results to export. Run runFullEvaluation() first.');
            end
            evaluationResults = obj.evaluationResults; %#ok<PROPLC>
            try
                save(filepath, 'evaluationResults', '-v7.3');
            catch ME
                error('RockEvaluationModule:exportResults', 'Save failed: %s', ME.message);
            end
            % JSON summary alongside .mat
            [fDir, fName, ~] = fileparts(filepath);
            jsonPath = fullfile(fDir, [fName '_summary.json']);
            try
                r   = obj.evaluationResults;
                fn  = fieldnames(r.topK);
                topKmap = struct();
                for i = 1:length(fn), topKmap.(fn{i}) = r.topK.(fn{i}); end
                cohenKappaVal = 0; macroF1Val = 0;
                if isfield(r,'classificationMetrics')
                    if isfield(r.classificationMetrics,'cohenKappa')
                        cohenKappaVal = r.classificationMetrics.cohenKappa;
                    end
                    if isfield(r.classificationMetrics,'macro_f1')
                        macroF1Val = r.classificationMetrics.macro_f1;
                    end
                end
                summary = struct( ...
                    'timestamp',       char(r.timestamp),   ...
                    'nTests',           r.nTests,           ...
                    'nSuccess',         r.nSuccess,         ...
                    'nSkipped',         r.nSkipped,         ...
                    'useDualStream',    r.useDualStream,    ...
                    'chatModel',        r.chatModel,        ...
                    'visionModel',      r.visionModel,      ...
                    'apiType',          r.apiType,          ...
                    'topK',             topKmap,            ...
                    'MAP',              r.MAP,              ...
                    'cohenKappa',       cohenKappaVal,      ...
                    'macro_f1',         macroF1Val,         ...
                    'rocAUC',           r.similarityDist.AUC, ...
                    'optimalThreshold', r.similarityDist.optimalThreshold);
                fid = fopen(jsonPath, 'w');
                if fid ~= -1
                    fprintf(fid, '%s\n', jsonencode(summary, 'PrettyPrint', true));
                    fclose(fid);
                end
            catch; end
        end

        % ---------------------------------------------------------------------
        function exportResultsToExcel(obj, excelPath)
            if isempty(obj.evaluationResults) || ~isfield(obj.evaluationResults,'topK')
                error('RockEvaluationModule:exportResultsToExcel', ...
                    'No results available. Run runFullEvaluation() first.');
            end
            r = obj.evaluationResults;
            safeGet = @(s,f,def) ternaryHelper(isfield(s,f)&&~isempty(s.(f)), s.(f), def);

            isPureCNN = isfield(r,'usePureCNN') && r.usePureCNN;
            if isPureCNN, modeStr = 'Pure CNN';
            elseif r.useDualStream, modeStr = 'Dual-Stream RAG';
            else, modeStr = 'Single-Stream RAG'; end

            % Sheet 1: Summary
            summaryData = {'Field','Value';
                'Timestamp',char(r.timestamp); 'Pipeline Mode',modeStr;
                'LLM1 (Decision)',r.chatModel; 'LLM2 (Description)',r.visionModel;
                'API Type',r.apiType;
                'Total Test Images',r.nTests; 'Successfully Evaluated',r.nSuccess;
                'Skipped/Failed',r.nSkipped; 'CNN Pool (retrievalK)',safeGet(r,'cnnPoolSize',0);
                '',''; '--- END-TO-END ACCURACY ---',''};
            fn = fieldnames(r.topK);
            for i = 1:length(fn)
                acc = r.topK.(fn{i});
                ci  = obj.computeBootstrapCI_scalar(acc, r.nSuccess);
                summaryData(end+1,:) = {[fn{i} ' Accuracy (%)'], acc*100};
                summaryData(end+1,:) = {[fn{i} ' 95% CI lower (%)'], ci(1)*100};
                summaryData(end+1,:) = {[fn{i} ' 95% CI upper (%)'], ci(2)*100};
            end
            summaryData(end+1,:) = {'',''}; summaryData(end+1,:) = {'--- IR METRICS ---',''};
            summaryData(end+1,:) = {'MAP', r.MAP};
            if isfield(r,'retrievalMetrics') && isfield(r.retrievalMetrics,'MRR')
                rm2 = r.retrievalMetrics;
                summaryData(end+1,:) = {'MRR', safeGet(rm2,'MRR',0)};
                summaryData(end+1,:) = {'R-Precision', safeGet(rm2,'RPrecision',0)};
                for ki = 1:length(safeGet(rm2,'K_values',[]))
                    ndcgV = safeGet(rm2,'NDCG',zeros(length(rm2.K_values),1));
                    summaryData(end+1,:) = {sprintf('NDCG@%d',rm2.K_values(ki)), ndcgV(ki)};
                end
            end
            if isfield(r,'classificationMetrics') && isfield(r.classificationMetrics,'accuracy')
                cm = r.classificationMetrics;
                summaryData(end+1,:) = {'',''}; summaryData(end+1,:) = {'--- QUALITY ---',''};
                summaryData(end+1,:) = {'Overall Accuracy', safeGet(cm,'accuracy',0)};
                summaryData(end+1,:) = {'Cohen Kappa',      safeGet(cm,'cohenKappa',0)};
                summaryData(end+1,:) = {'Macro F1',         safeGet(cm,'macro_f1',0)};
                summaryData(end+1,:) = {'Weighted F1',      safeGet(cm,'weighted_f1',0)};
                summaryData(end+1,:) = {'Micro F1',         safeGet(cm,'micro_f1',0)};
            end
            writecell(summaryData, excelPath, 'Sheet', 'Summary');

            % Sheet 2: RAG Pipeline
            if isfield(r,'ragMetrics') && isfield(r.ragMetrics,'K_values') && ...
                    ~isempty(r.ragMetrics.K_values)
                rm = r.ragMetrics;
                ragData = {'Stage','Metric','Value'};
                hitAtK = safeGet(rm.stage1,'hitAtK',zeros(1,length(rm.K_values)));
                for ki = 1:length(rm.K_values)
                    ragData(end+1,:) = {'Stage-1 Retrieval', sprintf('Hit@%d',rm.K_values(ki)), hitAtK(ki)};
                end
                ragData(end+1,:) = {'Stage-1 Retrieval','MRR',         safeGet(rm.stage1,'MRR',0)};
                ragData(end+1,:) = {'Stage-1 Retrieval','NDCG',        safeGet(rm.stage1,'NDCG',0)};
                ragData(end+1,:) = {'Stage-1 Retrieval','R-Precision', safeGet(rm.stage1,'RPrecision',0)};
                ragData(end+1,:) = {'Stage-2 Reader','Acc | Retrieved',    safeGet(rm.stage2,'precisionGivenRetrieved',0)};
                ragData(end+1,:) = {'Stage-2 Reader','Acc | Not Retrieved',safeGet(rm.stage2,'precisionGivenNotRetrieved',0)};
                ragData(end+1,:) = {'Stage-2 Reader','Faithfulness',       safeGet(rm.stage2,'faithfulness',0)};
                if isfield(rm,'retrievalCeiling')
                    cFn = fieldnames(rm.retrievalCeiling);
                    for i = 1:length(cFn)
                        ragData(end+1,:) = {'Retrieval Ceiling', cFn{i}, rm.retrievalCeiling.(cFn{i})};
                    end
                end
                if isfield(rm,'endToEnd')
                    eFn = fieldnames(rm.endToEnd);
                    for i = 1:length(eFn)
                        ragData(end+1,:) = {'End-to-End', eFn{i}, rm.endToEnd.(eFn{i})};
                    end
                end
                writecell(ragData, excelPath, 'Sheet','RAG Pipeline','WriteMode','overwritesheet');
            end

            % Sheet 3: Per-Class Metrics
            if isfield(r,'classificationMetrics') && isfield(r.classificationMetrics,'classes') && ...
                    ~isempty(r.classificationMetrics.classes)
                cm = r.classificationMetrics;
                [~, sortIdx] = sort(cm.f1(:), 'descend');
                pcHdr  = {'Rock Type','Precision','Recall','F1-Score','Support','Rank (by F1)'};
                pcData = cell(length(cm.classes), 6);
                for si = 1:length(sortIdx)
                    c = sortIdx(si);
                    pcData{si,1} = cm.classes{c};  pcData{si,2} = cm.precision(c);
                    pcData{si,3} = cm.recall(c);    pcData{si,4} = cm.f1(c);
                    pcData{si,5} = cm.support(c);   pcData{si,6} = si;
                end
                writecell([pcHdr;pcData], excelPath,'Sheet','Per-Class Metrics','WriteMode','overwritesheet');
            end

            % Sheet 4: Fine-Grained Confusion Matrix
            if isfield(r,'fineGrainedConfusion') && ~isempty(r.fineGrainedConfusion) && ...
                    isfield(r.fineGrainedConfusion,'categories') && ...
                    ~isempty(r.fineGrainedConfusion.categories)
                cats = r.fineGrainedConfusion.categories;
                mat  = r.fineGrainedConfusion.matrix;
                hdr  = [{'True \\ Predicted'}, cats(:)'];
                nC   = length(cats);
                rows2 = cell(nC+1, nC+1);
                rows2(1,:) = hdr;
                for ri2 = 1:nC
                    rows2{ri2+1,1} = cats{ri2};
                    for ci2 = 1:nC, rows2{ri2+1,ci2+1} = mat(ri2,ci2); end
                end
                writecell(rows2, excelPath,'Sheet','Confusion (Rock Type)','WriteMode','overwritesheet');
            end

            % Sheet 5: Tier-2 Confusion
            if isfield(r,'confusionTier2') && ~isempty(r.confusionTier2) && ...
                    isfield(r.confusionTier2,'categories') && ~isempty(r.confusionTier2.categories)
                t2cats = r.confusionTier2.categories;
                t2norm = r.confusionTier2.normalizedMatrix;
                t2hdr  = [{'True \\ Predicted'}, t2cats(:)'];
                nT2    = length(t2cats);
                t2rows = cell(nT2+1, nT2+1);
                t2rows(1,:) = t2hdr;
                for ri2 = 1:nT2
                    t2rows{ri2+1,1} = t2cats{ri2};
                    for ci2 = 1:nT2, t2rows{ri2+1,ci2+1} = t2norm(ri2,ci2); end
                end
                writecell(t2rows, excelPath,'Sheet','Confusion (Tier2)','WriteMode','overwritesheet');
            end

            % Sheet 6: Retrieval Metrics
            if isfield(r,'retrievalMetrics') && isfield(r.retrievalMetrics,'K_values') && ...
                    ~isempty(r.retrievalMetrics.K_values)
                rm3 = r.retrievalMetrics;
                retData = {'K','Hit@K','Precision@K','NDCG@K'};
                ndcgVec = safeGet(rm3,'NDCG',zeros(length(rm3.K_values),1));
                precVec = safeGet(rm3,'precisionAtK',zeros(length(rm3.K_values),1));
                hitVec  = safeGet(rm3,'hit_rate',zeros(length(rm3.K_values),1));
                for ki = 1:length(rm3.K_values)
                    retData(end+1,:) = {rm3.K_values(ki), hitVec(ki), precVec(ki), ndcgVec(ki)};
                end
                retData(end+1,:) = {'MRR', safeGet(rm3,'MRR',0),'',''};
                retData(end+1,:) = {'R-Precision', safeGet(rm3,'RPrecision',0),'',''};
                writecell(retData, excelPath,'Sheet','Retrieval Metrics','WriteMode','overwritesheet');
            end

            % Sheet 7: Similarity Distribution
            sd     = r.similarityDist;
            maxLen = max(length(sd.correctScores), length(sd.incorrectScores));
            simHdr = {'Correct Similarity','Incorrect Similarity'};
            simData = cell(maxLen, 2);
            for ii = 1:length(sd.correctScores),   simData{ii,1} = sd.correctScores(ii);   end
            for ii = 1:length(sd.incorrectScores), simData{ii,2} = sd.incorrectScores(ii); end
            writecell([simHdr;simData], excelPath,'Sheet','Similarity Dist.','WriteMode','overwritesheet');

            % Sheet 8: Per-Sample Log
            nSamp = length(r.groundTruths);
            sHdr  = {'#','Ground Truth','LLM Prediction','Correct', ...
                'Match Strength (%)','Confidence (evidence-based)','Top Similarity','Top-3 Retrieved'};
            sData = cell(nSamp, 8);
            for ii = 1:nSamp
                gt_ii   = r.groundTruths{ii};
                pred_ii = '';
                if size(r.predictions,1) >= ii && ~isempty(r.predictions{ii,1})
                    pred_ii = r.predictions{ii,1};
                end
                isCorrect = ~isempty(gt_ii) && ~isempty(pred_ii) && obj.labelsMatch(pred_ii, gt_ii);
                top3 = '';
                nCols = size(r.predictions, 2);
                if ~isempty(gt_ii)
                    parts3 = {};
                    for kk = 1:min(3,nCols)
                        if ~isempty(r.predictions{ii,kk}), parts3{end+1} = r.predictions{ii,kk}; end
                    end
                    top3 = strjoin(parts3, ' | ');
                end
                probVal = r.llmProbabilities(ii);
                confVal = r.llmConfidences{ii};
                sData{ii,1} = ii;        sData{ii,2} = gt_ii;       sData{ii,3} = pred_ii;
                sData{ii,4} = ternaryHelper(isempty(gt_ii),'', ternaryHelper(isCorrect,'✓','✗'));
                sData{ii,5} = ternaryHelper(isnan(probVal),'', probVal*100);
                sData{ii,6} = ternaryHelper(isempty(confVal),'', confVal);
                sData{ii,7} = r.similarities(ii,1);
                sData{ii,8} = top3;
            end
            writecell([sHdr;sData], excelPath,'Sheet','Per-Sample Log','WriteMode','overwritesheet');

            % Sheet 9: Error Log
            if isfield(r,'errorLog') && ~isempty(r.errorLog)
                errData = [{'Error / Skip Log'}; r.errorLog(:)];
                writecell(errData, excelPath,'Sheet','Error Log','WriteMode','overwritesheet');
            end

            fprintf('Evaluation exported to Excel (%d sheets): %s\n', 9, excelPath);
        end

        % =====================================================================
        %  VISUALIZATIONS
        % =====================================================================
        function generateAllVisualizations(obj, outputFolder)
            if isempty(obj.evaluationResults) || ~isfield(obj.evaluationResults,'topK')
                error('RockEvaluationModule:generateAllVisualizations', ...
                    'No results available. Run runFullEvaluation() first.');
            end
            if nargin < 2 || isempty(outputFolder), outputFolder = 'evaluation_figures'; end
            if ~exist(outputFolder,'dir'), mkdir(outputFolder); end
            r = obj.evaluationResults;
            hasField = @(f) isfield(r,f) && ~isempty(r.(f));

            if hasField('fineGrainedConfusion') && ~isempty(r.fineGrainedConfusion.categories)
                try, obj.plotFineGrainedConfusion(r.fineGrainedConfusion, ...
                        'Confusion Matrix (Rock Types) – Recall-Normalised', ...
                        fullfile(outputFolder,'fig1_confusion_rock_type.png')); catch ME
                    warning('Fig 1 failed: %s', ME.message); end
            end
            if hasField('confusionTier2') && ~isempty(r.confusionTier2.categories)
                try, obj.plotFineGrainedConfusion(r.confusionTier2, ...
                        'Confusion Matrix – Geological Category (Tier-2)', ...
                        fullfile(outputFolder,'fig2_confusion_tier2.png')); catch ME
                    warning('Fig 2 failed: %s', ME.message); end
            end
            if hasField('classificationMetrics') && ~isempty(r.classificationMetrics.classes)
                try, obj.plotPerClassBarChart(r.classificationMetrics, ...
                        fullfile(outputFolder,'fig3_per_class_performance.png')); catch ME
                    warning('Fig 3 failed: %s', ME.message); end
            end
            if hasField('topK')
                try, obj.plotTopKCurve(r, fullfile(outputFolder,'fig4_topK_accuracy.png')); catch ME
                    warning('Fig 4 failed: %s', ME.message); end
            end
            if hasField('retrievalMetrics') && isfield(r.retrievalMetrics,'K_values') && ...
                    ~isempty(r.retrievalMetrics.K_values)
                try, obj.plotRetrievalCurves(r.retrievalMetrics, ...
                        fullfile(outputFolder,'fig5_retrieval_hit_rate.png')); catch ME
                    warning('Fig 5 failed: %s', ME.message); end
            end
            if hasField('similarityDist') && ~isempty(r.similarityDist.correctScores)
                try, obj.plotSimilarityHistograms(r.similarityDist, ...
                        fullfile(outputFolder,'fig6_similarity_histogram.png')); catch ME
                    warning('Fig 6 failed: %s', ME.message); end
                try, obj.plotROCCurve(r.similarityDist, ...
                        fullfile(outputFolder,'fig7_roc_curve.png')); catch ME
                    warning('Fig 7 failed: %s', ME.message); end
                try, obj.plotPrecisionRecallCurve(r.similarityDist, ...
                        fullfile(outputFolder,'fig8_pr_curve.png')); catch ME
                    warning('Fig 8 failed: %s', ME.message); end
            end
            if hasField('classificationMetrics') && hasField('similarities')
                try, obj.plotSimilarityBoxplot(r, ...
                        fullfile(outputFolder,'fig9_similarity_boxplot.png')); catch ME
                    warning('Fig 9 failed: %s', ME.message); end
            end
            if hasField('llmProbabilities') && sum(~isnan(r.llmProbabilities)) > 10
                try, obj.plotCalibrationCurve(r, ...
                        fullfile(outputFolder,'fig10_llm_calibration.png')); catch ME
                    warning('Fig 10 failed: %s', ME.message); end
            end
            fprintf('Visualizations saved to: %s\n', fullfile(pwd, outputFolder));
        end

        % ---------------------------------------------------------------------
        function generateDashboardFigure(obj)
            if isempty(obj.evaluationResults) || ~isfield(obj.evaluationResults,'topK')
                error('RockEvaluationModule:generateDashboardFigure', ...
                    'No results available. Run runFullEvaluation() first.');
            end
            r = obj.evaluationResults;
            hasField = @(f) isfield(r,f) && ~isempty(r.(f));
            prevVis   = get(groot,'DefaultFigureVisible');
            set(groot,'DefaultFigureVisible','off');
            cleanupVis = onCleanup(@() set(groot,'DefaultFigureVisible',prevVis));

            scr    = get(0,'ScreenSize');
            margin = 80;
            fMain  = figure('Name','Rock Classification — Evaluation Dashboard', ...
                'NumberTitle','off','Color','w', ...
                'Position',[margin,margin,scr(3)-2*margin,scr(4)-2*margin]);
            set(fMain,'Visible','on');

            tl = tiledlayout(fMain, 2, 2, 'TileSpacing','compact','Padding','tight');
            title(tl, 'Rock Classification — Evaluation Dashboard', ...
                'FontSize',14,'FontWeight','bold','Color',[0.10 0.10 0.35]);

            ax = nexttile(tl,1);
            if hasField('fineGrainedConfusion') && ~isempty(r.fineGrainedConfusion.categories)
                obj.doTilePlot(ax, @() obj.plotFineGrainedConfusion(r.fineGrainedConfusion, ...
                    'Confusion Matrix – Rock Types (Recall-Normalised)',''));
            else
                text(ax,0.5,0.5,'No confusion data','HorizontalAlignment','center','FontSize',10,'Color',[0.5 0.5 0.5]);
                axis(ax,'off');
            end

            ax = nexttile(tl,2);
            if hasField('confusionTier2') && ~isempty(r.confusionTier2.categories)
                obj.doTilePlot(ax, @() obj.plotFineGrainedConfusion(r.confusionTier2, ...
                    'Confusion – Geological Category (Tier-2)',''));
            else
                text(ax,0.5,0.5,'No Tier-2 data','HorizontalAlignment','center','FontSize',10,'Color',[0.5 0.5 0.5]);
                axis(ax,'off');
            end

            ax = nexttile(tl,3);
            if hasField('classificationMetrics') && ~isempty(r.classificationMetrics.classes)
                obj.doTilePlot(ax, @() obj.plotPerClassBarChart(r.classificationMetrics,''));
            else
                text(ax,0.5,0.5,'No class metrics','HorizontalAlignment','center','FontSize',10,'Color',[0.5 0.5 0.5]);
                axis(ax,'off');
            end

            ax = nexttile(tl,4);
            if hasField('similarityDist') && ~isempty(r.similarityDist.correctScores)
                obj.doTilePlot(ax, @() obj.plotSimilarityHistograms(r.similarityDist,''));
            else
                text(ax,0.5,0.5,'No similarity scores','HorizontalAlignment','center','FontSize',10,'Color',[0.5 0.5 0.5]);
                axis(ax,'off');
            end
            drawnow;
        end

        % =====================================================================
        %  COMPATIBILITY SHIMS (kept for GUI code that calls these directly)
        % =====================================================================
        function match = labelsMatch(~, predicted, groundTruth)
            normalize = @(s) regexprep(lower(strtrim(strrep(char(s),'_',' '))),'\s+',' ');
            p = normalize(predicted); g = normalize(groundTruth);
            if isempty(p) || isempty(g) || length(p) < 3, match = false; return; end
            if strcmp(p,g), match = true; return; end
            if contains(p,g), match = true; return; end
            if contains(g,p), match = true; return; end
            pWords = strsplit(p,' '); gWords = strsplit(g,' ');
            if length(pWords) <= length(gWords), shorter=pWords; longer=gWords;
            else, shorter=gWords; longer=pWords; end
            if all(cellfun(@(w) any(strcmp(w,longer)), shorter)) && ...
                    ~isempty(shorter) && length(shorter{1}) >= 3
                match = true; return;
            end
            match = false;
        end

        function ambiguous = checkAmbiguityHelper(obj, retrievedSamples, tolerance)
            if nargin < 3, tolerance = obj.ambiguityTolerance; end
            if numel(retrievedSamples) < 2, ambiguous = false; return; end
            scores    = cellfun(@(s) s.similarity, retrievedSamples);
            ambiguous = (max(scores) - min(scores)) < tolerance;
        end

        function rockType = parseLLMPrediction(obj, llmResponse)
            % Legacy shim — parsing is now done inside classifyRockImage.
            % Returns the first CANDIDATE NUMBER or ROCK TYPE found in the response.
            parsed   = struct('rockType','__PARSE_FAILED__','candidateNumber',0,'probability',NaN);
            if isempty(llmResponse), rockType = parsed.rockType; return; end
            text = char(llmResponse);
            m = regexp(text,'\*\*CANDIDATE\s+NUMBER:\*\*\s*(\d+)','tokens','once');
            if isempty(m)
                m = regexp(text,'CANDIDATE[:\s]+(\d+)','tokens','once','ignorecase');
            end
            if ~isempty(m), parsed.candidateNumber = round(str2double(m{1})); end
            m = regexp(text,'\*\*ROCK TYPE:\*\*\s*([^\n\r\*\[]+)','tokens','once');
            if ~isempty(m), parsed.rockType = strtrim(m{1}); end
            rockType = parsed.rockType;
        end

    end % methods

    % =========================================================================
    %  PLOTTING (private or protected)
    % =========================================================================
    methods

        function plotFineGrainedConfusion(~, confStruct, titleStr, savePath)
            cats  = confStruct.categories;
            nCats = length(cats);
            rawMat = double(confStruct.matrix);
            if size(rawMat,1) ~= nCats || size(rawMat,2) ~= nCats
                n = min([nCats, size(rawMat,1), size(rawMat,2)]);
                rawMat = rawMat(1:n,1:n); cats = cats(1:n); nCats = n;
            end
            rowSums = max(sum(rawMat,2), 1);
            normMat = bsxfun(@rdivide, rawMat, rowSums);
            figSz   = max(600, nCats*30+150);
            fh = figure('Name',titleStr,'NumberTitle','off','Visible','off', ...
                'Position',[50 50 figSz+100 figSz],'Color','w');
            ax = axes(fh);
            imagesc(ax, normMat, [0 1]);
            colormap(ax, flipud(parula(256))); cb = colorbar(ax);
            cb.Label.String = 'Recall (row-normalised)';
            set(ax,'XTick',1:nCats,'XTickLabel',cats, ...
                'YTick',1:nCats,'YTickLabel',cats,'TickLabelInterpreter','none');
            fs = max(5, min(10, floor(200/max(nCats,1))));
            ax.XAxis.FontSize = fs; ax.YAxis.FontSize = fs;
            xtickangle(ax,45);
            xlabel(ax,'Predicted Class','FontSize',11,'FontWeight','bold');
            ylabel(ax,'True Class','FontSize',11,'FontWeight','bold');
            title(ax,titleStr,'FontSize',12,'FontWeight','bold','Interpreter','none');
            if nCats <= 25
                for ii = 1:nCats
                    for jj = 1:nCats
                        if rawMat(ii,jj) > 0
                            txtClr = ternaryHelper(normMat(ii,jj)>0.55,[1 1 1],[0 0 0]);
                            text(ax,jj,ii,sprintf('%.2f\n(%d)',normMat(ii,jj),rawMat(ii,jj)), ...
                                'HorizontalAlignment','center','VerticalAlignment','middle', ...
                                'Color',txtClr,'FontSize',max(5,fs-1));
                        end
                    end
                end
            end
            hold(ax,'on');
            for ii = 1:nCats
                rectangle(ax,'Position',[ii-0.5 ii-0.5 1 1], ...
                    'EdgeColor',[0.15 0.8 0.15],'LineWidth',1.8);
            end
            hold(ax,'off');
            if nargin >= 4 && ~isempty(savePath)
                try, exportgraphics(fh, savePath, 'Resolution',200); catch, saveas(fh,savePath); end
                close(fh);
            end
        end

        function plotPerClassBarChart(~, classMetrics, savePath)
            if ~isstruct(classMetrics) || ~isfield(classMetrics,'classes') || ...
                    isempty(classMetrics.classes), return; end
            classes = classMetrics.classes;
            prec = classMetrics.precision; rec = classMetrics.recall; f1 = classMetrics.f1;
            if ~isvector(prec) || length(classes) ~= length(prec), return; end
            figure('Name','Per-class Performance','NumberTitle','off','Visible','off');
            bar([prec,rec,f1]);
            set(gca,'XTickLabel',classes,'XTick',1:length(classes),...
                'TickLabelInterpreter','none','FontSize',8);
            xtickangle(45); ylabel('Score'); ylim([0 1]);
            legend('Precision','Recall','F1','Location','best');
            title('Per-class Classification Performance');
            if nargin >= 3 && ~isempty(savePath), saveas(gcf,savePath); close(gcf); end
        end

        function plotRetrievalCurves(~, retrievalMetrics, savePath)
            if ~isfield(retrievalMetrics,'K_values') || isempty(retrievalMetrics.K_values)
                warning('No valid K_values for retrieval curves.'); return;
            end
            K_vals = retrievalMetrics.K_values; hitRates = retrievalMetrics.hit_rate;
            fh = figure('Name','Retrieval Hit Rate @K','NumberTitle','off', ...
                'Position',[50 50 520 400],'Color','w','Visible','off');
            ax = axes(fh);
            plot(ax,K_vals,hitRates*100,'o-','LineWidth',2.5,'MarkerSize',8, ...
                'Color',[0.15 0.55 0.35],'MarkerFaceColor','w');
            xlabel(ax,'K','FontSize',11,'FontWeight','bold');
            ylabel(ax,'Hit Rate (%)','FontSize',11,'FontWeight','bold');
            title(ax,'Retrieval Hit Rate vs. K','FontSize',12,'FontWeight','bold');
            grid(ax,'on'); ylim(ax,[0 105]);
            if nargin >= 3 && ~isempty(savePath)
                exportgraphics(fh, savePath,'Resolution',200); close(fh);
            end
        end

        function plotSimilarityHistograms(~, similarityDist, savePath)
            fh = figure('Name','Similarity Score Distribution','NumberTitle','off', ...
                'Position',[50 50 560 420],'Color','w','Visible','off');
            ax = axes(fh); hold(ax,'on');
            if ~isempty(similarityDist.correctScores)
                histogram(ax,similarityDist.correctScores,'BinWidth',0.05, ...
                    'FaceColor',[0.20 0.72 0.35],'FaceAlpha',0.65,'EdgeColor','none');
            end
            if ~isempty(similarityDist.incorrectScores)
                histogram(ax,similarityDist.incorrectScores,'BinWidth',0.05, ...
                    'FaceColor',[0.85 0.25 0.25],'FaceAlpha',0.65,'EdgeColor','none');
            end
            if isfield(similarityDist,'optimalThreshold')
                xline(ax,similarityDist.optimalThreshold,'--k','LineWidth',2, ...
                    'Label',sprintf('F1-opt=%.3f',similarityDist.optimalThreshold));
            end
            if isfield(similarityDist,'youdenThreshold') && ~isnan(similarityDist.youdenThreshold)
                xline(ax,similarityDist.youdenThreshold,'-.','Color',[0.5 0 0.5],'LineWidth',1.5, ...
                    'Label',sprintf('Youden-J=%.3f',similarityDist.youdenThreshold));
            end
            xlabel(ax,'Similarity Score','FontSize',11,'FontWeight','bold');
            ylabel(ax,'Frequency','FontSize',11,'FontWeight','bold');
            legend(ax,'Correct','Incorrect','Location','northwest');
            title(ax,sprintf('Similarity Score Distribution  (AUC=%.4f)',similarityDist.AUC), ...
                'FontSize',12,'FontWeight','bold');
            grid(ax,'on'); ax.GridAlpha = 0.3;
            if nargin >= 3 && ~isempty(savePath)
                exportgraphics(fh,savePath,'Resolution',200); close(fh);
            end
        end

        function plotROCCurve(~, similarityDist, savePath)
            scores = [similarityDist.correctScores(:); similarityDist.incorrectScores(:)];
            labels = [ones(length(similarityDist.correctScores),1); ...
                zeros(length(similarityDist.incorrectScores),1)];
            if length(unique(labels)) < 2, return; end
            try, [X,Y,~,AUC] = perfcurve(labels,scores,1); catch; return; end
            fh = figure('Name','ROC Curve','NumberTitle','off', ...
                'Position',[50 50 520 440],'Color','w','Visible','off');
            ax = axes(fh);
            plot(ax,[0 1],[0 1],'--','Color',[0.6 0.6 0.6],'LineWidth',1.2); hold(ax,'on');
            plot(ax,X,Y,'-','Color',[0.15 0.35 0.80],'LineWidth',2.5);
            xlabel(ax,'False Positive Rate','FontSize',11,'FontWeight','bold');
            ylabel(ax,'True Positive Rate','FontSize',11,'FontWeight','bold');
            title(ax,sprintf('ROC Curve  (AUC=%.4f)',AUC),'FontSize',12,'FontWeight','bold');
            xlim(ax,[0 1]); ylim(ax,[0 1.02]);
            legend(ax,{'Random baseline','Model ROC'},'Location','southeast');
            grid(ax,'on'); ax.GridAlpha = 0.3;
            if nargin >= 3 && ~isempty(savePath)
                exportgraphics(fh,savePath,'Resolution',200); close(fh);
            end
        end

        function plotPrecisionRecallCurve(~, similarityDist, savePath)
            scores = [similarityDist.correctScores(:); similarityDist.incorrectScores(:)];
            labels = [ones(length(similarityDist.correctScores),1); ...
                zeros(length(similarityDist.incorrectScores),1)];
            if length(unique(labels)) < 2, return; end
            try
                [rec,prec,~,AUC_PR] = perfcurve(labels,scores,1,'XCrit','reca','YCrit','prec');
            catch; return; end
            fh = figure('Name','Precision-Recall Curve','NumberTitle','off', ...
                'Position',[50 50 520 430],'Color','w','Visible','off');
            ax = axes(fh);
            plot(ax,rec,prec,'-','Color',[0.15 0.55 0.35],'LineWidth',2.5);
            xlabel(ax,'Recall','FontSize',11,'FontWeight','bold');
            ylabel(ax,'Precision','FontSize',11,'FontWeight','bold');
            title(ax,sprintf('Precision-Recall Curve  (AUC-PR=%.4f)',AUC_PR), ...
                'FontSize',12,'FontWeight','bold');
            xlim(ax,[0 1]); ylim(ax,[0 1.05]); grid(ax,'on'); ax.GridAlpha = 0.3;
            if nargin >= 3 && ~isempty(savePath)
                exportgraphics(fh,savePath,'Resolution',200); close(fh);
            end
        end

        function plotTopKCurve(obj, r, savePath)
            fn  = fieldnames(r.topK);
            Ks  = cellfun(@(f) str2double(regexp(f,'\d+','match','once')), fn);
            acc = cellfun(@(f) r.topK.(f)*100, fn);
            ciLow = zeros(size(Ks)); ciHigh = zeros(size(Ks));
            for i = 1:length(Ks)
                ci = obj.computeBootstrapCI_scalar(r.topK.(fn{i}), r.nSuccess);
                ciLow(i) = ci(1)*100; ciHigh(i) = ci(2)*100;
            end
            fh = figure('Name','Top-K Accuracy','NumberTitle','off', ...
                'Position',[50 50 520 400],'Color','w','Visible','off');
            ax = axes(fh);
            errorbar(ax,Ks,acc,acc-ciLow,ciHigh-acc,'o-','Color',[0.15 0.45 0.85], ...
                'LineWidth',2,'MarkerSize',8,'MarkerFaceColor','w','CapSize',6);
            hold(ax,'on');
            if isfield(r,'ragMetrics') && isfield(r.ragMetrics,'retrievalCeiling')
                cFn  = fieldnames(r.ragMetrics.retrievalCeiling);
                cKs  = cellfun(@(f) str2double(regexp(f,'\d+','match','once')), cFn);
                cAcc = cellfun(@(f) r.ragMetrics.retrievalCeiling.(f)*100, cFn);
                plot(ax,cKs,cAcc,'s--','Color',[0.85 0.35 0.15], ...
                    'LineWidth',1.5,'MarkerSize',7,'MarkerFaceColor','w');
                legend(ax,{'End-to-End (95% CI)','Retrieval Ceiling'},'Location','southeast');
            else
                legend(ax,{'End-to-End (95% CI)'},'Location','southeast');
            end
            xlabel(ax,'K','FontSize',11,'FontWeight','bold');
            ylabel(ax,'Accuracy (%)','FontSize',11,'FontWeight','bold');
            title(ax,'End-to-End Top-K Accuracy','FontSize',12,'FontWeight','bold');
            ylim(ax,[0 105]); xlim(ax,[min(Ks)-0.3 max(Ks)+0.3]);
            grid(ax,'on'); ax.GridAlpha = 0.3;
            if nargin >= 3 && ~isempty(savePath)
                exportgraphics(fh,savePath,'Resolution',200); close(fh);
            end
        end

        function plotSimilarityBoxplot(obj, r, savePath)
            if ~isfield(r,'similarityDist') || isempty(r.similarityDist), return; end
            gt_all   = r.groundTruths; pred_all = r.predictions(:,1); sim_all = r.similarities(:,1);
            valid = ~cellfun('isempty',gt_all) & ~cellfun('isempty',pred_all) & sim_all > 0;
            if sum(valid) == 0, return; end
            gt_v = gt_all(valid); pr_v = pred_all(valid); sim_v = sim_all(valid);
            classes = unique(gt_v); nC = length(classes);
            corrSims = cell(nC,1); wrongSims = cell(nC,1);
            for ci = 1:nC
                idx = strcmp(gt_v,classes{ci}); sims = sim_v(idx); prs = pr_v(idx);
                isCorr = cellfun(@(p) obj.labelsMatch(p,classes{ci}), prs);
                corrSims{ci}  = sims( isCorr);
                wrongSims{ci} = sims(~isCorr);
            end
            meanCorr = cellfun(@(x) ternaryHelper(~isempty(x),mean(x),0), corrSims);
            [~, sortIdx] = sort(meanCorr,'descend');
            figH = max(400, nC*24+100);
            fh = figure('Name','Per-Class Similarity Boxplot','NumberTitle','off', ...
                'Position',[50 50 700 figH],'Color','w','Visible','off');
            ax = axes(fh); hold(ax,'on');
            for si = 1:nC
                ci = sortIdx(si); yPos = si;
                if ~isempty(corrSims{ci})
                    d = corrSims{ci}; q = quantile(d,[0.25 0.5 0.75]); iqr_d = q(3)-q(1);
                    lo = max(min(d),q(1)-1.5*iqr_d); hi = min(max(d),q(3)+1.5*iqr_d);
                    rectangle(ax,'Position',[q(1) yPos-0.18 iqr_d 0.36],'FaceColor',[0.65 0.85 0.95],'EdgeColor',[0.2 0.5 0.8]);
                    plot(ax,[lo q(1)],[yPos yPos],'Color',[0.2 0.5 0.8]);
                    plot(ax,[q(3) hi],[yPos yPos],'Color',[0.2 0.5 0.8]);
                    plot(ax,q(2),yPos,'|','Color',[0.1 0.3 0.7],'MarkerSize',12,'LineWidth',2);
                end
                if ~isempty(wrongSims{ci})
                    d = wrongSims{ci}; q = quantile(d,[0.25 0.5 0.75]); iqr_d = q(3)-q(1);
                    lo = max(min(d),q(1)-1.5*iqr_d); hi = min(max(d),q(3)+1.5*iqr_d);
                    rectangle(ax,'Position',[q(1) yPos-0.36 iqr_d 0.18],'FaceColor',[1.0 0.75 0.70],'EdgeColor',[0.8 0.2 0.2]);
                    plot(ax,[lo q(1)],[yPos-0.27 yPos-0.27],'Color',[0.8 0.2 0.2]);
                    plot(ax,[q(3) hi],[yPos-0.27 yPos-0.27],'Color',[0.8 0.2 0.2]);
                    plot(ax,q(2),yPos-0.27,'|','Color',[0.6 0.1 0.1],'MarkerSize',10,'LineWidth',2);
                end
            end
            set(ax,'YTick',1:nC,'YTickLabel',classes(sortIdx),'TickLabelInterpreter','none', ...
                'FontSize',max(6,min(9,floor(280/nC))));
            xlim(ax,[0 1.05]);
            xlabel(ax,'Top-1 Similarity','FontSize',11,'FontWeight','bold');
            title(ax,'Per Rock-Type Similarity (blue=correct, red=incorrect)', ...
                'FontSize',10,'FontWeight','bold');
            grid(ax,'on'); ax.GridAlpha = 0.25;
            if isfield(r.similarityDist,'optimalThreshold') && ~isnan(r.similarityDist.optimalThreshold)
                xline(ax,r.similarityDist.optimalThreshold,'--k','LineWidth',1.5, ...
                    'Label',sprintf('F1-opt=%.3f',r.similarityDist.optimalThreshold));
            end
            if nargin >= 3 && ~isempty(savePath)
                exportgraphics(fh,savePath,'Resolution',200); close(fh);
            end
        end

        function plotCalibrationCurve(~, results, savePath)
            probs = results.llmProbabilities;
            gt    = results.groundTruths;
            pred  = results.predictions(:,1);
            valid = ~isnan(probs) & ~cellfun('isempty',gt) & ~cellfun('isempty',pred);
            if sum(valid) < 10, return; end
            p       = probs(valid);
            correct = cellfun(@(g,p_) strcmpi(p_,g), gt(valid), pred(valid));
            edges = linspace(0,1,11); binConf=zeros(10,1); binAcc=zeros(10,1);
            binCount=zeros(10,1); ECE=0;
            for b = 1:10
                idx = p >= edges(b) & p < edges(b+1);
                if b==10, idx = p >= edges(b) & p <= edges(b+1); end
                if sum(idx) > 0
                    binConf(b)  = mean(p(idx)); binAcc(b) = mean(correct(idx));
                    binCount(b) = sum(idx);
                    ECE = ECE + (binCount(b)/sum(valid))*abs(binAcc(b)-binConf(b));
                end
            end
            fh = figure('Visible','off','Position',[50 50 600 500]);
            plot([0 1],[0 1],'--k'); hold on;
            scatter(binConf(binCount>0), binAcc(binCount>0),40,'b','filled');
            xlabel('LLM Confidence'); ylabel('Empirical Accuracy');
            title(sprintf('Calibration Curve (ECE=%.4f)',ECE));
            xlim([0 1]); ylim([0 1]); grid on;
            if nargin >= 3 && ~isempty(savePath)
                exportgraphics(fh,savePath,'Resolution',200); close(fh);
            end
        end

    end % plotting methods

    % =========================================================================
    %  PRIVATE / DISPLAY HELPERS
    % =========================================================================
    methods (Access = private)

        function entry = makeEntry(~, imgPath, groundTruth, tier2Category, subclass)
            entry = struct( ...
                'imagePath',      imgPath,       ...
                'groundTruth',    groundTruth,   ...
                'tier2Category',  tier2Category, ...
                'subclass',       subclass,      ...
                'cnnFeature',     [],            ...
                'llmDescription', '',            ...
                'textEmbedding',  []);
        end

        function subDirs = safeSubfolders(~, parentPath)
            all_  = dir(parentPath);
            all_  = all_([all_.isdir]);
            names = {all_.name};
            keep  = ~startsWith(names,'.') & ~startsWith(names,'$') & ~startsWith(names,'__');
            subDirs = all_(keep);
        end

        function files = listImages(~, folderPath, validExts)
            files    = {};
            allFiles = dir(folderPath);
            allFiles = allFiles(~[allFiles.isdir]);
            for i = 1:length(allFiles)
                [~,~,ext] = fileparts(allFiles(i).name);
                if ismember(lower(ext), validExts)
                    files{end+1} = fullfile(folderPath, allFiles(i).name); %#ok<AGROW>
                end
            end
        end

        function tier2 = normalizeTier2Category(~, rawName)
            t = lower(strtrim(rawName)); t = strrep(t,'_',' ');
            if     contains(t,'igneous'),     tier2 = 'Igneous';
            elseif contains(t,'sedimentary'), tier2 = 'Sedimentary';
            elseif contains(t,'metamorphic'), tier2 = 'Metamorphic';
            else,                             tier2 = rawName;
            end
        end

        % ── Progress display helpers ──────────────────────────────────────────

        function img = loadImageForPreview(obj, imagePath)
            try
                [b64, ~] = obj.rockModule.preprocessForLLM(imagePath);
                rawBytes = matlab.net.base64decode(b64);
                tmpFile  = [tempname '.jpg'];
                fid = fopen(tmpFile,'wb'); fwrite(fid,rawBytes,'uint8'); fclose(fid);
                img = imread(tmpFile); delete(tmpFile);
                img = obj.rockModule.ensureUint8(img);
            catch
                img = [];
            end
        end

        function compositeImg = buildComparisonGrid(obj, queryImg, retrievedImgs, winnerLabel, llmLimit)
            % Renders query (red border) + candidates (blue/green) side-by-side.
            % This delegates to RockClassificationModule.buildClassificationGrid
            % when available, or falls back to a local implementation.
            if nargin < 4, winnerLabel = ''; end
            if nargin < 5, llmLimit   = 0;  end

            % Prefer the classification module's renderer (identical to single-image view)
            if ismethod(obj.rockModule, 'buildClassificationGrid')
                try
                    compositeImg = obj.rockModule.buildClassificationGrid( ...
                        queryImg, retrievedImgs, winnerLabel);
                    return;
                catch; end
            end

            % ── Fallback: local figure-based renderer ─────────────────────────
            nCandidates = numel(retrievedImgs);
            nTiles      = nCandidates + 1;
            tileW = 260; tileH = 260; hPad = 14;
            vPadTop = 8; labelH = 60; vPadBot = 6;
            figW = nTiles*(tileW+hPad)+hPad;
            figH = vPadTop+tileH+labelH+vPadBot;

            fh = figure('Visible','off','Units','pixels','Position',[0 0 figW figH], ...
                'Color',[0.10 0.10 0.12],'PaperPositionMode','auto','InvertHardcopy','off');

            for ti = 0:nCandidates
                xLeft = (hPad + ti*(tileW+hPad)) / figW;
                yBot  = (labelH+vPadBot) / figH;
                axW = tileW/figW; axH = tileH/figH;
                ax = axes('Parent',fh,'Units','normalized','Position',[xLeft yBot axW axH], ...
                    'XTick',[],'YTick',[],'Box','on');

                if ti == 0
                    img = queryImg; borderClr = [0.95 0.13 0.13];
                    labelTxt = 'QUERY'; labelFontClr = [1.00 0.76 0.72];
                else
                    p  = retrievedImgs{ti}; img = p.image;
                    isWinner = ~isempty(winnerLabel) && ...
                        obj.labelsMatch(lower(strtrim(p.label)), lower(strtrim(winnerLabel)));
                    if isWinner
                        borderClr = [0.10 0.90 0.10]; labelFontClr = [0.70 1.00 0.70];
                        winMark   = ' ✓';
                    else
                        borderClr = [0.18 0.50 0.95]; labelFontClr = [0.72 0.88 1.00];
                        winMark   = '';
                    end
                    labelTxt = sprintf('#%d  %s%s\nsim=%.3f',ti,p.label,winMark,p.similarity);
                end
                if isempty(img), img = uint8(55*ones(tileH,tileW,3)); end
                imshow(img,'Parent',ax);
                ax.XColor = borderClr; ax.YColor = borderClr; ax.LineWidth = 3.5; ax.Box = 'on';
                annotation(fh,'textbox',[xLeft,vPadBot/figH,axW,labelH/figH], ...
                    'String',labelTxt,'HorizontalAlignment','center','VerticalAlignment','middle', ...
                    'FontSize',9.5,'FontWeight','bold','FontName','Arial','Color',labelFontClr, ...
                    'BackgroundColor','none','EdgeColor','none','Interpreter','none','FitBoxToText','off');
            end

            % LLM window bracket (amber dashed)
            if llmLimit > 0
                mg_  = 4;
                x1px = hPad + 1*(tileW+hPad) - mg_;
                x2px = hPad + llmLimit*(tileW+hPad) + tileW + mg_;
                y1px = vPadBot - mg_; y2px = vPadBot+labelH+tileH+mg_;
                rx = x1px/figW; ry = y1px/figH; rw = (x2px-x1px)/figW; rh = (y2px-y1px)/figH;
                annotation(fh,'rectangle',[rx,ry,rw,rh], ...
                    'Color',[1.00 0.72 0.08],'LineWidth',2.0,'LineStyle','--');
            end

            drawnow('nocallbacks');
            frame = getframe(fh); compositeImg = frame.cdata;
            close(fh);
        end

        function stop = fireProgressCallback(obj, cb, idx, total, gt, ...
                queryImg, origImgs, llmImgs, winnerImg, prebuiltGrid)
            if nargin < 10, prebuiltGrid = []; end
            stop = false;
            if isempty(cb), return; end
            % Try 8-arg (new), 7-arg (legacy), 5-arg (very legacy)
            try
                result = cb(idx,total,gt,queryImg,origImgs,llmImgs,winnerImg,prebuiltGrid);
                if isequal(result,true), stop = true; end; return;
            catch; end
            try
                result = cb(idx,total,gt,queryImg,origImgs,llmImgs,winnerImg);
                if isequal(result,true), stop = true; end; return;
            catch; end
            try
                result = cb(idx,total,gt,queryImg,origImgs);
                if isequal(result,true), stop = true; end
            catch ME5
                warning('RockEvaluationModule:progressCallback', ...
                    'All callback signatures failed: %s', ME5.message);
            end
        end

        function desc = generateQueryDescriptionViaModule(obj, imagePath)
            % Delegates to RockClassificationModule for generating visual descriptions.
            % Used only in precomputeTestFeatures — NOT used in runFullEvaluation
            % (which calls classifyRockImage, which handles descriptions internally).
            if ismethod(obj.rockModule, 'generateQueryDescriptionForClassification')
                desc = obj.rockModule.generateQueryDescriptionForClassification( ...
                    imagePath, obj.apiType, obj.localApiUrl, obj.cloudApiUrl, ...
                    obj.apiKey, obj.visionModel, obj.httpOptions);
            else
                error('RockEvaluationModule:generateQueryDescriptionViaModule', ...
                    'generateQueryDescriptionForClassification() not found in RockClassificationModule.');
            end
        end

        % ── Statistical helpers ───────────────────────────────────────────────

        function ci = computeBootstrapCI_scalar(~, proportion, n)
            if n <= 0, ci = [0 1]; return; end
            z = 1.96; denom = 1 + z^2/n;
            centre = (proportion + z^2/(2*n)) / denom;
            margin = z * sqrt(proportion*(1-proportion)/n + z^2/(4*n^2)) / denom;
            ci = [max(0, centre-margin), min(1, centre+margin)];
        end

        function kappa = computeCohenKappa(~, confusionMatrix)
            if isempty(confusionMatrix) || ~isnumeric(confusionMatrix), kappa=0; return; end
            n = sum(confusionMatrix(:));
            if n == 0, kappa=0; return; end
            po   = sum(diag(confusionMatrix)) / n;
            rowS = sum(confusionMatrix,2) / n;
            colS = (sum(confusionMatrix,1) / n)';
            pe   = dot(rowS, colS);
            if abs(1-pe) < 1e-12
                kappa = ternaryHelper(abs(po-pe)<1e-12, 1, 0);
            else
                kappa = (po-pe)/(1-pe);
            end
        end

        function mcc = computeMulticlassMCC(~, confusionMatrix)
            if isempty(confusionMatrix) || ~isnumeric(confusionMatrix), mcc=0; return; end
            C = double(confusionMatrix); n = sum(C(:));
            if n == 0, mcc=0; return; end
            t_k = sum(C,2); p_k = sum(C,1)';
            cov_yy        = sum(t_k .* (n-t_k));
            cov_yhat_yhat = sum(p_k .* (n-p_k));
            if cov_yy==0 || cov_yhat_yhat==0, mcc=0; return; end
            mcc = (sum(diag(C))*n - dot(t_k,p_k)) / sqrt(cov_yy*cov_yhat_yhat);
        end

        function str = kappaInterpretation(~, kappa)
            if     kappa >= 0.81, str = '(Almost perfect)';
            elseif kappa >= 0.61, str = '(Substantial)';
            elseif kappa >= 0.41, str = '(Moderate)';
            elseif kappa >= 0.21, str = '(Fair)';
            elseif kappa >= 0.00, str = '(Slight)';
            else,                  str = '(Poor / worse than chance)';
            end
        end

        % ── Dashboard tile helpers ────────────────────────────────────────────

        function doTilePlot(obj, destAx, plotFn)
            fBefore = findobj(groot,'Type','figure');
            try, plotFn(); catch ME
                text(destAx,0.5,0.5,['Error: ' ME.message],'HorizontalAlignment','center', ...
                    'FontSize',7,'Color',[0.6 0.2 0.2],'Interpreter','none');
                axis(destAx,'off'); return;
            end
            fAfter  = findobj(groot,'Type','figure');
            newFigs = setdiff(fAfter, fBefore);
            if isempty(newFigs)
                text(destAx,0.5,0.5,'No data','HorizontalAlignment','center', ...
                    'FontSize',10,'Color',[0.5 0.5 0.5]);
                axis(destAx,'off'); return;
            end
            try, obj.transferAxesToTile(newFigs(1), destAx);
            catch ME2
                text(destAx,0.5,0.5,['Transfer error: ' ME2.message],'HorizontalAlignment','center', ...
                    'FontSize',7,'Color',[0.6 0.2 0.2]);
            end
            close(newFigs(1));
        end

        function transferAxesToTile(~, srcFig, destAx)
            allAx = findobj(srcFig,'Type','axes');
            if isempty(allAx), return; end
            areas = zeros(numel(allAx),1);
            for k = 1:numel(allAx)
                pos = allAx(k).Position; areas(k) = pos(3)*pos(4);
            end
            [~, idx] = max(areas); srcAx = allAx(idx);
            kids = allchild(srcAx);
            if ~isempty(kids), copyobj(kids, destAx); end
            props = {'XLim','YLim','XScale','YScale','XTick','YTick', ...
                'XTickLabel','YTickLabel','XTickLabelRotation','YTickLabelRotation', ...
                'FontSize','GridAlpha','XGrid','YGrid','TickLabelInterpreter','XDir','YDir','Box'};
            for p = props
                try, destAx.(p{1}) = srcAx.(p{1}); catch; end
            end
            try
                xlabel(destAx, srcAx.XLabel.String,'FontSize',max(7,srcAx.XLabel.FontSize-1),'FontWeight',srcAx.XLabel.FontWeight);
            catch; end
            try
                ylabel(destAx, srcAx.YLabel.String,'FontSize',max(7,srcAx.YLabel.FontSize-1),'FontWeight',srcAx.YLabel.FontWeight);
            catch; end
            try
                title(destAx, srcAx.Title.String,'FontSize',max(8,srcAx.Title.FontSize-1), ...
                    'FontWeight',srcAx.Title.FontWeight,'Interpreter','none');
            catch; end
            try, colormap(destAx, colormap(srcAx)); catch; end
            try
                cb = srcAx.Colorbar;
                if ~isempty(cb) && isvalid(cb)
                    cbNew = colorbar(destAx); cbNew.Label.String = cb.Label.String; cbNew.FontSize = 7;
                end
            catch; end
            try
                lg = srcAx.Legend;
                if ~isempty(lg) && isvalid(lg)
                    legend(destAx, lg.String,'Location',lg.Location,'FontSize',7);
                end
            catch; end
        end

    end % private methods

end % classdef

% =============================================================================
%  File-scope helper (outside the class, mirrors the one inside)
% =============================================================================
function result = ternaryHelper(condition, trueValue, falseValue)
if condition, result = trueValue; else, result = falseValue; end
end