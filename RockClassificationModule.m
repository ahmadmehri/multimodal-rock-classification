classdef RockClassificationModule < handle

    properties
        rockDatabase
        featureExtractor
        featureLayer
        searchIndex
        textSearchIndex
        isInitialized
        modelName
        embedFunction
        processedIndices
        textProcessedIndices
        expectedEmbedDim
        searchIndices    % containers.Map: modelName → ExhaustiveSearcher (multi-CNN)
        activeModels     % cell array: CNN model names active in multi-CNN mode
        colorWeight      % [0..1] blend factor for HSV color histogram vs CNN features
        semanticOnlyMinSim  % [0..1] Dual-Stream: min TEXT similarity for a semantic-only
                            % candidate (not found by CNN) to be admitted to the pool.
                            % Lower = the semantic stream contributes more candidates.
        dualStreamWeight    % [0..1] Dual-Stream fusion balance. 1.0 = CNN ranking only,
                            % 0.0 = semantic ranking only, 0.5 = equal (default).
    end

    methods

        % -------------------------------------------------------------------------
        % PUBLIC: canonical query-description generator used by BOTH the interactive
        % classifier (GUI) and the evaluation, so the semantic stream is IDENTICAL.
        function desc = generateQueryDescriptionForClassification(obj, imagePath, ...
                apiType, localApiUrl, cloudApiUrl, apiKey, visionModel, httpOptions)
            % Reuses the database description prompt (generateLLMDescription) so the
            % query and stored descriptions share the same vocabulary space, then
            % strips any leaked rock-type names before embedding.
            desc = obj.generateLLMDescription(imagePath, '', '', ...
                visionModel, apiType, localApiUrl, cloudApiUrl, apiKey, httpOptions);
            desc = obj.stripForbiddenRockTerms(desc);
        end

        function s = stripForbiddenRockTerms(~, s)
            % Remove any leaked rock-type / category names before embedding, so the
            % semantic match stays purely descriptive (no label leakage).
            forbidden = {'granite','basalt','limestone','sandstone','schist','marble', ...
                'quartzite','obsidian','pumice','shale','gneiss','diorite','rhyolite', ...
                'andesite','gabbro','slate','phyllite','igneous','sedimentary','metamorphic'};
            s = char(s);
            for ti = 1:numel(forbidden)
                s = regexprep(s, ['\<', regexptranslate('escape', forbidden{ti}), '\>'], ...
                    '[removed]', 'ignorecase');
            end
        end

        function obj = RockClassificationModule(modelName, embedFunction)
            if nargin < 1, modelName = 'resnet50'; end
            if nargin < 2, embedFunction = []; end
            obj.modelName     = modelName;
            obj.rockDatabase  = {};
            obj.isInitialized = false;
            obj.embedFunction = embedFunction;
            obj.searchIndices = containers.Map('KeyType','char','ValueType','any');
            obj.activeModels  = {};
            % Color-vs-CNN blend used by extractFeature() and the kd-tree caches:
            %   0.00 = pure CNN          0.30 = CNN-favoured (recommended)
            %   0.50 = balanced          0.75 = color-dominated (old default)
            % Tunable at runtime via setColorWeight(w) — no image re-extraction needed
            % because cnn_only and color_only are stored separately on every sample.
            obj.colorWeight   = 0.30;
            % Dual-Stream semantic-only admission threshold. Default 0.50 suits the
            % built-in offline embedding (genuine matches ~0.6-0.7); raise toward
            % 0.7+ for sharper embedding models. Tunable from the main GUI.
            obj.semanticOnlyMinSim = 0.70;
            % Dual-Stream fusion balance (CNN vs semantic). 0.5 = equal. Tunable.
            obj.dualStreamWeight = 0.50;
            obj.loadCNNModel();
        end

        function setEmbedFunction(obj, embedFunction)
            obj.embedFunction = embedFunction;
        end

        function loadCNNModel(obj)
            try
                switch lower(obj.modelName)

                    case 'resnet50'
                        obj.featureExtractor = resnet50;
                        layerNames = {obj.featureExtractor.Layers.Name};

                        % This is the standard transfer-learning feature point for ResNet50.
                        % It is spatially invariant and encodes high-level global appearance,
                        % which transfers to rock images far better than the mid-level
                        % res4f_relu (14×14×1024) used previously.
                        if any(strcmp(layerNames, 'avg_pool'))
                            obj.featureLayer = 'avg_pool';
                        else
                            % ONNX-imported ResNet50 may use different layer names.
                            % Fallback: find the layer immediately before the classifier FC.
                            fcIdx = find(strcmp(layerNames, 'fc1000'), 1);
                            if isempty(fcIdx)
                                fcIdx = find(strcmp(layerNames, 'predictions'), 1);
                            end
                            if isempty(fcIdx)
                                % Search for any FC classification layer
                                for k = 1:length(layerNames)
                                    if contains(lower(layerNames{k}), {'fc1000','predictions','classifier'})
                                        fcIdx = k; break;
                                    end
                                end
                            end
                            if ~isempty(fcIdx) && fcIdx > 1
                                obj.featureLayer = layerNames{fcIdx - 1};
                            else
                                obj.featureLayer = 'avg_pool';   % safe default
                            end
                        end

                    case 'resnet18'
                        obj.featureExtractor = resnet18;
                        layerNames = {obj.featureExtractor.Layers.Name};

                        % the mid-level res4b_relu / res4a_relu (14×14×512 spatial maps).
                        if any(strcmp(layerNames, 'pool5'))
                            obj.featureLayer = 'pool5';
                        elseif any(strcmp(layerNames, 'avg_pool'))
                            obj.featureLayer = 'avg_pool';
                        else
                            % Fallback: layer before the classifier
                            fcIdx = [];
                            for k = 1:length(layerNames)
                                if contains(lower(layerNames{k}), {'fc1000','predictions','classifier','fc'})
                                    fcIdx = k;
                                end
                            end
                            if ~isempty(fcIdx) && fcIdx > 1
                                obj.featureLayer = layerNames{fcIdx - 1};
                            else
                                obj.featureLayer = 'pool5';
                            end
                        end

                    case 'vgg16'
                        obj.featureExtractor = vgg16;
                        layerNames = {obj.featureExtractor.Layers.Name};

                        % This is far more discriminative than pool5 (7×7×512 spatial),
                        % which requires manual GAP and gives only 512-dim embeddings.
                        if any(strcmp(layerNames, 'relu7'))
                            obj.featureLayer = 'relu7';
                        elseif any(strcmp(layerNames, 'relu6'))
                            obj.featureLayer = 'relu6';
                        else
                            % Last resort: spatial pool5 with GAP (handled by extractFeature)
                            obj.featureLayer = 'pool5';
                        end

                    case 'vgg19'
                        obj.featureExtractor = vgg19;
                        layerNames = {obj.featureExtractor.Layers.Name};

                        if any(strcmp(layerNames, 'relu7'))
                            obj.featureLayer = 'relu7';
                        elseif any(strcmp(layerNames, 'relu6'))
                            obj.featureLayer = 'relu6';
                        else
                            obj.featureLayer = 'pool5';
                        end

                    case 'googlenet'
                        obj.featureExtractor = googlenet;
                        layerNames = {obj.featureExtractor.Layers.Name};

                        % pool5-drop_7x7_s1 is AFTER the global average pooling layer,
                        % so its output is already 1×1×1024 — no manual GAP needed.
                        % Prefer this over inception_5b-output (7×7×1024 spatial).
                        if any(strcmp(layerNames, 'pool5-drop_7x7_s1'))
                            obj.featureLayer = 'pool5-drop_7x7_s1';
                        elseif any(strcmp(layerNames, 'pool5_drop_7x7_s1'))
                            obj.featureLayer = 'pool5_drop_7x7_s1';
                        else
                            % If neither variant found, fall back to the global pooling itself
                            poolIdx = find(contains(layerNames, 'pool5'), 1);
                            if ~isempty(poolIdx)
                                obj.featureLayer = layerNames{poolIdx};
                            else
                                % Spatial fallback — extractFeature will apply GAP
                                obj.featureLayer = 'inception_5b-output';
                            end
                        end

                    otherwise
                        warning('Unsupported model "%s". Defaulting to resnet50.', obj.modelName);
                        obj.featureExtractor = resnet50;
                        obj.featureLayer     = 'avg_pool';
                end

                % Store expected embedding dimension (CNN dim + color hist dim if blending)
                % Base CNN dims: resnet50/resnet18=2048/512, vgg16/vgg19=4096, googlenet=1024
                cnnDims = containers.Map(...
                    {'resnet50','resnet18','vgg16','vgg19','googlenet'}, ...
                    {2048, 512, 4096, 4096, 1024});
                if isKey(cnnDims, lower(obj.modelName))
                    baseDim = cnnDims(lower(obj.modelName));
                else
                    baseDim = 2048;
                end
                colorHistDim = 32 * 6 * 4 * (1 + 4);  % global(768) + 4 spatial(3072) = 3840
                % If color blending is active, dim = baseDim + colorHistDim; else baseDim
                obj.expectedEmbedDim = baseDim + colorHistDim;  % change to baseDim if you removed blending

            catch ME
                error('Failed to load CNN model: %s\nMake sure Deep Learning Toolbox is installed.', ...
                    ME.message);
            end
        end

        function embedding = extractFeature(obj, imagePath)
            % Blended CNN+color embedding using obj.colorWeight. For STORAGE prefer
            % extractFeatureComponents() so the blend can be re-tuned without re-extracting.
            try
                [cnnVec, colorVec] = obj.extractFeatureComponents(imagePath);
                embedding = obj.composeBlended(cnnVec, colorVec, obj.colorWeight);
            catch ME
                error('Feature extraction failed for "%s": %s', imagePath, ME.message);
            end
        end

        function embedding = extractFeatureFromBase64(obj, base64Str)
            % Decode base64 → temp file → extractFeature pipeline
            % Allows re-extraction without needing the original image path on disk.
            tmpFile = [tempname '.jpg'];
            try
                rawBytes = matlab.net.base64decode(base64Str);
                fid = fopen(tmpFile, 'wb');
                fwrite(fid, rawBytes, 'uint8');
                fclose(fid);
                embedding = obj.extractFeature(tmpFile);
                delete(tmpFile);
            catch ME
                if exist(tmpFile, 'file'), delete(tmpFile); end
                error('extractFeatureFromBase64 failed: %s', ME.message);
            end
        end

        function addRockSample(obj, imagePath, label, notes)
            label = obj.normalizeText(label);
            notes = obj.normalizeText(notes);
            [cnnVec, colorVec] = obj.extractFeatureComponents(imagePath);
            embedding          = obj.composeBlended(cnnVec, colorVec, obj.colorWeight);

            try
                [base64Image, mimeType] = obj.preprocessForLLM(imagePath);
            catch ME
                error('Failed to preprocess image "%s" for storage: %s', imagePath, ME.message);
            end

            cnnOnly       = struct();
            cnnOnly.(lower(obj.modelName))       = cnnVec;
            cnnEmbeddings = struct();
            cnnEmbeddings.(lower(obj.modelName)) = embedding;

            obj.rockDatabase{end+1} = struct( ...
                'image_path',      imagePath, ...
                'image_base64',    base64Image, ...
                'image_mime',      mimeType, ...
                'embedding',       embedding, ...       % cache (blended)
                'cnn_features',    embedding, ...       % cache (blended; legacy alias)
                'cnn_only',        cnnOnly, ...         % raw CNN per model (no color)
                'color_only',      colorVec, ...        % raw color (model-independent)
                'cnn_embeddings',  cnnEmbeddings, ...   % cache (per-model blended)
                'text_embedding',  [], ...
                'llm_description', '', ...
                'label',           label, ...
                'notes',           notes, ...
                'source',          'manual', ...   % user-entered Rock Type + Geological Notes
                'timestamp',       datetime('now'));
        end


        function buildSearchIndex(obj)
            if isempty(obj.rockDatabase)
                error('Rock database is empty. Add samples first.');
            end

            procMask = cellfun(@(s) isfield(s,'embedding') && ~isempty(s.embedding), ...
                obj.rockDatabase);
            obj.processedIndices = find(procMask);

            nProc  = numel(obj.processedIndices);
            nTotal = numel(obj.rockDatabase);

            if nProc == 0
                error(['No samples have valid CNN embeddings.\n' ...
                    'Use "Build/Rebuild Search Index" to process images first.']);
            end
            if nProc < nTotal
                warning('RockClassificationModule:partialIndex', ...
                    '%d of %d samples lack embeddings and are excluded from the index.', ...
                    nTotal - nProc, nTotal);
            end

            embDim = numel(obj.rockDatabase{obj.processedIndices(1)}.embedding);
            embMat = zeros(nProc, embDim);
            for i = 1:nProc
                embMat(i,:) = obj.rockDatabase{obj.processedIndices(i)}.embedding;
            end
            obj.searchIndex = createns(embMat, 'NSMethod', 'exhaustive', 'Distance', 'euclidean');

            hasText = cellfun(@(idx) ~isempty(obj.rockDatabase{idx}.text_embedding), ...
                num2cell(obj.processedIndices));
            obj.textProcessedIndices = obj.processedIndices(hasText);

            nText = numel(obj.textProcessedIndices);
            if nText > 0
                txtDim = numel(obj.rockDatabase{obj.textProcessedIndices(1)}.text_embedding);
                txtMat = zeros(nText, txtDim);
                for i = 1:nText
                    emb = obj.rockDatabase{obj.textProcessedIndices(i)}.text_embedding;
                    n   = norm(emb);
                    if n > 1e-10
                        emb = emb / n;   % L2-normalise to match CNN embedding scale
                    end
                    txtMat(i,:) = emb;
                end
                obj.textSearchIndex = createns(txtMat, 'NSMethod', 'exhaustive', 'Distance', 'euclidean');

            else
                obj.textSearchIndex      = [];
                obj.textProcessedIndices = [];
            end


            obj.isInitialized = true;
        end

        function retrievedSamples = retrieveSimilar(obj, queryImagePath, K)
            if nargin < 3, K = 3; end
            if ~obj.isInitialized
                error('Search index not built. Call buildSearchIndex() first.');
            end

            % never receives a K larger than the index population.
            maxAvailable = numel(obj.processedIndices);
            if maxAvailable == 0
                error('Search index is empty — no CNN-processed samples available.');
            end
            if K > maxAvailable
                warning('RockClassificationModule:retrieveSimilar', ...
                    'K=%d requested but only %d indexed samples available. Clamping to %d.', ...
                    K, maxAvailable, maxAvailable);
                K = maxAvailable;
            end

            queryEmbedding      = obj.extractFeature(queryImagePath);
            [idxInIndex, dists] = knnsearch(obj.searchIndex, queryEmbedding, 'K', K);
            similarities        = max(0, 1 - dists.^2 / 2);

            retrievedSamples = cell(K, 1);
            for i = 1:K
                dbIdx = obj.processedIndices(idxInIndex(i));
                retrievedSamples{i} = struct( ...
                    'sample',     obj.rockDatabase{dbIdx}, ...
                    'similarity', similarities(i), ...
                    'distance',   dists(i), ...
                    'rank',       i);
            end
        end

        function retrievedSamples = retrieveSimilarByText(obj, queryText, K)
            if nargin < 3, K = 3; end
            if ~obj.isInitialized
                error('Search index not built. Call buildSearchIndex() first.');
            end
            if isempty(obj.textSearchIndex)
                error('Text search index not available. Build index with LLM descriptions first.');
            end
            if isempty(obj.embedFunction)
                error('No embedding function set. Call setEmbedFunction() first.');
            end

            try
                queryEmb = obj.embedFunction(queryText);
                n = norm(queryEmb);
                if n > 1e-10
                    queryEmb = queryEmb / n;
                end
            catch ME
                error('Failed to generate query embedding: %s', ME.message);
            end

            storedDim = size(obj.textSearchIndex.X, 2);
            if length(queryEmb) ~= storedDim
                error(['Text embedding dimension mismatch: query has %d dims but the ' ...
                    'database index has %d dims.\nThe embedding model was likely changed ' ...
                    'after building the index. Rebuild the search index with the ' ...
                    'current embedding model.'], length(queryEmb), storedDim);
            end

            maxAvailable = numel(obj.textProcessedIndices);
            if maxAvailable == 0
                error('Text search index is empty — no text-processed samples available.');
            end
            if K > maxAvailable
                warning('RockClassificationModule:retrieveSimilarByText', ...
                    'K=%d requested but only %d text-indexed samples available. Clamping to %d.', ...
                    K, maxAvailable, maxAvailable);
                K = maxAvailable;
            end

            [idxInIndex, dists] = knnsearch(obj.textSearchIndex, queryEmb, 'K', K);
            similarities        = max(0, 1 - dists.^2 / 2);

            retrievedSamples = cell(K, 1);
            for i = 1:K
                dbIdx = obj.textProcessedIndices(idxInIndex(i));
                retrievedSamples{i} = struct( ...
                    'sample',     obj.rockDatabase{dbIdx}, ...
                    'similarity', similarities(i), ...
                    'distance',   dists(i), ...
                    'rank',       i);
            end
        end

        function rebuildTextEmbeddings(obj, progressFcn)
            % progressFcn (optional): a handle called as progressFcn(frac, msg)
            % with frac in [0,1] so a caller can drive a progress bar. The per-
            % sample embedding loop spans [0, 0.9]; the kd-tree rebuild spans the
            % remainder.
            if nargin < 2, progressFcn = []; end
            haveProg = ~isempty(progressFcn) && isa(progressFcn, 'function_handle');

            if isempty(obj.embedFunction)
                error('No embedding function set. Call setEmbedFunction() first.');
            end
            if isempty(obj.rockDatabase)
                warning('Database is empty - nothing to rebuild.');
                return;
            end

            n           = length(obj.rockDatabase);
            reportEvery = max(1, floor(n / 100));   % ~100 smooth updates

            % STRICT RULE: Embed ONLY the purely-visual LLM description.
            % 'notes' are intentionally excluded — they may contain rock type names
            % (e.g. "Granite sample from X") which would bias semantic retrieval
            % against unknown query images whose descriptions contain no rock names.
            for i = 1:n
                if haveProg && (mod(i, reportEvery) == 0 || i == n)
                    try
                        progressFcn(0.9 * (i / n), ...
                            sprintf('Embedding descriptions…  %d / %d', i, n));
                    catch
                    end
                end
                hasDesc = isfield(obj.rockDatabase{i},'llm_description') && ...
                    ~isempty(strtrim(obj.rockDatabase{i}.llm_description));
                if hasDesc
                    try
                        emb = obj.embedFunction(strtrim(obj.rockDatabase{i}.llm_description));
                        nn  = norm(emb);
                        if nn > 1e-10, emb = emb / nn; end
                        obj.rockDatabase{i}.text_embedding = emb;
                    catch ME
                        warning('Failed to embed description for sample %d (%s): %s', ...
                            i, obj.rockDatabase{i}.label, ME.message);
                        obj.rockDatabase{i}.text_embedding = [];
                    end
                else
                    % No purely-visual description exists — clear any stale embedding
                    % built from notes. Re-run Build Index with LLM descriptions enabled.
                    obj.rockDatabase{i}.text_embedding = [];
                end
            end

            if obj.isInitialized
                if haveProg
                    try, progressFcn(0.95, 'Rebuilding search index…'); catch, end
                end
                obj.buildSearchIndex();
            end
            if haveProg
                try, progressFcn(1.0, 'Done.'); catch, end
            end
        end

        function results = retrieveDualStream(obj, queryImagePath, K, queryDescription)
            if nargin < 3 || isempty(K),                K                = 5;  end
            if nargin < 4 || isempty(queryDescription), queryDescription = '';  end

            if ~obj.isInitialized
                error('Search index not built. Call buildSearchIndex() first.');
            end

            % ── Stream 1: CNN retrieves a WIDER pool (2×K) ────────────────────────
            % This ensures the semantic stream has enough candidates to meaningfully
            % decide among — correct samples ranked just outside K are now visible.
            maxAvailable = numel(obj.processedIndices);
            cnnK         = min(K * 2, maxAvailable);

            visualResults = obj.retrieveSimilar(queryImagePath, cnnK);

            results = struct();
            results.visual_results    = visualResults;
            results.semantic_results  = {};
            results.query_description = queryDescription;
            % Default: visual only, trimmed back to final K (not the wider cnnK)
            results.fused_results     = visualResults(1 : min(K, length(visualResults)));

            % ── Stream 2: Semantic retrieval ──────────────────────────────────────
            if isempty(queryDescription)
                warning('RockClassificationModule:retrieveDualStream', ...
                    'queryDescription is empty — semantic stream skipped. ', ...
                    'Generate a description first and pass it as the 4th argument.');
                return;
            end

            % Description quality gate:
            % A very short description produces a noisy embedding and unreliable
            % semantic ranking. Skip the semantic stream rather than use bad signal.
            descWords = numel(strsplit(strtrim(queryDescription)));
            if descWords < 20
                warning('RockClassificationModule:retrieveDualStream', ...
                    'Query description too short (%d words, minimum 20) — semantic stream skipped.', ...
                    descWords);
                return;
            end

            if isempty(obj.textSearchIndex)
                warning('RockClassificationModule:retrieveDualStream', ...
                    'Text search index not built — semantic stream skipped.');
                return;
            end
            if isempty(obj.embedFunction)
                warning('RockClassificationModule:retrieveDualStream', ...
                    'No embed function set — semantic stream skipped.');
                return;
            end

            try
                % Semantic stream searches for final K (not the wider cnnK).
                % mergeRetrievalResults will intersect this with the CNN pool.
                semanticResults = obj.retrieveSimilarByText(queryDescription, K);
            catch ME
                warning('RockClassificationModule:retrieveDualStream', ...
                    'Semantic retrieval failed: %s', ME.message);
                return;
            end

            results.semantic_results = semanticResults;
            % Fuse: CNN wide pool re-ranked by semantic, output trimmed to final K
            results.fused_results    = obj.mergeRetrievalResults(visualResults, semanticResults, K);
        end



        function semanticResults = completeSemanticStream(obj, queryDescription, K)
            if isempty(obj.textSearchIndex)
                error('Text search index not available.');
            end
            if isempty(obj.embedFunction)
                error('No embedding function set.');
            end

            try
                queryEmb = obj.embedFunction(queryDescription);
                n = norm(queryEmb);
                if n > 1e-10
                    queryEmb = queryEmb / n;
                end

                storedDim = size(obj.textSearchIndex.X, 2);
                if length(queryEmb) ~= storedDim
                    error(['Text embedding dimension mismatch: query has %d dims but the ' ...
                        'database index has %d dims.\nThe embedding model was likely changed ' ...
                        'after building the index. Rebuild the search index with the ' ...
                        'current embedding model.'], length(queryEmb), storedDim);
                end

                % knnsearch never receives a K larger than the index population.
                maxAvailable = numel(obj.textProcessedIndices);
                if maxAvailable == 0
                    error('Text search index is empty — no text-processed samples available.');
                end
                if K > maxAvailable
                    warning('RockClassificationModule:completeSemanticStream', ...
                        'K=%d requested but only %d text-indexed samples available. Clamping to %d.', ...
                        K, maxAvailable, maxAvailable);
                    K = maxAvailable;
                end

                [idxInIndex, distances] = knnsearch(obj.textSearchIndex, queryEmb, 'K', K);
                similarities            = max(0, 1 - distances.^2 / 2);

                semanticResults = cell(K, 1);
                for i = 1:K
                    dbIdx = obj.textProcessedIndices(idxInIndex(i));
                    semanticResults{i} = struct( ...
                        'sample',     obj.rockDatabase{dbIdx}, ...
                        'similarity', similarities(i), ...
                        'distance',   distances(i), ...
                        'rank',       i);
                end
            catch ME
                error('Semantic stream failed: %s', ME.message);
            end
        end

        function prompt = buildDualStreamPrompt(obj, queryImagePath, visualResults, ...
                semanticResults, queryDescription, docContext, numRefImages)
            if nargin < 6, docContext   = ''; end
            if nargin < 7, numRefImages = 0;  end

            nRef = min(numRefImages, length(visualResults));
            NL   = char(10);

            % ── Section 1: Image manifest ─────────────────────────────────────────
            if nRef > 0
                prompt = ['=== DUAL-STREAM ROCK CLASSIFICATION ===' NL NL ...
                    sprintf('You are provided with %d images in this message:', nRef + 1) NL ...
                    '  Image 1  :  *** UNKNOWN QUERY ROCK ***  — this is the specimen you must classify' NL];
                for i = 1:nRef
                    s = visualResults{i}.sample;
                    prompt = [prompt ...
                        sprintf('  Image %-2d :  REFERENCE #%d — confirmed rock type: "%s"   (CNN sim=%.3f)', ...
                        i+1, i, s.label, visualResults{i}.similarity) NL];
                end
                prompt = [prompt NL ...
                    'Image 1 is unknown — classify it.' NL ...
                    'Images 2+ are confirmed database specimens provided for visual comparison.' NL NL];
            else
                prompt = ['=== DUAL-STREAM ROCK CLASSIFICATION ===' NL NL ...
                    'You are provided with 1 image: the *** UNKNOWN QUERY ROCK *** to classify.' NL NL];
            end

            % ── Section 2: Knowledge base context ────────────────────────────────
            if ~isempty(docContext)
                prompt = [prompt docContext NL];
            end

            % ── Section 3: AI visual analysis of the query image ─────────────────
            if ~isempty(queryDescription)
                prompt = [prompt ...
                    '--- AI VISUAL ANALYSIS OF THE QUERY ROCK (Image 1) ---' NL ...
                    '(Purely visual — no rock type names used, to avoid classification bias)' NL ...
                    queryDescription NL ...
                    '--- END VISUAL ANALYSIS ---' NL NL];
            end

            % ── Section 4: Stream 1 — CNN visual retrieval ────────────────────────
            prompt = [prompt ...
                '--- STREAM 1: CNN VISUAL FEATURE MATCHING ---' NL ...
                'Specimens with the most visually similar CNN feature vectors to the query:' NL NL];
            nShowV = min(3, length(visualResults));
            for i = 1:nShowV
                s   = visualResults{i}.sample;
                sim = visualResults{i}.similarity;
                prompt = [prompt ...
                    sprintf('  [V%d]  %-25s  CNN-similarity: %.4f', i, s.label, sim) NL];
                if isfield(s, 'llm_description') && ~isempty(s.llm_description)
                    prompt = [prompt '    Description: ' s.llm_description NL];
                elseif ~isempty(s.notes)
                    prompt = [prompt '    Notes: ' s.notes NL];
                end
                if nRef >= i
                    prompt = [prompt sprintf('    (Shown as Image %d above)', i + 1) NL];
                end
                prompt = [prompt NL];
            end

            % ── Section 5: Stream 2 — Semantic text embedding retrieval ──────────
            prompt = [prompt ...
                '--- STREAM 2: SEMANTIC TEXT EMBEDDING MATCHING ---' NL ...
                'Specimens whose stored visual descriptions have the highest text-embedding similarity' NL ...
                'to the AI analysis of the query rock (Section 3 above):' NL NL];
            nShowS = min(3, length(semanticResults));
            for i = 1:nShowS
                s   = semanticResults{i}.sample;
                sim = semanticResults{i}.similarity;
                prompt = [prompt ...
                    sprintf('  [S%d]  %-25s  Semantic-similarity: %.4f', i, s.label, sim) NL];
                if isfield(s, 'llm_description') && ~isempty(s.llm_description)
                    prompt = [prompt '    Description: ' s.llm_description NL];
                elseif ~isempty(s.notes)
                    prompt = [prompt '    Notes: ' s.notes NL];
                end
                prompt = [prompt NL];
            end

            % ── Section 6: Stream agreement summary ──────────────────────────────
            visualTop   = strtrim(visualResults{1}.sample.label);
            semanticTop = strtrim(semanticResults{1}.sample.label);
            if strcmpi(visualTop, semanticTop)
                prompt = [prompt ...
                    sprintf('*** BOTH STREAMS AGREE: top match from BOTH streams = "%s" ***', visualTop) NL NL];
            else
                prompt = [prompt ...
                    '*** STREAMS DISAGREE — weigh the evidence carefully: ***' NL ...
                    sprintf('  Stream 1 (Visual CNN)  top: "%s"   (sim=%.3f)', ...
                    visualTop,   visualResults{1}.similarity)  NL ...
                    sprintf('  Stream 2 (Semantic)    top: "%s"   (sim=%.3f)', ...
                    semanticTop, semanticResults{1}.similarity) NL NL];
            end

            % ── Section 7: Task instructions ─────────────────────────────────────
            if nRef > 0
                prompt = [prompt ...
                    sprintf('TASK: Examine Image 1 (unknown query rock) and compare it VISUALLY') NL ...
                    sprintf('against Images 2 through %d (reference specimens).', nRef + 1) NL ...
                    'Integrate ALL available evidence streams listed above.' NL NL ...
                    'Evidence sources to consider:' NL];
            else
                prompt = [prompt ...
                    'TASK: Examine the query image and integrate ALL available evidence streams:' NL NL ...
                    'Evidence sources:' NL];
            end
            prompt = [prompt ...
                '  (A) Stream 1 — CNN visual feature matches (appearance-based retrieval)' NL ...
                '  (B) Stream 2 — Semantic description matches (geological-characteristic retrieval)' NL];
            if ~isempty(queryDescription)
                prompt = [prompt '  (C) AI visual analysis of the query (Section 3 above)' NL];
            end
            if ~isempty(docContext)
                prompt = [prompt '  (D) Knowledge base documents (Section 2 above)' NL];
            end
            prompt = [prompt NL ...
                'Ask yourself: do the streams agree? If not, which has stronger evidence?' NL ...
                'Are there specimens appearing in BOTH streams? (High-confidence indicators.)' NL NL];

            % ── Section 8: Required output format ────────────────────────────────
            prompt = [prompt ...
                '--- REQUIRED RESPONSE FORMAT (follow exactly) ---' NL ...
                '**ROCK TYPE:** [Your primary rock type classification]' NL ...
                '**PROBABILITY:** [Confidence percentage, e.g. "87%" — how certain you are this is correct]' NL ...
                '**STREAM AGREEMENT:** [Both Agree / Visual Stronger / Semantic Stronger / Conflicting]' NL ...
                '**CONFIDENCE:** [High (>80%) / Medium (50-80%) / Low (<50%)]' NL ...
                '**REASONING:** [Synthesis: compare query against both retrieval streams and justify]' NL ...
                '**KEY FEATURES:** [Comma-separated decisive visual features observed in Image 1]' NL ...
                '**ALTERNATIVES:** [Other plausible rock types with probabilities, if applicable]' NL];
            if ~isempty(docContext)
                prompt = [prompt '**KNOWLEDGE BASE:** [Relevant insights from uploaded documents]' NL];
            end
            prompt = [prompt '--- END FORMAT ---' NL];
        end

        function prompt = buildRockClassificationPrompt(obj, queryImagePath, ...
                retrievedSamples, isAmbiguous, docContext, numRefImages)
            if nargin < 4, isAmbiguous  = false; end
            if nargin < 5, docContext   = '';    end
            if nargin < 6, numRefImages = 0;     end

            nRef = min(numRefImages, length(retrievedSamples));
            NL   = char(10);

            % ── Section 1: Image manifest ─────────────────────────────────────────
            if nRef > 0
                prompt = ['=== ROCK CLASSIFICATION TASK (Visual Retrieval) ===' NL NL ...
                    sprintf('You are provided with %d images in this message:', nRef + 1) NL ...
                    '  Image 1  :  *** UNKNOWN QUERY ROCK ***  — this is the specimen you must classify' NL];
                for i = 1:nRef
                    s = retrievedSamples{i}.sample;
                    prompt = [prompt ...
                        sprintf('  Image %-2d :  REFERENCE #%d — confirmed rock type: "%s"   (CNN sim=%.3f)', ...
                        i+1, i, s.label, retrievedSamples{i}.similarity) NL];
                end
                prompt = [prompt NL ...
                    'Image 1 is unknown — classify it.' NL ...
                    'Images 2+ are confirmed database specimens provided for visual comparison.' NL NL];
            else
                prompt = ['=== ROCK CLASSIFICATION TASK (Visual Retrieval) ===' NL NL ...
                    'You are provided with 1 image: the *** UNKNOWN QUERY ROCK *** to classify.' NL NL];
            end

            % ── Section 2: Knowledge base context ────────────────────────────────
            if ~isempty(docContext)
                prompt = [prompt docContext NL];
            end

            % ── Section 3: Database matches metadata ─────────────────────────────
            prompt = [prompt '--- TOP DATABASE MATCHES (CNN visual similarity search) ---' NL NL];
            for i = 1:length(retrievedSamples)
                s   = retrievedSamples{i}.sample;
                sim = retrievedSamples{i}.similarity;
                prompt = [prompt ...
                    sprintf('  Match #%d:  %-25s  CNN-similarity: %.4f', i, s.label, sim) NL];
                if isfield(s, 'llm_description') && ~isempty(s.llm_description)
                    prompt = [prompt '    Visual Description: ' s.llm_description NL];
                end
                if ~isempty(s.notes)
                    prompt = [prompt '    Field Notes: ' s.notes NL];
                end
                if nRef >= i
                    prompt = [prompt sprintf('    (Shown to you as Image %d above)', i + 1) NL];
                end
                prompt = [prompt NL];
            end
            prompt = [prompt '--- END DATABASE MATCHES ---' NL NL];

            % ── Section 4: Task instructions ─────────────────────────────────────
            if nRef > 0
                prompt = [prompt ...
                    sprintf('TASK: Examine Image 1 (unknown query) and compare it VISUALLY against') NL ...
                    sprintf('Images 2 through %d (the reference specimens with known types).', nRef + 1) NL ...
                    'Also use the database metadata and descriptions above to inform your decision.' NL NL];
            else
                prompt = [prompt ...
                    'TASK: Examine the unknown query rock image.' NL ...
                    'Compare it against the database metadata and descriptions above.' NL NL];
            end

            prompt = [prompt ...
                'Analyze these geological features in the QUERY image (Image 1):' NL ...
                '  1. TEXTURE  — grain size, crystallinity, surface character (granular/glassy/foliated/etc.)' NL ...
                '  2. COLOR    — dominant hues, patterns, mineral colour contrast, banding' NL ...
                '  3. MINERALS — identifiable minerals: shape, lustre, cleavage, approximate abundance' NL ...
                '  4. STRUCTURE — layering, foliation, fractures, veins, vugs, fossils' NL ...
                '  5. ORIGIN   — indicators of igneous / sedimentary / metamorphic formation' NL NL];

            if isAmbiguous
                prompt = [prompt ...
                    '*** AMBIGUITY ALERT ***' NL ...
                    'The top database matches have very similar similarity scores.' NL ...
                    'The query rock may share features with multiple rock types.' NL ...
                    'You MUST list all plausible candidates with individual probability estimates,' NL ...
                    'explain which features support each, and recommend tests to resolve uncertainty.' NL NL];
            end

            % ── Section 5: Required output format ────────────────────────────────
            prompt = [prompt ...
                '--- REQUIRED RESPONSE FORMAT (follow exactly) ---' NL ...
                '**ROCK TYPE:** [Your primary rock type classification]' NL ...
                '**PROBABILITY:** [Confidence percentage, e.g. "87%" — how certain you are this is correct]' NL ...
                '**CONFIDENCE:** [High (>80%) / Medium (50-80%) / Low (<50%)]' NL ...
                '**REASONING:** [Step-by-step: describe query features then compare against each database match]' NL ...
                '**KEY FEATURES:** [Comma-separated list of decisive visual features observed in Image 1]' NL];
            if isAmbiguous
                prompt = [prompt ...
                    '**ALTERNATIVES:** [Other plausible rock types with probabilities, e.g. "Granodiorite 20%, Diorite 8%"]' NL ...
                    '**DISAMBIGUATION TESTS:** [Specific recommended field/lab tests, e.g. acid test, hardness, thin section]' NL];
            end
            if ~isempty(docContext)
                prompt = [prompt ...
                    '**KNOWLEDGE BASE:** [Relevant insights from the uploaded documents]' NL];
            end
            prompt = [prompt '--- END FORMAT ---' NL];
        end

        function saveDatabase(obj, filepath)
            rockDB    = obj.rockDatabase;
            modelInfo = struct('name', obj.modelName, 'layer', obj.featureLayer);
            save(filepath, 'rockDB', 'modelInfo', '-v7.3');
        end

        function loadDatabase(obj, filepath, progressFcn)
            % progressFcn (optional) — handle called as progressFcn(frac, msg)
            % with frac in [0,1] so a caller can drive a progress bar. The file
            % read is a single blocking step (the caller shows "Reading…" before
            % calling); progress here covers index building afterwards.
            if nargin < 3, progressFcn = []; end
            haveProg = ~isempty(progressFcn) && isa(progressFcn, 'function_handle');

            data = load(filepath);
            obj.rockDatabase = data.rockDB;
            if isfield(data, 'modelInfo') && ~strcmp(data.modelInfo.name, obj.modelName)
                warning(['Database was created with model "%s" but current model is "%s". ' ...
                    'Embeddings may be incompatible.'], data.modelInfo.name, obj.modelName);
            end

            % Reset runtime-only fields
            obj.searchIndices = containers.Map('KeyType','char','ValueType','any');
            obj.activeModels  = {};

            if haveProg, try, progressFcn(0.40, 'Building search index …'); catch, end; end
            obj.buildSearchIndex();   % seed kd-tree

            % ── Auto-rebuild Multi-CNN kd-trees from cnn_embeddings ──────────────
            % searchIndices / activeModels are runtime caches, not persisted on disk.
            % Without this rebuild, a saved Multi-CNN database loads as if Multi-CNN
            % had never been built.
            if isempty(obj.rockDatabase), return; end

            if haveProg, try, progressFcn(0.52, 'Scanning samples …'); catch, end; end
            nTotal      = length(obj.rockDatabase);
            modelCounts = containers.Map('KeyType','char','ValueType','double');
            for i = 1:nTotal
                s = obj.rockDatabase{i};
                if isfield(s,'cnn_embeddings') && isstruct(s.cnn_embeddings)
                    fn = fieldnames(s.cnn_embeddings);
                    for k = 1:length(fn)
                        if ~isempty(s.cnn_embeddings.(fn{k}))
                            if isKey(modelCounts, fn{k})
                                modelCounts(fn{k}) = modelCounts(fn{k}) + 1;
                            else
                                modelCounts(fn{k}) = 1;
                            end
                        end
                    end
                end
            end

            fullyCovered = {};
            keys_ = modelCounts.keys();
            for k = 1:length(keys_)
                if modelCounts(keys_{k}) == nTotal
                    fullyCovered{end+1} = keys_{k}; %#ok<AGROW>
                end
            end

            if length(fullyCovered) >= 2
                try
                    if haveProg
                        idxProg = @(f, m) progressFcn(0.60 + 0.39 * max(0, min(1, f)), m);
                    else
                        idxProg = [];
                    end
                    obj.buildMultiCNNIndex(fullyCovered, idxProg);
                    fprintf(['[loadDatabase] Multi-CNN data detected — rebuilt per-model ' ...
                        'kd-trees for: %s\n'], strjoin(fullyCovered, ', '));
                catch ME
                    warning('RockClassificationModule:loadDatabase', ...
                        'Could not auto-rebuild Multi-CNN indices: %s', ME.message);
                end
            elseif length(fullyCovered) == 1
                fprintf('[loadDatabase] Single-CNN database detected (model: %s).\n', ...
                    fullyCovered{1});
            end

            if haveProg, try, progressFcn(1.0, 'Finalizing …'); catch, end; end
        end

        function stats = getDatabaseStats(obj)
            stats.totalSamples  = length(obj.rockDatabase);
            stats.isInitialized = obj.isInitialized;
            stats.modelName     = obj.modelName;

            if ~isempty(obj.rockDatabase)
                labels            = cellfun(@(x) x.label, obj.rockDatabase, 'UniformOutput', false);
                labelsLower       = lower(labels);
                uniqueLabelsLower = unique(labelsLower);

                uniqueLabels = cell(size(uniqueLabelsLower));
                for i = 1:length(uniqueLabelsLower)
                    idx = find(strcmp(labelsLower, uniqueLabelsLower{i}), 1, 'first');
                    uniqueLabels{i} = labels{idx};
                end

                stats.rockTypes     = uniqueLabels;
                stats.countsPerType = containers.Map();
                for i = 1:length(uniqueLabels)
                    stats.countsPerType(uniqueLabels{i}) = ...
                        sum(strcmp(labelsLower, uniqueLabelsLower{i}));
                end

                stats.embeddingDim = 0;
                for ei = 1:numel(obj.rockDatabase)
                    e = obj.rockDatabase{ei}.embedding;
                    if ~isempty(e), stats.embeddingDim = numel(e); break; end
                end
                numWithText              = sum(cellfun(@(x) ~isempty(x.text_embedding), obj.rockDatabase));
                stats.hasTextEmbeddings  = (numWithText > 0);
                stats.textEmbeddingCount = numWithText;
            else
                stats.rockTypes          = {};
                stats.countsPerType      = containers.Map();
                stats.embeddingDim       = 0;
                stats.hasTextEmbeddings  = false;
                stats.textEmbeddingCount = 0;
            end
        end

        function base64Image = getImageBase64(obj, sampleIndex)
            if sampleIndex < 1 || sampleIndex > length(obj.rockDatabase)
                error('Invalid sample index: %d', sampleIndex);
            end

            sample = obj.rockDatabase{sampleIndex};

            if isfield(sample, 'image_base64') && ~isempty(sample.image_base64)
                base64Image = sample.image_base64;
                return;
            end

            if isfield(sample, 'image_path') && exist(sample.image_path, 'file')
                try
                    % Re-encode through the robust pipeline so the stored base64
                    % is ALWAYS a standard JPEG the LLM can decode — never the
                    % raw bytes of an exotic format (WebP, AVIF, ...).
                    [base64Image, mimeType] = obj.preprocessForLLM(sample.image_path);
                    obj.rockDatabase{sampleIndex}.image_base64 = base64Image;
                    obj.rockDatabase{sampleIndex}.image_mime   = mimeType;
                catch ME
                    error('Failed to encode image from path "%s": %s', ...
                        sample.image_path, ME.message);
                end
            else
                error('No image data available for sample %d', sampleIndex);
            end
        end

        function mimeType = getImageMimeTypeHelper(obj, ext)
            switch lower(ext)
                case {'.jpg', '.jpeg'}, mimeType = 'image/jpeg';
                case '.png',            mimeType = 'image/png';
                case '.bmp',            mimeType = 'image/bmp';
                otherwise,              mimeType = 'image/jpeg';
            end
        end

        function result = ternaryHelper(obj, condition, trueValue, falseValue)
            if condition
                result = trueValue;
            else
                result = falseValue;
            end
        end

        function addRockSampleMetadata(obj, imagePath, label, notes)
            if nargin < 4, notes = ''; end
            label = obj.normalizeText(label);
            notes = obj.normalizeText(notes);

            if ~isfile(imagePath)
                error('Image file not found: %s', imagePath);
            end

            newSample = struct( ...
                'label',           label, ...
                'notes',           notes, ...
                'image_path',      imagePath, ...
                'timestamp',       datetime('now'), ...
                'embedding',       [], ...
                'cnn_features',    [], ...
                'cnn_embeddings',  struct(), ...
                'image_base64',    '', ...
                'image_mime',      '', ...
                'llm_description', '', ...
                'text_embedding',  [], ...
                'source',          'batch');   % rock type from folder, description from LLM

            obj.rockDatabase{end+1} = newSample;
        end

        function processRockSample(obj, sampleIndex, generateLLM, visionModel, ...
                apiType, localApiUrl, cloudApiUrl, apiKey, httpOptions, forceFlags)

            if nargin < 10 || isempty(forceFlags)
                forceFlags = struct('cnn', true, 'color', true, ...
                    'llm', true, 'text', true);
            end

            sample    = obj.rockDatabase{sampleIndex};
            imagePath = sample.image_path;

            if ~isfile(imagePath)
                error('Image file not found: %s', imagePath);
            end

            % ── 1. Preprocessed JPEG for LLM storage ────────────────────────
            [sample.image_base64, sample.image_mime] = obj.preprocessForLLM(imagePath);

            % ── 2. CNN visual features (+ separated components for multi-CNN) ──
            seedKey    = lower(obj.modelName);
            hasSeedFt  = isfield(sample, 'cnn_embeddings') && isstruct(sample.cnn_embeddings) ...
                && isfield(sample.cnn_embeddings, seedKey) ...
                && ~isempty(sample.cnn_embeddings.(seedKey));
            hasCNNOnly = isfield(sample, 'cnn_only')   && isstruct(sample.cnn_only) ...
                && isfield(sample.cnn_only, seedKey)   && ~isempty(sample.cnn_only.(seedKey));
            hasColor   = isfield(sample, 'color_only') && ~isempty(sample.color_only);

            % Re-extract whenever forced OR any required component is missing.
            % Without separated components, the multi-CNN build cannot reuse color and
            % will crash trying to read sample.color_only.
            needExtract = forceFlags.cnn || forceFlags.color || ...
                ~hasSeedFt || ~hasCNNOnly || ~hasColor;

            if needExtract
                % Decode base64 to a temp file if the original image path is gone
                if isfile(imagePath)
                    srcPath = imagePath;
                    cleanupTmp = false;
                elseif isfield(sample, 'image_base64') && ~isempty(sample.image_base64)
                    srcPath = [tempname '.jpg'];
                    rawB = matlab.net.base64decode(sample.image_base64);
                    fid = fopen(srcPath, 'wb');
                    fwrite(fid, rawB, 'uint8');
                    fclose(fid);
                    cleanupTmp = true;
                else
                    error('No image available for sample "%s": path missing and no base64 stored.', ...
                        sample.label);
                end

                try
                    [cnnVec, colorVec] = obj.extractFeatureComponents(srcPath);
                catch ME
                    if cleanupTmp && exist(srcPath, 'file'), delete(srcPath); end
                    rethrow(ME);
                end
                if cleanupTmp && exist(srcPath, 'file'), delete(srcPath); end

                % Store separated components: CNN is model-specific, color is shared
                if ~isfield(sample, 'cnn_only') || ~isstruct(sample.cnn_only)
                    sample.cnn_only = struct();
                end
                sample.cnn_only.(seedKey) = cnnVec;
                sample.color_only         = colorVec;

                % Compose and store the blended cache fields
                feat = obj.composeBlended(cnnVec, colorVec, obj.colorWeight);
                sample.embedding    = feat;
                sample.cnn_features = feat;
                if ~isfield(sample, 'cnn_embeddings') || ~isstruct(sample.cnn_embeddings)
                    sample.cnn_embeddings = struct();
                end
                sample.cnn_embeddings.(seedKey) = feat;
            end

            % ── 3. Sample description ────────────────────────────────────────
            % MANUAL samples: the user's Geological Notes ARE the description.
            %   The vision LLM is never called — the notes are used verbatim
            %   (this is the text that gets embedded for semantic retrieval).
            % BATCH / legacy samples: generate a PURELY VISUAL LLM description.
            %   label/notes are passed for compatibility but generateLLMDescription
            %   intentionally ignores them to keep the description rock-type-free.
            if obj.isManualSample(sample)
                sample.llm_description = strtrim(char(sample.notes));
            else
                alreadyHasDesc = isfield(sample,'llm_description') && ...
                    ~isempty(sample.llm_description);
                if generateLLM && ~isempty(visionModel) && ~alreadyHasDesc
                    try
                        sample.llm_description = obj.generateLLMDescription( ...
                            imagePath, sample.label, sample.notes, ...
                            visionModel, apiType, ...
                            localApiUrl, cloudApiUrl, apiKey, httpOptions);
                    catch ME
                        warning('LLM description failed for sample %d (%s): %s', ...
                            sampleIndex, sample.label, ME.message);
                        sample.llm_description = '';
                    end
                end
            end

            % ── 4. Text embedding: llm_description ONLY ──────────────────────
            % STRICT RULE: Only the purely-visual LLM description (no rock names)
            % is embedded for semantic retrieval.  'notes' are deliberately excluded
            % because they may contain rock type names that would make retrieval
            % unfair when compared against unknown query descriptions.
            if ~isempty(obj.embedFunction)
                if isfield(sample,'llm_description') && ~isempty(strtrim(sample.llm_description))
                    try
                        emb = obj.embedFunction(strtrim(sample.llm_description));
                        n   = norm(emb);
                        if n > 1e-10, emb = emb / n; end
                        sample.text_embedding = emb;
                    catch ME

                        warning('Text embedding failed for sample %d (%s): %s', ...
                            sampleIndex, sample.label, ME.message);
                        sample.text_embedding = [];
                    end
                else
                    % No purely-visual description available yet — skip text embedding.
                    % Run Build/Rebuild Search Index with LLM descriptions enabled to populate.
                    sample.text_embedding = [];
                end
            end

            obj.rockDatabase{sampleIndex} = sample;
        end

        function description = generateLLMDescription(obj, imagePath, label, notes, ...
                visionModel, apiType, localApiUrl, cloudApiUrl, apiKey, httpOptions)

            notesContext = '';
            if nargin >= 4 && ~isempty(strtrim(char(notes)))
                notesContext = sprintf( ...
                    'FIELD CONTEXT (use only to guide what to look for): %s\n\n', ...
                    strtrim(char(notes)));
            end

            prompt = [notesContext ...
                'You are an expert geologist. Carefully examine this hand-sample rock photograph.\n\n' ...
                'YOUR RESPONSE MUST START WITH THIS EXACT LINE (no other text before it):\n' ...
                'COLOR: ___ | TEXTURE: ___ | GRAIN: ___ | PATTERN: ___\n\n' ...
                'Fill in each blank with ONE value from the lists below:\n' ...
                'COLOR:   white / cream / beige / light-grey / medium-grey / dark-grey / ' ...
                'black / pink / red / brown / dark-brown / green / dark-green / mixed\n' ...
                'TEXTURE: granular-fine / granular-coarse / glassy / vesicular / foliated / ' ...
                'massive / porphyritic / banded / layered / crystalline\n' ...
                '         (note: write granular-fine OR granular-coarse — never just "granular")\n' ...
                '         (note: if you see a fine matrix with larger crystals embedded, choose porphyritic)\n' ...
                'GRAIN:   very-fine / fine / medium / coarse / very-coarse / mixed\n' ...
                '         (note: choose mixed if grain size varies significantly across the surface)\n' ...
                'PATTERN: uniform / speckled / banded / mottled / veined / layered / random\n\n' ...
                'Example of a correct first line:\n' ...
                'COLOR: light-grey | TEXTURE: granular-coarse | GRAIN: coarse | PATTERN: speckled\n\n' ...
                '---\n' ...
                'After the header line, write FOUR paragraphs using exactly these labels.\n\n' ...
                'MINERALS:\n' ...
                'List each mineral on a separate line in this exact format:\n' ...
                'MineralName | colour | lustre | approximately X% of surface\n' ...
                'Example lines:\n' ...
                'Quartz | clear-white | glassy | approximately 40% of surface\n' ...
                'Feldspar | pink | vitreous | approximately 30% of surface\n' ...
                'Possibly biotite — black platy crystals with pearly sheen | approximately 15% of surface\n' ...
                'Rules for this paragraph:\n' ...
                '- List ONLY minerals for which you can see direct visual evidence in this image.\n' ...
                '- If a mineral is uncertain write: "Possibly [name] — [specific visual feature you see]"\n' ...
                '- CHOOSE EXACTLY ONE OF THE FOLLOWING — NEVER BOTH:\n' ...
                '   OPTION A: Write a list of one or more minerals as shown above.\n' ...
                '   OPTION B: Write ONLY this single sentence and nothing else: ' ...
                '"No individual minerals clearly distinguishable at this scale."\n' ...
                '- DO NOT list a mineral because the rock type typically contains it.\n' ...
                '- DO NOT write prose sentences in this paragraph — one line per mineral only.\n\n' ...
                'COLOUR:\n' ...
                'Describe colour distribution in 2-3 sentences:\n' ...
                '- Where are the light areas and what mineral or feature creates them?\n' ...
                '- Where are the dark areas and what creates them?\n' ...
                '- How are the colours arranged — banded, speckled, uniform, patchy?\n' ...
                'DO NOT draw any conclusions about rock type or formation in this paragraph.\n\n' ...
                'TEXTURE:\n' ...
                'Describe grain relationships in 2-3 sentences:\n' ...
                '- Are grains interlocking, cemented, or foliated?\n' ...
                '- Is there a fine matrix with larger crystals embedded within it?\n' ...
                '- Is grain size consistent or variable across the surface?\n' ...
                'IMPORTANT: Your TEXTURE description must be consistent with the TEXTURE ' ...
                'value you chose in the header. If you describe a fine matrix with larger ' ...
                'crystals embedded in it, your header must say porphyritic. If you describe ' ...
                'significantly varying grain sizes, your header GRAIN value must say mixed.\n' ...
                'DO NOT draw any conclusions about rock type or formation in this paragraph.\n\n' ...
                'STRUCTURES:\n' ...
                'List only structures you can directly see in this image: foliation, layering, ' ...
                'fractures, veins, vugs, fossils.\n' ...
                'IMPORTANT: If your PATTERN header is banded, layered, or veined, OR if your ' ...
                'TEXTURE header is banded, layered, or foliated, OR if you described banding or ' ...
                'layering in the COLOUR or TEXTURE paragraphs, you MUST list that structure here. ' ...
                'Do NOT write "none visible" if banding, layering, or foliation appears anywhere above.\n' ...
                'If genuinely nothing structural is visible write exactly this sentence ' ...
                'and nothing else:\n' ...
                '"No foliation, layering, fractures, veins, or fossils visible."\n' ...
                'DO NOT add any additional sentence after this. DO NOT describe the rock ' ...
                'as massive or comment on the absence of structures beyond this sentence.\n\n' ...
                '---\n' ...
                'ABSOLUTE RULES — apply to every paragraph:\n' ...
                '1. Write the COLOR/TEXTURE/GRAIN/PATTERN header as your very first line.\n' ...
                '2. Do not write any text before the header.\n' ...
                '3. DO NOT name or imply any rock type anywhere in the description — ' ...
                'no granite, basalt, tuff, andesite, gneiss, sandstone, schist, marble, ' ...
                'quartzite, obsidian, pumice, shale, diorite, rhyolite, limestone, ' ...
                'conglomerate, breccia, slate, phyllite, or any other rock name.\n' ...
                '4. DO NOT use the words igneous, sedimentary, or metamorphic.\n' ...
                '5. DO NOT speculate about formation environment, tectonic history, ' ...
                'eruption style, or burial depth.\n' ...
                '6. DO NOT write a summary or "Overall..." or "In summary..." paragraph at the end.\n' ...
                '7. DO NOT contradict your own header in the body text.\n' ...
                '8. Keep total body text (all four paragraphs combined) to 150 words maximum.\n'];

            [base64Img, mimeType] = obj.preprocessForLLM(imagePath);

            if strcmp(apiType, 'cloud')
                % Description-generation defaults are deliberately tied to the
                % prompt design: low temperature for determinism and a fixed
                % token budget large enough for the 4-paragraph output but
                % small enough to prevent runaway summarisation. These are
                % intentionally NOT read from the user's modelOptions so a
                % global "creative" setting cannot corrupt database builds.
                DESC_TEMPERATURE = 0.1;
                DESC_TOP_P       = 0.5;
                DESC_MAX_TOKENS  = 450;
                DESC_SEED        = 0;

                dataUrl = ['data:' mimeType ';base64,' base64Img];
                msgCell = {struct('role', 'user', 'content', {{ ...
                    struct('type', 'text',      'text',      prompt), ...
                    struct('type', 'image_url', 'image_url', struct('url', dataUrl)) }})};
                reqData = struct('model',       visionModel, ...
                    'messages',    {msgCell}, ...
                    'stream',      false, ...
                    'temperature', DESC_TEMPERATURE, ...
                    'top_p',       DESC_TOP_P, ...
                    'max_tokens',  DESC_MAX_TOKENS, ...
                    'seed',        DESC_SEED);
                httpOpts = weboptions('MediaType',    'application/json', ...
                    'RequestMethod', 'post', ...
                    'ArrayFormat',   'json', ...
                    'HeaderFields',  {'Authorization', ['Bearer ' apiKey]}, ...
                    'Timeout',       300);

                try
                    resp = webwrite(cloudApiUrl, reqData, httpOpts);
                catch ME
                    % Pass the model name through so error messages identify
                    % which sample/model combination failed — useful during
                    % long batch builds where many calls are issued.
                    if contains(ME.message, '401')
                        error('Cloud vision API authentication failed (401) for model "%s". Verify API key.', visionModel);
                    elseif contains(ME.message, '404')
                        error('Cloud vision API returned 404 for model "%s". Verify the model name and endpoint URL.', visionModel);
                    elseif contains(ME.message, '429')
                        error('Cloud vision API rate-limited (429) for model "%s". Reduce request rate or wait.', visionModel);
                    elseif contains(ME.message, '400')
                        error('Cloud vision API returned 400 (bad request) for model "%s". Image may be too large or model unsupported.\nOriginal: %s', visionModel, ME.message);
                    else
                        error('Cloud vision API call failed for model "%s": %s', visionModel, ME.message);
                    end
                end

                if isfield(resp,'choices') && ~isempty(resp.choices)
                    msg = resp.choices(1).message;
                    description = "";
                    if isfield(msg,'content') && iscell(msg.content)
                        parts = cellfun(@(p) obj.ternaryHelper( ...
                            isfield(p,'type') && strcmp(p.type,'text') && isfield(p,'text'), ...
                            p.text, ''), msg.content, 'UniformOutput', false);
                        description = strjoin(parts(~cellfun('isempty', parts)), ' ');
                    end
                    if strlength(description) == 0 && isfield(msg,'content') && ischar(msg.content)
                        description = string(msg.content);
                    end
                    if strlength(description) == 0
                        try
                            description = string(resp.choices(1).message.content);
                        catch
                            description = "";
                        end
                    end
                else
                    error('Unexpected cloud API response format (no "choices" field). Response keys: %s', ...
                        strjoin(fieldnames(resp), ', '));
                end

            else
                reqData = struct('model',   visionModel, ...
                    'prompt',  prompt, ...
                    'images',  {{base64Img}}, ...
                    'stream',  false, ...
                    'options', struct('temperature', 0.1, 'num_predict', 450));
                try
                    resp = webwrite(localApiUrl, reqData, httpOptions);
                catch ME
                    error('Local vision API call failed: %s', ME.message);
                end
                description = char(resp.response);
            end



            description = char(strtrim(description));

            % ── Post-processing ────────────────────────────────────────────────────

            % Strip placeholder header if a real header immediately follows it
            placeholderPattern = '^COLOR:\s*unknown[^\n]*\n';
            if ~isempty(regexp(description, placeholderPattern, 'once', 'ignorecase'))
                lines = strsplit(description, newline);
                if length(lines) >= 2
                    line2 = strtrim(lines{2});
                    isLine2Header = ~isempty(regexp(line2, ...
                        '^COLOR:\s*[\w][\w\s-]*\s*\|.*TEXTURE:\s*[\w][\w\s-]*\s*\|.*GRAIN:\s*[\w][\w\s-]*\s*\|.*PATTERN:\s*[\w][\w\s-]*', ...
                        'once', 'ignorecase'));
                    if isLine2Header
                        description = strjoin(lines(2:end), newline);
                        description = strtrim(description);
                    end
                end
            end

            % Normalize header value spacing to hyphenated form
            lines = strsplit(description, newline);
            if ~isempty(lines)
                headerLine = lines{1};
                headerLine = regexprep(headerLine, ...
                    '(COLOR:|TEXTURE:|GRAIN:|PATTERN:)\s*([\w]+)\s+([\w-]+)', ...
                    '$1 $2-$3', 'ignorecase');
                headerLine = regexprep(headerLine, ...
                    '(COLOR:|TEXTURE:|GRAIN:|PATTERN:)\s*([\w]+)\s+([\w-]+)', ...
                    '$1 $2-$3', 'ignorecase');
                lines{1} = headerLine;
                description = strjoin(lines, newline);
            end

            % Strip trailing summary paragraphs
            summaryPatterns = { ...
                '(?is)\n\s*Overall[,\s].*$', ...
                '(?is)\n\s*In summary[,\s].*$', ...
                '(?is)\n\s*To summari[sz]e[,\s].*$', ...
                '(?is)\n\s*In conclusion[,\s].*$'};
            for k = 1:length(summaryPatterns)
                description = regexprep(description, summaryPatterns{k}, '');
            end

            % Strip any stray CONSISTENT/INCONSISTENT sentence
            description = regexprep(description, ...
                '(?im)^\s*(CONSISTENT|INCONSISTENT)\s*:.*$', '');
            description = strtrim(description);

            % ── Cross-paragraph consistency enforcement ────────────────────────────

            % FIX 1: MINERALS contradiction
            % If the MINERALS section contains a list AND the "not distinguishable"
            % sentence, remove the contradicting sentence and keep the list.
            minBlockMatch = regexp(description, ...
                '(?is)(MINERALS:\s*)(.+?)(?=\n[A-Z]{4,}:|\Z)', 'tokens', 'once');
            if ~isempty(minBlockMatch)
                minHeader = minBlockMatch{1};
                minBody   = minBlockMatch{2};
                hasMineralLine = ~isempty(regexp(minBody, ...
                    '\|\s*approximately\s+\d', 'once', 'ignorecase')) || ...
                    ~isempty(regexp(minBody, ...
                    '^\s*(Possibly\s+)?[A-Z][a-z]+\s*[\|—-]', 'lineanchors', 'once'));
                hasNotDistinguishable = ~isempty(regexp(minBody, ...
                    'No individual minerals clearly distinguishable', 'once', 'ignorecase'));
                if hasMineralLine && hasNotDistinguishable
                    cleanedBody = regexprep(minBody, ...
                        '\s*No individual minerals clearly distinguishable[^\n]*\n?', '', 'ignorecase');
                    cleanedBody = strtrim(cleanedBody);
                    description = regexprep(description, ...
                        '(?is)(MINERALS:\s*)(.+?)(?=\n[A-Z]{4,}:|\Z)', ...
                        [minHeader cleanedBody newline], 'once');
                end
            end

            % FIX 2: STRUCTURES contradiction
            % If header PATTERN/TEXTURE indicates banding/layering/foliation
            % but STRUCTURES says nothing visible, replace with the correct structure.
            firstLineForCheck = strtrim(regexp(description, '^[^\n]*', 'match', 'once'));
            patternBanded  = ~isempty(regexp(firstLineForCheck, ...
                'PATTERN:\s*(banded|layered|veined)', 'once', 'ignorecase'));
            textureBanded  = ~isempty(regexp(firstLineForCheck, ...
                'TEXTURE:\s*(banded|layered|foliated)', 'once', 'ignorecase'));
            structuresSaysNone = ~isempty(regexp(description, ...
                'STRUCTURES:\s*No foliation, layering, fractures, veins, or fossils visible', ...
                'once', 'ignorecase'));
            if (patternBanded || textureBanded) && structuresSaysNone
                detected = {};
                if ~isempty(regexp(firstLineForCheck, 'PATTERN:\s*banded',   'once', 'ignorecase')), detected{end+1} = 'banding'; end
                if ~isempty(regexp(firstLineForCheck, 'PATTERN:\s*layered',  'once', 'ignorecase')), detected{end+1} = 'layering'; end
                if ~isempty(regexp(firstLineForCheck, 'PATTERN:\s*veined',   'once', 'ignorecase')), detected{end+1} = 'veining'; end
                if ~isempty(regexp(firstLineForCheck, 'TEXTURE:\s*banded',   'once', 'ignorecase')), detected{end+1} = 'banding'; end
                if ~isempty(regexp(firstLineForCheck, 'TEXTURE:\s*layered',  'once', 'ignorecase')), detected{end+1} = 'layering'; end
                if ~isempty(regexp(firstLineForCheck, 'TEXTURE:\s*foliated', 'once', 'ignorecase')), detected{end+1} = 'foliation'; end
                detected = unique(detected, 'stable');
                if ~isempty(detected)
                    structurePhrase = strjoin(detected, ' and ');
                    correctedSentence = sprintf( ...
                        'Visible %s consistent with the header. No other fractures, veins, or fossils visible.', ...
                        structurePhrase);
                    description = regexprep(description, ...
                        'STRUCTURES:\s*No foliation, layering, fractures, veins, or fossils visible\.?', ...
                        ['STRUCTURES: ' correctedSentence], 'once', 'ignorecase');
                end
            end

            % FIX 3: Strip "appears to be massive" tail sentence
            description = regexprep(description, ...
                'The rock appears to be massive[^.]*\.', '', 'ignorecase');
            description = regexprep(description, ...
                'The rock appears to have a massive structure[^.]*\.', '', 'ignorecase');

            % FIX 4: Strip any post-required-sentence additions in STRUCTURES
            description = regexprep(description, ...
                '(No foliation, layering, fractures, veins, or fossils visible\.)\s+[A-Z][^.]*\.', ...
                '$1', 'ignorecase');

            description = strtrim(description);

            % ── Quality checks ─────────────────────────────────────────────────────

            firstLine = strtrim(regexp(description, '^[^\n]*', 'match', 'once'));
            hasHeader = ~isempty(regexp(firstLine, ...
                '^COLOR:\s*[\w][\w\s-]*\s*\|.*TEXTURE:\s*[\w][\w\s-]*\s*\|.*GRAIN:\s*[\w][\w\s-]*\s*\|.*PATTERN:\s*[\w][\w\s-]*', ...
                'once', 'ignorecase'));

            if ~hasHeader
                warning('RockClassificationModule:missingHeader', ...
                    ['Description for "%s" is missing the structured header.\n' ...
                    'First line received: "%s"\n' ...
                    'Prepending placeholder — rebuild this sample manually.'], ...
                    char(label), firstLine);
                description = ['COLOR: unknown | TEXTURE: unknown | GRAIN: unknown | PATTERN: unknown' ...
                    newline description];
            end

            descWords = numel(strsplit(strtrim(description)));
            if descWords < 40
                warning('RockClassificationModule:shortDescription', ...
                    'Description for "%s" is very short (%d words) — the LLM may have failed silently.', ...
                    char(label), descWords);
            end

            missingLabels = {};
            expectedLabels = {'MINERALS:', 'COLOUR:', 'TEXTURE:', 'STRUCTURES:'};
            for k = 1:length(expectedLabels)
                if isempty(regexp(description, expectedLabels{k}, 'once', 'ignorecase'))
                    missingLabels{end+1} = expectedLabels{k}; %#ok<AGROW>
                end
            end
            if ~isempty(missingLabels)
                warning('RockClassificationModule:missingParagraphs', ...
                    'Description for "%s" is missing paragraph(s): %s', ...
                    char(label), strjoin(missingLabels, ', '));
            end
        end

        function img = ensureUint8(~, img)
            if isa(img, 'uint8'),   return; end
            if isa(img, 'uint16'),  img = uint8(double(img) / 65535 * 255); return; end
            if isa(img, 'logical'), img = uint8(img) * 255;                  return; end
            if max(img(:)) <= 1.0
                img = uint8(double(img) * 255);
            else
                img = uint8(double(img));
            end
        end

        function rgb = flattenAlpha(~, img)
            % Composite transparent pixels on the ImageNet mean color (~[123, 116, 103])
            % instead of white. White is far outside the natural image distribution that
            % ResNet50 was trained on, so white backgrounds produce spurious activations.
            alpha = double(img(:,:,4)) / 255;
            rgb   = double(img(:,:,1:3));
            % ImageNet per-channel mean (approximate)
            bgR = 123; bgG = 116; bgB = 103;
            rgb(:,:,1) = rgb(:,:,1) .* alpha + bgR .* (1 - alpha);
            rgb(:,:,2) = rgb(:,:,2) .* alpha + bgG .* (1 - alpha);
            rgb(:,:,3) = rgb(:,:,3) .* alpha + bgB .* (1 - alpha);
            rgb = uint8(rgb);
        end

        function imgOut = preprocessForCNN(obj, imagePath)
            img = fmReadImage(imagePath);
            if size(img, 3) == 4
                img = obj.flattenAlpha(img);
            end
            if size(img, 3) == 1
                img = repmat(img, [1 1 3]);
            end
            img       = obj.ensureUint8(img);
            inputSize = obj.featureExtractor.Layers(1).InputSize(1:2);
            imgOut    = imresize(img, inputSize, 'bicubic');
        end

        function [b64, mimeType] = preprocessForLLM(obj, imagePath, maxDim)
            if nargin < 3, maxDim = 1024; end

            img = fmReadImage(imagePath);
            if size(img, 3) == 4
                img = obj.flattenAlpha(img);
            end
            if size(img, 3) == 1
                img = repmat(img, [1 1 3]);
            end
            img = obj.ensureUint8(img);

            [h, w, ~] = size(img);
            if max(h, w) > maxDim
                scale = maxDim / max(h, w);
                img   = imresize(img, scale, 'bicubic');
            end

            tmpFile = [tempname '.jpg'];
            imwrite(img, tmpFile, 'JPEG', 'Quality', 85);
            fid      = fopen(tmpFile, 'rb');
            rawBytes = fread(fid, inf, '*uint8');
            fclose(fid);
            delete(tmpFile);

            b64      = matlab.net.base64encode(rawBytes);
            mimeType = 'image/jpeg';
        end

        function p = normPath(~, rawPath)
            try
                jf = java.io.File(rawPath);
                p  = char(jf.getCanonicalPath());
            catch
                p = fullfile(rawPath);
            end
            if ispc, p = lower(p); end
        end

        function idx = findDuplicateByPath(obj, imagePath)
            idx     = 0;
            normNew = obj.normPath(imagePath);
            for i = 1:length(obj.rockDatabase)
                if strcmp(obj.normPath(obj.rockDatabase{i}.image_path), normNew)
                    idx = i;
                    return;
                end
            end
        end

        function replaceRockSample(obj, idx, imagePath, label, notes)
            label = obj.normalizeText(label);
            notes = obj.normalizeText(notes);
            [cnnVec, colorVec] = obj.extractFeatureComponents(imagePath);
            embedding          = obj.composeBlended(cnnVec, colorVec, obj.colorWeight);

            try
                [base64Image, mimeType] = obj.preprocessForLLM(imagePath);
            catch ME
                error('Failed to preprocess image "%s": %s', imagePath, ME.message);
            end

            cnnOnly       = struct();
            cnnOnly.(lower(obj.modelName))       = cnnVec;
            cnnEmbeddings = struct();
            cnnEmbeddings.(lower(obj.modelName)) = embedding;

            obj.rockDatabase{idx} = struct( ...
                'image_path',      imagePath, ...
                'image_base64',    base64Image, ...
                'image_mime',      mimeType, ...
                'embedding',       embedding, ...
                'cnn_features',    embedding, ...
                'cnn_only',        cnnOnly, ...
                'color_only',      colorVec, ...
                'cnn_embeddings',  cnnEmbeddings, ...
                'text_embedding',  [], ...
                'llm_description', '', ...
                'label',           label, ...
                'notes',           notes, ...
                'source',          'manual', ...   % user-entered Rock Type + Geological Notes
                'timestamp',       datetime('now'));
        end

        function replaceRockSampleMetadata(obj, idx, imagePath, label, notes)
            label = obj.normalizeText(label);
            notes = obj.normalizeText(notes);
            obj.rockDatabase{idx} = struct( ...
                'label',           label, ...
                'notes',           notes, ...
                'image_path',      imagePath, ...
                'timestamp',       datetime('now'), ...
                'embedding',       [], ...
                'cnn_features',    [], ...
                'cnn_embeddings',  struct(), ...
                'image_base64',    '', ...
                'image_mime',      '', ...
                'llm_description', '', ...
                'text_embedding',  [], ...
                'source',          'batch');   % rock type from folder, description from LLM
        end

        function desc = generateImageDescription(~, ~)
            % LEGACY STUB — not used by any active code path.
            %
            % Database descriptions are generated by:
            %   processRockSample()  (called from the Build Index button)
            %
            % Evaluation descriptions are generated by:
            %   RockEvaluationModule.generateQueryDescription()
            %
            % This stub throws a clear error so any accidental call is
            % immediately visible rather than silently failing with a
            % confusing "undefined variable ollamaModel" message.
            error('RockClassificationModule:generateImageDescription', ...
                ['generateImageDescription() is a legacy stub — do not call it directly.\n' ...
                '  For database build :  use processRockSample().\n' ...
                '  For evaluation     :  use RockEvaluationModule.generateQueryDescription().']);
        end

        function response = callLLM(~, ~)
            % LEGACY STUB — not used by any active code path.
            %
            % LLM text calls during evaluation go through:
            %   RockEvaluationModule.callLLMForClassification()
            error('RockClassificationModule:callLLM', ...
                ['callLLM() is a legacy stub — do not call it directly.\n' ...
                '  For evaluation LLM calls: use RockEvaluationModule.callLLMForClassification().']);
        end

        function merged = mergeRetrievalResults(obj, visualResults, semanticResults, maxK)
            % Reciprocal Rank Fusion of the CNN (visual) and semantic (text) streams.
            %
            % Symmetric union: the candidate pool is CNN ∪ semantic (semantic-only
            % hits gated by semanticOnlyMinSim, the #1 semantic match always kept),
            % so the semantic stream can recover samples the CNN missed. Each stream's
            % RRF contribution is scaled by dualStreamWeight (CNN vs semantic balance).
            % The LLM still makes the final visual+textual decision, so admitting an
            % extra candidate is safe.

            RRF_K     = 60;
            scoreMap  = containers.Map('KeyType', 'char', 'ValueType', 'double');
            resultMap = containers.Map('KeyType', 'char', 'ValueType', 'any');
            simMap    = containers.Map('KeyType', 'char', 'ValueType', 'double');

            % Stream balance (CNN vs semantic). 0.5 = equal.
            if isprop(obj,'dualStreamWeight') && ~isempty(obj.dualStreamWeight)
                cnnW = max(0, min(1, obj.dualStreamWeight));
            else
                cnnW = 0.50;
            end
            semW = 1 - cnnW;

            % ── Stream 1: CNN visual retrieval ─────────────────────────────────────
            for i = 1:length(visualResults)
                key      = visualResults{i}.sample.image_path;   % unique per sample
                rrfScore = cnnW / (i + RRF_K);
                if isKey(scoreMap, key)
                    scoreMap(key) = scoreMap(key) + rrfScore;
                else
                    scoreMap(key)  = rrfScore;
                    resultMap(key) = visualResults{i};
                    simMap(key)    = visualResults{i}.similarity; % actual CNN cosine sim
                end
            end

            % ── Stream 2: Semantic retrieval ──────────────────────────────────────
            % Samples already found by CNN: full RRF boost (tie-breaker / re-ranker).
            % Samples found ONLY by semantic: admitted at half-weight if their text
            % similarity is >= SEMANTIC_ONLY_MIN_SIM, guarding against vocabulary-
            % bleed false positives while allowing the enriched process-indicator
            % language in DB descriptions to surface genuinely different candidates.
            SEMANTIC_ONLY_WEIGHT   = 1;
            % Tunable admission threshold for semantic-ONLY candidates (set from the
            % main GUI). Falls back to a scale-appropriate default if unset.
            if isprop(obj,'semanticOnlyMinSim') && ~isempty(obj.semanticOnlyMinSim)
                semOnlyMinSim = obj.semanticOnlyMinSim;
            else
                semOnlyMinSim = 0.70;
            end
            for i = 1:length(semanticResults)
                key      = semanticResults{i}.sample.image_path;
                rrfScore = semW / (i + RRF_K);
                if isKey(scoreMap, key)
                    % Found by CNN too — full RRF boost.
                    scoreMap(key) = scoreMap(key) + rrfScore;
                else
                    % Semantic-only hit: admit if above the (tunable) threshold, OR
                    % if it is the #1 semantic match (always give the semantic
                    % stream's best guess a chance — the LLM still filters visually).
                    semSim = semanticResults{i}.similarity;
                    if semSim >= semOnlyMinSim || i == 1
                        scoreMap(key)  = rrfScore * SEMANTIC_ONLY_WEIGHT;
                        resultMap(key) = semanticResults{i};
                        simMap(key)    = semSim;
                    end
                    % else: low-confidence semantic-only — discard.
                end
            end

            % ── Sort by fused RRF score and assemble output ────────────────────────
            allKeys   = scoreMap.keys();
            allScores = cell2mat(scoreMap.values(allKeys));
            [sortedRRF, sortIdx] = sort(allScores, 'descend');

            nReturn = min(maxK, length(allKeys));
            merged  = cell(nReturn, 1);
            for i = 1:nReturn
                key              = allKeys{sortIdx(i)};
                entry            = resultMap(key);
                entry.similarity = simMap(key);       % actual CNN cosine similarity (0-1)
                entry.rrf_score  = sortedRRF(i);      % RRF fusion score (diagnostic only)
                entry.rank       = i;
                merged{i}        = entry;
            end
        end

        function result = classifyRockImage(obj, imagePath, K, ...
                useDualStream, usePureCNN, ...
                apiType, localApiUrl, cloudApiUrl, apiKey, ...
                visionModel, chatModel, httpOptions, modelOptions, ...
                rockReferenceImageCount, similarityThreshold, useMultiCNN, visionImageMode, ...
                usePureLLM)

            % ── Defaults ─────────────────────────────────────────────────────────
            if nargin < 3  || isempty(K),                      K                      = 3;                    end
            if nargin < 4  || isempty(useDualStream),          useDualStream          = false;                end
            if nargin < 5  || isempty(usePureCNN),             usePureCNN             = false;                end
            if nargin < 6  || isempty(apiType),                apiType                = 'local';              end
            if nargin < 7  || isempty(localApiUrl),            localApiUrl            = 'http://localhost:11434/api/generate'; end
            if nargin < 8  || isempty(cloudApiUrl),            cloudApiUrl            = '';                   end
            if nargin < 9,                                     apiKey                 = '';                   end
            if nargin < 10 || isempty(visionModel),            visionModel            = '';                   end
            if nargin < 11 || isempty(chatModel),              chatModel              = '';                   end
            if nargin < 12 || isempty(httpOptions)
                httpOptions = weboptions('MediaType','application/json', ...
                    'RequestMethod','post','ArrayFormat','json','Timeout',300);
            end
            if nargin < 13 || isempty(modelOptions)
                modelOptions = struct('temperature',0.5,'top_p',0.5,'top_k',40, ...
                    'num_ctx',2048,'seed',0,'num_predict',-1);
            end
            if nargin < 14 || isempty(rockReferenceImageCount), rockReferenceImageCount = 0;                  end
            if nargin < 15 || isempty(similarityThreshold),     similarityThreshold     = 0;                  end
            if nargin < 16 || isempty(useMultiCNN),             useMultiCNN             = false;              end
            if nargin < 17 || isempty(visionImageMode),         visionImageMode         = 'Individual images'; end
            if nargin < 18 || isempty(usePureLLM),              usePureLLM              = false;              end

            % Pure CNN overrides dual-stream
            if usePureCNN, useDualStream = false; end
            % Pure LLM = semantic-only RAG: LLM describes the query, semantic text
            % similarity retrieves candidates (NO CNN), then the LLM picks the
            % winner from the retrieved images — like the other methods.
            if usePureLLM, usePureCNN = false; end

            if ~obj.isInitialized
                error('RockClassificationModule:classifyRockImage', ...
                    'Search index not built. Call buildSearchIndex() first.');
            end
            if ~isfile(imagePath)
                error('RockClassificationModule:classifyRockImage', ...
                    'Image file not found: %s', imagePath);
            end

            % ── Resolve model names ───────────────────────────────────────────────
            if isempty(chatModel) || strcmp(chatModel,'(no vision model found)')
                chatModel = visionModel;
            end

            % ── 1. Wide CNN retrieval (SKIPPED for Pure LLM = semantic-only) ──────
            maxAvailable = numel(obj.processedIndices);
            cnnK         = min(K * 2, maxAvailable);

            useMultiCNN_ = useMultiCNN && ...
                ~isempty(obj.searchIndices) && ...
                obj.searchIndices.Count > 0;

            retrieved = {};
            if ~usePureLLM
                if useMultiCNN_
                    try
                        retrieved = obj.retrieveMultiCNN(imagePath, cnnK);
                    catch ME_mc
                        warning('RockClassificationModule:classifyRockImage', ...
                            'Multi-CNN retrieval failed (%s) — falling back to single CNN.', ...
                            ME_mc.message);
                        useMultiCNN_ = false;
                    end
                end
                if ~useMultiCNN_
                    retrieved = obj.retrieveSimilar(imagePath, cnnK);
                end

                % Threshold check
                if ~isempty(retrieved) && retrieved{1}.similarity < similarityThreshold
                    error('RockClassificationModule:classifyRockImage', ...
                        'Top CNN similarity %.3f is below threshold %.3f — no confident match found.', ...
                        retrieved{1}.similarity, similarityThreshold);
                end
            end

            % ── 2. Semantic stream (Dual-Stream AND Pure LLM) ─────────────────────
            queryDescription  = '';
            semanticRetrieved = {};

            if (useDualStream || usePureLLM) && ~isempty(obj.textSearchIndex)
                try
                    queryDescription = obj.generateQueryDescriptionForClassification( ...
                        imagePath, apiType, localApiUrl, cloudApiUrl, apiKey, ...
                        visionModel, httpOptions);
                    descWords = numel(strsplit(strtrim(queryDescription)));
                    if descWords >= 20
                        semanticRetrieved = obj.completeSemanticStream(queryDescription, K);
                    elseif usePureLLM
                        error('RockClassificationModule:classifyRockImage', ...
                            ['Pure LLM: the query description was too short (%d words) ' ...
                            'for semantic retrieval.'], descWords);
                    else
                        warning('RockClassificationModule:classifyRockImage', ...
                            'Query description too short (%d words) — falling back to CNN-only.', descWords);
                    end
                catch ME
                    if usePureLLM, rethrow(ME); end   % Pure LLM has no CNN fallback
                    warning('RockClassificationModule:classifyRockImage', ...
                        'Semantic stream failed: %s — continuing CNN-only.', ME.message);
                end
            elseif usePureLLM
                error('RockClassificationModule:classifyRockImage', ...
                    ['Pure LLM needs the semantic text index. Build/Rebuild the search ' ...
                    'index with AI descriptions enabled so the database has text embeddings.']);
            end

            % ── 3. Fuse results ───────────────────────────────────────────────────
            if usePureLLM
                fusedResults = semanticRetrieved(1 : min(K, length(semanticRetrieved)));
            elseif useDualStream && ~isempty(semanticRetrieved)
                fusedResults = obj.mergeRetrievalResults(retrieved, semanticRetrieved, K);
            else
                fusedResults = retrieved(1 : min(K, length(retrieved)));
            end

            % ── 4. Prepare preview images ─────────────────────────────────────────
            previewImgs = obj.prepareClassificationPreviews(fusedResults);

            % ── 5. Classify ───────────────────────────────────────────────────────
            llmSkipped_ = false;
            if usePureCNN
                parsedResult = struct( ...
                    'rockType',        lower(strtrim(char(fusedResults{1}.sample.label))), ...
                    'candidateNumber', 1, ...
                    'probability',     fusedResults{1}.similarity, ...
                    'confidence',      'N/A (Pure CNN)', ...
                    'alternatives',    '', ...
                    'streamAgreement', 'N/A (Pure CNN)');
                rawLLMResponse = '(Pure CNN — no LLM call)';
            elseif rockReferenceImageCount < 1
                % LLM Candidates = 0 — the LLM decision step is explicitly disabled.
                % Mirror the interactive (single-sample) pipeline, which returns the
                % top fused candidate with no LLM call, instead of silently clamping
                % the candidate count and calling the LLM anyway.
                parsedResult = struct( ...
                    'rockType',        lower(strtrim(char(fusedResults{1}.sample.label))), ...
                    'candidateNumber', 1, ...
                    'probability',     fusedResults{1}.similarity, ...
                    'confidence',      'N/A (LLM skipped)', ...
                    'alternatives',    '', ...
                    'streamAgreement', 'N/A (LLM skipped)');
                rawLLMResponse = '(LLM Candidates = 0 — no LLM call made)';
                % Same promotion as the GUI: downstream steps treat this as Pure CNN
                % (no evidence-confidence overwrite of the 'N/A' label).
                llmSkipped_ = true;
                usePureCNN  = true;
            else
                % Pass visionImageMode through to the vision API call
                [parsedResult, rawLLMResponse] = obj.runVisualRankingClassification( ...
                    imagePath, fusedResults, ...
                    apiType, localApiUrl, cloudApiUrl, apiKey, ...
                    chatModel, httpOptions, modelOptions, rockReferenceImageCount, ...
                    queryDescription, visionImageMode);
            end

            % ── 5b. Evidence-based probability & confidence ───────────────────────
            % Mirror the interactive classifier so EVALUATION reports the same honest
            % numbers: derive probability/confidence from the retrieval evidence
            % (selected type's similarity + margin over the best different type),
            % NOT the LLM's near-useless self-report.
            if ~usePureCNN
                selNorm__   = regexprep(lower(strtrim(strrep(char(parsedResult.rockType),'_',' '))),'\s+',' ');
                selSim__    = NaN;
                otherBest__ = NaN;
                for ci = 1:numel(fusedResults)
                    cl__  = regexprep(lower(strtrim(strrep(char(fusedResults{ci}.sample.label),'_',' '))),'\s+',' ');
                    sim__ = fusedResults{ci}.similarity;
                    if strcmp(cl__, selNorm__)
                        if isnan(selSim__) || sim__ > selSim__, selSim__ = sim__; end
                    else
                        if isnan(otherBest__) || sim__ > otherBest__, otherBest__ = sim__; end
                    end
                end
                if ~isnan(selSim__)
                    if ~isfield(parsedResult,'llmStatedConfidence')
                        parsedResult.llmStatedConfidence = parsedResult.confidence;
                    end
                    parsedResult.probability = selSim__;
                    if usePureLLM
                        parsedResult.confidence = obj.semanticConfidenceLabel(selSim__, otherBest__);
                    else
                        margin__ = NaN;
                        if ~isnan(otherBest__), margin__ = selSim__ - otherBest__; end
                        parsedResult.confidence = obj.evidenceConfidenceLabel(selSim__, margin__);
                    end
                end
            end

            % ── 6. Build winner visualization ────────────────────────────────────
            llmOrderedImgs = obj.reorderClassificationPreviews(previewImgs, parsedResult.rockType);
            winnerImg      = obj.findWinnerPreviewImage(previewImgs, parsedResult.rockType);

            % ── 7. Assemble output ────────────────────────────────────────────────
            if usePureLLM
                modeStr = 'Pure LLM (semantic text retrieval → LLM)';
            elseif usePureCNN
                if llmSkipped_ && useDualStream && ~isempty(semanticRetrieved)
                    modeStr = 'Dual-Stream retrieval, top-1 (LLM Candidates = 0 — no LLM)';
                elseif llmSkipped_
                    modeStr = 'CNN retrieval, top-1 (LLM Candidates = 0 — no LLM)';
                else
                    modeStr = 'Pure CNN (top-1 cosine similarity)';
                end
            elseif useDualStream && ~isempty(semanticRetrieved)
                if useMultiCNN_
                    modeStr = 'Dual-Stream RAG (Multi-CNN visual + Semantic text → LLM)';
                else
                    modeStr = 'Dual-Stream RAG (CNN visual + Semantic text → LLM)';
                end
            else
                if useMultiCNN_
                    modeStr = 'Single-Stream RAG (Multi-CNN visual → LLM)';
                else
                    modeStr = 'Single-Stream RAG (CNN visual → LLM)';
                end
            end

            llmStated__ = '';
            if isfield(parsedResult,'llmStatedConfidence')
                llmStated__ = parsedResult.llmStatedConfidence;
            end
            result = struct( ...
                'rockType',         parsedResult.rockType,        ...
                'probability',      parsedResult.probability,     ...
                'confidence',       parsedResult.confidence,      ...
                'llmStatedConfidence', llmStated__,               ...
                'alternatives',     parsedResult.alternatives,    ...
                'streamAgreement',  parsedResult.streamAgreement, ...
                'candidateNumber',  parsedResult.candidateNumber, ...
                'fusedResults',     {fusedResults},               ...
                'previewImgs',      {previewImgs},                ...
                'llmOrderedImgs',   {llmOrderedImgs},             ...
                'winnerImg',        winnerImg,                    ...
                'rawLLMResponse',   rawLLMResponse,               ...
                'queryDescription', queryDescription,             ...
                'cnnPoolSize',      cnnK,                         ...
                'pipelineMode',     modeStr);
        end

        % -------------------------------------------------------------------------
        function c = evidenceConfidenceLabel(~, selSim, margin)
            % Confidence from CNN retrieval evidence (matches the GUI's logic).
            if isnan(selSim)
                c = 'Unknown'; return;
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

        function c = semanticConfidenceLabel(~, selSim, otherBest)
            % Confidence for SEMANTIC (text) retrieval — relative margin (matches GUI).
            if isnan(selSim) || selSim <= 0
                c = 'Unknown'; return;
            end
            if isnan(otherBest)
                c = 'Medium (only one type retrieved)'; return;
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

        % -------------------------------------------------------------------------
        function [nText, nProc] = textIndexCoverage(obj)
            % How many samples the SEMANTIC (text) index actually covers, vs how
            % many are CNN-processed. A small nText means semantic / Pure-LLM
            % retrieval can only ever return that handful of samples.
            nText = numel(obj.textProcessedIndices);
            nProc = numel(obj.processedIndices);
        end

        function info = checkEmbeddingConsistency(obj)
            % Verify the CURRENT embedding model is compatible with the stored text
            % index — both DIMENSION and EMBEDDING SPACE. A same-dimension-but-
            % different-model mismatch passes the dim check yet produces near-
            % orthogonal vectors, so semantic retrieval returns garbage / the same
            % few samples for every query.
            %   .checked    – a real comparison was possible
            %   .dimMatch   – stored dim == current-model dim
            %   .spaceMatch – re-embedding a stored description reproduces (≈) its
            %                 stored vector (selfCosine ≥ 0.95) → same model/space
            %   .storedDim/.queryDim/.selfCosine/.reason
            info = struct('checked',false,'dimMatch',true,'spaceMatch',true, ...
                'storedDim',0,'queryDim',0,'selfCosine',NaN,'reason','');
            if isempty(obj.textSearchIndex)
                info.reason = 'No text/semantic index in this database.'; return;
            end
            if isempty(obj.embedFunction)
                info.reason = 'No embedding model is configured.'; return;
            end
            % Find a sample that has BOTH a description and a stored text embedding.
            sIdx = 0;
            for k = 1:numel(obj.rockDatabase)
                s = obj.rockDatabase{k};
                if isfield(s,'llm_description') && ~isempty(strtrim(s.llm_description)) && ...
                        isfield(s,'text_embedding') && ~isempty(s.text_embedding)
                    sIdx = k; break;
                end
            end
            if sIdx == 0
                info.reason = 'No sample has both a description and a stored text embedding.'; return;
            end
            stored = double(obj.rockDatabase{sIdx}.text_embedding(:));
            info.storedDim = numel(stored);
            try
                fresh = double(obj.embedFunction(strtrim(obj.rockDatabase{sIdx}.llm_description)));
                fresh = fresh(:);
                info.queryDim = numel(fresh);
            catch ME
                info.reason = ['Embedding probe failed: ' ME.message]; return;
            end
            info.checked  = true;
            info.dimMatch = (info.queryDim == info.storedDim);
            if ~info.dimMatch
                info.spaceMatch = false;
                return;
            end
            % Same dimension → compare the SPACE. Re-embedding the SAME text must
            % reproduce (nearly) the SAME vector if the model is identical.
            sn = norm(stored); if sn > 1e-10, stored = stored / sn; end
            fn = norm(fresh);  if fn > 1e-10, fresh  = fresh  / fn;  end
            info.selfCosine = dot(stored, fresh);
            info.spaceMatch = (info.selfCosine >= 0.95);
        end

        function info = checkTextEmbeddingDim(obj)
            % Compare the CURRENT embedding model's output dimension to the
            % dimension stored in the database's text (semantic) index, so a
            % mismatch can be caught BEFORE a semantic / Dual-Stream / Pure-LLM run.
            %   .checked   – whether a real comparison was possible
            %   .match     – true if the dimensions agree (or nothing to compare)
            %   .storedDim – dimension of the stored text index
            %   .queryDim  – dimension produced by the current embedding model
            %   .reason    – why the check could not run (when .checked is false)
            info = struct('checked',false,'match',true,'storedDim',0,'queryDim',0,'reason','');

            if isempty(obj.textSearchIndex)
                info.reason = 'No text/semantic index in this database.';
                return;
            end
            try
                info.storedDim = size(obj.textSearchIndex.X, 2);
            catch
                info.storedDim = 0;
            end
            if info.storedDim == 0
                for i = 1:numel(obj.rockDatabase)
                    s = obj.rockDatabase{i};
                    if isfield(s,'text_embedding') && ~isempty(s.text_embedding)
                        info.storedDim = numel(s.text_embedding);
                        break;
                    end
                end
            end
            if info.storedDim == 0
                info.reason = 'Could not determine the stored text-embedding dimension.';
                return;
            end
            if isempty(obj.embedFunction)
                info.reason = 'No embedding model is configured.';
                return;
            end
            try
                probe = obj.embedFunction('rock sample texture grain colour mineral');
                info.queryDim = numel(probe);
                info.checked  = true;
                info.match    = (info.queryDim == info.storedDim);
            catch ME
                info.reason = ['Embedding probe failed: ' ME.message];
            end
        end

        % -------------------------------------------------------------------------
        %  DEPRECATED / UNUSED — early "direct classify" helpers from the first
        %  Pure LLM design. Pure LLM is now SEMANTIC-ONLY retrieval (handled inside
        %  classifyRockImage), so these are no longer called. Kept as harmless
        %  utilities; safe to delete.
        % -------------------------------------------------------------------------
        function types = getKnownRockTypes(obj)
            % Unique, lower-cased rock-type labels present in the database.
            types = {};
            for i = 1:numel(obj.rockDatabase)
                s = obj.rockDatabase{i};
                if isfield(s,'label') && ~isempty(s.label)
                    types{end+1} = lower(strtrim(char(s.label))); %#ok<AGROW>
                end
            end
            if ~isempty(types), types = unique(types); end
        end

        function [parsed, rawText] = classifyImagePureLLM(obj, imagePath, knownTypes, ...
                apiType, localApiUrl, cloudApiUrl, apiKey, chatModel, httpOptions, modelOptions)
            % PURE LLM classification: no CNN retrieval, no candidates. The vision
            % model names the rock type, constrained to the database's known types
            % so predictions stay comparable for the evaluation metrics.
            if nargin < 10, modelOptions = []; end
            typeList = strjoin(knownTypes, ', ');
            prompt = [ ...
                'You are an expert geologist examining a hand-sample rock photograph.\n\n' ...
                'Identify the rock. Choose the SINGLE best-matching type from THIS list ONLY:\n' ...
                typeList '\n\n' ...
                'If several are plausible pick the most likely; if none fits well pick the closest.\n\n' ...
                'Respond in EXACTLY this format and nothing else:\n' ...
                'ROCK TYPE: <one type copied exactly from the list>\n' ...
                'CONFIDENCE: <Low or Medium or High>\n' ...
                'REASON: <one short sentence citing the key visual evidence>\n'];
            rawText = obj.callVisionLLMText(imagePath, prompt, apiType, ...
                localApiUrl, cloudApiUrl, apiKey, chatModel, httpOptions, modelOptions, 200);
            parsed = obj.parsePureLLMResponse(rawText, knownTypes);
        end

        function p = parsePureLLMResponse(obj, rawText, knownTypes)
            % Parse "ROCK TYPE / CONFIDENCE / REASON" and map the type to a known label.
            p = struct('rockType','__PARSE_FAILED__','confidence','Unknown','reason','');
            t = char(rawText);
            mt = regexp(t, 'ROCK\s*TYPE\s*:?\s*([^\n\r]+)', 'tokens','once','ignorecase');
            rawType = '';
            if ~isempty(mt), rawType = strtrim(mt{1}); end
            mc = regexp(t, 'CONFIDENCE\s*:?\s*(Low|Medium|High)', 'tokens','once','ignorecase');
            if ~isempty(mc)
                cw = lower(char(mc{1})); p.confidence = [upper(cw(1)) cw(2:end)];
            end
            mr = regexp(t, 'REASON\s*:?\s*([^\n\r]+)', 'tokens','once','ignorecase');
            if ~isempty(mr), p.reason = strtrim(mr{1}); end
            matched = obj.matchToKnownType(rawType, knownTypes);
            if ~isempty(matched)
                p.rockType = matched;
            elseif ~isempty(rawType)
                % No list match — keep a cleaned raw answer so it is still recorded.
                p.rockType = lower(strtrim(regexprep(rawType, '[^A-Za-z0-9 \-]', '')));
            end
        end

        function m = matchToKnownType(~, rawType, knownTypes)
            % Map a free-text rock name to a known database label (exact, else the
            % longest containing match).
            m = '';
            if isempty(rawType) || isempty(knownTypes), return; end
            norm = @(s) regexprep(lower(strtrim(strrep(char(s),'_',' '))), '\s+', ' ');
            r = norm(rawType);
            for i = 1:numel(knownTypes)
                if strcmp(r, norm(knownTypes{i}))
                    m = lower(strtrim(char(knownTypes{i}))); return;
                end
            end
            best = ''; bestLen = 0;
            for i = 1:numel(knownTypes)
                g = norm(knownTypes{i});
                if ~isempty(g) && (contains(r,g) || contains(g,r)) && numel(g) > bestLen
                    bestLen = numel(g);
                    best = lower(strtrim(char(knownTypes{i})));
                end
            end
            m = best;
        end

        function txt = callVisionLLMText(obj, imagePath, prompt, apiType, ...
                localApiUrl, cloudApiUrl, apiKey, visionModel, httpOptions, modelOptions, maxTokens)
            % Send ONE image + a text prompt to the vision LLM and return its text.
            % Mirrors the request structure used by generateLLMDescription().
            if nargin < 11 || isempty(maxTokens), maxTokens = 300; end
            temp = 0.2; topp = 0.5; seed = 0;
            if isstruct(modelOptions)
                if isfield(modelOptions,'temperature') && ~isempty(modelOptions.temperature), temp = modelOptions.temperature; end
                if isfield(modelOptions,'top_p')       && ~isempty(modelOptions.top_p),       topp = modelOptions.top_p;       end
                if isfield(modelOptions,'seed')        && ~isempty(modelOptions.seed),        seed = modelOptions.seed;        end
            end
            [base64Img, mimeType] = obj.preprocessForLLM(imagePath);
            if strcmp(apiType, 'cloud')
                dataUrl = ['data:' mimeType ';base64,' base64Img];
                msgCell = {struct('role','user','content',{{ ...
                    struct('type','text','text',prompt), ...
                    struct('type','image_url','image_url',struct('url',dataUrl)) }})};
                reqData = struct('model',visionModel,'messages',{msgCell},'stream',false, ...
                    'temperature',temp,'top_p',topp,'max_tokens',maxTokens,'seed',seed);
                httpOpts = weboptions('MediaType','application/json','RequestMethod','post', ...
                    'ArrayFormat','json','HeaderFields',{'Authorization',['Bearer ' apiKey]},'Timeout',300);
                resp = webwrite(cloudApiUrl, reqData, httpOpts);
                txt = '';
                if isfield(resp,'choices') && ~isempty(resp.choices)
                    msg = resp.choices(1).message;
                    if isfield(msg,'content') && iscell(msg.content)
                        parts = cellfun(@(pp) obj.ternaryHelper(isfield(pp,'type') && ...
                            strcmp(pp.type,'text') && isfield(pp,'text'), pp.text, ''), ...
                            msg.content, 'UniformOutput', false);
                        txt = char(strjoin(parts(~cellfun('isempty',parts)), ' '));
                    elseif isfield(msg,'content') && ischar(msg.content)
                        txt = char(msg.content);
                    end
                end
            else
                reqData = struct('model',visionModel,'prompt',prompt,'images',{{base64Img}}, ...
                    'stream',false,'options',struct('temperature',temp,'num_predict',maxTokens));
                resp = webwrite(localApiUrl, reqData, httpOptions);
                txt = char(resp.response);
            end
            txt = char(strtrim(txt));
        end

        % -------------------------------------------------------------------------
        function compositeImg = buildClassificationGrid(obj, queryImg, previewImgs, winnerLabel)
            % BUILDCLASSIFICATIONGRID
            %   Renders query + candidates side-by-side, matching the evaluation
            %   module's buildComparisonGrid() but with an added green border on
            %   the winner tile.
            %
            %   queryImg    – uint8 RGB of query image
            %   previewImgs – cell array of preview structs (.image .label .similarity .rank)
            %   winnerLabel – rock type string decided by LLM ('' = no winner yet)

            nCandidates = numel(previewImgs);
            nTiles      = nCandidates + 1;

            tileW   = 260;  tileH   = 260;
            hPad    = 14;
            vPadTop = 8;
            labelH  = 60;
            vPadBot = 6;
            figW    = nTiles * tileW + (nTiles + 1) * hPad;
            figH    = vPadTop + tileH + labelH + vPadBot;

            fh = figure('Visible','off','Units','pixels', ...
                'Position',[0 0 figW figH], ...
                'Color',[0.10 0.10 0.12], ...
                'PaperPositionMode','auto','InvertHardcopy','off');

            for ti = 0 : nCandidates

                xLeft = (hPad + ti * (tileW + hPad)) / figW;
                yBot  = (labelH + vPadBot) / figH;
                axW   = tileW / figW;
                axH   = tileH / figH;

                ax = axes('Parent',fh,'Units','normalized', ...
                    'Position',[xLeft yBot axW axH], ...
                    'XTick',[],'YTick',[],'Box','on');

                if ti == 0
                    % ── Query tile ────────────────────────────────────────────────
                    img          = queryImg;
                    borderClr    = [0.95 0.13 0.13];   % vivid red
                    labelTxt     = 'QUERY';
                    labelFontClr = [1.00 0.76 0.72];
                else
                    p   = previewImgs{ti};
                    img = p.image;

                    % Winner gets green border; others get blue
                    isWinner = ~isempty(winnerLabel) && ...
                        obj.classifLabelsMatch(lower(strtrim(p.label)), lower(strtrim(winnerLabel)));

                    if isWinner
                        borderClr    = [0.10 0.90 0.10];   % vivid green
                        labelFontClr = [0.70 1.00 0.70];
                        winMark      = ' ✓';
                    else
                        borderClr    = [0.18 0.50 0.95];   % vivid blue
                        labelFontClr = [0.72 0.88 1.00];
                        winMark      = '';
                    end
                    labelTxt = sprintf('#%d  %s%s\nsim = %.3f', ...
                        ti, p.label, winMark, p.similarity);
                end

                if isempty(img)
                    img = uint8(55 * ones(tileH, tileW, 3));
                end

                imshow(img, 'Parent', ax);
                ax.XColor    = borderClr;
                ax.YColor    = borderClr;
                ax.LineWidth = 3.5;
                ax.Box       = 'on';

                annotation(fh, 'textbox', ...
                    [xLeft, vPadBot/figH, axW, labelH/figH], ...
                    'String',              labelTxt,      ...
                    'HorizontalAlignment', 'center',      ...
                    'VerticalAlignment',   'middle',      ...
                    'FontSize',            9.5,           ...
                    'FontWeight',          'bold',        ...
                    'FontName',            'Arial',       ...
                    'Color',               labelFontClr,  ...
                    'BackgroundColor',     'none',        ...
                    'EdgeColor',           'none',        ...
                    'Interpreter',         'none',        ...
                    'FitBoxToText',        'off');
            end

            drawnow('nocallbacks');
            frame        = getframe(fh);
            compositeImg = frame.cdata;
            close(fh);
        end

        function colorHist = extractColorHistogram(~, imagePath)
            img = fmReadImage(imagePath);

            % ── Save alpha mask BEFORE compositing ──────────────────────────────
            % Transparent pixels must be excluded — compositing them on white creates
            % fake white rock-pixels that corrupt the color histogram.
            hasAlpha = (size(img, 3) == 4);
            if hasAlpha
                rawAlpha    = img(:,:,4);            % uint8 alpha channel
                alpha_dbl   = double(rawAlpha) / 255;
                rgb_dbl     = double(img(:,:,1:3));
                % Composite on white only for HSV conversion (visualization),
                % but keep the original alpha mask for histogram gating.
                img         = uint8(rgb_dbl .* alpha_dbl + 255 .* (1 - alpha_dbl));
            elseif size(img, 3) == 1
                img = repmat(img, [1 1 3]);
            end

            img    = imresize(img, [128 128], 'bilinear');
            hsvImg = rgb2hsv(im2double(img));

            hBins = 32; sBins = 6; vBins = 4;

            % ── Rock mask: prefer alpha, fall back to dark-bg heuristic ─────────
            if hasAlpha
                % Resize alpha mask to match the resized image
                alphaMaskR = imresize(rawAlpha, [128 128], 'nearest');
                rockMask   = alphaMaskR > 30;           % threshold: > ~12% opacity = rock
                validFrac  = sum(rockMask(:)) / numel(rockMask);
                if validFrac < 0.10                     % extreme case: nearly all transparent
                    rockMask = true(128, 128);
                end
            else
                % No alpha — use HSV heuristic to exclude dark/near-black background
                bgMask   = (hsvImg(:,:,3) < 0.12) & (hsvImg(:,:,2) < 0.15);
                rockMask = ~bgMask;
                validFrac = sum(rockMask(:)) / numel(rockMask);
                if validFrac < 0.25
                    rockMask = true(size(bgMask));
                end
            end

            H_ch = hsvImg(:,:,1);
            S_ch = hsvImg(:,:,2);
            V_ch = hsvImg(:,:,3);

            H_rock = min(floor(H_ch(rockMask) * hBins) + 1, hBins);
            S_rock = min(floor(S_ch(rockMask) * sBins) + 1, sBins);
            V_rock = min(floor(V_ch(rockMask) * vBins) + 1, vBins);

            hist3D     = accumarray([H_rock(:), S_rock(:), V_rock(:)], 1, [hBins, sBins, vBins]);
            globalHist = double(hist3D(:)');
            n = norm(globalHist);
            if n > 1e-10, globalHist = globalHist / n;
            else, globalHist = zeros(1, hBins * sBins * vBins); end

            % ── Spatial 2×2 grid (pattern-aware) — rock pixels only ─────────────
            [rows, cols, ~] = size(hsvImg);
            rMid = floor(rows / 2);
            cMid = floor(cols  / 2);

            quadrants = {
                [1, rMid,      1, cMid     ];
                [1, rMid,      cMid+1, cols];
                [rMid+1, rows, 1, cMid     ];
                [rMid+1, rows, cMid+1, cols]
                };

            spatialHist = zeros(1, 4 * hBins * sBins * vBins);
            for qi = 1:4
                r1 = quadrants{qi}(1); r2 = quadrants{qi}(2);
                c1 = quadrants{qi}(3); c2 = quadrants{qi}(4);

                qMask = rockMask(r1:r2, c1:c2);
                qH    = H_ch(r1:r2, c1:c2);
                qS    = S_ch(r1:r2, c1:c2);
                qV    = V_ch(r1:r2, c1:c2);

                if sum(qMask(:)) < 50
                    qMask = true(size(qMask));
                end

                Hq = min(floor(qH(qMask) * hBins) + 1, hBins);
                Sq = min(floor(qS(qMask) * sBins) + 1, sBins);
                Vq = min(floor(qV(qMask) * vBins) + 1, vBins);

                h3 = accumarray([Hq(:), Sq(:), Vq(:)], 1, [hBins, sBins, vBins]);
                h3 = double(h3(:)');
                ng = norm(h3);
                if ng > 1e-10, h3 = h3 / ng;
                else, h3 = zeros(1, hBins * sBins * vBins); end

                spatialHist((qi-1)*hBins*sBins*vBins + 1 : qi*hBins*sBins*vBins) = h3;
            end

            % 70% global color identity + 30% spatial pattern
            % (color identity is more reliable than spatial distribution across different
            %  capture distances and lighting conditions)
            colorHist = [0.70 * globalHist, 0.30 * spatialHist];
            n = norm(colorHist);
            if n > 1e-10, colorHist = colorHist / n;
            else, colorHist = zeros(1, numel(colorHist)); end
        end


        % =====================================================================
        % MULTI-CNN RETRIEVAL METHODS
        % Added alongside existing single-CNN pipeline; all existing methods
        % remain completely unchanged.
        % =====================================================================

        function embedding = extractFeatureWithModel(obj, imagePath, targetModelName)
            % Blended embedding using a different CNN model, inheriting obj.colorWeight.
            try
                tmpMod             = RockClassificationModule(targetModelName, []);
                tmpMod.colorWeight = obj.colorWeight;
                embedding          = tmpMod.extractFeature(imagePath);
            catch ME
                error('extractFeatureWithModel: failed for "%s" on "%s":\n%s', ...
                    targetModelName, imagePath, ME.message);
            end
        end

        function buildMultiCNNIndex(obj, activeModelNames, progressFcn)
            % BUILDMULTICNNINDEX
            %   Builds one kd-tree index per active CNN model, stored in
            %   obj.searchIndices (containers.Map).  obj.searchIndex and
            %   all other existing properties are NEVER modified.
            %
            %   Each database sample must have a cnn_embeddings sub-struct
            %   with a field for each model (populated by processRockSample
            %   or addRockSample).  Samples without the field are silently
            %   skipped — old databases fall back gracefully.
            %
            %   Input
            %     activeModelNames – cell array of model name strings

            if nargin < 3, progressFcn = []; end
            haveProg = ~isempty(progressFcn) && isa(progressFcn, 'function_handle');

            if nargin < 2 || isempty(activeModelNames)
                warning('RockClassificationModule:buildMultiCNNIndex', ...
                    'No active models specified — multi-CNN index not built.');
                return;
            end
            if isempty(obj.rockDatabase)
                error('Rock database is empty. Add samples first.');
            end

            obj.activeModels  = activeModelNames;
            obj.searchIndices = containers.Map('KeyType','char','ValueType','any');

            nM = numel(activeModelNames);
            for mi = 1:nM
                modelName_ = lower(strtrim(activeModelNames{mi}));

                if haveProg
                    try
                        progressFcn((mi - 1) / nM, ...
                            sprintf('Building index %d/%d: %s …', mi, nM, modelName_));
                    catch
                    end
                end

                % Gather database indices that have an embedding for this model
                hasEmb = cellfun(@(s) ...
                    isfield(s,'cnn_embeddings') && isstruct(s.cnn_embeddings) && ...
                    isfield(s.cnn_embeddings, modelName_) && ...
                    ~isempty(s.cnn_embeddings.(modelName_)), ...
                    obj.rockDatabase);
                modelDbIdx = find(hasEmb);

                if isempty(modelDbIdx)
                    warning('RockClassificationModule:buildMultiCNNIndex', ...
                        ['No cnn_embeddings.%s found in database — ' ...
                        'skipping model. Run Build Index in Multi mode to populate.'], ...
                        modelName_);
                    continue;
                end

                % Assemble embedding matrix
                embDim = numel(obj.rockDatabase{modelDbIdx(1)}.cnn_embeddings.(modelName_));
                embMat = zeros(numel(modelDbIdx), embDim);
                for i = 1:numel(modelDbIdx)
                    embMat(i,:) = obj.rockDatabase{modelDbIdx(i)}.cnn_embeddings.(modelName_);
                end

                % Build exhaustive kd-tree and store with its index map
                idx_struct.searcher = createns(embMat, ...
                    'NSMethod','exhaustive','Distance','euclidean');
                idx_struct.dbIndices = modelDbIdx;   % maps row → rockDatabase index

                obj.searchIndices(modelName_) = idx_struct;
                fprintf('[Multi-CNN] Index built for %-12s: %d samples\n', ...
                    modelName_, numel(modelDbIdx));
            end
        end

        function retrievedSamples = retrieveMultiCNN(obj, queryImagePath, K)
            % RETRIEVEMULTICNN
            %   Queries every model's per-model kd-tree, then fuses the
            %   ranked lists with Reciprocal Rank Fusion (RRF) via the
            %   existing mergeRetrievalResults() — identical to dual-stream
            %   fusion.  All downstream steps receive a standard cell array
            %   of retrieval structs, identical in shape to retrieveSimilar().
            %
            %   Falls back to retrieveSimilar() with a warning when the
            %   multi-CNN index is absent or when every model query fails.
            %
            %   Inputs
            %     queryImagePath – path to the query image
            %     K              – final number of results to return
            %   Output
            %     retrievedSamples – K×1 cell array of retrieval structs

            if nargin < 3, K = 3; end

            if ~obj.isInitialized
                error('RockClassificationModule:retrieveMultiCNN', ...
                    'Search index not built. Call buildSearchIndex() first.');
            end

            % ── Fallback guard ─────────────────────────────────────────────
            if isempty(obj.searchIndices) || obj.searchIndices.Count == 0
                warning('RockClassificationModule:retrieveMultiCNN', ...
                    ['Multi-CNN indices not built — falling back to single-CNN. ' ...
                    'Build the index in Multi-CNN mode to enable multi-model fusion.']);
                retrievedSamples = obj.retrieveSimilar(queryImagePath, K);
                return;
            end

            modelNames_ = obj.searchIndices.keys();
            perModelResults = {};   % one cell per model that succeeds

            for mi = 1:numel(modelNames_)
                modelName_ = modelNames_{mi};
                idx_struct = obj.searchIndices(modelName_);
                searcher_  = idx_struct.searcher;
                dbIndices_ = idx_struct.dbIndices;

                maxAvail_ = numel(dbIndices_);
                kThis_    = min(K, maxAvail_);
                if kThis_ < 1, continue; end

                try
                    queryEmb_ = obj.extractFeatureWithModel(queryImagePath, modelName_);
                    [idxInIdx_, dists_] = knnsearch(searcher_, queryEmb_, 'K', kThis_);
                    sims_ = max(0, 1 - dists_.^2 / 2);

                    res_ = cell(kThis_, 1);
                    for i = 1:kThis_
                        dbIdx_ = dbIndices_(idxInIdx_(i));
                        res_{i} = struct( ...
                            'sample',     obj.rockDatabase{dbIdx_}, ...
                            'similarity', sims_(i), ...
                            'distance',   dists_(i), ...
                            'rank',       i);
                    end
                    perModelResults{end+1} = res_;

                catch ME_r
                    warning('RockClassificationModule:retrieveMultiCNN', ...
                        'Retrieval failed for model "%s": %s — skipping.', ...
                        modelName_, ME_r.message);
                end
            end

            % ── All models failed ─────────────────────────────────────────
            if isempty(perModelResults)
                warning('RockClassificationModule:retrieveMultiCNN', ...
                    'All multi-CNN model queries failed — falling back to single-CNN.');
                retrievedSamples = obj.retrieveSimilar(queryImagePath, K);
                return;
            end

            % ── Single model — no fusion needed ───────────────────────────
            if numel(perModelResults) == 1
                retrievedSamples = perModelResults{1}(1:min(K, numel(perModelResults{1})));
                return;
            end

            % ── Multi-model RRF fusion (iterative pairwise merge) ─────────
            % mergeRetrievalResults() treats arg1 as the "visual" list and
            % arg2 as the "semantic" list — both contribute to RRF equally.
            fused_ = perModelResults{1};
            for mi = 2:numel(perModelResults)
                fused_ = obj.mergeRetrievalResults(fused_, perModelResults{mi}, K);
            end
            retrievedSamples = fused_;
        end

        function setColorWeight(obj, w, progressFcn)
            % Change the CNN/color blend and refresh kd-trees (no image extraction).
            % Samples without cnn_only/color_only fields keep their legacy values
            % and are reported via the rebuildBlendedCache counts.
            % progressFcn (optional) is forwarded to rebuildBlendedCache so a
            % caller can drive a progress bar; omit it for a silent run.
            if nargin < 3, progressFcn = []; end
            if ~isnumeric(w) || ~isscalar(w) || w < 0 || w > 1
                error('setColorWeight: w must be a scalar in [0, 1].');
            end
            oldW = obj.colorWeight;
            obj.colorWeight = w;
            [nU, nL, ~] = obj.rebuildBlendedCache(true, progressFcn);
            fprintf('Color weight %.3f → %.3f.  Re-blended: %d  |  legacy untouched: %d\n', ...
                oldW, w, nU, nL);
        end

        function cnnVec = extractCNNOnly(obj, imagePath)
            % Pure, L2-normalized CNN feature vector for obj.modelName. No color.
            img     = single(obj.preprocessForCNN(imagePath));
            rawActs = activations(obj.featureExtractor, img, obj.featureLayer, ...
                'OutputAs', 'channels');
            rawActs = squeeze(rawActs);
            sz = size(rawActs);
            if numel(sz) == 3 && (sz(1) > 1 || sz(2) > 1)
                pooled = mean(mean(rawActs, 1), 2);
                cnnVec = double(pooled(:)');
            else
                cnnVec = double(rawActs(:)');
            end
            n = norm(cnnVec);
            if n > 1e-10
                cnnVec = cnnVec / n;
            else
                cnnVec = zeros(1, numel(cnnVec));
            end
        end

        function [cnnVec, colorVec] = extractFeatureComponents(obj, imagePath)
            % CNN and HSV color histogram extracted as SEPARATE L2-normalized vectors.
            % Used by processRockSample / addRockSample so they can be stored
            % independently and re-blended later at any colorWeight.
            cnnVec = obj.extractCNNOnly(imagePath);
            try
                colorVec = obj.extractColorHistogram(imagePath);
                n = norm(colorVec);
                if n > 1e-10, colorVec = colorVec / n; end
            catch
                colorVec = zeros(1, 32 * 6 * 4 * 5);   % matches extractColorHistogram dim
            end
        end

        function blended = composeBlended(~, cnnVec, colorVec, weight)
            % Concatenate weighted CNN and color, then L2-normalize. Dimension is
            % constant (numel(cnnVec)+numel(colorVec)) regardless of weight.
            blended = [(1 - weight) * cnnVec, weight * colorVec];
            n = norm(blended);
            if n > 1e-10
                blended = blended / n;
            end
        end

        function s = normalizeText(~, v)
            % Coerce a label/notes value into a single char row vector.
            %
            % CRITICAL: uitextarea returns a CELL array (one char row per line)
            % and uieditfield may return a string. If such a value is passed
            % straight into struct(), MATLAB expands it into a struct ARRAY (one
            % element per cell), corrupting the sample so later code like
            % length(sample.embedding) errors with "Too many input arguments".
            % Normalising here guarantees every sample is a scalar struct.
            if isempty(v)
                s = '';
            elseif iscell(v)
                rows = cellfun(@(x) char(string(x)), v(:)', 'UniformOutput', false);
                s = strjoin(rows, newline);
            elseif isstring(v)
                s = char(strjoin(v(:)', newline));
            elseif ischar(v)
                if size(v, 1) > 1
                    s = strjoin(cellstr(v)', newline);   % char matrix → join rows
                else
                    s = v;
                end
            else
                s = char(string(v));
            end
        end

        function tf = isManualSample(~, sample)
            % A sample is "manual" when it was added via Add Samples (the user
            % typed the Rock Type and Geological Notes). For these, the notes ARE
            % the description and the vision LLM is never used. Samples imported
            % from a folder are 'batch'; legacy samples (no source field) are
            % treated as batch to preserve the original behaviour.
            tf = isstruct(sample) && isscalar(sample) && ...
                isfield(sample, 'source') && strcmp(sample.source, 'manual');
        end

        function cnnVec = extractCNNOnlyWithModel(~, imagePath, targetModelName)
            % CNN-only extraction with a DIFFERENT model. Used by multi-CNN build
            % to add extra-model embeddings without re-running color extraction
            % (color is identical across CNN models).
            try
                tmpMod = RockClassificationModule(targetModelName, []);
                cnnVec = tmpMod.extractCNNOnly(imagePath);
            catch ME
                error('extractCNNOnlyWithModel: failed for "%s" on "%s":\n%s', ...
                    targetModelName, imagePath, ME.message);
            end
        end

        function [nUpdated, nLegacy, nMissing] = rebuildBlendedCache(obj, verbose, progressFcn)
            % Re-compose every blended-cache field (embedding, cnn_features,
            % cnn_embeddings.<model>) from cnn_only and color_only using
            % obj.colorWeight. NO image extraction is performed.
            % Samples that only have legacy fused embeddings are kept untouched.
            %
            % progressFcn (optional) — a handle called as progressFcn(frac, msg)
            % with frac in [0,1] so a caller can drive a progress bar. The
            % per-sample loop spans [0, 0.90]; the kd-tree rebuild spans the
            % remainder. Omit it (legacy callers) for the original silent run.
            if nargin < 2, verbose = false; end
            if nargin < 3, progressFcn = []; end
            haveProg = ~isempty(progressFcn) && isa(progressFcn, 'function_handle');
            nUpdated = 0;  nLegacy = 0;  nMissing = 0;
            seedModel = lower(obj.modelName);

            nSamples    = length(obj.rockDatabase);
            reportEvery = max(1, floor(nSamples / 80));   % ~80 smooth updates

            % The re-blend loop occupies [0, 0.55] of the bar; the kd-tree
            % rebuild below occupies the remaining [0.55, 1.0] (it is the slow
            % step on large multi-CNN databases and is reported per model).
            for i = 1:nSamples
                if haveProg && (mod(i, reportEvery) == 0 || i == nSamples)
                    try
                        progressFcn(0.55 * (i / nSamples), ...
                            sprintf('Re-blending sample %d / %d …', i, nSamples));
                    catch
                    end
                end

                s = obj.rockDatabase{i};
                hasColor    = isfield(s,'color_only') && ~isempty(s.color_only);
                hasCNNStore = isfield(s,'cnn_only')   && isstruct(s.cnn_only);

                if ~hasColor || ~hasCNNStore
                    if isfield(s,'embedding') && ~isempty(s.embedding)
                        nLegacy = nLegacy + 1;
                    else
                        nMissing = nMissing + 1;
                    end
                    continue;
                end

                if isfield(s.cnn_only, seedModel) && ~isempty(s.cnn_only.(seedModel))
                    s.embedding    = obj.composeBlended( ...
                        s.cnn_only.(seedModel), s.color_only, obj.colorWeight);
                    s.cnn_features = s.embedding;
                end

                if ~isfield(s,'cnn_embeddings') || ~isstruct(s.cnn_embeddings)
                    s.cnn_embeddings = struct();
                end
                fn = fieldnames(s.cnn_only);
                for k = 1:length(fn)
                    mdl = fn{k};
                    if ~isempty(s.cnn_only.(mdl))
                        s.cnn_embeddings.(mdl) = obj.composeBlended( ...
                            s.cnn_only.(mdl), s.color_only, obj.colorWeight);
                    end
                end

                obj.rockDatabase{i} = s;
                nUpdated = nUpdated + 1;
            end

            if verbose
                fprintf(['[rebuildBlendedCache] re-blended: %d  |  legacy kept: %d  ' ...
                    '|  no embeddings: %d  |  weight=%.3f\n'], ...
                    nUpdated, nLegacy, nMissing, obj.colorWeight);
            end

            % Refresh kd-trees so retrieval sees the new blend. This is the slow
            % step on large databases, so it gets the bulk of the bar [0.55, 1.0].
            if obj.isInitialized
                if haveProg
                    try, progressFcn(0.58, 'Building search index …'); catch, end
                end
                try, obj.buildSearchIndex(); catch, end

                if ~isempty(obj.searchIndices) && obj.searchIndices.Count > 0 && ...
                        ~isempty(obj.activeModels)
                    % Map the per-model build progress into [0.65, 0.99].
                    if haveProg
                        idxProg = @(f, m) progressFcn(0.65 + 0.34 * max(0, min(1, f)), m);
                    else
                        idxProg = [];
                    end
                    try, obj.buildMultiCNNIndex(obj.activeModels, idxProg); catch, end
                end
            end

            if haveProg
                try, progressFcn(1.0, 'Done.'); catch, end
            end
        end


    end % end methods

    methods (Access = private)

        function [parsedResult, rawText] = runVisualRankingClassification(obj, ...
                imagePath, fusedResults, ...
                apiType, localApiUrl, cloudApiUrl, apiKey, ...
                modelName, httpOptions, modelOptions, rockReferenceImageCount, ...
                queryDescription, visionImageMode)

            if nargin < 12, queryDescription = ''; end
            if nargin < 13 || isempty(visionImageMode)
                visionImageMode = 'Individual images';
            end

            % DIAGNOSTIC — this is the ONLY place retrieved samples are sent to the
            % LLM. It must NEVER run in Pure CNN mode. If you see this red line in
            % the Command Window during a Pure CNN evaluation, the LLM is being
            % invoked wrongly (and the most likely cause is a stale class loaded in
            % the session — run "clear classes" and re-launch the app).
            fprintf(2, '[LLM-RANKING] sending %d retrieved sample(s) to the LLM for: %s\n', ...
                length(fusedResults), imagePath);

            % Determine candidate count
            maxCandidates = min(rockReferenceImageCount, length(fusedResults));
            if maxCandidates < 1
                maxCandidates = min(3, length(fusedResults));
            end

            % Encode query image
            [queryB64, queryMime] = obj.classifEncodeImage(imagePath);
            if isempty(queryB64)
                error('RockClassificationModule:runVisualRankingClassification', ...
                    'Cannot encode query image: %s', imagePath);
            end

            % Load candidate images — labels kept server-side only
            candidates = struct('b64',{}, 'mime',{}, 'label',{}, 'similarity',{}, 'rank',{}, 'llm_description',{});
            for i = 1:maxCandidates
                sample = fusedResults{i}.sample;
                [b64, mime] = obj.classifLoadCandidateImage(sample);
                if ~isempty(b64)
                    candidates(end+1).b64        = b64;       %#ok<AGROW>
                    candidates(end).mime         = mime;
                    candidates(end).label        = lower(strtrim(char(sample.label)));
                    candidates(end).similarity   = fusedResults{i}.similarity;
                    candidates(end).rank         = i;
                    if isfield(sample,'llm_description') && ~isempty(strtrim(sample.llm_description))
                        candidates(end).llm_description = strtrim(sample.llm_description);
                    else
                        candidates(end).llm_description = '';
                    end
                end
            end

            % ── Compute color-only similarity for each candidate ─────────────────
            try
                queryFull = obj.extractFeature(imagePath);
                cnnDims = containers.Map(...
                    {'resnet50','resnet18','vgg16','vgg19','googlenet'}, ...
                    {2048, 512, 4096, 4096, 1024});
                if isKey(cnnDims, lower(obj.modelName))
                    cnnDim = cnnDims(lower(obj.modelName));
                else
                    cnnDim = 2048;
                end
                colorDim  = numel(queryFull) - cnnDim;
                if colorDim > 0 && colorDim <= numel(queryFull)
                    queryColorPart = queryFull(cnnDim+1 : end);
                    for ci = 1:length(candidates)
                        try
                            samp = fusedResults{candidates(ci).rank}.sample;
                            if ~isempty(samp.embedding) && numel(samp.embedding) == numel(queryFull)
                                candColorPart = samp.embedding(cnnDim+1 : end);
                                candidates(ci).colorSim = max(0, dot(queryColorPart, candColorPart) / ...
                                    max(norm(queryColorPart)*norm(candColorPart), 1e-10));
                            else
                                candidates(ci).colorSim = NaN;
                            end
                        catch
                            candidates(ci).colorSim = NaN;
                        end
                    end
                else
                    for ci = 1:length(candidates)
                        candidates(ci).colorSim = NaN;
                    end
                end
            catch
                for ci = 1:length(candidates)
                    candidates(ci).colorSim = NaN;
                end
            end

            if isempty(candidates)
                warning('RockClassificationModule:runVisualRankingClassification', ...
                    'No candidate images loaded — CNN top-1 fallback.');
                parsedResult = obj.classifFallbackCNNTop1(fusedResults);
                rawText      = '(fallback — no candidates loaded)';
                return;
            end

            nCandidates = length(candidates);

            % Build prompt (pass queryDescription for process-indicator context)
            textPrompt = obj.buildVisualRankingPromptForClassif(candidates, queryDescription);

            % Call vision API — pass visionImageMode for individual vs composite delivery
            rawText = obj.classifCallVisionAPI(modelName, textPrompt, ...
                queryB64, queryMime, candidates, ...
                apiType, localApiUrl, cloudApiUrl, apiKey, httpOptions, modelOptions, ...
                visionImageMode);

            % Parse response
            parsedResult = obj.classifParseLLMResponse(rawText, nCandidates);

            % Three-tier label resolution
            resolved = false;

            % Tier A: candidate number
            if parsedResult.candidateNumber >= 1 && parsedResult.candidateNumber <= nCandidates
                idx = parsedResult.candidateNumber;
                parsedResult.rockType = candidates(idx).label;
                if isnan(parsedResult.probability)
                    parsedResult.probability = candidates(idx).similarity;
                end
                resolved = true;

                % Tier B: named rock type → fuzzy match, best by color similarity
            elseif ~strcmp(parsedResult.rockType, '__PARSE_FAILED__')
                bestCI    = 0;
                bestScore = -Inf;
                for ci = 1:nCandidates
                    if obj.classifLabelsMatch(parsedResult.rockType, candidates(ci).label)
                        if isfield(candidates,'colorSim') && ~isnan(candidates(ci).colorSim)
                            score = candidates(ci).colorSim;
                        else
                            score = candidates(ci).similarity;
                        end;
                        if score > bestScore
                            bestScore = score;
                            bestCI    = ci;
                        end
                    end
                end
                if bestCI > 0
                    parsedResult.rockType = candidates(bestCI).label;
                    if isnan(parsedResult.probability)
                        parsedResult.probability = candidates(bestCI).similarity;
                    end
                    resolved = true;
                else
                    warning('RockClassificationModule:runVisualRankingClassification', ...
                        'LLM named "%s" not in candidate list — CNN top-1 fallback.', ...
                        parsedResult.rockType);
                end
            end

            % Tier C: CNN top-1 fallback
            if ~resolved
                warning('RockClassificationModule:runVisualRankingClassification', ...
                    'Could not resolve LLM response — CNN top-1 fallback.\nRaw (300 chars): %s', ...
                    rawText(1:min(300,length(rawText))));
                parsedResult = obj.classifFallbackCNNTop1(fusedResults);
            end
        end

        % -------------------------------------------------------------------------
        function prompt = buildVisualRankingPromptForClassif(~, candidates, queryDescription)
            if nargin < 3, queryDescription = ''; end

            candLines = '';
            for i = 1:length(candidates)
                if isfield(candidates, 'colorSim') && ~isnan(candidates(i).colorSim)
                    candLines = sprintf('%s  • Image %d = Candidate #%d  [Color similarity: %.3f]\n', ...
                        candLines, i+1, i, candidates(i).colorSim);
                else
                    candLines = sprintf('%s  • Image %d = Candidate #%d\n', candLines, i+1, i);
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
            for i = 1:length(candidates)
                if isfield(candidates,'llm_description') && ~isempty(strtrim(candidates(i).llm_description))
                    if isempty(descSection)
                        descSection = ['=== CANDIDATE VISUAL PROFILES (database records — no rock names) ===\n' ...
                            'Compare these stored descriptions against the query description above\n' ...
                            'AND your direct visual comparison of the images:\n\n'];
                    end
                    descSection = sprintf('%sCandidate #%d:\n  %s\n\n', ...
                        descSection, i, strtrim(candidates(i).llm_description));
                end
            end

            fullContext = [contextSection descSection];

            prompt = sprintf([ ...
                'You are performing a VISUAL rock identification task.\n\n' ...
                'IMAGES PROVIDED:\n' ...
                '  • Image 1 = QUERY: the unknown rock sample to identify\n' ...
                '%s\n' ...
                '%s' ...
                '=== MANDATORY STEP 1: COLOR MATCH (eliminates wrong candidates) ===\n' ...
                'BEFORE doing anything else, look only at COLOR in Image 1 (QUERY):\n' ...
                '  Q1. Overall brightness: light / medium / dark?\n' ...
                '  Q2. Dominant hue: white / beige / grey / brown / black / green / red / other?\n' ...
                '  Q3. Two-tone pattern? e.g. light base with dark specks, or banded?\n\n' ...
                'For EACH candidate image, ask: does its overall color match Q1, Q2, Q3?\n' ...
                '  → If a candidate''s color does NOT match on ANY of Q1/Q2/Q3: ELIMINATE IT.\n' ...
                '  → The Color similarity scores above are pre-computed — use them as supporting\n' ...
                '    evidence. A lower score = worse color match = stronger reason to eliminate.\n' ...
                '  → A candidate that looks darker, lighter, or a different hue than the QUERY\n' ...
                '    must be eliminated even if it is Candidate #1.\n\n' ...
                '=== STEP 2: PATTERN SELECTION (among color-survivors only) ===\n' ...
                'Among candidates that PASSED Step 1, choose the one whose SURFACE PATTERN\n' ...
                'best matches the QUERY:\n' ...
                '  - Speckle or crystal density and size distribution\n' ...
                '  - Banding, layering, or veining present / absent\n' ...
                '  - Uniform vs. heterogeneous mineral distribution\n\n' ...
                '=== STEP 3: DESCRIPTION MATCH (decisive when colour + pattern do not separate) ===\n' ...
                'Compare the QUERY description against each surviving candidate''s stored description above.\n' ...
                'Weigh DISTINGUISHING features that colour alone cannot show:\n' ...
                '  - foliation / banding / layering   vs   massive / uniform fabric\n' ...
                '  - the mineral assemblage actually named (e.g. quartz+feldspar+mica vs calcite-only)\n' ...
                '  - structures: veins, vugs, interlocking crystals, fine matrix with larger crystals\n' ...
                'Prefer the candidate whose DESCRIBED features best match the QUERY description.\n\n' ...
                '=== STEP 4: TEXTURE TIE-BREAKER (only if still tied) ===\n' ...
                '  - Granular / glassy / foliated / massive / vesicular / porphyritic\n\n' ...
                'ABSOLUTE RULES:\n' ...
                '  ✗ Do NOT name any rock type or mineral name.\n' ...
                '  ✗ Do NOT pick a candidate just because it has a higher rank number or appears first.\n' ...
                '  ✗ GRAIN SIZE is UNRELIABLE — images were taken at different distances. IGNORE IT.\n' ...
                '  ✓ COLOR is the primary criterion. Wrong color = automatic elimination.\n' ...
                '  ✓ If ALL candidates share the same color as the QUERY, proceed to Step 2.\n' ...
                '  ✓ If you eliminate all but one candidate in Step 1, that candidate is the answer.\n\n' ...
                'RESPOND IN THIS EXACT FORMAT — nothing else:\n' ...
                '**ELIMINATED:** [list candidate numbers eliminated in Step 1, e.g. "#1, #3" or "none"]\n' ...
                '**CANDIDATE NUMBER:** [integer between 1 and %d]\n' ...
                '**PROBABILITY:** [integer 0-100]%%\n' ...
                '**CONFIDENCE:** [Low / Medium / High]\n' ...
                '**REASON:** [(1) why you eliminated each candidate by color; (2) why the chosen candidate\n' ...
                'best matches color+pattern of the QUERY]\n'], ...
                candLines, fullContext, length(candidates));
        end

        % -------------------------------------------------------------------------
        function rawText = classifCallVisionAPI(obj, modelName, textPrompt, ...
                queryB64, queryMime, candidates, ...
                apiType, localApiUrl, cloudApiUrl, apiKey, httpOptions, modelOptions, visionImageMode)

            if nargin < 13 || isempty(visionImageMode)
                visionImageMode = 'Individual images';
            end

            opts          = modelOptions;
            nCands_       = length(candidates);
            useIndividual = strcmp(visionImageMode, 'Individual images');

            % ── Pre-build composite grid if requested ─────────────────────────────
            % Mirrors callVisionAPILocal in the main GUI (Composite grid branch).
            compositeB64__ = '';
            layoutPrefix__ = '';
            if ~useIndividual
                try
                    queryImgRC__ = obj.classifDecodeB64ToImg(queryB64);
                    candPrevs__  = cell(nCands_, 1);
                    for ci__ = 1:nCands_
                        candPrevs__{ci__} = struct( ...
                            'image',      obj.classifDecodeB64ToImg(candidates(ci__).b64), ...
                            'label',      candidates(ci__).label, ...
                            'similarity', candidates(ci__).similarity, ...
                            'rank',       ci__);
                    end
                    % Build composite: no winner label (forLLM intent — avoids biasing LLM)
                    compositeGrid__ = obj.buildClassificationGrid(queryImgRC__, candPrevs__, '');
                    tmpF__ = [tempname '.jpg'];
                    imwrite(compositeGrid__, tmpF__, 'jpeg', 'Quality', 92);
                    fid__  = fopen(tmpF__, 'rb');
                    compositeB64__ = char(matlab.net.base64encode(fread(fid__, inf, '*uint8')));
                    fclose(fid__); delete(tmpF__);
                    layoutPrefix__ = sprintf([ ...
                        'IMPORTANT — IMAGE FORMAT: You are seeing ONE composite image.\n' ...
                        'LAYOUT: The LEFT tile (red border) is the QUERY.\n' ...
                        'The RIGHT %d tiles (blue borders) are Candidates #1 to #%d, left to right.\n' ...
                        '"Image N" references map as:\n' ...
                        '  Image 1 = QUERY tile, Image 2 = Candidate #1 tile, etc.\n\n'], ...
                        nCands_, nCands_);
                catch ME_comp
                    warning('RockClassificationModule:classifCallVisionAPI', ...
                        'Composite grid build failed (%s) — falling back to individual images.', ...
                        ME_comp.message);
                    useIndividual = true;
                    compositeB64__ = '';
                end
            end

            % ── CLOUD API ─────────────────────────────────────────────────────────
            if strcmp(apiType, 'cloud')
                if useIndividual
                    % Cloud | Individual: one image_url per image
                    contentParts    = {};
                    contentParts{1} = struct('type','text','text',textPrompt);
                    contentParts{end+1} = struct('type','image_url','image_url', ...
                        struct('url', ['data:' queryMime ';base64,' queryB64]));
                    for i = 1:nCands_
                        contentParts{end+1} = struct('type','image_url','image_url', ...
                            struct('url', ['data:' candidates(i).mime ';base64,' candidates(i).b64]));
                    end
                else
                    % Cloud | Composite: single stitched grid image
                    dataUrl = ['data:image/jpeg;base64,' compositeB64__];
                    contentParts = { ...
                        struct('type','text','text',[layoutPrefix__ textPrompt]), ...
                        struct('type','image_url','image_url',struct('url',dataUrl))};
                end

                msgCell = {struct('role','user','content',{contentParts})};
                reqData = struct('model', modelName, 'messages', {msgCell}, ...
                    'stream', false, ...
                    'temperature', opts.temperature, ...
                    'top_p',       opts.top_p, ...
                    'max_tokens',  512);

                httpOpts = weboptions('MediaType','application/json', ...
                    'RequestMethod','post','ArrayFormat','json', ...
                    'HeaderFields',{'Authorization',['Bearer ' apiKey]}, ...
                    'Timeout',300);
                try
                    resp = webwrite(cloudApiUrl, reqData, httpOpts);
                catch ME
                    error('RockClassificationModule:classifCallVisionAPI', ...
                        'Cloud API failed: %s', ME.message);
                end
                if ~isfield(resp,'choices') || isempty(resp.choices)
                    error('RockClassificationModule:classifCallVisionAPI', ...
                        'Cloud API response missing choices.');
                end
                msg = resp.choices(1).message;
                if iscell(msg.content)
                    parts   = cellfun(@(p) obj.classifSafeTextPart(p), msg.content, 'UniformOutput', false);
                    rawText = strjoin(parts(~cellfun('isempty',parts)), ' ');
                else
                    rawText = char(msg.content);
                end

                % ── LOCAL OLLAMA API ──────────────────────────────────────────────────
            else
                if useIndividual
                    % Local | Individual: cell array with one base64 per image
                    % query first, then candidates — order matches prompt convention
                    allImages = [{queryB64}, {candidates.b64}];
                    reqData = struct('model',   modelName, ...
                        'prompt',  textPrompt, ...
                        'images',  {allImages}, ...
                        'stream',  false, ...
                        'options', struct( ...
                        'temperature', opts.temperature, ...
                        'top_p',       opts.top_p, ...
                        'top_k',       opts.top_k, ...
                        'num_ctx',     opts.num_ctx, ...
                        'num_predict', 512, ...
                        'seed',        opts.seed));
                else
                    % Local | Composite: single stitched grid
                    reqData = struct('model',   modelName, ...
                        'prompt',  [layoutPrefix__ textPrompt], ...
                        'images',  {{compositeB64__}}, ...
                        'stream',  false, ...
                        'options', struct( ...
                        'temperature', opts.temperature, ...
                        'top_p',       opts.top_p, ...
                        'top_k',       opts.top_k, ...
                        'num_ctx',     opts.num_ctx, ...
                        'num_predict', 512, ...
                        'seed',        opts.seed));
                end

                try
                    resp = webwrite(localApiUrl, reqData, httpOptions);
                catch ME
                    error('RockClassificationModule:classifCallVisionAPI', ...
                        'Local API failed: %s', ME.message);
                end
                if ~isfield(resp,'response')
                    error('RockClassificationModule:classifCallVisionAPI', ...
                        'Local API response missing response field.');
                end
                rawText = char(resp.response);
            end
        end

        % -------------------------------------------------------------------------
        function parsed = classifParseLLMResponse(~, llmResponse, nCandidates)
            if nargin < 3, nCandidates = Inf; end   % safe default: no upper-bound check            % Mirrors RockEvaluationModule.parseLLMResponse() exactly.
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

            % 1. Candidate number (primary) — line-anchored to avoid matching
            %    numbers in the ELIMINATED or REASON sections.
            parsed.candidateNumber = 0;
            lines = strsplit(text, {'\n', '\r\n', '\r'});
            for li = 1:numel(lines)
                ln = strtrim(lines{li});
                % Match only a line whose first non-whitespace content is the answer field
                tok = regexp(ln, ...
                    '^\*{0,2}CANDIDATE\s+NUMBER\s*:\*{0,2}\s*#?\s*(\d+)', ...
                    'tokens', 'once', 'ignorecase');
                if ~isempty(tok)
                    num = str2double(tok{1});
                    if ~isnan(num) && num >= 1 && num <= nCandidates
                        parsed.candidateNumber = round(num);
                    end
                    break;   % found the dedicated answer line — stop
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

        % -------------------------------------------------------------------------
        function previewImgs = prepareClassificationPreviews(obj, fusedResults)
            % Mirrors RockEvaluationModule.prepareRetrievedImagesForPreview()
            n = numel(fusedResults);
            previewImgs = cell(n, 1);
            for i = 1:n
                r      = fusedResults{i};
                sample = r.sample;
                sim    = r.similarity;
                label  = '';
                if isfield(sample,'label') && ~isempty(sample.label)
                    label = char(sample.label);
                end
                img = obj.classifTryLoadImage(sample);
                previewImgs{i} = struct('image',img,'similarity',sim,'label',label,'rank',i);
            end
        end

        % -------------------------------------------------------------------------
        function llmOrdered = reorderClassificationPreviews(obj, previewImgs, llmRockType)
            % Mirrors RockEvaluationModule.reorderPreviewsByLLMDecision()
            if isempty(previewImgs), llmOrdered = previewImgs; return; end
            llmNorm   = lower(strtrim(char(llmRockType)));
            idxWinner = 0;
            for k = 1:numel(previewImgs)
                if obj.classifLabelsMatch(lower(strtrim(previewImgs{k}.label)), llmNorm)
                    idxWinner = k; break;
                end
            end
            if idxWinner == 0
                llmOrdered = previewImgs;
                for k = 1:numel(llmOrdered), llmOrdered{k}.rank = k; end
                return;
            end
            others    = [1:idxWinner-1, idxWinner+1:numel(previewImgs)];
            reordered = [previewImgs(idxWinner); previewImgs(others(:))];
            for k = 1:numel(reordered), reordered{k}.rank = k; end
            llmOrdered = reordered;
        end

        % -------------------------------------------------------------------------
        function winnerImg = findWinnerPreviewImage(obj, previewImgs, llmRockType)
            % Mirrors RockEvaluationModule.findWinnerFromPreviews()
            winnerImg = [];
            llmNorm   = lower(strtrim(char(llmRockType)));
            for i = 1:numel(previewImgs)
                if obj.classifLabelsMatch(lower(strtrim(previewImgs{i}.label)), llmNorm)
                    winnerImg = previewImgs{i}.image;
                    return;
                end
            end
        end

        % -------------------------------------------------------------------------
        function img = classifTryLoadImage(obj, sample)
            img = [];
            % Priority 1: inline base64
            if isfield(sample,'image_base64') && ischar(sample.image_base64) ...
                    && length(sample.image_base64) > 100
                try
                    rawBytes = matlab.net.base64decode(sample.image_base64);
                    tmpFile  = [tempname '.jpg'];
                    fid = fopen(tmpFile,'wb');
                    if fid ~= -1
                        fwrite(fid, rawBytes, 'uint8');
                        fclose(fid);
                        img = obj.ensureUint8(imread(tmpFile));
                        delete(tmpFile);
                        return;
                    end
                catch
                    img = [];
                end
            end
            % Priority 2: on-disk path
            if isfield(sample,'image_path') && isfile(sample.image_path)
                try
                    img = obj.ensureUint8(fmReadImage(sample.image_path));
                catch
                    img = [];
                end
            end
        end

        % -------------------------------------------------------------------------
        function [b64, mime] = classifEncodeImage(obj, imagePath)
            b64  = '';
            mime = 'image/jpeg';
            if isempty(imagePath) || ~isfile(imagePath), return; end
            try
                [b64, mime] = obj.preprocessForLLM(imagePath);
            catch
                try
                    img = fmReadImage(imagePath);
                    if size(img,3)==4
                        alpha=double(img(:,:,4))/255; rgb=double(img(:,:,1:3));
                        img=uint8(rgb.*alpha+255.*(1-alpha));
                    elseif size(img,3)==1, img=repmat(img,[1 1 3]); end
                    img = uint8(img);
                    tmpFile = [tempname '.jpg'];
                    imwrite(img, tmpFile, 'jpeg', 'Quality', 90);
                    fid = fopen(tmpFile,'rb'); raw = fread(fid,inf,'*uint8'); fclose(fid);
                    b64  = matlab.net.base64encode(raw);
                    mime = 'image/jpeg';
                    if isfile(tmpFile), delete(tmpFile); end
                catch
                    b64 = ''; mime = 'image/jpeg';
                end
            end
        end

        % -------------------------------------------------------------------------
        function [b64, mime] = classifLoadCandidateImage(obj, sample)
            b64 = ''; mime = 'image/jpeg';
            if isfield(sample,'image_base64') && ischar(sample.image_base64) ...
                    && length(sample.image_base64) > 100
                b64  = sample.image_base64;
                mime = 'image/jpeg';
                if isfield(sample,'image_mime') && ~isempty(sample.image_mime)
                    mime = sample.image_mime;
                end
                return;
            end
            if isfield(sample,'image_path') && isfile(sample.image_path)
                [b64, mime] = obj.classifEncodeImage(sample.image_path);
            end
        end

        % -------------------------------------------------------------------------
        function parsedResult = classifFallbackCNNTop1(~, fusedResults)
            parsedResult = struct( ...
                'rockType',        lower(strtrim(char(fusedResults{1}.sample.label))), ...
                'candidateNumber', 1, ...
                'probability',     fusedResults{1}.similarity, ...
                'confidence',      'Low (CNN top-1 fallback)', ...
                'alternatives',    '', ...
                'streamAgreement', 'N/A (fallback)');
        end

        % -------------------------------------------------------------------------
        function match = classifLabelsMatch(~, predicted, groundTruth)
            normalize = @(s) regexprep(lower(strtrim(strrep(char(s),'_',' '))),'\s+',' ');
            p = normalize(predicted);
            g = normalize(groundTruth);
            if isempty(p) || isempty(g) || length(p) < 3, match = false; return; end
            if strcmp(p,g),      match = true; return; end
            if contains(p,g),    match = true; return; end
            if contains(g,p),    match = true; return; end
            pW = strsplit(p,' '); gW = strsplit(g,' ');
            if length(pW) <= length(gW), s=pW; l=gW; else, s=gW; l=pW; end
            if all(cellfun(@(w) any(strcmp(w,l)), s)) && ~isempty(s) && length(s{1})>=3
                match = true; return;
            end
            match = false;
        end

        % -------------------------------------------------------------------------
        function txt = classifSafeTextPart(~, part)
            if isstruct(part) && isfield(part,'type') && strcmp(part.type,'text') ...
                    && isfield(part,'text')
                txt = char(part.text);
            else
                txt = '';
            end
        end

        function img = classifDecodeB64ToImg(obj, b64str)
            % Decode a base64 string to a uint8 RGB image.
            % Used for composite grid construction in classifCallVisionAPI.
            img = [];
            if isempty(b64str), return; end
            try
                rawBytes = matlab.net.base64decode(b64str);
                tmpFile  = [tempname '.jpg'];
                fid = fopen(tmpFile, 'wb');
                if fid == -1, return; end
                fwrite(fid, rawBytes, 'uint8');
                fclose(fid);
                raw = imread(tmpFile);
                delete(tmpFile);
                if size(raw,3) == 4,     raw = obj.flattenAlpha(raw); end
                if size(raw,3) == 1,     raw = repmat(raw,[1 1 3]);   end
                img = obj.ensureUint8(raw);
            catch
                img = [];
            end
        end

    end   % end private methods

end % end classdef