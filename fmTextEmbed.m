function v = fmTextEmbed(text)
%FMTEXTEMBED  Built-in, offline, deterministic text embedding for rock descriptions.
%
%   v = fmTextEmbed(text) returns a FIXED-length, L2-normalised row vector that
%   represents a geological hand-sample description. It is PURE MATLAB — no
%   Ollama, no toolbox, no model download — so the SAME text always produces the
%   SAME vector on any machine and in any session. Because it ships inside the
%   app and never changes, the database (build-time) and query-time embeddings
%   can never silently diverge: the embedding-model-mismatch problem is removed
%   by construction.
%
%   It is DOMAIN-AWARE. The classification descriptions follow a controlled
%   vocabulary (COLOR / TEXTURE / GRAIN / PATTERN drawn from fixed lists, plus
%   named minerals and structures). fmTextEmbed scores that vocabulary directly
%   — the geologically meaningful signal — and adds a hashed word-ngram block for
%   the remaining free text. Two descriptions of the same rock therefore share
%   strong, interpretable features and score a high cosine similarity.
%
%   The returned dimension is constant (see DIM below). Determinism + a fixed
%   dimension are what make this safe as a drop-in embedding source.
%
%   See also: the embedding-model selector in Settings -> Connection.

    % ---- Vocabularies (FIXED ORDER → fixed dimension). Multi-word phrases are
    %      matched as phrases; single words as whole-word tokens. -------------
    colors = {'light grey','medium grey','dark grey','dark brown','dark green', ...
        'white','cream','beige','black','pink','red','brown','green','grey','mixed'};
    textures = {'granular-fine','granular-coarse','granular','glassy','vesicular', ...
        'foliated','massive','porphyritic','banded','layered','crystalline'};
    grains = {'very fine','very coarse','fine','medium','coarse','mixed'};
    patterns = {'uniform','speckled','banded','mottled','veined','layered','random'};
    minerals = {'quartz','feldspar','plagioclase','orthoclase','mica','biotite', ...
        'muscovite','calcite','dolomite','olivine','pyroxene','amphibole','hornblende', ...
        'garnet','chlorite','epidote','magnetite','pyrite','hematite','gypsum','halite', ...
        'clay','serpentine','talc','glauconite'};
    structures = {'foliation','layering','fracture','vein','vug','fossil','bedding', ...
        'lamination','cleavage','phenocryst','matrix','groundmass','interlocking', ...
        'cement','pore','void'};

    NBINS    = 384;     % hashed word-ngram bins
    W_VOCAB  = 3.0;     % controlled-vocabulary terms weigh more (most discriminative)
    W_HASH   = 1.0;     % free-text lexical content

    % ---- Normalise the text --------------------------------------------------
    s = lower(char(text));
    s = strrep(s, 'gray', 'grey');                 % unify spelling
    s = regexprep(s, '[^a-z0-9\- ]', ' ');         % keep letters/digits/hyphen/space
    s = regexprep(s, '\s+', ' ');

    % ---- Block 1: controlled-vocabulary occurrence features ------------------
    vocab   = [colors, textures, grains, patterns, minerals, structures];
    vfeat   = zeros(1, numel(vocab));
    for i = 1:numel(vocab)
        vfeat(i) = localCountTerm(s, vocab{i});
    end
    % Soft-saturate counts so one repeated word can't dominate.
    vfeat = sqrt(vfeat);

    % ---- Block 2: hashed word unigram + bigram TF ----------------------------
    hfeat  = zeros(1, NBINS);
    tokens = strsplit(strtrim(s), ' ');
    tokens = tokens(~cellfun('isempty', tokens));
    for i = 1:numel(tokens)
        hfeat(localHash(tokens{i}, NBINS)) = hfeat(localHash(tokens{i}, NBINS)) + 1;
        if i < numel(tokens)
            bg = [tokens{i} '_' tokens{i+1}];
            hfeat(localHash(bg, NBINS)) = hfeat(localHash(bg, NBINS)) + 1;
        end
    end
    hfeat = sqrt(hfeat);

    % ---- Combine, weight, L2-normalise (constant length) ---------------------
    v = [W_VOCAB * vfeat, W_HASH * hfeat];
    n = norm(v);
    if n > 1e-12
        v = v / n;
    end
    v = double(v);   % row vector, length numel(vocab)+NBINS
end

% =========================================================================
function c = localCountTerm(s, term)
    % Count phrase/word occurrences. Multi-word terms match as a phrase; single
    % words match whole-word only (so "red" doesn't match "covered").
    if any(term == ' ') || any(term == '-')
        c = numel(regexp(s, regexptranslate('escape', term), 'start'));
    else
        c = numel(regexp(s, ['\<' regexptranslate('escape', term) '\>'], 'start'));
    end
end

% =========================================================================
function h = localHash(str, nbins)
    % Deterministic djb2 hash → 1..nbins. Same on every machine/session.
    b = double(str);
    hv = 5381;
    for i = 1:numel(b)
        hv = mod(hv * 33 + b(i), 4294967296);   % mod 2^32
    end
    h = mod(hv, nbins) + 1;
end
