function img = fmReadImage(imagePath)
%FMREADIMAGE  Robustly read an image of (almost) any format into a numeric array.
%
%   img = fmReadImage(path) is a hardened, drop-in replacement for IMREAD for
%   USER-supplied images. It returns the decoded image as a numeric array
%   (HxWx1 grayscale, HxWx3 RGB, or HxWx4 RGB+alpha). Callers remain
%   responsible for channel / bit-depth normalisation (grayscale->RGB, alpha
%   flatten, uint8 cast) via their existing helpers.
%
%   Why this exists: MATLAB's built-in IMREAD cannot decode every format a user
%   may download from the web (notably WebP, and often AVIF). Passing such a
%   file to IMREAD throws, and base64-encoding its raw bytes would hand the LLM
%   an image it cannot read. fmReadImage tries several decoders in order and
%   only fails if none works:
%
%     1. Built-in IMREAD (bmp/jpg/png/tif/gif/heic/jp2/...), expanding indexed
%        (colormap) images to true-colour. Format is detected by CONTENT, so a
%        mislabeled extension still works.
%     2. Bundled dwebp.exe (Google libwebp) for WebP files — a tiny, offline,
%        dependency-free decoder shipped WITH the app, so WebP works on any
%        machine with ZERO end-user setup. Searched next to this file (bin\),
%        under ctfroot\bin (compiled app), the FM_DWEBP env var, or PATH.
%     3. Python Pillow (if a Python environment with PIL is available to MATLAB)
%        — decodes WebP and most other formats reliably and cross-machine.
%     4. The Windows imaging stack (WIC, via a short PowerShell/.NET call) —
%        decodes WebP/AVIF/HEIC/... when the matching OS codec is installed
%        (e.g. the free "WebP Image Extensions" from the Microsoft Store).
%     5. If everything fails it throws a clear, actionable error.
%
%   To enable the zero-setup WebP path, place dwebp.exe in the bin\ folder next
%   to this file (see bin\README.txt) and bundle it when compiling.
%
%   See also IMREAD.

    if nargin < 1 || isempty(imagePath)
        error('fmReadImage:noPath', 'No image path supplied.');
    end
    imagePath = char(imagePath);
    if ~isfile(imagePath)
        error('fmReadImage:notFound', 'Image file not found:\n%s', imagePath);
    end

    % ---- 1. Native imread (expand indexed images via their colormap) -------
    try
        [raw, map] = imread(imagePath);
        if ~isempty(map)
            raw = im2uint8(ind2rgb(raw, map));
        end
        img = raw;
        return;
    catch
        % fall through to the fallbacks
    end

    % ---- 2. Bundled dwebp.exe (offline, zero end-user setup) ---------------
    %  Only attempted for genuine WebP files (checked by magic bytes), so it
    %  never runs for other formats.
    if localIsWebp(imagePath)
        try
            img = localReadViaDwebp(imagePath);
            if ~isempty(img), return; end
        catch
            % bundled decoder missing / failed — try the next fallback
        end
    end

    % ---- 3. Python Pillow (handles WebP and almost everything) -------------
    try
        img = localReadViaPython(imagePath);
        if ~isempty(img), return; end
    catch
        % Pillow not available / failed — try the OS stack next
    end

    % ---- 4. Windows OS image stack (WIC) ----------------------------------
    if ispc
        try
            img = localReadViaWindowsWIC(imagePath);
            if ~isempty(img), return; end
        catch
            % fall through to the error below
        end
    end

    % ---- 5. Give up with a helpful, specific message ----------------------
    [~, ~, ext] = fileparts(imagePath);
    if isempty(ext), ext = '(none)'; end
    error('fmReadImage:unsupported', ...
        ['Could not decode the image:\n%s\n\n' ...
         'The "%s" format is not supported by the readers available on this ' ...
         'machine.\n\nFor WebP, place dwebp.exe in the app''s bin\\ folder ' ...
         '(see bin\\README.txt) so it works everywhere offline. Otherwise ' ...
         'convert the file to JPG or PNG and try again.'], imagePath, ext);
end

% =========================================================================
function tf = localIsWebp(p)
    % True if the file's magic bytes are RIFF....WEBP (a real WebP container).
    tf = false;
    fid = fopen(p, 'rb');
    if fid < 0, return; end
    b = fread(fid, 12, '*uint8')';
    fclose(fid);
    tf = numel(b) >= 12 && isequal(char(b(1:4)), 'RIFF') && ...
         isequal(char(b(9:12)), 'WEBP');
end

% =========================================================================
function img = localReadViaDwebp(imagePath)
    % Decode a WebP using the bundled dwebp.exe (Google libwebp), re-saved as a
    % PNG that IMREAD always understands. Fully offline — no OS codec or Python.
    img = [];
    exe = localFindDwebp();
    if isempty(exe), return; end

    outp    = [tempname '.png'];
    cleanup = onCleanup(@() localDeleteIfExists(outp)); %#ok<NASGU>
    cmd = sprintf('"%s" "%s" -o "%s"', exe, imagePath, outp);
    [st, msg] = system(cmd);
    if st ~= 0 || ~isfile(outp)
        error('fmReadImage:dwebpFailed', 'dwebp decode failed.\n%s', strtrim(msg));
    end
    img = imread(outp);   % PNG (RGB or RGBA) — channels handled by callers
end

% =========================================================================
function exe = localFindDwebp()
    % Locate a bundled (or system) dwebp.exe. Returns '' if none is found.
    exe = '';
    cands = {};

    ov = getenv('FM_DWEBP');                 % explicit override
    if ~isempty(ov), cands{end+1} = ov; end

    here = fileparts(mfilename('fullpath')); % alongside this .m (dev mode)
    cands{end+1} = fullfile(here, 'bin', 'dwebp.exe');
    cands{end+1} = fullfile(here, 'dwebp.exe');

    try                                       % compiled standalone extraction root
        r = ctfroot;
        if ~isempty(r)
            cands{end+1} = fullfile(r, 'bin', 'dwebp.exe');
            cands{end+1} = fullfile(r, 'dwebp.exe');
        end
    catch
    end

    if isdeployed                             % next to the running .exe
        try
            d = fileparts(which(mfilename));
            if ~isempty(d)
                cands{end+1} = fullfile(d, 'bin', 'dwebp.exe');
                cands{end+1} = fullfile(d, 'dwebp.exe');
            end
        catch
        end
    end

    for i = 1:numel(cands)
        if ~isempty(cands{i}) && isfile(cands{i})
            exe = cands{i};
            return;
        end
    end

    % Last resort: rely on PATH.
    [st, ~] = system('where dwebp.exe');
    if st == 0, exe = 'dwebp'; end
end

% =========================================================================
function img = localReadViaPython(imagePath)
    % Decode with Pillow and hand back a standard RGB(A) array. Pillow reads
    % WebP natively and AVIF/HEIC when the matching plugins are installed.
    img = [];

    % Is a Python environment actually available? (Guarded for the compiled
    % standalone, where the end user may have no Python at all.)
    try
        pe = pyenv;
        if isempty(char(pe.Executable)), return; end
    catch
        return;
    end

    PILImage = py.importlib.import_module('PIL.Image');
    im = PILImage.open(imagePath);

    % Preserve transparency when present (so callers can flatten it), otherwise
    % use plain RGB. Re-save as a PNG that IMREAD always understands.
    hasAlpha = false;
    try
        m = char(im.mode);
        hasAlpha = contains(m, 'A') || ~isempty(py.getattr(im, 'info').get('transparency'));
    catch
    end
    if hasAlpha
        im = im.convert('RGBA');
    else
        im = im.convert('RGB');
    end

    tmp = [tempname '.png'];
    cleanup = onCleanup(@() localDeleteIfExists(tmp)); %#ok<NASGU>
    im.save(tmp);
    if isfile(tmp)
        img = imread(tmp);
    end
end

% =========================================================================
function img = localReadViaWindowsWIC(imagePath)
    % Decode via the Windows Imaging Component (WIC) and re-save as a plain PNG
    % that IMREAD can always read. WIC supports WebP/AVIF/HEIC/... only when the
    % corresponding OS codec is installed.
    img     = [];
    pngPath = [tempname '.png'];
    cleanup = onCleanup(@() localDeleteIfExists(pngPath)); %#ok<NASGU>

    % Build a single-quoted PowerShell script. Single quotes keep Windows
    % backslashes literal; double any single quote inside the paths.
    inEsc  = strrep(imagePath, '''', '''''');
    outEsc = strrep(pngPath,  '''', '''''');
    ps = [ ...
        '$ErrorActionPreference=''Stop'';' ...
        'Add-Type -AssemblyName PresentationCore;' ...
        '$u=New-Object System.Uri(''' inEsc ''');' ...
        '$d=[System.Windows.Media.Imaging.BitmapDecoder]::Create($u,' ...
        '[System.Windows.Media.Imaging.BitmapCreateOptions]::None,' ...
        '[System.Windows.Media.Imaging.BitmapCacheOption]::OnLoad);' ...
        '$e=New-Object System.Windows.Media.Imaging.PngBitmapEncoder;' ...
        '$e.Frames.Add([System.Windows.Media.Imaging.BitmapFrame]::Create($d.Frames[0]));' ...
        '$fs=[System.IO.File]::Open(''' outEsc ''',[System.IO.FileMode]::Create);' ...
        '$e.Save($fs);$fs.Close();'];
    cmd = ['powershell -NoProfile -NonInteractive -ExecutionPolicy Bypass -Command "' ps '"'];

    [st, msg] = system(cmd);
    if st ~= 0 || ~isfile(pngPath)
        error('fmReadImage:wicFailed', ...
            'Windows image decode failed.\n%s', strtrim(msg));
    end
    img = imread(pngPath);
end

% =========================================================================
function localDeleteIfExists(p)
    if exist(p, 'file')
        try, delete(p); catch, end %#ok<CTCH>
    end
end
