function fmApplyTheme(root)
%FMAPPLYTHEME  Apply the refined light "slate / indigo" theme to a uifigure.
%
%   fmApplyTheme(figOrContainer) walks the given uifigure (or panel/tab) and
%   restyles every child widget to a single cohesive, professional light
%   theme: a soft slate background, near-white "card" panels with bold indigo
%   titles, white input fields, harmonised buttons (accent / success / danger /
%   neutral), and one consistent typeface.
%
%   IMPORTANT: this function changes only COLOURS and FONTS — never positions,
%   sizes, or layout — so it is always safe to call once, right after a window
%   has finished building. Dynamic widgets that recolour themselves at runtime
%   (status badges, the colour-weight Apply button, busy banners) keep working,
%   because their own callbacks override these initial colours as needed.
%
%   The single source of truth for the palette is fmThemePalette() below; edit
%   it there to retint the whole application at once.

    if nargin < 1 || isempty(root) || ~isvalid(root), return; end
    T = fmThemePalette();

    % Window background.
    if isprop(root, 'Color')
        try, root.Color = T.bg; catch, end %#ok<*CTCH>
    end

    objs = findall(root);
    for i = 1:numel(objs)
        h = objs(i);
        if ~isvalid(h), continue; end
        try
            switch class(h)
                case 'matlab.ui.container.Panel'
                    h.BackgroundColor = T.panel;
                    if isprop(h,'ForegroundColor'), h.ForegroundColor = T.title; end
                    if isprop(h,'FontName'),        h.FontName        = T.font;  end
                    if isprop(h,'FontWeight'),      h.FontWeight      = 'bold';  end

                case 'matlab.ui.container.Tab'
                    if isprop(h,'BackgroundColor'), h.BackgroundColor = T.panel; end
                    if isprop(h,'ForegroundColor'), h.ForegroundColor = T.text;  end

                case 'matlab.ui.control.Button'
                    styleButton(h, T);

                case {'matlab.ui.control.DropDown', ...
                      'matlab.ui.control.Spinner', ...
                      'matlab.ui.control.EditField', ...
                      'matlab.ui.control.NumericEditField', ...
                      'matlab.ui.control.TextArea', ...
                      'matlab.ui.control.ListBox'}
                    if isprop(h,'BackgroundColor'), h.BackgroundColor = T.input; end
                    if isprop(h,'FontColor'),       h.FontColor       = T.text;  end
                    if isprop(h,'FontName'),        h.FontName        = T.font;  end

                case 'matlab.ui.control.CheckBox'
                    if isprop(h,'FontName'),  h.FontName  = T.font; end
                    if isprop(h,'FontColor'), h.FontColor = T.text; end

                case 'matlab.ui.control.Label'
                    % Keep the existing FontColor so deliberately-coloured status
                    % labels (greys, greens, reds) stay meaningful — just unify
                    % the typeface.
                    if isprop(h,'FontName'), h.FontName = T.font; end

                case {'matlab.ui.control.Table'}
                    if isprop(h,'FontName'), h.FontName = T.font; end

                otherwise
                    % Switches, sliders, etc. — just unify the typeface if present.
                    if isprop(h,'FontName'), try, h.FontName = T.font; catch, end; end
            end
        catch
            % Never let a single widget abort the whole restyle.
        end
    end
end

% -------------------------------------------------------------------------
function styleButton(h, T)
%STYLEBUTTON  Remap a button's colour to the themed palette by its hue, so the
%   author's intent (blue = primary, green = positive, red = destructive,
%   grey = secondary) is preserved but harmonised to one set of shades.
    if ~isprop(h,'BackgroundColor'), return; end
    c = h.BackgroundColor;
    if ~(isnumeric(c) && numel(c) == 3)
        return;
    end
    r = c(1); g = c(2); b = c(3);
    spread = max(c) - min(c);

    if spread < 0.10
        % Grey / MATLAB default — a secondary/neutral button.
        bg = T.btnNeutralBg; fg = T.btnNeutralFg;
    elseif b >= r && b >= g
        bg = T.accent;  fg = [1 1 1];   % blue-ish  -> primary accent
    elseif g >= r && g >= b
        bg = T.success; fg = [1 1 1];   % green-ish -> success
    elseif r >= g && r >= b
        bg = T.danger;  fg = [1 1 1];   % red-ish   -> danger
    else
        bg = T.btnNeutralBg; fg = T.btnNeutralFg;
    end

    h.BackgroundColor = bg;
    if isprop(h,'FontColor'), h.FontColor = fg; end
    if isprop(h,'FontName'),  h.FontName  = T.font; end
end

% -------------------------------------------------------------------------
function T = fmThemePalette()
%FMTHEMEPALETTE  Single source of truth for the application colour theme.
%   Refined light theme anchored on slate-blue / indigo.
    T.bg           = [0.913 0.925 0.949];   % window background — light slate
    T.panel        = [0.973 0.980 0.992];   % card panels — near white, faint blue
    T.title        = [0.16  0.21  0.38 ];   % panel-title text — deep indigo
    T.text         = [0.21  0.25  0.33 ];   % body / input text — dark slate
    T.accent       = [0.255 0.345 0.655];   % primary action — slate indigo
    T.success      = [0.205 0.520 0.360];   % positive action — green
    T.danger       = [0.745 0.270 0.300];   % destructive action — red
    T.btnNeutralBg = [0.886 0.906 0.945];   % secondary button background
    T.btnNeutralFg = [0.18  0.23  0.34 ];   % secondary button text
    T.input        = [1.000 1.000 1.000];   % field / dropdown background
    T.font         = 'Segoe UI';            % consistent modern typeface
end
