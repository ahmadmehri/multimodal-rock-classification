================================================================================
  bin\  —  bundled helper binaries for the Rock Classification app
================================================================================

WHY THIS FOLDER EXISTS
----------------------
MATLAB's imread() cannot decode WebP images. To make WebP work on ANY machine
with ZERO setup for the end user, the app uses Google's tiny official WebP
decoder, "dwebp.exe", which it looks for in THIS folder (fmReadImage.m).

WHAT YOU (the developer) MUST DO — ONCE
---------------------------------------
1. Download the official libwebp binaries for Windows from Google:

      https://developers.google.com/speed/webp/download
   (direct: the "libwebp-<version>-windows-x64.zip" on
    https://storage.googleapis.com/downloads.webmproject.org/releases/webp/index.html )

2. Open the zip, go into its  bin\  sub-folder, and copy ONLY:

      dwebp.exe

   into THIS folder, so the final path is:

      <repository>\bin\dwebp.exe

That's it. From then on the app reads WebP everywhere, fully offline — no
Python, no Microsoft Store codec, no internet needed at run time.

   • dwebp.exe is ~1 MB, statically linked, BSD-licensed (free for commercial use).
   • Only dwebp.exe is needed (the decoder). cwebp.exe etc. are not required.

WHEN YOU COMPILE THE STANDALONE
-------------------------------
Bundle this file so it ships with the app. With MATLAB Compiler:

   • deploytool / Application Compiler GUI:
        add  bin\dwebp.exe  under "Files required for your application to run"
        (or the "Additional files installed for your end user" list).

   • Or programmatically (compiler.build.standaloneWindowsApplication):
        opts = compiler.build.standaloneWindowsApplication( ...
                  'LocalOllamaRAGChat_RockClassification.m', ...
                  'AdditionalFiles', {fullfile(pwd,'bin','dwebp.exe')});

The app searches, in order: the FM_DWEBP environment variable, this bin\ folder
next to fmReadImage.m, <ctfroot>\bin (inside the compiled app), the folder next
to the running .exe, and finally the system PATH.

FALLBACKS (used only if dwebp.exe is absent)
--------------------------------------------
Even without dwebp.exe the app still tries Python/Pillow and the Windows WIC
codec, but those depend on the end user's machine. dwebp.exe is the only option
that guarantees WebP works with zero end-user setup, so adding it is recommended.

OPTIONAL OVERRIDE
-----------------
Set the FM_DWEBP environment variable to an absolute path of dwebp.exe to use a
copy stored elsewhere.
