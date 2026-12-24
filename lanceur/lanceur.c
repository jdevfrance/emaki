/* Lanceur d'Emaki (Emaki.exe) — construit par construire_exe.py.

   Emaki.exe = ce lanceur + une archive zip collée à la fin (les modules du projet compilés en .pyc et un
   __main__.py). Au lancement, il cherche le Python du projet (.venv\Scripts\pythonw.exe à côté de l'exe ou dans un
   dossier parent, ou la variable EMAKI_PYTHON) et lui fait exécuter l'exe lui-même : Python sait lire une archive zip
   précédée d'autres données. Les arguments sont transmis (ex. Emaki.exe --storyboard).

   Compilation (dans ce dossier) :
     zig build-exe lanceur.c lanceur.rc -target x86_64-windows-gnu -O ReleaseSmall --subsystem windows -lc
         -luser32 -lshlwapi -femit-bin=lanceur_w64.exe
*/
#define WIN32_LEAN_AND_MEAN
#define UNICODE
#define _UNICODE
#include <windows.h>
#include <shlwapi.h>
#include <wchar.h>

#define BIG 32768

static void fail(const wchar_t *text) {
    MessageBoxW(NULL, text, L"Emaki", MB_OK | MB_ICONERROR);
}

static int exists(const wchar_t *path) {
    DWORD a = GetFileAttributesW(path);
    return a != INVALID_FILE_ATTRIBUTES && !(a & FILE_ATTRIBUTE_DIRECTORY);
}

/* Python du projet : EMAKI_PYTHON, sinon .venv\Scripts\pythonw.exe dans le dossier de l'exe ou un parent (4 niveaux). */
static int find_python(const wchar_t *dir, wchar_t *python) {
    DWORD n = GetEnvironmentVariableW(L"EMAKI_PYTHON", python, BIG);
    if (n > 0 && n < BIG && exists(python))
        return 1;
    wchar_t base[BIG];
    wcsncpy(base, dir, BIG - 1);
    base[BIG - 1] = 0;
    for (int level = 0; level < 5; level++) {
        wcsncpy(python, base, BIG - 40);
        python[BIG - 40] = 0;
        PathAppendW(python, L".venv\\Scripts\\pythonw.exe");
        if (exists(python))
            return 1;
        if (!PathRemoveFileSpecW(base) || base[0] == 0)
            break;
    }
    return 0;
}

/* Arguments donnés à l'exe (la ligne de commande sans le nom du programme). */
static const wchar_t *arguments(void) {
    const wchar_t *p = GetCommandLineW();
    if (*p == L'"') {
        p++;
        while (*p && *p != L'"')
            p++;
        if (*p == L'"')
            p++;
    } else {
        while (*p && *p != L' ' && *p != L'\t')
            p++;
    }
    while (*p == L' ' || *p == L'\t')
        p++;
    return p;
}

int WINAPI WinMain(HINSTANCE inst, HINSTANCE prev, LPSTR cmd, int show) {   /* ligne de commande lue en Unicode */
    (void)inst; (void)prev; (void)cmd; (void)show;
    static wchar_t exe[BIG], dir[BIG], python[BIG], line[BIG * 2], msg[BIG];
    DWORD n = GetModuleFileNameW(NULL, exe, BIG);
    if (n == 0 || n >= BIG) {
        fail(L"Chemin de l'exécutable introuvable.");
        return 1;
    }
    wcsncpy(dir, exe, BIG - 1);
    PathRemoveFileSpecW(dir);
    if (!find_python(dir, python)) {
        _snwprintf(msg, BIG - 1,
                   L"Python d'Emaki introuvable.\n\nEmaki.exe cherche .venv\\Scripts\\pythonw.exe dans son dossier "
                   L"(%ls) ou dans un dossier parent.\n\nCrée le venv (voir README), ou indique le Python à utiliser "
                   L"dans la variable d'environnement EMAKI_PYTHON.", dir);
        fail(msg);
        return 1;
    }
    _snwprintf(line, BIG * 2 - 1, L"\"%ls\" \"%ls\" %ls", python, exe, arguments());
    STARTUPINFOW si;
    PROCESS_INFORMATION pi;
    ZeroMemory(&si, sizeof(si));
    si.cb = sizeof(si);
    ZeroMemory(&pi, sizeof(pi));
    if (!CreateProcessW(python, line, NULL, NULL, FALSE, 0, NULL, dir, &si, &pi)) {
        _snwprintf(msg, BIG - 1, L"Impossible de lancer Python :\n%ls\n\n(erreur Windows %lu)", python,
                   GetLastError());
        fail(msg);
        return 1;
    }
    CloseHandle(pi.hThread);
    CloseHandle(pi.hProcess);
    return 0;
}
