import os as _os
_TESTS = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))   # dossier tests/
_EMAKI = _os.path.dirname(_TESTS)
import re, glob, sys
table = set(re.findall(r'\{ "([^"]+)", 0x', open(_os.path.join(_TESTS, "outils", "tkref", "ks_core-8-6-12.h")).read()))
MODS = {"Control","Shift","Alt","Lock","Mod1","Mod2","Mod3","Mod4","Mod5","Meta","M","Double","Triple","Quadruple",
        "Button1","Button2","Button3","Button4","Button5","B1","B2","B3","B4","B5","Command","Option","Extended"}
EVENTS = {"Activate","ButtonPress","Button","ButtonRelease","Circulate","CirculateRequest","Colormap","Configure",
          "ConfigureRequest","Create","Deactivate","Destroy","Enter","Expose","FocusIn","FocusOut","Gravity",
          "KeyPress","Key","KeyRelease","Leave","Map","MapRequest","Motion","MouseWheel","Property","Reparent",
          "ResizeRequest","Unmap","Visibility","TouchpadScroll"}
bad, seen = [], set()
pat = re.compile(r'''(?:bind|bind_all|bind_class|tag_bind|event_generate|unbind|event_add)\(\s*(?:[^,()]*,\s*)?(?:[rbuf]?["'])(<[^"'<>]+>)["']''')
for f in sorted(glob.glob(_os.path.join(_EMAKI, "*.py"))):
    for n, line in enumerate(open(f, encoding="utf-8"), 1):
        for seq in re.findall(r'["\'](<[A-Za-z0-9_\-]+>)["\']', line):
            if "bind" not in line and "event_generate" not in line and "for key in" not in line:
                continue
            seen.add(seq)
            parts = seq[1:-1].split("-")
            detail = parts[-1]
            rest = [p for p in parts[:-1]]
            ok = True
            for p in rest:
                if p not in MODS and p not in EVENTS:
                    ok = False
            if detail in EVENTS or detail.isdigit() or (len(detail) == 1) or detail in table:
                pass
            else:
                ok = False
            if not ok:
                bad.append(f"{f.split('/')[-1]}:{n}: {seq}")
print(len(seen), "séquences distinctes vérifiées")
print("\n".join(bad) or "aucune touche inconnue de Tk 8.6.12")
print(sorted(seen))
