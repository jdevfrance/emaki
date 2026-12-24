import os as _os
_TESTS = _os.path.dirname(_os.path.abspath(__file__))   # dossier tests/ du dépôt
_EMAKI = _os.path.dirname(_TESTS)                        # racine d'Emaki
import json, os, sys, tempfile, shutil, threading
sys.path.insert(0, _EMAKI)
import prompt_ia as p
R = []
def ok(n, c): R.append((n, bool(c)))
code = p.load_data(tempfile.mkdtemp())
ok("dossier vide → valeurs du code", not code["used"] and not code["warnings"] and code["system_full"] == p.build_system(p.SYSTEM_BASE, code["styles"], p.SEVERAL_PEOPLE) and p.build_system(p.SYSTEM_BASE, code["styles"], "").strip() == p.SYSTEM_PROMPT.strip())
ok("dossier absent → valeurs du code, sans erreur", p.load_data("/tmp/n_existe_pas_123")["system_full"] == code["system_full"])
d = tempfile.mkdtemp(); p.export_defaults(d)
ok("modèles exportés = valeurs du code", p.load_data(d)["system_full"] == code["system_full"] and p.load_data(d)["styles"] == code["styles"])
ok("export ne remplace pas un fichier existant", p.export_defaults(d) == [])
# fichier modifié
st = json.load(open(f"{d}/styles.json", encoding="utf-8"))
st["styles"].append({"label": "Hosoe : N&B dramatique", "key": "HOSOE", "description": ["Grainy high-contrast black and white, dramatic."]})
json.dump(st, open(f"{d}/styles.json", "w", encoding="utf-8"), ensure_ascii=False)
data = p.load_data(d)
ok("style ajouté dans la liste", "Hosoe : N&B dramatique" in data["styles"])
ok("style ajouté dans la consigne", "HOSOE\nGrainy high-contrast" in data["system_full"])
sysj = json.load(open(f"{d}/system.json", encoding="utf-8")); sysj["system_prompt"] = ["Custom base prompt."]; sysj["studio_hint"] = "STUDIO!"
json.dump(sysj, open(f"{d}/system.json", "w", encoding="utf-8"))
json.dump({"options": {"temperature": 0.3, "num_predict": 900}}, open(f"{d}/options.json", "w"))
data = p.load_data(d)
ok("consigne principale remplacée", data["system_full"].startswith("Custom base prompt.") and "STYLE PRESETS" in data["system_full"])
ok("options fusionnées (champs absents gardés)", data["options"]["temperature"] == 0.3 and data["options"]["num_predict"] == 900 and data["options"]["top_k"] == 64)
ok("phrase studio remplacée", "STUDIO!" in p.build_message("x", None, False, True, studio_hint=data["studio_hint"]))
# fichier abîmé
open(f"{d}/cadrage.json", "w").write("{ pas du json")
data = p.load_data(d)
ok("JSON abîmé : ignoré avec avertissement", any("cadrage.json ignoré" in w for w in data["warnings"]) and data["bottom_cuts"] == code["bottom_cuts"])
json.dump({"bottom_cuts": {"knees": {"shot": "S"}}}, open(f"{d}/cadrage.json", "w"))
data = p.load_data(d)
ok("champ invalide : fichier entier ignoré", any("cadrage.json" in w for w in data["warnings"]) and data["bottom_cuts"] == code["bottom_cuts"])
json.dump({"styles": []}, open(f"{d}/styles.json", "w"))
ok("liste de styles vide refusée", any("styles.json" in w for w in p.load_data(d)["warnings"]))
# cadrage coupé + consigne utilisée dans la requête
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
SEEN = []
class H(BaseHTTPRequestHandler):
    def log_message(self, *a): pass
    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"]))); SEEN.append(body)
        self.send_response(200); self.end_headers()
        self.wfile.write((json.dumps({"message": {"content": "PROMPT:\nA photo.\nNEGATIVE:\nblur\nFORMAT:\nsquare"}, "done": True}) + "\n").encode())
srv = ThreadingHTTPServer(("127.0.0.1", 0), H); threading.Thread(target=srv.serve_forever, daemon=True).start()
os.environ["OLLAMA_HOST"] = f"127.0.0.1:{srv.server_address[1]}"
e = tempfile.mkdtemp(); json.dump({"enabled": False}, open(f"{e}/cadrage.json", "w")); json.dump({"system_prompt": "BASE PERSO"}, open(f"{e}/system.json", "w"))
from PIL import Image; Image.new("RGB", (600, 800)).save("/tmp/r.jpg")
p.Job(None, "x", None, "/tmp/r.jpg", data=p.load_data(e)).run()
ok("cadrage coupé : pas de mesure", len(SEEN) == 1 and not SEEN[0].get("format"))
ok("consigne perso envoyée au modèle", SEEN[0]["messages"][0]["content"].startswith("BASE PERSO"))
os.environ["EMAKI_PROMPT_IA_DATA"] = e
import importlib; importlib.reload(p); SEEN.clear()
p.Job(None, "x").run()
ok("Job sans data : relit le dossier des consignes", SEEN[0]["messages"][0]["content"].startswith("BASE PERSO"))
for n, c in R: print(("OK    " if c else "ÉCHEC ") + n)
# modèles livrés (templates/prompt_ia) = valeurs du code
importlib.reload(p)
R2 = [("modèles livrés identiques au code", p.templates_up_to_date() == [])]
t = tempfile.mkdtemp(); shutil.copytree(p.TEMPLATES_DIR, t + "/m")
s = json.load(open(t + "/m/system.json", encoding="utf-8")); s["system_prompt"][0] += " (modifié)"; json.dump(s, open(t + "/m/system.json", "w"))
R2.append(("modèle décalé détecté", p.templates_up_to_date(t + "/m") == ["system.json"]))
for n, c in R2: print(("OK    " if c else "ÉCHEC ") + n)

# brut.json
R3 = []
b = tempfile.mkdtemp()
dflt = p.load_data(b)
R3.append(("brut : consigne Chroma par défaut", dflt["raw_system"] == p.chroma_only_system() and dflt["raw_options"] == {}))
json.dump({"system_prompt": ["RAW PERSO"], "options": {"temperature": 0.4, "num_ctx": 16384}, "default_request": "Décris."}, open(b + "/brut.json", "w"))
json.dump({"system_prompt": "SYSTEM PERSO"}, open(b + "/system.json", "w"))
SEEN.clear()
p.Job(None, "", None, "/tmp/r.jpg", data=p.load_data(b), raw=True).run()
m = SEEN[-1]["messages"]
R3.append(("brut.json utilisé en mode brut", m[0]["content"] == "RAW PERSO" and m[1]["content"] == "Décris."))
R3.append(("options brut.json (num_ctx compris)", SEEN[-1]["options"] == {"num_ctx": 16384, "temperature": 0.4}))
SEEN.clear(); p.Job(None, "x", data=p.load_data(b)).run()
R3.append(("hors mode brut : brut.json ignoré, system.json lu", SEEN[-1]["messages"][0]["content"].startswith("SYSTEM PERSO")))
open(b + "/brut.json", "w").write('{"system_prompt": ""}')
R3.append(("brut.json invalide : ignoré et signalé", any(w.startswith("brut.json") for w in p.load_data(b)["warnings"]) and p.load_data(b)["raw_system"] == p.chroma_only_system()))
R3.append(("modèle brut.json livré et à jour", (p.TEMPLATES_DIR / "brut.json").is_file() and p.templates_up_to_date() == []))
for n, c in R3: print(("OK    " if c else "ÉCHEC ") + n)
