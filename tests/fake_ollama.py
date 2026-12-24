import json, os, sys, time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
ANSWER = ("**PROMPT:**\nA black and white fine-art studio photograph of a man in his early thirties, seated in profile.\n\n"
          "NEGATIVE:\nillustration, anime, color\n\nFORMAT:\nsquare\n")
DECOUP = ("```\nDépart : A color photograph of a man in a white shirt standing on a sandy beach at sunrise, seen from behind, whole body in frame.\nFil conducteur : Un homme seul face à la mer au lever du soleil. Caméra : plan moyen ; elle suit l'homme de dos, il reste au centre de l'image.\n\n1 (5 s) : The man walks slowly toward the sea, the camera follows from behind.\n2 (3 s) : The man stops at the water's edge and looks at the horizon; the camera stays still.\n3 (4 s) : The man sits down slowly on the wet sand; slow push-in.\n\nNOTES:\n- 3 plans, environ 12 s\n- raccords précisés\n- ⚠ Caméra : « garder le cadrage » remplacé par une caméra qui suit l'homme de dos\n```")
DECOUP_IMG = ("Fil conducteur : Un homme seul face à la mer.\n\n1 (5 s) : The man walks slowly toward the sea.\n2 (3 s) : The man stops and looks at the horizon.\n\nNOTES:\n- 2 plans")
ADAPT = ("Fil conducteur : Un homme seul face à la mer au lever du soleil.\n\n1 (5 s) : The man in a blue jacket walks slowly to the left toward the sea.\n2 (3 s) : The man in the blue jacket stops and looks at the horizon.\n3 (4 s) : The man sits down slowly on the sand.\n\nNOTES:\n- plan 1 : veste bleue sur l'image\n- plan 1 : il part vers la gauche")
SEQ = ("PROMPT:\nThe man slowly sits down on the sofa, then leans back; the camera stays still.\n\nNOTES:\n- traduit en anglais\n- raccord avec le plan précédent précisé")
CORR = ("PROMPT:\nA color photograph of a nude man in his early thirties standing on a sandy beach at sunset, real photograph, natural skin texture with visible pores.\n\n"
        "NEGATIVE:\nillustration, anime, cartoon, blurry\n\nNOTES:\n- traduit en anglais\n- poids (mot:1.2) retirés\n- indices de réalisme ajoutés\n")
WAN = ("PROMPT:\nThe man slowly turns his head to the left and smiles, his hair moving in the wind. The camera slowly pushes in.\n\n"
       "NEGATIVE:\nstatic image, frozen frame, jerky motion, flickering\n\nNOTES:\n- traduit en anglais\n- vitesse du mouvement précisée\n- ⚠ le prompt parle d'une femme, l'image montre un homme\n")
IMPROVE = ("PROMPT:\nA black and white full body photograph of a man in his early thirties standing, framed from head to feet with both feet visible, natural skin texture with visible pores.\n\n"
           "NEGATIVE:\nillustration, plastic skin, cropped feet, extra fingers\n\n"
           "ISSUES:\n- les pieds sont coupés alors que le prompt demande un plein pied\n- la peau a un aspect plastique\n\n"
           "ADVICE:\n- monter le CFG à 4,5\n")
MODE = {"think_error": False, "slow": False, "no_vision": False}
SEEN = {}

class H(BaseHTTPRequestHandler):
    def log_message(self, *a): pass
    def _json(self, code, obj):
        b = json.dumps(obj).encode(); self.send_response(code)
        self.send_header("Content-Type", "application/json"); self.send_header("Content-Length", str(len(b)))
        self.end_headers(); self.wfile.write(b)
    def do_GET(self):
        if self.path == "/api/ps":
            import os   # autres modèles chargés : seulement si le test les déclare (/tmp/fake_loaded.txt)
            extra = open("/tmp/fake_loaded.txt").read().split() if os.path.exists("/tmp/fake_loaded.txt") else []
            return self._json(200, {"models": [{"name": "huihui_ai/gemma-4-abliterated:12b-qat"}] + [{"name": n} for n in extra]})
        if self.path == "/api/tags":
            self._json(200, {"models": [{"name": "huihui_ai/gemma-4-abliterated:12b-qat"}, {"name": "nomic-embed-text:latest"}]})
    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        if self.path == "/api/show":
            return self._json(200, {"capabilities": ["completion", "vision", "thinking"]})
        if self.path == "/api/generate":
            if body.get("keep_alive") == 0:
                open("/tmp/fake_unloaded.txt", "a").write(body["model"] + "\n")
            return self._json(200, {"done": True})
        if self.path == "/api/chat" and body["messages"][0]["content"].startswith("You sort the sentences"):
            open("/tmp/fake_split_seen.json", "w").write(json.dumps(body))   # ✂ Répartir (sans flux)
            text = body["messages"][1]["content"].split("PROMPT TO SORT:", 1)[-1].strip()
            first, _, rest = text.partition(". ")
            answer = f"MEDIUM: {first}.\nLIGHTING: {rest}" if rest else f"[MEDIUM] {first}"
            if not body.get("stream"):
                return self._json(200, {"message": {"content": answer}, "done": True})
            self.send_response(200); self.send_header("Content-Type", "application/x-ndjson"); self.end_headers()
            if body.get("think") is True:
                for t in ("The first sentence is the medium. ", "The rest is light. "):
                    self.wfile.write((json.dumps({"message": {"thinking": t, "content": ""}, "done": False}) + "\n").encode())
            self.wfile.write((json.dumps({"message": {"content": answer}, "done": False}) + "\n").encode())
            self.wfile.write((json.dumps({"message": {"content": ""}, "done": True}) + "\n").encode())
            return
        if self.path == "/api/chat" and body["messages"][0]["content"].startswith("You turn the panels of a film storyboard"):
            um = body["messages"][1]
            import re as _re
            k = int(_re.search(r"SHOT (\d+) of", um["content"]).group(1))
            open("/tmp/fake_sb_seen.json", "a").write(json.dumps(dict(shot=k, images=len(um.get("images", [])), text=um["content"], think=body.get("think"))) + "\n")
            if body["model"].startswith("novision") and um.get("images"):
                return self._json(400, {"error": "Multimodal data provided, but model does not support multimodal requests."})
            if __import__("os").path.exists("/tmp/fake_sb_delay.txt"):   # chargement du modèle : rien avant
                time.sleep(float(open("/tmp/fake_sb_delay.txt").read() or 5))
            cut = "yes" if k in (1, 2, 4) else "no"
            reply = (f"**TITLE:** Plan {k} lu\nCUT: {cut}\nSECONDS: {3 + k % 3}\n"
                     f"REDRAW: MEDIUM: Black and white still of shot {k}. SETTING: A dark hangar.\n"
                     f"PROMPT: [SUBJECT] Three astronauts in shot {k}. [ACTION] They walk slowly toward the camera. [CAMERA] Static.\n"
                     f"NOTE: {'raccord à vérifier' if k == 3 else 'nothing'}")
            self.send_response(200); self.send_header("Content-Type", "application/x-ndjson"); self.end_headers()
            if body.get("think") is True:
                self.wfile.write((json.dumps({"message": {"thinking": "Panel shows a hangar. ", "content": ""}, "done": False}) + "\n").encode())
            for w in reply.split(" "):
                self.wfile.write((json.dumps({"message": {"content": w + " "}, "done": False}) + "\n").encode()); self.wfile.flush()
                if __import__("os").path.exists("/tmp/fake_slow.txt"): time.sleep(0.2)
            self.wfile.write((json.dumps({"message": {"content": ""}, "done": True}) + "\n").encode())
            return
        if self.path == "/api/chat" and body.get("format"):
            SEEN["framing"] = body
            import os
            if os.path.exists("/tmp/fake_framing_delay.txt"):
                time.sleep(float(open("/tmp/fake_framing_delay.txt").read()))
            return self._json(200, {"message": {"content": json.dumps({"bottom_edge_cuts_body_at": "knees",
                "space_above_head": "small space above head", "subject_position": "centre",
                "camera_angle": "eye level", "people": 1})}, "done": True})
        if self.path == "/api/chat":
            SEEN["last"] = body
            import os   # chargement du modèle simulé : délai avant la réponse (/tmp/fake_delay.txt, secondes)
            if os.path.exists("/tmp/fake_delay.txt"):
                time.sleep(float(open("/tmp/fake_delay.txt").read() or 0))
            if body["model"] not in ("huihui_ai/gemma-4-abliterated:12b-qat", "novision:latest", "novision2:latest"):
                return self._json(404, {"error": f"model '{body['model']}' not found"})
            if MODE["think_error"] and "think" in body:
                return self._json(400, {"error": "registry.ollama.ai/x does not support thinking"})
            self.send_response(200); self.send_header("Content-Type", "application/x-ndjson"); self.end_headers()
            if body.get("think") is True:   # réflexion avant la réponse, comme Ollama
                for t in ("Let me look at the pose. ", "Knees are at the bottom edge. "):
                    self.wfile.write((json.dumps({"message": {"thinking": t, "content": ""}, "done": False}) + "\n").encode())
            correcting = body["messages"][0]["content"].startswith("You correct prompts")
            wan = body["messages"][0]["content"].startswith("You correct prompts for Wan")
            improving = body["messages"][0]["content"].startswith("You improve a prompt")
            seq = body["messages"][0]["content"].startswith("You improve the prompt of ONE shot")
            sysmsg = body["messages"][0]["content"]
            decoup = sysmsg.startswith("You plan a short video sequence")
            adapt = sysmsg.startswith("You adapt the shots")
            if decoup or adapt:
                open("/tmp/fake_decoup_seen.json", "a").write(json.dumps(dict(kind="decoup" if decoup else "adapt", images=len(body["messages"][1].get("images", [])), text=body["messages"][1]["content"], options=body.get("options"))) + "\n")
            if seq:
                open("/tmp/fake_seq_seen.json", "a").write(json.dumps(dict(images=len(body["messages"][1].get("images", [])), text=body["messages"][1]["content"])) + "\n")
            if improving:
                open("/tmp/fake_improve_seen.json", "w").write(json.dumps(dict(images=len(body["messages"][1].get("images", [])), text=body["messages"][1]["content"])))
            if correcting:
                SEEN["correction"] = body
            if body["model"].startswith("novision") and any("images" in m for m in body["messages"]):
                return self._json(500, {"error": "this model is missing data required for image input"})
            if body["model"].startswith("novision2") and any("images" in m for m in body["messages"]):
                return self._json(400, {"error": "Multimodal data provided, but model does not support multimodal requests."})
            um = body["messages"][1]["content"]
            if decoup and "<rewrite_shot>" in um:
                k = um.split("<rewrite_shot>")[1].split("<")[0]
                decoup_reply = f"{k} (3 s) : The man stops at the water's edge and turns his head slowly toward the camera, in the center of the frame.\n\nNOTES:\n- plan {k} réécrit"
            elif decoup and "<change>" in um:
                decoup_reply = DECOUP.replace("The man stops at the water's edge", "The man stops very slowly at the water's edge").replace("- 3 plans, environ 12 s", "- plan 2 ralenti")
            elif decoup and "<camera_rule>" in um:
                decoup_reply = DECOUP.replace("Caméra : plan moyen ; elle suit l'homme de dos, il reste au centre de l'image.", "Caméra : plan moyen ; la caméra suit l'homme de dos à distance constante, il reste au centre de l'image.")
            else:
                decoup_reply = DECOUP_IMG if "The start image is attached" in um else DECOUP
            words = (ADAPT if adapt else decoup_reply if decoup else SEQ if seq else IMPROVE if improving else WAN if wan else CORR if correcting else ANSWER).split(" ")
            for i, w in enumerate(words):
                chunk = w + (" " if i < len(words) - 1 else "")
                try:
                    self.wfile.write((json.dumps({"message": {"content": chunk}, "done": False}) + "\n").encode()); self.wfile.flush()
                except Exception:
                    return
                if MODE["slow"] or os.path.exists("/tmp/fake_slow.txt"): time.sleep(0.3)
            self.wfile.write((json.dumps({"message": {"content": ""}, "done": True, "eval_count": 60,
                                          "eval_duration": 3_000_000_000, "done_reason": "stop"}) + "\n").encode())

srv = ThreadingHTTPServer(('127.0.0.1', int(os.environ.get('FAKE_PORT', '51234'))), H)
srv.serve_forever()
