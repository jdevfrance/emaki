import os as _os
_TESTS = _os.path.dirname(_os.path.abspath(__file__))   # dossier tests/ du dépôt
_EMAKI = _os.path.dirname(_TESTS)                        # racine d'Emaki
import json, os, sys, threading, time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
sys.path.insert(0, _EMAKI)
import prompt_ia

ANSWER = ("**PROMPT:**\nA black and white fine-art studio photograph of a man in his early thirties, seated in profile.\n\n"
          "NEGATIVE:\nillustration, anime, color\n\nFORMAT:\nsquare\n")
MODE = {"think_error": False, "slow": False}
SEEN = {}

class H(BaseHTTPRequestHandler):
    def log_message(self, *a): pass
    def _json(self, code, obj):
        b = json.dumps(obj).encode(); self.send_response(code)
        self.send_header("Content-Type", "application/json"); self.send_header("Content-Length", str(len(b)))
        self.end_headers(); self.wfile.write(b)
    def do_GET(self):
        if self.path == "/api/tags":
            self._json(200, {"models": [{"name": "huihui_ai/gemma-4-abliterated:12b-qat"}, {"name": "nomic-embed-text:latest"}]})
    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        if self.path == "/api/show":
            return self._json(200, {"capabilities": ["completion", "vision", "thinking"]})
        if self.path == "/api/generate":
            return self._json(200, {"done": True})
        if self.path == "/api/chat" and body.get("format"):
            SEEN["framing"] = body
            return self._json(200, {"message": {"content": json.dumps({"bottom_edge_cuts_body_at": "knees",
                "space_above_head": "small space above head", "subject_position": "centre",
                "camera_angle": "eye level", "people": 1})}, "done": True})
        if self.path == "/api/chat":
            SEEN["last"] = body
            if body["model"] != "huihui_ai/gemma-4-abliterated:12b-qat":
                return self._json(404, {"error": f"model '{body['model']}' not found"})
            if MODE["think_error"] and "think" in body:
                return self._json(400, {"error": "registry.ollama.ai/x does not support thinking"})
            self.send_response(200); self.send_header("Content-Type", "application/x-ndjson"); self.end_headers()
            if body.get("think") is True:   # réflexion avant la réponse, comme Ollama
                for t in ("Let me look at the pose. ", "Knees are at the bottom edge. "):
                    self.wfile.write((json.dumps({"message": {"thinking": t, "content": ""}, "done": False}) + "\n").encode())
            words = ANSWER.split(" ")
            for i, w in enumerate(words):
                chunk = w + (" " if i < len(words) - 1 else "")
                try:
                    self.wfile.write((json.dumps({"message": {"content": chunk}, "done": False}) + "\n").encode()); self.wfile.flush()
                except Exception:
                    return
                if MODE["slow"]: time.sleep(0.05)
            self.wfile.write((json.dumps({"message": {"content": ""}, "done": True, "eval_count": 60,
                                          "eval_duration": 3_000_000_000, "done_reason": "stop"}) + "\n").encode())

# 1. Ollama absent
os.environ["OLLAMA_HOST"] = "127.0.0.1:59999"
r = prompt_ia.check("huihui_ai/gemma-4-abliterated:12b-qat"); print("absent:", r["level"], "|", r["text"])
try:
    prompt_ia.Job(None, "test").run()
except prompt_ia.PromptIAError as e:
    print("absent run ->", str(e).splitlines()[0])
prompt_ia.unload("x"); print("unload sans Ollama : ok")

srv = ThreadingHTTPServer(("127.0.0.1", 0), H); threading.Thread(target=srv.serve_forever, daemon=True).start()
os.environ["OLLAMA_HOST"] = f"127.0.0.1:{srv.server_address[1]}"
print("host:", prompt_ia.ollama_host())
# 2. check
print("check ok:", prompt_ia.check("huihui_ai/gemma-4-abliterated:12b-qat"))
print("check missing:", prompt_ia.check("emaki-prompt-12b")["text"])
# 3. run + parse
chunks = []
job = prompt_ia.Job("huihui_ai/gemma-4-abliterated:12b-qat", "homme assis", "MAPPLETHORPE", None, True)
text = job.run(on_text=chunks.append, log=print)
print("chunks:", len(chunks), "stats:", job.stats)
print("parse:", prompt_ia.parse(text))
print("payload think:", SEEN["last"].get("think"), "keep_alive:", SEEN["last"]["keep_alive"], "sys:", SEEN["last"]["messages"][0]["role"])
print("user msg:", SEEN["last"]["messages"][1]["content"])
# 4. missing model
try:
    prompt_ia.Job("emaki-prompt-12b", "x").run()
except prompt_ia.PromptIAError as e:
    print("missing ->", str(e).replace("\n", " / "))
# 5. think retry
MODE["think_error"] = True
t = prompt_ia.Job(None, "x").run(log=print); print("think retry ok:", "think" not in SEEN["last"], len(t))
MODE["think_error"] = False
# 6. cancel
MODE["slow"] = True
job = prompt_ia.Job(None, "x"); res = {}
def go():
    try: res["t"] = job.run()
    except prompt_ia.Cancelled as e: res["c"] = str(e)
    except Exception as e: res["e"] = repr(e)
th = threading.Thread(target=go); th.start(); time.sleep(0.3); job.cancel(); th.join(5)
print("cancel ->", res, "alive:", th.is_alive())
MODE["slow"] = False
# 7. image
from PIL import Image
Image.new("RGB", (2000, 1500), (120, 80, 60)).save("/tmp/ref.jpg")
prompt_ia.Job(None, "", None, "/tmp/ref.jpg").run()
m = SEEN["last"]["messages"][1]; print("image sent:", len(m["images"][0]) > 1000, "|", m["content"])
try:
    prompt_ia.Job(None, "", None, "/tmp/nope.jpg").run()
except prompt_ia.PromptIAError as e:
    print("bad image ->", str(e).splitlines()[0])
try:
    prompt_ia.Job(None, "  ").run()
except prompt_ia.PromptIAError as e:
    print("empty ->", e)
# 8. parse variants
print(prompt_ia.parse("A photo of a man standing.\nNEGATIVE: blur, cgi\nSETTINGS: 832x1216, CFG 4.0, 30 steps"))
print(prompt_ia.parse("Just a paragraph without headers."))
print(prompt_ia.parse("PROMPT:\n\"A quoted prompt.\"\nNegative prompt: a, b\nFormat: **wide**"))

# 9. cadrage mesuré
prompt_ia.Job(None, "chemise rouge", None, "/tmp/ref.jpg").run(log=print)
m = SEEN["last"]["messages"][1]["content"]
print("framing schema sent:", SEEN["framing"]["format"]["required"][0], "| image:", bool(SEEN["framing"]["messages"][0]["images"]))
print("framing in prompt:", "Measured framing: American shot (knee-length): the frame is cut at the knees" in m)

# 10. réflexion
th = []
j = prompt_ia.Job(None, "homme assis", None, None, think=True)
t = j.run(on_thinking=th.append)
print("think on:", SEEN["last"]["think"] is True, "| thinking reçu:", "".join(th) == j.thinking != "", "| pas dans la réponse:", "Knees" not in t,
      "| num_predict:", SEEN["last"]["options"]["num_predict"], "| num_ctx:", SEEN["last"]["options"]["num_ctx"])
j = prompt_ia.Job(None, "homme assis", None, None, think=False); j.run()
print("think off:", SEEN["last"]["think"] is False, "| num_predict:", SEEN["last"]["options"]["num_predict"])
# 11. mode brut
SEEN.pop("framing", None)
j = prompt_ia.Job(None, "décris cette image pour un prompt Chroma", None, "/tmp/ref.jpg", raw=True, think=True)
t = j.run()
m = SEEN["last"]["messages"]
sysm = m[0]["content"]
print("raw:", len(m) == 2 and m[0]["role"] == "system" and m[1]["role"] == "user",
      "| consigne Chroma seule:", sysm == prompt_ia.chroma_only_system() and "HOW CHROMA1-HD" in sysm and "STYLE PRESETS" not in sysm and "BODY AND ANATOMY" not in sysm and "FORMAT:" not in sysm,
      "| texte tel quel:", m[1]["content"] == "décris cette image pour un prompt Chroma",
      "| image:", bool(m[1].get("images")), "| options:", SEEN["last"]["options"], "| pas de cadrage:", "framing" not in SEEN,
      "| think:", SEEN["last"]["think"])

# ordre des instructions Chroma (2026.12.19-4) : type de plan dans la 1re phrase, corps décrit une seule fois
import prompt_ia as _p
_s = _p.SYSTEM_PROMPT
_o = _s[_s.index("PROMPT ORDER"):_s.index("OUTPUT FORMAT")]
assert "1. First sentence: medium and genre + shot type + subject" in _o
assert _o.index("Pose:") < _o.index("Body and nudity") < _o.index("Clothing") < _o.index("Setting") < _o.index("Lighting") < _o.index("Camera") < _o.index("Rendering")
assert "never twice" in _o and "exact crop" in _o
assert "the shot type, then the subject" in _s and "shot type" in _p.chroma_only_system()
print("ordre Chroma : OK")
