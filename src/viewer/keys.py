"""The in-page keyboard listener (viser has no key API) and its tiny local HTTP endpoint."""

import errno
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlparse


# ----------------------------------------------------------------------------- arrow keys
# viser has no keyboard API and uses the arrow keys for its camera. This snippet (run via an
# <img onerror> in a GUI html element) grabs ←/→ before viser sees them and pings a tiny
# local HTTP endpoint, which steps the selection on the Python side.
KEY_JS = (
    "window.__curbKeyUrl='http://'+location.hostname+':{port}/key?a=';"
    "if(!window.__curbKeys){{window.__curbKeys=1;"
    "const send=a=>fetch(window.__curbKeyUrl+encodeURIComponent(a),{{mode:'no-cors'}}).catch(()=>{{}});"
    "const act=e=>{{"
    "if(e.metaKey||e.ctrlKey||e.altKey)return null;"            # leave browser shortcuts alone (Cmd+[ = back)
    "const k=e.key;"
    "if(k==='ArrowLeft')return e.shiftKey?'frame_prev':'slice_prev';"
    "if(k==='ArrowRight')return e.shiftKey?'frame_next':'slice_next';"
    "if(k==='[')return 'frame_prev';if(k===']')return 'frame_next';"
    "if(k==='Tab'&&!e.shiftKey)return 'side';"
    "if(k==='f'||k==='F')return 'focus';if(k==='c'||k==='C')return 'camera';"
    "if(k==='l'||k==='L')return 'lock';"
    "if(k==='o'||k==='O')return 'overlay';if(k==='z'||k==='Z')return 'zoom';"
    "if(k==='p'||k==='P')return 'print_view';"
    "if(k==='Escape')return 'escape';if(k==='?')return 'help';if(k==='Home')return 'recenter';"
    "return null;}};"
    "const h=e=>{{const t=e.target;"
    "if(t&&(t.tagName==='INPUT'||t.tagName==='TEXTAREA'||t.tagName==='SELECT'||t.isContentEditable))return;"
    "const a=act(e);if(!a)return;"
    "e.stopImmediatePropagation();e.preventDefault();"          # viser never sees these keys
    "if(e.type==='keydown'&&!e.repeat)send(a);}};"
    "window.addEventListener('keydown',h,true);window.addEventListener('keyup',h,true);}}"
)

KEY_HELP = """
| Key | Action |
|---|---|
| **→ / ←** | farther / nearer slice on this curb (loops at the ends) |
| **Shift + ← / →**, **[ / ]** | previous / next frame |
| **L** | lock / unlock the camera between frames (off = follow the car) |
| **Tab** | other curb, at the most similar distance |
| **O** | photo: overlay on / off (off = clean camera image) |
| **Z** | photo: zoom to the selected slice / back to the full image |
| **F** | focus on the selected slice (3D) |
| **C** | view from the car's camera |
| **Home** | re-centre the view on this frame |
| **P** | print the current 3D camera position in the terminal (to choose the start view) |
| **Esc** | clear the picked point (or close this window) |
| **?** | show / hide this window |
| **Shift + click** | pick a point in 3D (shown in the photo) |
| W A S D / Q E / ↑ ↓ | move / raise / tilt the 3D camera |
| mouse | left-drag orbit · right-drag pan · scroll zoom |
"""


def start_key_server(port, on_action):
    """Bind the keyboard endpoint; port 0 reserves an available port atomically."""
    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            q = parse_qs(urlparse(self.path).query)
            try:
                on_action(q.get("a", [""])[0])
            except Exception as e:  # never let a bad request kill the server
                print("key handler error:", e)
            self.send_response(204)
            self.send_header("Access-Control-Allow-Origin", "*")
            self.end_headers()

        def log_message(self, *args):
            pass

    try:
        srv = ThreadingHTTPServer(("0.0.0.0", port), Handler)
    except OSError as exc:
        if exc.errno == errno.EADDRINUSE:
            raise SystemExit(
                f"Keyboard-shortcut port {port} is already in use. "
                "Omit --key-port to choose an available port automatically, "
                "or set --key-port to a different port."
            ) from None
        raise
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv


