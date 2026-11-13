"""
Keyboard shortcuts for the curb viewer.

viser has no keyboard API, and it uses the arrow keys (and WASD/QE) for its own camera. So:

  1. key_html(port) returns a small HTML snippet for a GUI html element. Its <img onerror> runs a
     script in the page that listens to keys in the capture phase (before viser sees them),
     swallows the keys we use (keydown AND keyup, so viser's camera doesn't react), and sends
     each one as  GET http://<host>:<port>/key?a=<action>  to
  2. start_key_server(port, on_action): a tiny local HTTP server that calls on_action(action).

Keys typed into inputs / dropdowns and keys with Cmd / Ctrl / Alt (browser shortcuts such as
Cmd+[ = back) are left alone. Action names must be URL-safe ("slice_next", not "slice+1": a "+"
in a URL query decodes to a space).

To add a shortcut: map the key to an action in act() below, handle the action in
CurbViewer.on_key, and add a row to KEY_HELP.
"""
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlparse

_KEY_JS = (
    "if(!window.__curbKeys){{window.__curbKeys=1;"
    "const u='http://'+location.hostname+':{port}/key?a=';"
    "const send=a=>fetch(u+encodeURIComponent(a),{{mode:'no-cors'}}).catch(()=>{{}});"
    "const act=e=>{{"
    "if(e.metaKey||e.ctrlKey||e.altKey)return null;"
    "const k=e.key;"
    "if(k==='ArrowLeft')return e.shiftKey?'frame_prev':'slice_prev';"
    "if(k==='ArrowRight')return e.shiftKey?'frame_next':'slice_next';"
    "if(k==='[')return 'frame_prev';if(k===']')return 'frame_next';"
    "if(k==='Tab'&&!e.shiftKey)return 'other_side';"
    "if(k==='f'||k==='F')return 'focus';if(k==='c'||k==='C')return 'camera';"
    "if(k==='l'||k==='L')return 'lock';"
    "if(k==='o'||k==='O')return 'overlay';if(k==='z'||k==='Z')return 'zoom';"
    "if(k==='Escape')return 'escape';if(k==='?')return 'help';if(k==='Home')return 'recenter';"
    "return null;}};"
    "const h=e=>{{const t=e.target;"
    "if(t&&(t.tagName==='INPUT'||t.tagName==='TEXTAREA'||t.tagName==='SELECT'||t.isContentEditable))return;"
    "const a=act(e);if(!a)return;"
    "e.stopImmediatePropagation();e.preventDefault();"
    "if(e.type==='keydown'&&!e.repeat)send(a);}};"
    "window.addEventListener('keydown',h,true);window.addEventListener('keyup',h,true);}}"
)

KEY_HELP = """
| Key | Action |
|---|---|
| **← / →** | previous / next slice along the current curb (nearest → farthest, loops around) |
| **Tab** | jump to the other curb (the slice at the most similar distance) |
| **Shift + ← / →**, **[ / ]** | previous / next frame |
| **L** | lock / unlock the camera between frames (off = the view follows the car) |
| **O** | photo: overlay on / off (clean image) |
| **Z** | photo: zoom to the selected slice |
| **F** | focus the 3D view on the selected slice |
| **C** | view from the car's camera |
| **Home** | re-centre the view on this frame |
| **Esc** / **?** | close / open this window |
| click a slice | select it |
| W A S D / Q E / ↑ ↓ | move / raise / tilt the 3D camera |
| mouse | left-drag orbit · right-drag pan · scroll zoom |
"""


def key_html(port):
    """Hint line + the hidden <img> whose onerror installs the key listener (once per page)."""
    return ('<div style="font-size:12px;opacity:.7;padding:2px 0 4px">'
            '<b>← / →</b> slice · <b>Tab</b> other curb · <b>shift+← / →</b> frame · <b>L</b> lock camera · '
            '<b>?</b> all shortcuts (click the 3D view first)</div>'
            f'<img src="/__curb_keys_{port}.png" style="display:none" onerror="{_KEY_JS.format(port=port)}">')


def start_key_server(port, on_action):
    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            action = parse_qs(urlparse(self.path).query).get("a", [""])[0]
            try:
                on_action(action)
            except Exception as e:      # a bad request must not kill the server
                print("key handler error:", e)
            self.send_response(204)
            self.send_header("Access-Control-Allow-Origin", "*")
            self.end_headers()

        def log_message(self, *args):
            pass

    srv = ThreadingHTTPServer(("0.0.0.0", port), Handler)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv