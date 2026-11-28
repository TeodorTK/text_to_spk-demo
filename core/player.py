"""A small HTML5 audio player: scrub bar, skip buttons and live speed control."""
from __future__ import annotations

import base64

# Streamlit components run inside a sandboxed iframe, so the whole player -
# markup, style and script - is self-contained here.
_TEMPLATE = """
<meta charset="utf-8">
<style>
  .sap-wrap {{
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
    border: 1px solid rgba(128,128,128,.35);
    border-radius: 12px;
    padding: 14px 16px 12px;
    background: rgba(128,128,128,.07);
    color: inherit;
  }}
  .sap-title {{ font-size: .82rem; opacity: .75; margin-bottom: 8px; }}
  .sap-wrap audio {{ width: 100%; display: block; }}
  .sap-row {{ display: flex; flex-wrap: wrap; gap: 6px; align-items: center; margin-top: 10px; }}
  .sap-row button {{
    font: inherit; font-size: .8rem; line-height: 1;
    padding: 6px 10px; border-radius: 8px; cursor: pointer;
    border: 1px solid rgba(128,128,128,.4); background: transparent; color: inherit;
  }}
  .sap-row button:hover {{ border-color: currentColor; }}
  .sap-row button.active {{ background: #ff4b4b; border-color: #ff4b4b; color: #fff; }}
  .sap-sep {{ flex: 1 1 auto; }}
  .sap-time {{ font-variant-numeric: tabular-nums; font-size: .8rem; opacity: .75; }}
</style>

<div class="sap-wrap">
  <div class="sap-title">{label}</div>
  <audio id="sap-audio" controls preload="metadata" src="data:audio/mpeg;base64,{b64}"></audio>
  <div class="sap-row">
    <button onclick="sapSkip(-15)">&#8630; 15s</button>
    <button onclick="sapSkip(15)">15s &#8631;</button>
    <span style="opacity:.6;font-size:.8rem;margin-left:6px">speed</span>
    {speed_buttons}
    <span class="sap-sep"></span>
    <span class="sap-time" id="sap-time">0:00</span>
  </div>
</div>

<script>
  const sapAudio = document.getElementById('sap-audio');
  function sapSkip(sec) {{
    sapAudio.currentTime = Math.max(0, Math.min(sapAudio.duration || 1e9, sapAudio.currentTime + sec));
  }}
  function sapRate(rate, el) {{
    sapAudio.playbackRate = rate;
    document.querySelectorAll('.sap-rate').forEach(b => b.classList.remove('active'));
    el.classList.add('active');
  }}
  function sapFmt(t) {{
    if (!isFinite(t)) return '0:00';
    const h = Math.floor(t / 3600), m = Math.floor((t % 3600) / 60), s = Math.floor(t % 60);
    return (h ? h + ':' + String(m).padStart(2, '0') : m) + ':' + String(s).padStart(2, '0');
  }}
  function sapUpdate() {{
    document.getElementById('sap-time').textContent =
      sapFmt(sapAudio.currentTime) + ' / ' + sapFmt(sapAudio.duration);
  }}
  sapAudio.addEventListener('timeupdate', sapUpdate);
  sapAudio.addEventListener('loadedmetadata', sapUpdate);
</script>
"""


def audio_player_html(audio: bytes, label: str = "", speeds: list[float] | None = None) -> str:
    """Build the player markup for a block of MP3 bytes."""
    speeds = speeds or [0.75, 1.0, 1.25, 1.5, 1.75, 2.0]
    buttons = "".join(
        '<button class="sap-rate{active}" onclick="sapRate({rate}, this)">{rate}x</button>'.format(
            rate=s, active=" active" if abs(s - 1.0) < 1e-9 else ""
        )
        for s in speeds
    )
    return _TEMPLATE.format(
        b64=base64.b64encode(audio).decode("ascii"),
        label=label,
        speed_buttons=buttons,
    )
