"""Animated pipeline for the Home page: the whole idea told in a 12-second loop.

Phase A (0-33%): all three sensors healthy, full evidence.
Phase B (34-75%): sound fails; its line breaks, the model switches to vibration + speed, an
                  inferred estimate of sound appears (shown, never evidence).
Phase C (77-92%): sound returns and is checked before it is trusted again; then back to A.

Self-contained SVG and CSS, our own work, following Material Design motion principles (short
eased transitions, motion only where something changes). With "reduce motion" switched on, the
animation stops and phase A is shown as a still diagram.
"""

from sensefusion.ui_fonts import FONT_FACES  # self-hosted (SECURITY_REVIEW S31)

HTML = (
    """
<style>
"""
    + FONT_FACES
    + """
  html, body { margin: 0; overflow: hidden; }
  body { background: transparent; font-family: Barlow, "Segoe UI", sans-serif; }
  /* Never taller than its frame on Home (345 px), so it never needs a scrollbar. */
  svg { width: 100%; height: auto; max-height: 340px; display: block; }
  .box { fill: #FFFFFF; stroke: #C9D1D6; stroke-width: 1.5; }
  .name { font-size: 16px; font-weight: 600; fill: #1C2B34; }
  .small { font-size: 13px; fill: #4A5961; }
  .ok { fill: #2E6B47; font-weight: 600; font-size: 13px; }
  .bad { fill: #A3362A; font-weight: 600; font-size: 13px; }
  .rec { fill: #A86B12; font-weight: 600; font-size: 13px; }
  .flow { fill: none; stroke: #1F5F8B; stroke-width: 3; stroke-dasharray: 8 6;
          animation: flow 1s linear infinite; }
  .inferred { fill: none; stroke: #A86B12; stroke-width: 3; stroke-dasharray: 8 6;
              animation: flow 1s linear infinite; }
  .broken { fill: none; stroke: #8B959C; stroke-width: 3; }
  .dotted { fill: none; stroke: #8B959C; stroke-width: 1.5; stroke-dasharray: 2 4; }
  .caption { font-size: 15px; fill: #1C2B34; }
  @keyframes flow { to { stroke-dashoffset: -14; } }
  /* Visibility windows on a 12 s loop. Base opacity = the still diagram (phase A). */
  .winA { opacity: 1; animation: winA 12s infinite; }
  .winB { opacity: 0; animation: winB 12s infinite; }
  .winC { opacity: 0; animation: winC 12s infinite; }
  .winBC { opacity: 0; animation: winBC 12s infinite; }
  .notB { opacity: 1; animation: notB 12s infinite; }
  .cap1 { opacity: 1; animation: cap1 12s infinite; }
  .cap3 { opacity: 0; animation: cap3 12s infinite; }
  @keyframes winA { 0%, 32% { opacity: 1; } 34%, 91% { opacity: 0; } 93%, 100% { opacity: 1; } }
  @keyframes winB { 0%, 33% { opacity: 0; } 36%, 74% { opacity: 1; } 77%, 100% { opacity: 0; } }
  @keyframes winC { 0%, 75% { opacity: 0; } 78%, 90% { opacity: 1; } 93%, 100% { opacity: 0; } }
  @keyframes winBC { 0%, 33% { opacity: 0; } 36%, 90% { opacity: 1; } 93%, 100% { opacity: 0; } }
  @keyframes notB { 0%, 32% { opacity: 1; } 34%, 75% { opacity: 0; } 78%, 100% { opacity: 1; } }
  @keyframes cap1 { 0%, 31% { opacity: 1; } 34%, 100% { opacity: 0; } }
  @keyframes cap3 { 0%, 75% { opacity: 0; } 78%, 98% { opacity: 1; } 100% { opacity: 0; } }
  @media (prefers-reduced-motion: reduce) { * { animation: none !important; } }
</style>
<svg viewBox="0 0 900 340" preserveAspectRatio="xMinYMid meet" role="img" aria-labelledby="t d">
  <title id="t">How SenseFusion works</title>
  <desc id="d">Three sensors feed health checks, then a model that uses observed data only, then
  the machine assessment. When the sound sensor fails, its readings are estimated and shown but
  never used as evidence; when it returns it is checked before it is trusted again.</desc>

  <!-- sensors -->
  <rect class="box" x="10" y="20" width="170" height="58"/>
  <text class="name" x="24" y="44">Vibration</text><text class="ok" x="24" y="65">✓ OK</text>
  <rect class="box" x="10" y="122" width="170" height="58"/>
  <text class="name" x="24" y="146">Sound</text>
  <text class="ok winA" x="24" y="167">✓ OK</text>
  <text class="bad winB" x="24" y="167">✕ Missing</text>
  <text class="rec winC" x="24" y="167">↻ Recovering, checked</text>
  <rect class="box" x="10" y="224" width="170" height="58"/>
  <text class="name" x="24" y="248">Rotation speed</text><text class="ok" x="24" y="269">✓ OK</text>

  <!-- sensor lines -->
  <path class="flow" d="M180 49 C215 49 215 150 250 150"/>
  <path class="flow notB" d="M180 151 H250"/>
  <g class="winB"><path class="broken" d="M180 151 H204"/><path class="broken" d="M226 151 H250"/>
    <text class="bad" x="208" y="156">✕</text></g>
  <path class="flow" d="M180 253 C215 253 215 150 250 150"/>

  <!-- health checks, model, tag -->
  <rect class="box" x="250" y="110" width="170" height="80"/>
  <text class="name" x="264" y="142">Health and</text>
  <text class="name" x="264" y="164">consistency checks</text>
  <path class="flow" d="M420 150 H470"/>
  <rect class="box" x="470" y="110" width="170" height="80" style="stroke:#1F5F8B"/>
  <text class="name" x="484" y="140">Model, observed only</text>
  <text class="small winA" x="484" y="163">vibration + sound + speed</text>
  <text class="small winBC" x="484" y="163">vibration + speed</text>
  <path class="flow" d="M640 150 H690"/>
  <rect class="box" x="690" y="95" width="200" height="112"/>
  <rect x="690" y="95" width="10" height="112" fill="#A3362A"/>
  <text x="712" y="126" style="font-size:19px;font-weight:700;fill:#A3362A">Likely imbalance</text>
  <text class="small winA" x="712" y="150">Evidence: 3 of 3 sensors</text>
  <text class="small winA" x="712" y="170">Plan an inspection</text>
  <text class="small winBC" x="712" y="150">Verify manually:</text>
  <text class="small winBC" x="712" y="170">evidence 2 of 3 sensors,</text>
  <text class="small winBC" x="712" y="190">repair the sound sensor</text>

  <!-- inferred estimate branch -->
  <g class="winB">
    <path class="inferred" d="M335 190 V262 H470"/>
    <rect x="470" y="234" width="170" height="58" fill="#FFFFFF" stroke="#A86B12"
          stroke-width="2" stroke-dasharray="6 4"/>
    <text class="name" x="484" y="258" style="fill:#A86B12">◐ Estimate of sound</text>
    <text class="small" x="484" y="279">inferred, with a range</text>
    <path class="dotted" d="M640 263 H790 V207"/>
    <text class="small" x="650" y="285">shown, never used as evidence</text>
  </g>

  <!-- captions -->
  <text class="caption cap1" x="10" y="326">1. All three sensors are healthy, so the assessment uses full evidence.</text>
  <text class="caption winB" x="10" y="326">2. Sound fails: it is excluded, its readings are estimated, and the assessment asks for a check.</text>
  <text class="caption cap3" x="10" y="326">3. Sound returns: it is compared with the estimate for 3 seconds before it is trusted again.</text>
</svg>
"""
)
