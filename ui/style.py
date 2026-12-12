"""Page styling the theme cannot express: a centred conversation column, cards, chips and a
narrow-screen layout. Colours come from the theme's CSS variables where possible, so light and
dark both work."""

CSS = """
<style>
/* a centred reading column, like a chat app */
.block-container { max-width: 52rem; padding-top: 2.2rem; padding-bottom: 7rem; }
section[data-testid="stSidebar"] .block-container { padding-top: 1.2rem; }
/* the run list reads like a chat list: left-aligned, one line each */
section[data-testid="stSidebar"] button[data-testid^="stBaseButton"] { justify-content: flex-start; }
section[data-testid="stSidebar"] button[data-testid^="stBaseButton"] > div { justify-content: flex-start;
  width: 100%; overflow: hidden; }
section[data-testid="stSidebar"] button[data-testid^="stBaseButton"] p { text-align: left; white-space: nowrap;
  overflow: hidden; text-overflow: ellipsis; }

/* the empty-state greeting */
.ost-hero { text-align: center; margin: 9vh 0 1.2rem 0; }
.ost-hero h1 { font-family: Georgia, "Times New Roman", serif; font-weight: 500;
               font-size: 2.3rem; letter-spacing: -0.01em; margin-bottom: .35rem; }
.ost-hero p  { opacity: .72; font-size: 1rem; }
.ost-logo { display: inline-block; width: 2.2rem; height: 2.2rem; border-radius: .65rem;
            background: linear-gradient(135deg, #0F766E, #14B8A6); color: #fff;
            font-size: 1.25rem; line-height: 2.2rem; margin-bottom: .6rem; }

/* small rounded labels */
.ost-chip { display: inline-block; padding: .08rem .55rem; margin: 0 .3rem .25rem 0;
            border-radius: 999px; font-size: .78rem; font-weight: 500;
            border: 1px solid rgba(128,128,128,.28); white-space: nowrap; }
.ost-chip.ok   { background: rgba(16,185,129,.14); color: #0FA474; border-color: rgba(16,185,129,.40); }
.ost-chip.bad  { background: rgba(239,68,68,.12); color: #DC4A44; border-color: rgba(239,68,68,.38); }
.ost-chip.info { background: rgba(59,130,246,.12); color: #3B82F6; border-color: rgba(59,130,246,.36); }
.ost-chip.warn { background: rgba(245,158,11,.14); color: #B7791F; border-color: rgba(245,158,11,.42); }
.ost-chip.sys  { background: rgba(20,184,166,.12); color: #14A396; border-color: rgba(20,184,166,.38); }
.ost-meta { font-size: .82rem; opacity: .7; margin: .1rem 0 .5rem 0; }

/* the outcome card at the end of a reply */
.ost-card { border-radius: .9rem; padding: .85rem 1rem; margin: .4rem 0 .7rem 0;
            border: 1px solid rgba(128,128,128,.22); }
.ost-card.ok  { background: rgba(16,185,129,.07); border-color: rgba(16,185,129,.30); }
.ost-card.bad { background: rgba(239,68,68,.06); border-color: rgba(239,68,68,.28); }
.ost-card.warn { background: rgba(245,158,11,.08); border-color: rgba(245,158,11,.34); }
.ost-card.ask { background: rgba(59,130,246,.06); border-color: rgba(59,130,246,.28); }
.ost-card b { font-weight: 600; }

/* the decision trail: one line per choice */
.ost-trail { font-size: .86rem; line-height: 1.55; margin: .2rem 0 .6rem 0; }
.ost-trail .arrow { opacity: .55; }
.ost-trail code { font-size: .78rem; }

/* live progress lines inside the working panel */
.ost-step { font-size: .85rem; line-height: 1.5; margin: .05rem 0; }
.ost-step .who { font-family: ui-monospace, monospace; font-size: .78rem; padding: 0 .4rem;
                 border-radius: .35rem; background: rgba(128,128,128,.14); margin-right: .35rem; }
.ost-step .what { opacity: .65; }

/* long code and tables scroll instead of widening the page */
pre, .stCodeBlock { max-width: 100%; overflow-x: auto; }
div[data-testid="stTabs"] [role="tablist"] { overflow-x: auto; flex-wrap: nowrap; }

/* phones and narrow windows */
@media (max-width: 640px) {
  /* clear Streamlit's fixed header (about 3.75rem), or it covers the mode switcher */
  .block-container { padding-left: .8rem; padding-right: .8rem; padding-top: 4rem; }
  .ost-hero { margin-top: 4vh; }
  .ost-hero h1 { font-size: 1.7rem; }
  .ost-meta, .ost-trail, .ost-step { font-size: .8rem; }
  div[data-testid="stMetricValue"] { font-size: 1.15rem; }
  /* two example buttons per row: four stacked ones make the empty page taller than the screen, and
     the chat layout then scrolls to the bottom and hides the mode switcher */
  div[data-testid="column"], div[data-testid="stColumn"] { min-width: 45% !important; }
}

/* short phones: drop the intro line and tighten, so the page still fits and the controls stay on screen */
@media (max-width: 640px) and (max-height: 760px) {
  .ost-hero { margin: 0 0 .6rem 0; }
  .ost-hero p { display: none; }
  .ost-hero h1 { font-size: 1.5rem; margin: .2rem 0; }
  .block-container { padding-bottom: 5rem; }
}
</style>
"""
