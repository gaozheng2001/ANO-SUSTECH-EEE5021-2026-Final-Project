#!/usr/bin/env python3
"""Assemble the final beamer page PNGs into a PPTX with the three embedded videos.

Pages are rendered from ``report/final/final-slides.pdf`` at 300 dpi into
``report/final/pages300/`` (one ``slide-NN.png`` per page).  The PPTX is not
editable; it only adds the videos on top of the page images:

  page 3  (0-based 2): two-reactor demo             report/midterm2/demo/demo.mp4
  page 14 (0-based 13): a-scan animation            report/final/figs/fig_p14_animation.mp4
  page 19 (0-based 18): search replay               figures/viz/replay_a20/replay_a20.mp4

All three are configured like PowerPoint's Playback tab: start automatically,
loop until stopped, rewind after playing (and click-to-pause).

Run from ``code/`` after ``make_final_figs.py`` and ``make_p14_animation.py``:
    python main.py viz final-pptx
Requires optional ``python-pptx``.
"""
from __future__ import annotations

import argparse
import glob
from pathlib import Path

from lxml import etree
from pptx import Presentation
from pptx.oxml.ns import qn
from pptx.util import Inches

from core.paths import FINAL_DIR, FINAL_FIG_DIR, PROJECT_ROOT

PAGES_DIR = FINAL_DIR / "pages300"
OUT = FINAL_DIR / "final-slides.pptx"

# PowerPoint's saved playback timing for one autoplay+loop+rewind video.
# The placeholder shape id is 3 and the displayed media-call duration is 5100 ms
# (the demo clip); both are replaced per video below.
_TIMING_TEMPLATE = (
    '<p:timing xmlns:p="http://schemas.openxmlformats.org/presentationml/2006/main" '
    'xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main" '
    'xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships">'
    '<p:tnLst><p:par><p:cTn id="1" dur="indefinite" restart="never" nodeType="tmRoot">'
    '<p:childTnLst><p:seq concurrent="1" nextAc="seek"><p:cTn id="2" dur="indefinite" nodeType="mainSeq">'
    '<p:childTnLst><p:par><p:cTn id="3" fill="hold"><p:stCondLst><p:cond delay="indefinite"/>'
    '<p:cond evt="onBegin" delay="0"><p:tn val="2"/></p:cond></p:stCondLst><p:childTnLst>'
    '<p:par><p:cTn id="4" fill="hold"><p:stCondLst><p:cond delay="0"/></p:stCondLst><p:childTnLst>'
    '<p:par><p:cTn id="5" presetID="1" presetClass="mediacall" presetSubtype="0" fill="hold" nodeType="afterEffect">'
    '<p:stCondLst><p:cond delay="0"/></p:stCondLst><p:childTnLst><p:cmd type="call" cmd="playFrom(0.0)">'
    '<p:cBhvr><p:cTn id="6" dur="5100" fill="hold"/><p:tgtEl><p:spTgt spid="3"/></p:tgtEl></p:cBhvr>'
    '</p:cmd></p:childTnLst></p:cTn></p:par></p:childTnLst></p:cTn></p:par></p:childTnLst>'
    '</p:cTn></p:par></p:childTnLst></p:cTn><p:prevCondLst><p:cond evt="onPrev" delay="0"><p:tgtEl>'
    '<p:sldTgt/></p:tgtEl></p:cond></p:prevCondLst><p:nextCondLst><p:cond evt="onNext" delay="0"><p:tgtEl>'
    '<p:sldTgt/></p:tgtEl></p:cond></p:nextCondLst></p:seq><p:video><p:cMediaNode vol="80000">'
    '<p:cTn id="7" repeatCount="indefinite" fill="remove" display="0"><p:stCondLst>'
    '<p:cond delay="indefinite"/></p:stCondLst></p:cTn><p:tgtEl><p:spTgt spid="3"/></p:tgtEl>'
    '</p:cMediaNode></p:video><p:seq concurrent="1" nextAc="seek"><p:cTn id="8" restart="whenNotActive" '
    'fill="hold" evtFilter="cancelBubble" nodeType="interactiveSeq"><p:stCondLst>'
    '<p:cond evt="onClick" delay="0"><p:tgtEl><p:spTgt spid="3"/></p:tgtEl></p:cond></p:stCondLst>'
    '<p:endSync evt="end" delay="0"><p:rtn val="all"/></p:endSync><p:childTnLst><p:par>'
    '<p:cTn id="9" fill="hold"><p:stCondLst><p:cond delay="0"/></p:stCondLst><p:childTnLst><p:par>'
    '<p:cTn id="10" fill="hold"><p:stCondLst><p:cond delay="0"/></p:stCondLst><p:childTnLst><p:par>'
    '<p:cTn id="11" presetID="2" presetClass="mediacall" presetSubtype="0" fill="hold" nodeType="clickEffect">'
    '<p:stCondLst><p:cond delay="0"/></p:stCondLst><p:childTnLst><p:cmd type="call" cmd="togglePause">'
    '<p:cBhvr><p:cTn id="12" dur="1" fill="hold"/><p:tgtEl><p:spTgt spid="3"/></p:tgtEl></p:cBhvr>'
    '</p:cmd></p:childTnLst></p:cTn></p:par></p:childTnLst></p:cTn></p:par></p:childTnLst>'
    '</p:cTn></p:par></p:childTnLst></p:cTn><p:nextCondLst><p:cond evt="onClick" delay="0"><p:tgtEl>'
    '<p:spTgt spid="3"/></p:tgtEl></p:cond></p:nextCondLst></p:seq></p:childTnLst></p:cTn></p:par>'
    '</p:tnLst></p:timing>'
)

# (slide index, video path, poster image, (left, top, width, height) EMU, media-call duration ms)
VIDEO_PAGES = {
    2: dict(
        path=PROJECT_ROOT / "report" / "midterm2" / "demo" / "demo.mp4",
        poster=PROJECT_ROOT / "report" / "midterm2" / "assets" / "demo_frame_t050.png",
        box=(4434840, 1508760, 7406640, 4490275),
        duration_ms=5100,
    ),
    13: dict(
        path=FINAL_FIG_DIR / "fig_p14_animation.mp4",
        poster=FINAL_FIG_DIR / "fig_p14_animation_poster.png",
        box=(1397427, 2093080, 9397259, 3605872),
        duration_ms=3667,
    ),
    18: dict(
        path=PROJECT_ROOT / "figures" / "viz" / "replay_a20" / "replay_a20.mp4",
        poster=PROJECT_ROOT / "figures" / "viz" / "replay_a20" / "f_045.png",
        box=(4434840, 1508760, 7406640, 4376650),
        duration_ms=8400,
    ),
}


def _set_video_playback(slide, movie, duration_ms):
    """Set start=automatically, loop=indefinite, rewind=after playing for *movie*."""
    xml = (
        _TIMING_TEMPLATE.replace('dur="5100"', f'dur="{duration_ms}"')
        .replace('spid="3"', f'spid="{movie.shape_id}"')
    )
    timing = etree.fromstring(xml.encode("utf-8"))
    old = slide._element.find(qn("p:timing"))
    if old is None:
        slide._element.append(timing)
    else:
        slide._element.replace(old, timing)


def build(pages_dir=PAGES_DIR, out=OUT):
    pages = sorted(glob.glob(str(Path(pages_dir) / "slide-*.png")))
    if len(pages) != 22:
        raise SystemExit(f"expected 22 page PNGs in {pages_dir}, found {len(pages)}; "
                         "render report/final/final-slides.pdf at 300 dpi first")
    prs = Presentation()
    prs.slide_width, prs.slide_height = Inches(13.333), Inches(7.5)
    blank = prs.slide_layouts[6]
    for i, png in enumerate(pages):
        slide = prs.slides.add_slide(blank)
        slide.shapes.add_picture(png, 0, 0, width=prs.slide_width, height=prs.slide_height)
        v = VIDEO_PAGES.get(i)
        if not v:
            continue
        if not v["path"].exists():
            raise FileNotFoundError(f"missing video for page {i + 1}: {v['path']}")
        left, top, width, height = v["box"]
        movie = slide.shapes.add_movie(
            str(v["path"]), left, top, width, height,
            poster_frame_image=str(v["poster"]), mime_type="video/mp4",
        )
        _set_video_playback(slide, movie, v["duration_ms"])
    out = Path(out)
    prs.save(str(out))
    print(f"saved {out}: {len(pages)} pages, videos on pages {sorted(k + 1 for k in VIDEO_PAGES)}")
    return 0


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--pages", type=Path, default=PAGES_DIR,
                    help="directory with slide-NN.png page renders")
    ap.add_argument("--out", type=Path, default=OUT, help="output PPTX path")
    args = ap.parse_args(argv)
    return build(args.pages, args.out)


if __name__ == "__main__":
    raise SystemExit(main())
