"""P5 - on-screen text localisation.

A Hindi voice over English slides splits the student's attention. All paths
share detection (:mod:`.detect`) and slide segmentation (:mod:`.keyframes`):
slides are static, so only one keyframe per slide interval is analysed.

* Path A (:mod:`.path_a_inpaint`)    – erase glyphs, inpaint, render the translation in place.
* Path B (:mod:`.path_b_overlay`)    – positioned opaque-box subtitles (ASS / JSON), pixels untouched.
* Path C (:mod:`.path_c_coursebook`) – a localised HTML/PDF handout of the unique slides.
"""
from .detect import OpenCVTextDetector, TextBox, attach_text, get_detector, iou  # noqa: F401
from .keyframes import SlideInterval, SlideTrack, change_recall, detect_slides, dhash, hamming  # noqa: F401
from .path_a_inpaint import CachedTranslate, inpaint, localize_frame, localize_video, text_mask  # noqa: F401
from .path_b_overlay import build_overlays, burn_in, occlusion_ratio, write_ass, write_json  # noqa: F401
from .path_c_coursebook import build_coursebook, write_html, write_pdf  # noqa: F401
from .render import draw_texts, estimate_colors, find_font, fit_font_size  # noqa: F401
