"""P1 - visual-acoustic desynchronisation (the isochrony problem).

Hindi dubs of dense English explanations run 15-30 % longer than the source.
After the audio-side budget (small speed change + the following pause, see
:mod:`.timing`) the remaining *residual* must be absorbed somewhere:

* Path A (:mod:`.path_a_microhold`)       – freeze low-motion frames at dubbed pauses.
* Path B (:mod:`.path_b_interpolate`)     – smooth slow motion with synthesised frames.
* Path C (:mod:`.path_c_constrained_mt`)  – translate to the right spoken length up front.
"""
from .path_a_microhold import HoldSchedule, micro_hold, plan_holds, render_holds  # noqa: F401
from .path_b_interpolate import (  # noqa: F401
    DISFlowInterpolator,
    LinearBlend,
    get_interpolator,
    render_slowmo,
    retime_schedule,
)
from .path_c_constrained_mt import STRATEGIES, ConstrainedResult, DurationConstrainedTranslator  # noqa: F401
from .timing import SegmentTiming, TimingPlan, pause_fractions, plan_timing, uniform_stretch_report  # noqa: F401
