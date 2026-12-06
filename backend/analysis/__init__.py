"""
Analysis package for person scanning.

Stage 2: body analysis (YOLO Pose → proportions → classification)
Stage 3: face analysis (MediaPipe)
Stage 7: combined person profile
"""

from .body import analyze_body
from .face import analyze_face
from .profile import (
    analyze_person,
    build_person_profile,
    format_person_profile,
    print_person_profile,
    save_person_profile,
)
