"""The training-free detector.

The pipeline is four stages, one module each: build a prototype from the
support boxes (:mod:`prototypes`), threshold the resulting score field
(:mod:`otsu`), decode the mask into instances (:mod:`decode`), and score them
against the ground truth (:mod:`metrics`).  :mod:`geometry` holds the box and
peak primitives the last three share.

Importing the names from here keeps call sites stable if a function later moves
between modules.
"""

from odfund.detector.decode import (
    fit_otsu_instance_prior,
    otsu_instance_boxes,
    region_boxes,
    select_otsu_classes,
)
from odfund.detector.geometry import (
    bipartite_match,
    box_iou,
    centers_to_boxes,
    match,
    match_iou,
    peaks,
    peaks_with_suppressed,
)
from odfund.detector.metrics import (
    evaluate,
    evaluate_otsu_instances,
    evaluate_regions,
    pick_region_threshold,
    pick_threshold,
    support_min_dist,
)
from odfund.detector.otsu import (
    foreground_threshold,
    multilevel_otsu_thresholds,
    otsu_threshold,
)
from odfund.detector.prototypes import (
    area_to_core,
    patch_labels,
    prototype,
    pyramid_prototype,
    whitened_prototype,
    whitened_pyramid_prototype,
)

__all__ = [
    "area_to_core", "bipartite_match", "box_iou", "centers_to_boxes",
    "evaluate", "evaluate_otsu_instances", "evaluate_regions",
    "fit_otsu_instance_prior", "foreground_threshold", "match", "match_iou",
    "multilevel_otsu_thresholds", "otsu_instance_boxes", "otsu_threshold",
    "patch_labels", "peaks", "peaks_with_suppressed", "pick_region_threshold",
    "pick_threshold", "prototype", "pyramid_prototype", "region_boxes",
    "select_otsu_classes", "support_min_dist", "whitened_prototype",
    "whitened_pyramid_prototype",
]
