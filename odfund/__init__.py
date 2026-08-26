"""Training-free few-shot object detection with frozen vision foundation models.

The detector never updates a weight.  It reads patch tokens out of a frozen
backbone, turns a handful of support boxes into a whitened prototype, projects
the query onto it, and decodes the resulting score field into instances with an
Otsu threshold whose class count is fitted on the support set.

Layout::

    odfund.paths       every machine-specific path, resolved from env or YAML
    odfund.data        packed HDF5 datasets and the builders that create them
    odfund.encoders    frozen DINOv2 / AM-RADIO backbones and the token cache
    odfund.detector    prototypes, thresholding, decoding, metrics
    odfund.baselines   PET-DINO and GeCo2, each driven in its own interpreter
    odfund.episodes    the paired episode protocol shared by every method
"""

__version__ = "1.0.0"
