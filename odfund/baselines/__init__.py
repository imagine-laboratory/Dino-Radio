"""External few-shot baselines: PET-DINO and GeCo2.

Neither runs in this repository's environment -- each needs its own checkout and
its own interpreter, configured through :mod:`odfund.paths`.  The modules here
drive them over the *same* paired episodes our detector sees (see
:mod:`odfund.episodes`) and normalise their outputs into one result schema, so
the comparison is like-for-like.  See ``docs/baselines.md`` for the setup.
"""
