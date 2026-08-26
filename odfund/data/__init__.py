"""Packed-dataset access.

Every dataset in the paper is packed into one HDF5 file with the same layout --
images, depth, boxes, and a leakage-free split assignment -- so a single reader
serves all three.
"""

from odfund.data.h5 import PineappleH5, collate

__all__ = ["PineappleH5", "collate"]
