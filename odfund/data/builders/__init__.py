"""Dataset builders: raw release directories in, one packed HDF5 out.

Each builder writes the same layout -- images, depth, boxes, and a
capture-block assignment used to make leakage-free splits -- so the detector and
both baselines read every dataset through the same code path.
"""
