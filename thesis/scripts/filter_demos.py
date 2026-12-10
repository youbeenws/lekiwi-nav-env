"""Copy episodes with seed >= min_seed from a demo hdf5 into a new file (keeps the expert version consistent).
usage: filter_demos.py <in.hdf5> <out.hdf5> <min_seed>"""
import sys
import h5py

src, dst, min_seed = sys.argv[1], sys.argv[2], int(sys.argv[3])
n = 0
with h5py.File(src, "r") as fi, h5py.File(dst, "w") as fo:
    for k in fi.keys():
        if k.startswith("episode_") and int(k.split("_")[1]) >= min_seed:
            fi.copy(k, fo)
            n += 1
print(f"{n} episodes with seed >= {min_seed} -> {dst}")
