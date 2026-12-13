import h5py, time
t0 = time.time()
f = h5py.File('/project/6001537/cdaley/calibrated-all-tiles/build/shape_catalog_comprehensive_ngmix.hdf5', 'r')
ks = list(f.keys()); print('top keys', len(ks), ks[:5], '%.0f s' % (time.time() - t0), flush=True)
o = f[ks[0]]
if isinstance(o, h5py.Dataset): print('dataset', o.shape, o.dtype.names, o.chunks)
else:
    k2 = list(o.keys()); print('group', ks[0], len(k2), k2[:5], flush=True)
    d = o[k2[0]]
    print(type(d), getattr(d, 'shape', None), getattr(d, 'dtype', None) if not hasattr(d, 'keys') else list(d.keys())[:80])
print('%.0f s' % (time.time() - t0))
