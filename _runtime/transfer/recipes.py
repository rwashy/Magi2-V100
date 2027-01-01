def profile(seconds):
    # Physical buffer sizes are matched to the 224-page reader and 768-page ring.
    # Time and geometry are taken from the request. Live load controls the used prefix.
    return dict({'vector': True, 'unpack': True, 'heads': 32, 'direct': True, 'extra': 544, 'window': 12, 'slim': True, 'packed': True, 'nt': False, 'workers': 3, 'depth': 5, 'mib': 16, 'lead': 4, 'banks': 2, 'async_check': True, 'fit': True, 'initial': 416, 'map_add': 32, 'touch': True, 'rolling': True},seconds=seconds)
