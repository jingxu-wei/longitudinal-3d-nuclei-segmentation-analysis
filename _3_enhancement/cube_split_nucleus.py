def cube_split_nucleus(nucleus_real, block_size=(30, 30, 30)):

    bz, by, bx = block_size
    Z, Y, X = nucleus_real.shape

    cubes = []
    coords = []

    for z0 in range(0, Z, bz):
        for y0 in range(0, Y, by):
            for x0 in range(0, X, bx):
                z1, y1, x1 = min(z0+bz, Z), min(y0+by, Y), min(x0+bx, X)
                cube = nucleus_real[z0:z1, y0:y1, x0:x1]

                if not cube.any():
                    continue
                
                cubes.append(cube)
                coords.append((z0, y0, x0))
                
    return cubes, coords