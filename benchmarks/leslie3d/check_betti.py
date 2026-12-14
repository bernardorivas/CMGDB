"""Cross-check 3D run homology against sparse cubical boundaries over F_5."""
from itertools import product
from pathlib import Path
import json
import random
import struct
import subprocess
import tempfile

def rank(columns):
    pivots = {}
    for column in columns:
        while column:
            p = max(column)
            if p not in pivots:
                pivots[p] = column
                break
            q = pivots[p]
            m = (column[p] * pow(q[p], -1, 5)) % 5
            for i, v in q.items():
                c = (column.get(i, 0) - m*v) % 5
                if c:
                    column[i] = c
                else:
                    column.pop(i, None)
    return len(pivots)

def boundary(cell):
    # Odd coordinates denote unit intervals, even coordinates vertices.
    sign = 1
    result = {}
    for axis, x in enumerate(cell):
        if x % 2:
            for step in (-1, 1):
                face = cell[:axis] + (x+step,) + cell[axis+1:]
                result[face] = (sign*step) % 5
            sign *= -1
    return result

def betti(cubes):
    faces = [set() for _ in range(4)]
    faces[3] = {tuple(2*x+1 for x in xyz) for xyz in cubes}
    ranks = [0]*5
    for d in (3, 2, 1):
        columns = [boundary(c) for c in faces[d]]
        for col in columns:
            faces[d-1].update(col)
        ranks[d] = rank(columns)
    return [len(faces[d])-ranks[d]-ranks[d+1] for d in range(4)]

def shapes():
    # Every nonempty 2 x 2 x 2 configuration, including corner contacts.
    for mask in range(1, 256):
        yield [c for i,c in enumerate(product(range(2), repeat=3)) if mask & (1<<i)]
    shells = list(product(range(3), repeat=3))
    yield [p for p in shells if p != (1,1,1)]
    yield [p for p in shells if p[:2] != (1,1)]
    yield [p for p in shells if p not in [(1,1,1), (0,0,0)]]
    yield [p for p in shells if p not in [(1,1,1), (0,1,1)]]
    rng = random.Random(3105)
    for n in (3, 4, 5, 6):
        for _ in range(50):
            density = rng.uniform(.05,.98)
            pts = [p for p in product(range(n), repeat=3) if rng.random()<density]
            yield pts or [(0,0,0)]

if __name__ == '__main__':
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp)/'test.u64'
        for i,cubes in enumerate(shapes(),1):
            path.write_bytes(b''.join(struct.pack('<Q',64*x+8*y+z) for x,y,z in sorted(cubes)))
            result = json.loads(subprocess.check_output(['./sink_index','9',str(path),'--betti']))
            expected = betti(cubes)
            if result['betti'] != expected:
                raise ValueError((cubes, expected, result))
        print(f'Matched every Betti number for {i} cubical complexes over F_5.')
