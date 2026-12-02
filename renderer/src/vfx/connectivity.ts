/**
 * Distances through connected air, for volumes that grow outward from a point and are held back by walls (see
 * `VfxConnectivityGrowth`). Distances are measured in steps to all 26 neighbours (face, edge and corner steps
 * weighted 1, about 1.4 and about 1.7), so the front spreads round in open air rather than as a diamond. A step
 * past an edge or a corner is only taken when the cells it cuts past are air too, so nothing slips diagonally
 * between two voxels that touch along an edge.
 */

/** Distance units per cell along an axis. */
export const CONNECTIVITY_UNITS_PER_CELL = 10;
/** Distance of a cell not reached: walled off, or farther than the limit. */
export const CONNECTIVITY_UNREACHED = 0xffff;
/** Cells along each side of a brick, the unit a growing volume's cells are worked on in. */
export const CONNECTIVITY_BRICK_CELLS = 8;

const FACE_UNITS = 10;
const EDGE_UNITS = 14;
const CORNER_UNITS = 17;
/** Cells a seed inside a solid voxel is moved up by, at most, to find air. */
const SEED_CLIMB_CELLS = 8;

export interface ConnectivityInput {
  /** 1 for each solid cell of the box, x fastest, then y, then z. */
  solid: Uint8Array;
  dims: readonly [number, number, number];
  /** Cell the volume grows from; moved up when it is solid. */
  seed: readonly [number, number, number];
  /** Distances past this, in units, are left unreached. */
  maxUnits: number;
}

interface Step {
  offset: [number, number, number];
  units: number;
  /** Cells the step cuts past, which must be air for it to be taken. */
  past: Array<[number, number, number]>;
}

const STEPS: Step[] = (() => {
  const steps: Step[] = [];
  for (let dz = -1; dz <= 1; dz++) {
    for (let dy = -1; dy <= 1; dy++) {
      for (let dx = -1; dx <= 1; dx++) {
        const axes = Math.abs(dx) + Math.abs(dy) + Math.abs(dz);
        if (axes === 0) continue;
        const past: Array<[number, number, number]> = [];
        if (axes >= 2) {
          // Every cell between the two corners the step joins: its face neighbours along each axis, and for a
          // corner step also the edge neighbours
          const d = [dx, dy, dz];
          for (let mask = 1; mask < 7; mask++) {
            const o: [number, number, number] = [0, 0, 0];
            let valid = true;
            let count = 0;
            for (let a = 0; a < 3; a++) {
              if (mask & (1 << a)) {
                if (d[a] === 0) valid = false;
                o[a] = d[a];
                count++;
              }
            }
            if (valid && count < axes) past.push(o);
          }
        }
        steps.push({
          offset: [dx, dy, dz],
          units: axes === 1 ? FACE_UNITS : axes === 2 ? EDGE_UNITS : CORNER_UNITS,
          past,
        });
      }
    }
  }
  return steps;
})();

/**
 * Distance in units (see `CONNECTIVITY_UNITS_PER_CELL`) from the seed to every air cell of the box it connects
 * to, up to `maxUnits`; `CONNECTIVITY_UNREACHED` for the rest. A bucket queue (Dial's algorithm) keeps it
 * linear in the cells reached.
 */
export function computeConnectivity(input: ConnectivityInput): Uint16Array {
  const [nx, ny, nz] = input.dims;
  const solid = input.solid;
  const strideY = nx;
  const strideZ = nx * ny;
  const dist = new Uint16Array(nx * ny * nz).fill(CONNECTIVITY_UNREACHED);
  const maxUnits = Math.min(CONNECTIVITY_UNREACHED - 1, Math.max(0, Math.floor(input.maxUnits)));

  const sx = Math.floor(input.seed[0]);
  let sy = Math.floor(input.seed[1]);
  const sz = Math.floor(input.seed[2]);
  if (sx < 0 || sz < 0 || sx >= nx || sz >= nz || sy < 0 || sy >= ny) return dist;
  for (
    let i = 0;
    i < SEED_CLIMB_CELLS && sy < ny - 1 && solid[sx + sy * strideY + sz * strideZ];
    i++
  )
    sy++;
  const seedIndex = sx + sy * strideY + sz * strideZ;
  if (solid[seedIndex]) return dist;

  const stepDelta = STEPS.map((s) => s.offset[0] + s.offset[1] * strideY + s.offset[2] * strideZ);
  const pastDelta = STEPS.map((s) => s.past.map((p) => p[0] + p[1] * strideY + p[2] * strideZ));
  const ringSize = CORNER_UNITS + 1;
  const ring: number[][] = Array.from({ length: ringSize }, () => []);
  dist[seedIndex] = 0;
  ring[0].push(seedIndex);
  let pending = 1;

  for (let current = 0; pending > 0 && current <= maxUnits; current++) {
    const bucket = ring[current % ringSize];
    while (bucket.length > 0) {
      const index = bucket.pop()!;
      pending--;
      if (dist[index] !== current) continue;
      const x = index % nx;
      const y = ((index - x) / nx) % ny;
      const z = (index - x - y * nx) / strideZ;
      for (let s = 0; s < STEPS.length; s++) {
        const step = STEPS[s];
        const next = current + step.units;
        if (next > maxUnits) continue;
        const qx = x + step.offset[0];
        const qy = y + step.offset[1];
        const qz = z + step.offset[2];
        if (qx < 0 || qy < 0 || qz < 0 || qx >= nx || qy >= ny || qz >= nz) continue;
        const q = index + stepDelta[s];
        if (solid[q] || dist[q] <= next) continue;
        const past = pastDelta[s];
        let blocked = false;
        for (let p = 0; p < past.length; p++) {
          if (solid[index + past[p]]) {
            blocked = true;
            break;
          }
        }
        if (blocked) continue;
        dist[q] = next;
        ring[next % ringSize].push(q);
        pending++;
      }
    }
  }
  // Entries past the limit can still sit in the ring; they were never written to `dist`
  return dist;
}

/** Smallest distance of the cells of each brick of a box, bricks x fastest. */
export function brickMinimumDistances(
  dist: Uint16Array,
  dims: readonly [number, number, number],
): Uint16Array {
  const [nx, ny, nz] = dims;
  const b = CONNECTIVITY_BRICK_CELLS;
  const bx = Math.ceil(nx / b);
  const by = Math.ceil(ny / b);
  const bz = Math.ceil(nz / b);
  const out = new Uint16Array(bx * by * bz).fill(CONNECTIVITY_UNREACHED);
  let i = 0;
  for (let z = 0; z < nz; z++) {
    const rowZ = Math.floor(z / b) * bx * by;
    for (let y = 0; y < ny; y++) {
      const row = rowZ + Math.floor(y / b) * bx;
      for (let x = 0; x < nx; x++, i++) {
        const d = dist[i];
        const brick = row + Math.floor(x / b);
        if (d < out[brick]) out[brick] = d;
      }
    }
  }
  return out;
}
