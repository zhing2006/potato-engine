/** Placement and size of the World-Space Radiance Cache's probe grid. */
export interface WorldCacheGridSpec {
  originMeters: readonly [number, number, number];
  cellSizeMeters: number;
  dims: readonly [number, number, number];
}

/**
 * The 12 edges of the 8-probe sampling cube as `[lowCorner, highCorner, passBit at low, passBit at high]`.
 * Corner index: bit 0 = x1, bit 1 = y1, bit 2 = z1. A probe's 6-bit pass mask has one bit per neighbour that
 * can be reached through open air: +x = 1, -x = 2, +y = 4, -y = 8, +z = 16, -z = 32.
 */
export const CUBE_EDGES: ReadonlyArray<readonly [number, number, number, number]> = [
  [0, 1, 1, 2],
  [2, 3, 1, 2],
  [4, 5, 1, 2],
  [6, 7, 1, 2],
  [0, 2, 4, 8],
  [1, 3, 4, 8],
  [4, 6, 4, 8],
  [5, 7, 4, 8],
  [0, 4, 16, 32],
  [1, 5, 16, 32],
  [2, 6, 16, 32],
  [3, 7, 16, 32],
];
