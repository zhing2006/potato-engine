/** Side of the atlas in cells. */
export const VOLUME_ATLAS_CELLS = 128;
/** Sides of the slots a volume can take, smallest first. */
export const VOLUME_SLOT_SIZES = [16, 32, 64] as const;
/** Side of the bricks a volume is updated in, in cells. */
export const VOLUME_BRICK_CELLS = 8;
/**
 * Cells of a slot of the growth page, which holds the volumes that grow through connected air (see
 * `VfxConnectivityGrowth`): large ones, each with its own slot of this size.
 */
export const GROWTH_SLOT_DIMS = [128, 64, 128] as const;
/** Slots of the growth page along x and along z; the page is one slot tall. */
export const GROWTH_PAGE_SLOTS_X = 2;
export const GROWTH_PAGE_SLOTS_Z = 2;
export const GROWTH_SLOT_COUNT = GROWTH_PAGE_SLOTS_X * GROWTH_PAGE_SLOTS_Z;
export const GROWTH_SLOT_CELLS = GROWTH_SLOT_DIMS[0] * GROWTH_SLOT_DIMS[1] * GROWTH_SLOT_DIMS[2];

export interface VolumeSlot {
  /** Lowest corner of the slot in the atlas, in cells. */
  readonly x: number;
  readonly y: number;
  readonly z: number;
  /** Side of the slot in cells. */
  readonly size: number;
}

/** Side of the smallest slot a box of `dims` cells fits in, or null when it fits in none. */
export function slotSizeFor(dims: readonly [number, number, number]): number | null {
  const longest = Math.max(dims[0], dims[1], dims[2]);
  for (const size of VOLUME_SLOT_SIZES) {
    if (longest <= size) return size;
  }
  return null;
}

/**
 * Hands out cubes of the volume atlas: 64-cell slots, each of which can be split into eight 32-cell slots, and
 * those again into 16-cell slots. A freed slot joins its seven siblings back into the larger one when they are
 * all free, so small effects do not leave the atlas unable to hold a large one.
 */
export class VolumeAtlasAllocator {
  /** Free slots by size, each as a packed corner (see `pack`). */
  private readonly free = new Map<number, Set<number>>();

  constructor() {
    for (const size of VOLUME_SLOT_SIZES) this.free.set(size, new Set());
    const largest = VOLUME_SLOT_SIZES[VOLUME_SLOT_SIZES.length - 1];
    const set = this.free.get(largest)!;
    for (let z = 0; z < VOLUME_ATLAS_CELLS; z += largest) {
      for (let y = 0; y < VOLUME_ATLAS_CELLS; y += largest) {
        for (let x = 0; x < VOLUME_ATLAS_CELLS; x += largest) set.add(pack(x, y, z));
      }
    }
  }

  /** A free slot of `size` cells a side (one of `VOLUME_SLOT_SIZES`), or null when the atlas is full. */
  allocate(size: number): VolumeSlot | null {
    const corner = this.take(size);
    if (corner === null) return null;
    return { x: corner & 0xff, y: (corner >> 8) & 0xff, z: (corner >> 16) & 0xff, size };
  }

  release(slot: VolumeSlot): void {
    let { x, y, z, size } = slot;
    const largest = VOLUME_SLOT_SIZES[VOLUME_SLOT_SIZES.length - 1];
    while (size < largest) {
      const parentSize = size * 2;
      const px = x - (x % parentSize);
      const py = y - (y % parentSize);
      const pz = z - (z % parentSize);
      const set = this.free.get(size)!;
      const siblings: number[] = [];
      for (let i = 0; i < 8; i++) {
        const sx = px + (i & 1) * size;
        const sy = py + ((i >> 1) & 1) * size;
        const sz = pz + ((i >> 2) & 1) * size;
        if (sx === x && sy === y && sz === z) continue;
        siblings.push(pack(sx, sy, sz));
      }
      if (!siblings.every((s) => set.has(s))) break;
      for (const s of siblings) set.delete(s);
      x = px;
      y = py;
      z = pz;
      size = parentSize;
    }
    this.free.get(size)!.add(pack(x, y, z));
  }

  private take(size: number): number | null {
    const set = this.free.get(size);
    if (!set) return null;
    const first = set.values().next();
    if (!first.done) {
      set.delete(first.value);
      return first.value;
    }
    // Split a slot of the next size up: one eighth is taken, the other seven become free
    const parent = this.take(size * 2);
    if (parent === null) return null;
    const px = parent & 0xff;
    const py = (parent >> 8) & 0xff;
    const pz = (parent >> 16) & 0xff;
    for (let i = 1; i < 8; i++) {
      set.add(pack(px + (i & 1) * size, py + ((i >> 1) & 1) * size, pz + ((i >> 2) & 1) * size));
    }
    return parent;
  }
}

function pack(x: number, y: number, z: number): number {
  return x | (y << 8) | (z << 16);
}
