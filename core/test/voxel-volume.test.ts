import { describe, expect, test } from 'vitest';
import {
  BUILTIN_MATERIAL_IDS,
  CELL_EMPTY,
  CELL_MIXED,
  CELL_SOLID,
  decodeCellKind,
  fillBox,
  hollowRoom,
  VoxelVolume,
} from '../src/index.ts';

describe.concurrent('VoxelVolume sparse storage & CSG invariants', () => {
  test('reads the solid mask of a box brick by brick exactly as voxel by voxel, past the volume edges too', () => {
    const vol = new VoxelVolume({ sizeX: 32, sizeY: 32, sizeZ: 32, chunkSize: 16 });
    // A uniform brick, a mixed one, a floor across many bricks, and air everywhere else
    vol.fillBrickUniform(1, 1, 1, BUILTIN_MATERIAL_IDS.CONCRETE);
    fillBox(vol, 0, 0, 0, 31, 2, 31, BUILTIN_MATERIAL_IDS.STONE_TILE);
    vol.setVoxel(19, 20, 21, BUILTIN_MATERIAL_IDS.WOOD_PLANK);
    vol.setVoxel(10, 10, 10, BUILTIN_MATERIAL_IDS.AIR);
    // Not aligned to bricks, and hanging over the volume's low and high sides
    const [ox, oy, oz, nx, ny, nz] = [-3, -2, 5, 29, 37, 30];
    const mask = vol.readSolidMask(ox, oy, oz, nx, ny, nz);
    let i = 0;
    let solid = 0;
    for (let z = 0; z < nz; z++) {
      for (let y = 0; y < ny; y++) {
        for (let x = 0; x < nx; x++, i++) {
          const expected =
            vol.getVoxel(ox + x, oy + y, oz + z) !== BUILTIN_MATERIAL_IDS.AIR ? 1 : 0;
          if (mask[i] !== expected) throw new Error(`voxel ${ox + x},${oy + y},${oz + z}`);
          solid += expected;
        }
      }
    }
    expect(solid).toBeGreaterThan(1000);
  });

  test('promotes Empty -> Solid -> Mixed and collapses back when homogenized, recycling brick slots', () => {
    const vol = new VoxelVolume({ sizeX: 16, sizeY: 16, sizeZ: 16, chunkSize: 16 });
    expect(vol.allocatedBrickSlots).toBe(0);

    // Uniform brick fill uses zero pool slots
    vol.fillBrickUniform(0, 0, 0, BUILTIN_MATERIAL_IDS.CONCRETE);
    expect(vol.allocatedBrickSlots).toBe(0);
    expect(decodeCellKind(vol.indirection[vol.brickIndex(0, 0, 0)])).toBe(CELL_SOLID);
    expect(vol.getVoxel(3, 4, 5)).toBe(BUILTIN_MATERIAL_IDS.CONCRETE);

    // Carving 1 voxel promotes Solid -> Mixed and allocates 1 slot
    vol.setVoxel(3, 4, 5, BUILTIN_MATERIAL_IDS.AIR);
    expect(vol.allocatedBrickSlots).toBe(1);
    expect(decodeCellKind(vol.indirection[vol.brickIndex(0, 0, 0)])).toBe(CELL_MIXED);
    expect(vol.getVoxel(3, 4, 5)).toBe(BUILTIN_MATERIAL_IDS.AIR);
    expect(vol.getVoxel(3, 4, 6)).toBe(BUILTIN_MATERIAL_IDS.CONCRETE);

    // Restoring that single voxel collapses Mixed -> Solid and reclaims the slot
    vol.setVoxel(3, 4, 5, BUILTIN_MATERIAL_IDS.CONCRETE);
    expect(vol.allocatedBrickSlots).toBe(0);
    expect(decodeCellKind(vol.indirection[vol.brickIndex(0, 0, 0)])).toBe(CELL_SOLID);

    // Clearing whole brick resets macro occupancy bit
    vol.fillBrickUniform(0, 0, 0, BUILTIN_MATERIAL_IDS.AIR);
    expect(decodeCellKind(vol.indirection[vol.brickIndex(0, 0, 0)])).toBe(CELL_EMPTY);
    expect(vol.isMacroNonEmpty(0, 0, 0)).toBe(false);
  });

  test('tracks 64-bit macro occupancy across both low and high 32-bit words', () => {
    // 32x32x32 voxels = 4x4x4 = 64 bricks = 1 macro cell
    const vol = new VoxelVolume({ sizeX: 32, sizeY: 32, sizeZ: 32, chunkSize: 16 });
    expect(vol.isMacroNonEmpty(0, 0, 0)).toBe(false);

    // Brick (3, 3, 3) maps to bitIndex = 3 | (3<<2) | (3<<4) = 63 (highest bit of hi32 word)
    vol.setVoxel(31, 31, 31, BUILTIN_MATERIAL_IDS.RED_BRICK);
    expect(vol.isMacroNonEmpty(0, 0, 0)).toBe(true);
    expect(vol.macroMask[0]).toBe(0);
    expect(vol.macroMask[1]).toBe(0x80000000);

    vol.setVoxel(31, 31, 31, BUILTIN_MATERIAL_IDS.AIR);
    expect(vol.isMacroNonEmpty(0, 0, 0)).toBe(false);
  });

  test('editing a chunk-corner voxel invalidates face, edge, and diagonal corner neighbors for vertex AO', () => {
    const vol = new VoxelVolume({ sizeX: 32, sizeY: 32, sizeZ: 32, chunkSize: 16 });
    fillBox(vol, 0, 0, 0, 31, 31, 31, BUILTIN_MATERIAL_IDS.CONCRETE);
    vol.consumeDirtyChunks(); // clear initial fill

    // Voxel (16, 16, 16) sits at the corner of chunk (1,1,1), touching all 8 chunks in [0..1]^3
    vol.setVoxel(16, 16, 16, BUILTIN_MATERIAL_IDS.AIR);
    const dirty = vol.consumeDirtyChunks();
    expect(dirty).toContain(vol.chunkIndex(1, 1, 1));
    expect(dirty).toContain(vol.chunkIndex(0, 1, 1));
    expect(dirty).toContain(vol.chunkIndex(0, 0, 1));
    expect(dirty).toContain(vol.chunkIndex(0, 0, 0));
    expect(dirty.length).toBe(8);
  });

  test('uniform brick fillBox invalidates all diagonal neighbor chunks touching any brick corner', () => {
    const vol = new VoxelVolume({ sizeX: 32, sizeY: 32, sizeZ: 16, chunkSize: 16 });
    vol.consumeDirtyChunks();

    // Fill brick (1, 2, 0) covering x=8..15, y=16..23, z=0..7 via fast uniform brick path.
    // Corner (15, 16, 0) touches +X/-Y diagonal chunk (1, 0, 0) (chunk (1,0,0) has x=16..31, y=0..15).
    fillBox(vol, 8, 16, 0, 15, 23, 7, BUILTIN_MATERIAL_IDS.RED_BRICK);
    const dirty = vol.consumeDirtyChunks();
    expect(dirty).toContain(vol.chunkIndex(0, 1, 0)); // own chunk
    expect(dirty).toContain(vol.chunkIndex(1, 1, 0)); // +X face neighbor
    expect(dirty).toContain(vol.chunkIndex(0, 0, 0)); // -Y face neighbor
    expect(dirty).toContain(vol.chunkIndex(1, 0, 0)); // +X/-Y diagonal neighbor
  });

  test('hollowRoom builds layered outer shell, inner lining, floor, ceiling, and empty interior', () => {
    const vol = new VoxelVolume({ sizeX: 24, sizeY: 24, sizeZ: 24, chunkSize: 16 });
    hollowRoom(vol, {
      minX: 2,
      minY: 2,
      minZ: 2,
      maxX: 21,
      maxY: 18,
      maxZ: 21,
      wallThickness: 2,
      outerWallMaterial: BUILTIN_MATERIAL_IDS.RED_BRICK,
      innerWallMaterial: BUILTIN_MATERIAL_IDS.WHITE_PLASTER,
      floorMaterial: BUILTIN_MATERIAL_IDS.TERRACOTTA,
      ceilingMaterial: BUILTIN_MATERIAL_IDS.WOOD_PLANK,
    });

    expect(vol.getVoxel(2, 10, 10)).toBe(BUILTIN_MATERIAL_IDS.RED_BRICK); // outer wall skin
    expect(vol.getVoxel(3, 10, 10)).toBe(BUILTIN_MATERIAL_IDS.WHITE_PLASTER); // inner wall lining
    expect(vol.getVoxel(10, 3, 10)).toBe(BUILTIN_MATERIAL_IDS.TERRACOTTA); // floor surface
    expect(vol.getVoxel(10, 17, 10)).toBe(BUILTIN_MATERIAL_IDS.WOOD_PLANK); // ceiling surface
    expect(vol.getVoxel(10, 10, 10)).toBe(BUILTIN_MATERIAL_IDS.AIR); // hollow interior
  });
  test('batchEdit reuses a slot freed earlier in the same batch when the brick pool is full', () => {
    const vol = new VoxelVolume({
      sizeX: 16,
      sizeY: 8,
      sizeZ: 8,
      chunkSize: 16,
      maxBricks: 1,
      initialBrickCapacity: 1,
    });
    vol.setVoxel(0, 0, 0, BUILTIN_MATERIAL_IDS.CONCRETE); // mixed brick holding the only pool slot
    fillBox(vol, 8, 0, 0, 15, 7, 7, BUILTIN_MATERIAL_IDS.RED_BRICK); // uniform brick, no slot

    vol.batchEdit(() => {
      vol.setVoxel(0, 0, 0, BUILTIN_MATERIAL_IDS.AIR); // first brick is now all air
      vol.setVoxel(9, 1, 1, BUILTIN_MATERIAL_IDS.AIR); // second brick needs a slot to become mixed
    });

    expect(vol.getVoxel(0, 0, 0)).toBe(BUILTIN_MATERIAL_IDS.AIR);
    expect(vol.getVoxel(9, 1, 1)).toBe(BUILTIN_MATERIAL_IDS.AIR);
    expect(vol.getVoxel(10, 1, 1)).toBe(BUILTIN_MATERIAL_IDS.RED_BRICK);
  });

  test('replaceContentsFrom adopts the source texture origin and remeshes bricks whose voxels did not change', () => {
    const build = (uvOriginVoxel: [number, number, number]) => {
      const v = new VoxelVolume({ sizeX: 32, sizeY: 16, sizeZ: 16, chunkSize: 16, uvOriginVoxel });
      fillBox(v, 0, 0, 0, 7, 7, 7, BUILTIN_MATERIAL_IDS.CONCRETE);
      return v;
    };
    const target = build([0, 0, 0]);
    target.consumeDirtyChunks();

    target.replaceContentsFrom(build([5, 0, 3]));

    expect(target.uvOriginVoxel).toEqual([5, 0, 3]);
    expect(target.consumeDirtyChunks()).toContain(target.chunkIndex(0, 0, 0));
  });

  test('tracks dirtyBoundsBrick for in-place mixed-brick edits and grows batch lists beyond 256 bricks', () => {
    const vol = new VoxelVolume({ sizeX: 64, sizeY: 64, sizeZ: 64, chunkSize: 16 });
    // Create a mixed brick at (2, 1, 3) and drain its initial GPU sync state
    vol.setVoxel(16, 8, 24, 1);
    vol.setVoxel(17, 8, 24, 1);
    const initial = vol.consumeGpuSyncDirty();
    expect(initial.dirtyBoundsBrick).toEqual([2, 1, 3, 2, 1, 3]);

    // In-place edit keeps the brick CELL_MIXED (no indirection change) yet must still report dirty bounds
    vol.setVoxel(17, 8, 24, 0);
    const inPlace = vol.consumeGpuSyncDirty();
    expect(inPlace.dirtyBrickIndices).toEqual([]);
    expect(inPlace.dirtyBrickSlots.length).toBe(1);
    expect(inPlace.dirtyBoundsBrick).toEqual([2, 1, 3, 2, 1, 3]);

    // Batch edit touching >256 bricks grows the dynamic touched list without losing collapse tracking
    vol.batchEdit(() => {
      for (let bz = 0; bz < 8; bz++) {
        for (let by = 0; by < 8; by++) {
          for (let bx = 0; bx < 5; bx++) {
            vol.setVoxel(bx * 8 + 1, by * 8 + 1, bz * 8 + 1, 2);
            vol.setVoxel(bx * 8 + 1, by * 8 + 1, bz * 8 + 1, 0);
          }
        }
      }
    });
    expect(vol.allocatedBrickSlots).toBe(1);
    const afterBatch = vol.consumeGpuSyncDirty();
    expect(afterBatch.dirtyBoundsBrick).toEqual([0, 0, 0, 4, 7, 7]);
  });
});
