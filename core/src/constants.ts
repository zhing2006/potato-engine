/** 1 voxel = 0.1 meters (10 voxels per meter, 1000 voxels per cubic meter). */
export const VOXEL_SIZE_METERS = 0.1;
export const INV_VOXEL_SIZE = 10;

/** Fundamental sparse brick dimension: 8x8x8 voxels = 0.8m x 0.8m x 0.8m. */
export const BRICK_SIZE = 8;
export const BRICK_SHIFT = 3;
export const BRICK_MASK = BRICK_SIZE - 1;
export const BRICK_VOXEL_COUNT = BRICK_SIZE * BRICK_SIZE * BRICK_SIZE; // 512
export const BRICK_U32_COUNT = BRICK_VOXEL_COUNT >>> 1; // 256 u32 words (1024 bytes)

/** Macro occupancy grid cell: 4x4x4 bricks = 32x32x32 voxels = 3.2m cube (64-bit bitmask). */
export const MACRO_BRICK_SIZE = 4;
export const MACRO_SHIFT = 2;
export const MACRO_MASK = MACRO_BRICK_SIZE - 1;
export const MACRO_VOXEL_SIZE = BRICK_SIZE * MACRO_BRICK_SIZE; // 32 voxels = 3.2m

/** Default maximum world bounds: 256m x 128m x 256m = 2560 x 1280 x 2560 voxels. */
export const DEFAULT_WORLD_VOXELS_X = 2560;
export const DEFAULT_WORLD_VOXELS_Y = 1280;
export const DEFAULT_WORLD_VOXELS_Z = 2560;

/** Maximum bricks within a single 128 MiB WebGPU StorageBuffer (1024 bytes/brick -> 131,072 max, reserve 120,000). */
export const MAX_GPU_BRICKS = 120_000;

/**
 * Top-level Indirection Grid uint32 encoding:
 * - Bits 31..30 (2 bits): Cell Kind
 *   - 0 (CELL_EMPTY): all 512 voxels are air (0)
 *   - 1 (CELL_SOLID): all 512 voxels share uniform uint16 materialId in bits 15..0
 *   - 2 (CELL_MIXED): heterogeneous brick stored at pool slot in bits 29..0
 */
export const CELL_KIND_SHIFT = 30;
export const CELL_VALUE_MASK = 0x3fffffff;
export const CELL_EMPTY = 0;
export const CELL_SOLID = 1;
export const CELL_MIXED = 2;

export const AIR_MATERIAL_ID = 0;

/** Fixed simulation tick rate (60 Hz). */
export const FIXED_TIMESTEP_SEC = 1 / 60;

export function encodeSolidCell(materialId: number): number {
  return ((CELL_SOLID << CELL_KIND_SHIFT) | (materialId & 0xffff)) >>> 0;
}

export function encodeMixedCell(brickSlot: number): number {
  return ((CELL_MIXED << CELL_KIND_SHIFT) | (brickSlot & CELL_VALUE_MASK)) >>> 0;
}

export function decodeCellKind(entry: number): number {
  return entry >>> CELL_KIND_SHIFT;
}

export function decodeCellValue(entry: number): number {
  return entry & CELL_VALUE_MASK;
}
