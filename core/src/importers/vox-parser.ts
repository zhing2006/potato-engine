import { AIR_MATERIAL_ID } from '../constants.ts';
import type { MaterialRegistry } from '../materials/material-registry.ts';
import { VoxelVolume } from '../voxel/voxel-volume.ts';

export interface ParsedVoxModel {
  /** Y-up converted dimensions (MagicaVoxel Z-up -> Engine Y-up). */
  sizeX: number;
  sizeY: number;
  sizeZ: number;
  /** Voxel entries [x, y, z, colorIndex (1..255)]. */
  voxels: Array<[number, number, number, number]>;
  /** 256 RGBA colors [r, g, b, a] in 0..255 range (index 1..255 corresponds to palette[index - 1]). */
  palette: Uint8Array;
}

/**
 * Generates the official MagicaVoxel 256-entry default palette (RGBA8, entries 0..254 map to colorIndex 1..255).
 * Structure matches ephtracy's official `default_palette[256]`:
 * - 6x6x6 RGB color cube descending [0xff, 0xcc, 0x99, 0x66, 0x33, 0x00] excluding (0,0,0) = 215 entries
 * - 10-step Red, Green, Blue, and Gray ramps over [0xee, 0xdd, 0xbb, 0xaa, 0x88, 0x77, 0x55, 0x44, 0x22, 0x11] = 40 entries
 * - Final black entry (0,0,0,255) = 1 entry
 */
function createDefaultMagicaVoxelPalette(): Uint8Array {
  const pal = new Uint8Array(256 * 4);
  const cubeLevels = [0xff, 0xcc, 0x99, 0x66, 0x33, 0x00];
  let idx = 0;

  for (const r of cubeLevels) {
    for (const g of cubeLevels) {
      for (const b of cubeLevels) {
        if (r === 0 && g === 0 && b === 0) continue;
        const base = idx * 4;
        pal[base + 0] = r;
        pal[base + 1] = g;
        pal[base + 2] = b;
        pal[base + 3] = 0xff;
        idx++;
      }
    }
  }

  const rampLevels = [0xee, 0xdd, 0xbb, 0xaa, 0x88, 0x77, 0x55, 0x44, 0x22, 0x11];
  for (const v of rampLevels) {
    const base = idx * 4;
    pal[base + 0] = v;
    pal[base + 1] = 0;
    pal[base + 2] = 0;
    pal[base + 3] = 0xff;
    idx++;
  }
  for (const v of rampLevels) {
    const base = idx * 4;
    pal[base + 0] = 0;
    pal[base + 1] = v;
    pal[base + 2] = 0;
    pal[base + 3] = 0xff;
    idx++;
  }
  for (const v of rampLevels) {
    const base = idx * 4;
    pal[base + 0] = 0;
    pal[base + 1] = 0;
    pal[base + 2] = v;
    pal[base + 3] = 0xff;
    idx++;
  }
  for (const v of rampLevels) {
    const base = idx * 4;
    pal[base + 0] = v;
    pal[base + 1] = v;
    pal[base + 2] = v;
    pal[base + 3] = 0xff;
    idx++;
  }

  pal[idx * 4 + 3] = 0xff;
  return pal;
}

function readAscii(view: DataView, offset: number, length: number): string {
  let out = '';
  for (let i = 0; i < length; i++) {
    out += String.fromCharCode(view.getUint8(offset + i));
  }
  return out;
}

/**
 * Parses a binary MagicaVoxel `.vox` buffer (v150 / v200) and converts Z-up coordinates to Engine Y-up.
 */
export function parseVoxBuffer(buffer: ArrayBuffer | Uint8Array): ParsedVoxModel {
  const bytes = buffer instanceof Uint8Array ? buffer : new Uint8Array(buffer);
  const view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);

  if (bytes.byteLength < 20 || readAscii(view, 0, 4) !== 'VOX ') {
    throw new Error('Invalid MagicaVoxel .vox header');
  }

  let offset = 8; // skip 'VOX ' + int32 version
  const mainId = readAscii(view, offset, 4);
  if (mainId !== 'MAIN') {
    throw new Error(`Expected MAIN chunk, found ${mainId}`);
  }
  const mainContentSize = view.getInt32(offset + 4, true);
  const mainChildrenSize = view.getInt32(offset + 8, true);
  if (mainContentSize < 0 || mainChildrenSize < 0) {
    throw new Error('Invalid negative MAIN chunk size in .vox file');
  }
  offset += 12 + mainContentSize;
  if (offset > bytes.byteLength) {
    throw new Error('Truncated MAIN chunk in .vox file');
  }
  const endOffset = Math.min(bytes.byteLength, offset + mainChildrenSize);

  let voxSizeX = 0;
  let voxSizeY = 0;
  let voxSizeZ = 0;
  const voxels: Array<[number, number, number, number]> = [];
  const palette = createDefaultMagicaVoxelPalette();

  let parsedFirstModel = false;

  while (offset + 12 <= endOffset) {
    const chunkId = readAscii(view, offset, 4);
    const contentBytes = view.getInt32(offset + 4, true);
    const childrenBytes = view.getInt32(offset + 8, true);
    const contentStart = offset + 12;

    if (contentBytes < 0 || childrenBytes < 0) {
      throw new Error(`Invalid negative chunk size in .vox chunk "${chunkId}"`);
    }
    const contentEnd = contentStart + contentBytes;
    const nextOffset = contentEnd + childrenBytes;
    if (contentEnd > endOffset || nextOffset > endOffset || nextOffset <= offset) {
      throw new Error(`Corrupt .vox chunk bounds for "${chunkId}"`);
    }

    if (chunkId === 'SIZE' && !parsedFirstModel && contentBytes >= 12) {
      voxSizeX = view.getInt32(contentStart, true);
      voxSizeY = view.getInt32(contentStart + 4, true);
      voxSizeZ = view.getInt32(contentStart + 8, true);
    } else if (chunkId === 'XYZI' && !parsedFirstModel && contentBytes >= 4) {
      const numVoxels = view.getInt32(contentStart, true);
      let p = contentStart + 4;
      for (let i = 0; i < numVoxels && p + 4 <= contentEnd; i++) {
        const mx = view.getUint8(p);
        const my = view.getUint8(p + 1);
        const mz = view.getUint8(p + 2);
        const ci = view.getUint8(p + 3);
        p += 4;
        // Convert MagicaVoxel right-handed Z-up (X right, Y depth, Z up)
        // -> Engine right-handed Y-up (X right, Y up, Z = sizeY - 1 - my)
        const ex = mx;
        const ey = mz;
        const ez = Math.max(0, voxSizeY - 1 - my);
        if (ci > 0) {
          voxels.push([ex, ey, ez, ci]);
        }
      }
      parsedFirstModel = true;
    } else if (chunkId === 'RGBA' && contentBytes >= 1024) {
      palette.set(bytes.subarray(contentStart, contentStart + 1024));
    }

    offset = nextOffset;
  }

  return {
    sizeX: Math.max(1, voxSizeX),
    sizeY: Math.max(1, voxSizeZ),
    sizeZ: Math.max(1, voxSizeY),
    voxels,
    palette,
  };
}

export interface VoxImportOptions {
  /** Optional explicit mapping from .vox colorIndex (1..255) -> Engine uint16 materialId. */
  paletteMaterialMap?: ReadonlyMap<number, number> | Record<number, number>;
}

/** Converts a ParsedVoxModel into a standalone VoxelVolume mapped against MaterialRegistry. */
export function voxModelToVolume(
  model: ParsedVoxModel,
  registry: MaterialRegistry,
  options: VoxImportOptions = {},
): VoxelVolume {
  const vol = new VoxelVolume({
    sizeX: model.sizeX,
    sizeY: model.sizeY,
    sizeZ: model.sizeZ,
    chunkSize: 16,
    initialBrickCapacity: Math.max(8, Math.ceil((model.sizeX * model.sizeY * model.sizeZ) / 512)),
  });
  stampVoxModel(vol, model, 0, 0, 0, registry, options);
  return vol;
}

/** Stamps a ParsedVoxModel into an existing VoxelVolume at voxel offset (offsetX, offsetY, offsetZ). */
export function stampVoxModel(
  target: VoxelVolume,
  model: ParsedVoxModel,
  offsetX: number,
  offsetY: number,
  offsetZ: number,
  registry: MaterialRegistry,
  options: VoxImportOptions = {},
): void {
  const colorCache = new Int32Array(256).fill(-1);

  const resolveMat = (ci: number): number => {
    if (ci <= 0) return AIR_MATERIAL_ID;
    if (colorCache[ci] >= 0) return colorCache[ci];

    if (options.paletteMaterialMap) {
      const mapOrObj = options.paletteMaterialMap;
      const mapped =
        'get' in mapOrObj ? mapOrObj.get(ci) : (mapOrObj as Record<number, number>)[ci];
      if (mapped !== undefined) {
        colorCache[ci] = mapped;
        return mapped;
      }
    }

    const pIdx = (ci - 1) * 4;
    const r = (model.palette[pIdx] / 255) ** 2.2;
    const g = (model.palette[pIdx + 1] / 255) ** 2.2;
    const b = (model.palette[pIdx + 2] / 255) ** 2.2;
    const closest = registry.findClosestByColor(r, g, b);
    colorCache[ci] = closest;
    return closest;
  };

  for (const [vx, vy, vz, ci] of model.voxels) {
    target.setVoxel(offsetX + vx, offsetY + vy, offsetZ + vz, resolveMat(ci));
  }
}

/** Encodes a minimal valid binary .vox file (useful for procedural prefabs & fast headless tests). */
export function encodeVoxBuffer(
  sizeX: number,
  sizeY: number,
  sizeZ: number,
  voxelsYUp: ReadonlyArray<readonly [number, number, number, number]>,
  palette?: Uint8Array,
): Uint8Array {
  // Engine Y-up (sizeX, sizeY, sizeZ) -> MagicaVoxel Z-up (sizeX, mvY=sizeZ, mvZ=sizeY)
  const mvSizeX = sizeX;
  const mvSizeY = sizeZ;
  const mvSizeZ = sizeY;

  const sizeChunkLen = 12 + 12;
  const xyziBodyLen = 4 + voxelsYUp.length * 4;
  const xyziChunkLen = 12 + xyziBodyLen;
  const rgbaChunkLen = palette ? 12 + 1024 : 0;
  const childrenTotal = sizeChunkLen + xyziChunkLen + rgbaChunkLen;

  const out = new Uint8Array(8 + 12 + childrenTotal);
  const view = new DataView(out.buffer);

  const writeTag = (off: number, tag: string) => {
    for (let i = 0; i < 4; i++) view.setUint8(off + i, tag.charCodeAt(i));
  };

  writeTag(0, 'VOX ');
  view.setInt32(4, 150, true);
  writeTag(8, 'MAIN');
  view.setInt32(12, 0, true);
  view.setInt32(16, childrenTotal, true);

  let pos = 20;
  writeTag(pos, 'SIZE');
  view.setInt32(pos + 4, 12, true);
  view.setInt32(pos + 8, 0, true);
  view.setInt32(pos + 12, mvSizeX, true);
  view.setInt32(pos + 16, mvSizeY, true);
  view.setInt32(pos + 20, mvSizeZ, true);
  pos += sizeChunkLen;

  writeTag(pos, 'XYZI');
  view.setInt32(pos + 4, xyziBodyLen, true);
  view.setInt32(pos + 8, 0, true);
  view.setInt32(pos + 12, voxelsYUp.length, true);
  let p = pos + 16;
  for (const [ex, ey, ez, ci] of voxelsYUp) {
    view.setUint8(p, ex & 0xff);
    view.setUint8(p + 1, Math.max(0, mvSizeY - 1 - ez) & 0xff);
    view.setUint8(p + 2, ey & 0xff);
    view.setUint8(p + 3, ci & 0xff);
    p += 4;
  }
  pos += xyziChunkLen;

  if (palette) {
    writeTag(pos, 'RGBA');
    view.setInt32(pos + 4, 1024, true);
    view.setInt32(pos + 8, 0, true);
    out.set(palette.subarray(0, 1024), pos + 12);
  }

  return out;
}
