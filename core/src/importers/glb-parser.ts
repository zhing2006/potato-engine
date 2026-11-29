import {
  BRICK_U32_COUNT,
  CELL_EMPTY,
  CELL_MIXED,
  CELL_SOLID,
  decodeCellKind,
  decodeCellValue,
  encodeMixedCell,
  encodeSolidCell,
} from '../constants.ts';
import { VoxelVolume } from '../voxel/voxel-volume.ts';
import type { MeshPrimitiveInput } from './mesh-voxelizer.ts';

interface GltfJson {
  scenes?: Array<{ nodes?: number[] }>;
  scene?: number;
  nodes?: Array<{
    mesh?: number;
    children?: number[];
    matrix?: number[];
    translation?: [number, number, number];
    rotation?: [number, number, number, number];
    scale?: [number, number, number];
  }>;
  meshes?: Array<{
    primitives: Array<{
      attributes: { POSITION?: number };
      indices?: number;
      material?: number;
      mode?: number;
    }>;
  }>;
  materials?: Array<{
    name?: string;
    pbrMetallicRoughness?: {
      baseColorFactor?: [number, number, number, number];
    };
  }>;
  accessors?: Array<{
    bufferView?: number;
    byteOffset?: number;
    componentType: number;
    count: number;
    type: string;
  }>;
  bufferViews?: Array<{
    buffer: number;
    byteOffset?: number;
    byteLength: number;
    byteStride?: number;
  }>;
}

function mat4Identity(): Float64Array {
  const m = new Float64Array(16);
  m[0] = 1;
  m[5] = 1;
  m[10] = 1;
  m[15] = 1;
  return m;
}

function mat4Multiply(a: Float64Array, b: Float64Array): Float64Array {
  const out = new Float64Array(16);
  for (let col = 0; col < 4; col++) {
    for (let row = 0; row < 4; row++) {
      out[col * 4 + row] =
        a[0 * 4 + row] * b[col * 4 + 0] +
        a[1 * 4 + row] * b[col * 4 + 1] +
        a[2 * 4 + row] * b[col * 4 + 2] +
        a[3 * 4 + row] * b[col * 4 + 3];
    }
  }
  return out;
}

function mat4FromTRS(
  t: readonly [number, number, number] = [0, 0, 0],
  q: readonly [number, number, number, number] = [0, 0, 0, 1],
  s: readonly [number, number, number] = [1, 1, 1],
): Float64Array {
  const [x, y, z, w] = q;
  const x2 = x + x;
  const y2 = y + y;
  const z2 = z + z;
  const xx = x * x2;
  const xy = x * y2;
  const xz = x * z2;
  const yy = y * y2;
  const yz = y * z2;
  const zz = z * z2;
  const wx = w * x2;
  const wy = w * y2;
  const wz = w * z2;

  const m = new Float64Array(16);
  m[0] = (1 - (yy + zz)) * s[0];
  m[1] = (xy + wz) * s[0];
  m[2] = (xz - wy) * s[0];
  m[3] = 0;

  m[4] = (xy - wz) * s[1];
  m[5] = (1 - (xx + zz)) * s[1];
  m[6] = (yz + wx) * s[1];
  m[7] = 0;

  m[8] = (xz + wy) * s[2];
  m[9] = (yz - wx) * s[2];
  m[10] = (1 - (xx + yy)) * s[2];
  m[11] = 0;

  m[12] = t[0];
  m[13] = t[1];
  m[14] = t[2];
  m[15] = 1;
  return m;
}

/**
 * Pure headless glTF 2.0 binary `.glb` parser that extracts world-transformed triangle meshes
 * and Blender material names/colors without requiring DOM or Three.js.
 */
export function parseGlbPrimitives(glbData: ArrayBuffer | Uint8Array): MeshPrimitiveInput[] {
  const bytes = glbData instanceof Uint8Array ? glbData : new Uint8Array(glbData);
  const view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);

  if (bytes.byteLength < 20 || view.getUint32(0, true) !== 0x46546c67) {
    throw new Error('Invalid binary glTF (.glb) magic header');
  }

  let offset = 12;
  let jsonText = '';
  let binChunk: Uint8Array | null = null;
  const decoder = new TextDecoder();

  while (offset + 8 <= bytes.byteLength) {
    const chunkLength = view.getUint32(offset, true);
    const chunkType = view.getUint32(offset + 4, true);
    const dataStart = offset + 8;
    if (chunkType === 0x4e4f534a) {
      jsonText = decoder.decode(bytes.subarray(dataStart, dataStart + chunkLength));
    } else if (chunkType === 0x004e4942) {
      binChunk = bytes.subarray(dataStart, dataStart + chunkLength);
    }
    offset = dataStart + chunkLength;
  }

  if (!jsonText || !binChunk) {
    throw new Error('Incomplete .glb file: missing JSON or BIN chunk');
  }

  const gltf = JSON.parse(jsonText) as GltfJson;
  const accessors = gltf.accessors ?? [];
  const bufferViews = gltf.bufferViews ?? [];
  const materials = gltf.materials ?? [];
  const meshes = gltf.meshes ?? [];
  const nodes = gltf.nodes ?? [];

  const readPositions = (accIdx: number): Float32Array => {
    const acc = accessors[accIdx];
    const bv = bufferViews[acc.bufferView!];
    const byteOffset = (bv.byteOffset ?? 0) + (acc.byteOffset ?? 0);
    const stride = bv.byteStride ?? 12;
    const out = new Float32Array(acc.count * 3);
    const dv = new DataView(
      binChunk.buffer,
      binChunk.byteOffset + byteOffset,
      bv.byteLength - (acc.byteOffset ?? 0),
    );
    for (let i = 0; i < acc.count; i++) {
      const base = i * stride;
      out[i * 3 + 0] = dv.getFloat32(base, true);
      out[i * 3 + 1] = dv.getFloat32(base + 4, true);
      out[i * 3 + 2] = dv.getFloat32(base + 8, true);
    }
    return out;
  };

  const readIndices = (accIdx: number): Uint32Array => {
    const acc = accessors[accIdx];
    const bv = bufferViews[acc.bufferView!];
    const byteOffset = (bv.byteOffset ?? 0) + (acc.byteOffset ?? 0);
    const out = new Uint32Array(acc.count);
    const dv = new DataView(
      binChunk.buffer,
      binChunk.byteOffset + byteOffset,
      bv.byteLength - (acc.byteOffset ?? 0),
    );
    if (acc.componentType === 5121) {
      for (let i = 0; i < acc.count; i++) out[i] = dv.getUint8(i);
    } else if (acc.componentType === 5123) {
      for (let i = 0; i < acc.count; i++) out[i] = dv.getUint16(i * 2, true);
    } else {
      for (let i = 0; i < acc.count; i++) out[i] = dv.getUint32(i * 4, true);
    }
    return out;
  };

  const result: MeshPrimitiveInput[] = [];
  let nextMeshGroupId = 1;

  const visitNode = (nodeIdx: number, parentWorld: Float64Array): void => {
    const node = nodes[nodeIdx];
    if (!node) return;

    const local = node.matrix
      ? new Float64Array(node.matrix)
      : mat4FromTRS(node.translation, node.rotation, node.scale);
    const world = mat4Multiply(parentWorld, local);

    if (node.mesh !== undefined && meshes[node.mesh]) {
      const meshGroupId = nextMeshGroupId++;
      // glTF 2.0 §3.7.2.1: negative upper-3x3 determinant reverses triangle winding; flip back to CCW outward!
      const det3 =
        world[0] * (world[5] * world[10] - world[6] * world[9]) -
        world[4] * (world[1] * world[10] - world[2] * world[9]) +
        world[8] * (world[1] * world[6] - world[2] * world[5]);
      const flipWinding = det3 < 0;

      for (const prim of meshes[node.mesh].primitives) {
        if (prim.mode !== undefined && prim.mode !== 4) continue; // Only TRIANGLES (4)
        if (prim.attributes.POSITION === undefined) continue;

        const rawPos = readPositions(prim.attributes.POSITION);
        const transformedPos = new Float32Array(rawPos.length);
        for (let i = 0; i < rawPos.length; i += 3) {
          const x = rawPos[i];
          const y = rawPos[i + 1];
          const z = rawPos[i + 2];
          transformedPos[i + 0] = world[0] * x + world[4] * y + world[8] * z + world[12];
          transformedPos[i + 1] = world[1] * x + world[5] * y + world[9] * z + world[13];
          transformedPos[i + 2] = world[2] * x + world[6] * y + world[10] * z + world[14];
        }

        const indices = prim.indices !== undefined ? readIndices(prim.indices) : undefined;
        if (flipWinding) {
          if (indices) {
            for (let t = 0; t + 2 < indices.length; t += 3) {
              const tmp = indices[t + 1];
              indices[t + 1] = indices[t + 2];
              indices[t + 2] = tmp;
            }
          } else {
            for (let b = 0; b + 8 < transformedPos.length; b += 9) {
              const tx = transformedPos[b + 3];
              const ty = transformedPos[b + 4];
              const tz = transformedPos[b + 5];
              transformedPos[b + 3] = transformedPos[b + 6];
              transformedPos[b + 4] = transformedPos[b + 7];
              transformedPos[b + 5] = transformedPos[b + 8];
              transformedPos[b + 6] = tx;
              transformedPos[b + 7] = ty;
              transformedPos[b + 8] = tz;
            }
          }
        }
        const mat = prim.material !== undefined ? materials[prim.material] : undefined;
        const colorFactor = mat?.pbrMetallicRoughness?.baseColorFactor;

        result.push({
          positions: transformedPos,
          indices,
          materialName: mat?.name,
          fallbackLinearColor: colorFactor
            ? [colorFactor[0], colorFactor[1], colorFactor[2]]
            : undefined,
          meshGroupId,
        });
      }
    }

    if (node.children) {
      for (const childIdx of node.children) {
        visitNode(childIdx, world);
      }
    }
  };

  const rootSceneIdx = gltf.scene ?? 0;
  const rootNodes = gltf.scenes?.[rootSceneIdx]?.nodes ?? nodes.map((_, idx) => idx);
  const identity = mat4Identity();
  for (const nIdx of rootNodes) {
    visitNode(nIdx, identity);
  }

  return result;
}

/** Builds a minimal valid binary `.glb` containing one indexed triangle mesh (for CLI/importer testing & prefabs). */
export function encodeMinimalGlb(
  positions: Float32Array,
  indices: Uint16Array,
  materialName: string,
): Uint8Array {
  const posByteLen = positions.byteLength;
  const idxByteLen = indices.byteLength;
  const idxPaddedLen = (idxByteLen + 3) & ~3;
  const binLen = posByteLen + idxPaddedLen;

  let minX = Infinity;
  let minY = Infinity;
  let minZ = Infinity;
  let maxX = -Infinity;
  let maxY = -Infinity;
  let maxZ = -Infinity;
  for (let i = 0; i < positions.length; i += 3) {
    if (positions[i] < minX) minX = positions[i];
    if (positions[i + 1] < minY) minY = positions[i + 1];
    if (positions[i + 2] < minZ) minZ = positions[i + 2];
    if (positions[i] > maxX) maxX = positions[i];
    if (positions[i + 1] > maxY) maxY = positions[i + 1];
    if (positions[i + 2] > maxZ) maxZ = positions[i + 2];
  }

  const gltfJson = JSON.stringify({
    asset: { version: '2.0' },
    scene: 0,
    scenes: [{ nodes: [0] }],
    nodes: [{ mesh: 0 }],
    materials: [{ name: materialName }],
    meshes: [{ primitives: [{ attributes: { POSITION: 0 }, indices: 1, material: 0 }] }],
    buffers: [{ byteLength: binLen }],
    bufferViews: [
      { buffer: 0, byteOffset: 0, byteLength: posByteLen },
      { buffer: 0, byteOffset: posByteLen, byteLength: idxByteLen },
    ],
    accessors: [
      {
        bufferView: 0,
        componentType: 5126,
        count: positions.length / 3,
        type: 'VEC3',
        min: [minX, minY, minZ],
        max: [maxX, maxY, maxZ],
      },
      {
        bufferView: 1,
        componentType: 5123,
        count: indices.length,
        type: 'SCALAR',
      },
    ],
  });

  const encoder = new TextEncoder();
  const jsonBytes = encoder.encode(gltfJson);
  const jsonPaddedLen = (jsonBytes.byteLength + 3) & ~3;
  const totalLen = 12 + 8 + jsonPaddedLen + 8 + binLen;

  const out = new Uint8Array(totalLen);
  const dv = new DataView(out.buffer);
  dv.setUint32(0, 0x46546c67, true); // 'glTF'
  dv.setUint32(4, 2, true);
  dv.setUint32(8, totalLen, true);

  dv.setUint32(12, jsonPaddedLen, true);
  dv.setUint32(16, 0x4e4f534a, true); // 'JSON'
  out.fill(0x20, 20, 20 + jsonPaddedLen);
  out.set(jsonBytes, 20);

  const binHeaderOff = 20 + jsonPaddedLen;
  dv.setUint32(binHeaderOff, binLen, true);
  dv.setUint32(binHeaderOff + 4, 0x004e4942, true); // 'BIN\0'
  out.set(new Uint8Array(positions.buffer, positions.byteOffset, posByteLen), binHeaderOff + 8);
  out.set(
    new Uint8Array(indices.buffer, indices.byteOffset, idxByteLen),
    binHeaderOff + 8 + posByteLen,
  );

  return out;
}

const VMAP_MAGIC = 0x50414d56; // 'VMAP'

/**
 * Serializes a sparse VoxelVolume into a compact `.vmap` binary snapshot for instant zero-voxelize startup.
 * Stores ONLY non-empty indirection cells and active mixed bricks!
 */
export function serializeVolumeBinary(volume: VoxelVolume): Uint8Array {
  const nonEmptyBricks: Array<[number, number]> = [];
  const mixedSlotsOrdered: number[] = [];
  const slotRemap = new Map<number, number>();

  for (let i = 0; i < volume.indirection.length; i++) {
    const entry = volume.indirection[i];
    if (entry === CELL_EMPTY) continue;
    const kind = decodeCellKind(entry);
    if (kind === CELL_SOLID) {
      nonEmptyBricks.push([i, entry]);
    } else if (kind === CELL_MIXED) {
      const origSlot = decodeCellValue(entry);
      let compactSlot = slotRemap.get(origSlot);
      if (compactSlot === undefined) {
        compactSlot = mixedSlotsOrdered.length;
        slotRemap.set(origSlot, compactSlot);
        mixedSlotsOrdered.push(origSlot);
      }
      nonEmptyBricks.push([i, encodeMixedCell(compactSlot)]);
    }
  }

  // Header v2: magic(4), version(4), sizeX(4), sizeY(4), sizeZ(4), chunkSize(4), nonEmptyCount(4), mixedBrickCount(4),
  // uvOriginVoxelX(4), uvOriginVoxelY(4), uvOriginVoxelZ(4) = 44 bytes
  const headerBytes = 44;
  const tableBytes = nonEmptyBricks.length * 8;
  const poolBytes = mixedSlotsOrdered.length * BRICK_U32_COUNT * 4;

  const out = new Uint8Array(headerBytes + tableBytes + poolBytes);
  const dv = new DataView(out.buffer);
  dv.setUint32(0, VMAP_MAGIC, true);
  dv.setUint32(4, 2, true);
  dv.setUint32(8, volume.sizeX, true);
  dv.setUint32(12, volume.sizeY, true);
  dv.setUint32(16, volume.sizeZ, true);
  dv.setUint32(20, volume.chunkSize, true);
  dv.setUint32(24, nonEmptyBricks.length, true);
  dv.setUint32(28, mixedSlotsOrdered.length, true);
  dv.setInt32(32, volume.uvOriginVoxel[0], true);
  dv.setInt32(36, volume.uvOriginVoxel[1], true);
  dv.setInt32(40, volume.uvOriginVoxel[2], true);

  let pos = headerBytes;
  for (const [bIdx, encodedEntry] of nonEmptyBricks) {
    dv.setUint32(pos, bIdx, true);
    dv.setUint32(pos + 4, encodedEntry, true);
    pos += 8;
  }

  const outU32 = new Uint32Array(out.buffer, pos, mixedSlotsOrdered.length * BRICK_U32_COUNT);
  for (let i = 0; i < mixedSlotsOrdered.length; i++) {
    const srcSlot = mixedSlotsOrdered[i];
    outU32.set(
      volume.brickPool32.subarray(srcSlot * BRICK_U32_COUNT, (srcSlot + 1) * BRICK_U32_COUNT),
      i * BRICK_U32_COUNT,
    );
  }

  return out;
}

export function deserializeVolumeBinary(data: ArrayBuffer | Uint8Array): VoxelVolume {
  const bytes = data instanceof Uint8Array ? data : new Uint8Array(data);
  const dv = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
  if (bytes.byteLength < 32 || dv.getUint32(0, true) !== VMAP_MAGIC) {
    throw new Error('Invalid .vmap binary header');
  }

  const version = dv.getUint32(4, true);
  if (version !== 1 && version !== 2) {
    throw new Error(`Unsupported .vmap binary version: ${version}`);
  }
  const headerBytes = version >= 2 ? 44 : 32;
  if (bytes.byteLength < headerBytes) {
    throw new Error('Truncated .vmap binary header');
  }

  const sizeX = dv.getUint32(8, true);
  const sizeY = dv.getUint32(12, true);
  const sizeZ = dv.getUint32(16, true);
  const chunkSize = dv.getUint32(20, true) === 16 ? 16 : 32;
  const nonEmptyCount = dv.getUint32(24, true);
  const mixedBrickCount = dv.getUint32(28, true);
  const uvOriginVoxel: [number, number, number] =
    version >= 2
      ? [dv.getInt32(32, true), dv.getInt32(36, true), dv.getInt32(40, true)]
      : [0, 0, 0];

  const vol = new VoxelVolume({
    sizeX,
    sizeY,
    sizeZ,
    chunkSize,
    initialBrickCapacity: Math.max(16, mixedBrickCount + 16),
    uvOriginVoxel,
  });

  const tableEnd = headerBytes + nonEmptyCount * 8;
  const poolStart = tableEnd;

  // Read mixed brick payloads into temporary slice, then populate via public/brick ops so macroMask & dirty flags stay consistent!
  const tempWords = new Uint32Array(mixedBrickCount * BRICK_U32_COUNT);
  for (let w = 0; w < tempWords.length; w++) {
    tempWords[w] = dv.getUint32(poolStart + w * 4, true);
  }
  const tempU16 = new Uint16Array(tempWords.buffer);

  let pos = headerBytes;
  for (let i = 0; i < nonEmptyCount; i++) {
    const bIdx = dv.getUint32(pos, true);
    const entry = dv.getUint32(pos + 4, true);
    pos += 8;

    const bx = bIdx % vol.bricksX;
    const rem = (bIdx - bx) / vol.bricksX;
    const by = rem % vol.bricksY;
    const bz = (rem - by) / vol.bricksY;

    const kind = decodeCellKind(entry);
    if (kind === CELL_SOLID) {
      vol.fillBrickUniform(bx, by, bz, decodeCellValue(entry));
    } else if (kind === CELL_MIXED) {
      const slot = decodeCellValue(entry);
      const base = slot * 512;
      const vx0 = bx * 8;
      const vy0 = by * 8;
      const vz0 = bz * 8;
      for (let lz = 0; lz < 8; lz++) {
        for (let ly = 0; ly < 8; ly++) {
          for (let lx = 0; lx < 8; lx++) {
            const mat = tempU16[base + (lx | (ly << 3) | (lz << 6))];
            if (mat !== 0) {
              vol.setVoxel(vx0 + lx, vy0 + ly, vz0 + lz, mat);
            }
          }
        }
      }
    }
  }

  // Keep encodeSolidCell referenced cleanly
  void encodeSolidCell;
  return vol;
}
