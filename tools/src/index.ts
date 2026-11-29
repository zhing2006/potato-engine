import { readFile, writeFile } from 'node:fs/promises';
import {
  MaterialRegistry,
  type MeshVoxelizeOptions,
  parseGlbPrimitives,
  serializeVolumeBinary,
  type VoxelizedMeshResult,
  voxelizeMeshPrimitives,
} from '@potato-engine/core';

export interface BakeGlbOptions extends MeshVoxelizeOptions {
  registry?: MaterialRegistry;
}

export function bakeGlbToVmapBuffer(
  glbBytes: ArrayBuffer | Uint8Array,
  options: BakeGlbOptions = {},
): { vmapBytes: Uint8Array; result: VoxelizedMeshResult } {
  const registry = options.registry ?? new MaterialRegistry(true);
  const primitives = parseGlbPrimitives(glbBytes);
  const result = voxelizeMeshPrimitives(primitives, registry, options);
  const vmapBytes = serializeVolumeBinary(result.volume);
  return { vmapBytes, result };
}

export async function bakeGlbFileToVmap(
  inputGlbPath: string,
  outputVmapPath: string,
  options: BakeGlbOptions = {},
): Promise<{ voxelDims: [number, number, number]; byteLength: number }> {
  const glbBuf = await readFile(inputGlbPath);
  const { vmapBytes, result } = bakeGlbToVmapBuffer(glbBuf, options);
  await writeFile(outputVmapPath, vmapBytes);
  return {
    voxelDims: [result.volume.sizeX, result.volume.sizeY, result.volume.sizeZ],
    byteLength: vmapBytes.byteLength,
  };
}
