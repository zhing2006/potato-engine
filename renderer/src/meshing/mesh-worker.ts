import {
  type ChunkMeshBuffers,
  type ChunkSurfaceBuffers,
  greedyMeshPaddedChunk,
  type PaddedChunkInput,
} from '@potato-engine/core';

export interface MeshWorkerJobInput {
  paddedVoxels: Uint16Array;
  chunkSize: number;
  originVoxelX: number;
  originVoxelY: number;
  originVoxelZ: number;
  uvOriginVoxelX: number;
  uvOriginVoxelY: number;
  uvOriginVoxelZ: number;
  enableVertexAO: boolean;
  /** Present only when the worker has not yet received the latest `materialUvLut` version. */
  materialUvLut?: Float32Array;
}

export interface MeshWorkerRequest {
  jobId: number;
  input: MeshWorkerJobInput;
}

export interface MeshWorkerResponse {
  jobId: number;
  buffers: ChunkMeshBuffers;
}

function surfaceTransferables(surface: ChunkSurfaceBuffers): Transferable[] {
  return [
    surface.positions.buffer,
    surface.normals.buffer,
    surface.uvs.buffer,
    surface.materialData.buffer,
    surface.indices.buffer,
  ];
}

const workerScope = globalThis as unknown as {
  onmessage: ((ev: MessageEvent<MeshWorkerRequest>) => void) | null;
  postMessage: (message: MeshWorkerResponse, transfer: Transferable[]) => void;
};

let cachedMaterialUvLut: Float32Array = new Float32Array(0);

workerScope.onmessage = (ev: MessageEvent<MeshWorkerRequest>) => {
  const { jobId, input } = ev.data;
  if (input.materialUvLut) {
    cachedMaterialUvLut = input.materialUvLut;
  }
  const fullInput: PaddedChunkInput = {
    paddedVoxels: input.paddedVoxels,
    chunkSize: input.chunkSize,
    originVoxelX: input.originVoxelX,
    originVoxelY: input.originVoxelY,
    originVoxelZ: input.originVoxelZ,
    uvOriginVoxelX: input.uvOriginVoxelX,
    uvOriginVoxelY: input.uvOriginVoxelY,
    uvOriginVoxelZ: input.uvOriginVoxelZ,
    enableVertexAO: input.enableVertexAO,
    materialUvLut: cachedMaterialUvLut,
  };
  const buffers = greedyMeshPaddedChunk(fullInput);
  const transfer = surfaceTransferables(buffers);
  if (buffers.transmissive) transfer.push(...surfaceTransferables(buffers.transmissive));
  workerScope.postMessage({ jobId, buffers }, transfer);
};
