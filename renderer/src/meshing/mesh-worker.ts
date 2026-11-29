import {
  type ChunkMeshBuffers,
  type ChunkSurfaceBuffers,
  greedyMeshPaddedChunk,
  type PaddedChunkInput,
} from '@potato-engine/core';

export interface MeshWorkerRequest {
  jobId: number;
  input: PaddedChunkInput;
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

workerScope.onmessage = (ev: MessageEvent<MeshWorkerRequest>) => {
  const { jobId, input } = ev.data;
  const buffers = greedyMeshPaddedChunk(input);
  const transfer = surfaceTransferables(buffers);
  if (buffers.transmissive) transfer.push(...surfaceTransferables(buffers.transmissive));
  workerScope.postMessage({ jobId, buffers }, transfer);
};
