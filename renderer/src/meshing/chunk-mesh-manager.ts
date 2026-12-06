import {
  buildMaterialUvLut,
  type ChunkMeshBuffers,
  type ChunkSurfaceBuffers,
  type DynamicVoxelBody,
  extractPaddedChunkVoxels,
  greedyMeshPaddedChunk,
  type MaterialRegistry,
  type VoxelVolume,
} from '@potato-engine/core';
import {
  BufferAttribute,
  BufferGeometry,
  type Frustum,
  Group,
  type Material,
  Mesh,
  Quaternion,
  Sphere,
  Vector3,
} from 'three/webgpu';
import { SKIP_MESH_GBUFFER_SCAN_FLAG } from '../gi/lumen-mesh-scene.ts';
import type { MeshWorkerRequest, MeshWorkerResponse } from './mesh-worker.ts';

export interface ChunkMeshManagerOptions {
  material: Material;
  /** Optional static-world-space G-Buffer material (skips per-object VelocityNode updates on static chunks). */
  staticMaterial?: Material;
  /** Material for the see-through (glass) surface of each chunk; those meshes go under `transmissiveRoot`. */
  transmissiveMaterial: Material;
  registry: MaterialRegistry;
  enableVertexAO?: boolean;
  workerCount?: number;
}

interface PendingJob {
  resolve: (res: ChunkMeshBuffers) => void;
}

interface DynamicBodyRecord {
  /** Opaque meshes of the body, under `dynamicGroup`. */
  group: Group;
  /** See-through meshes of the body, under `transmissiveRoot`, kept at the same transform as `group`. */
  glassGroup: Group;
  builtRevision: number;
  builtVolume: VoxelVolume | null;
  /** Meshes (opaque and/or see-through) of each chunk of the body's volume that has a surface. */
  chunkMeshes: Map<number, Mesh[]>;
  /** Meshing batch that last re-meshed each chunk; an older batch's result for the chunk is dropped. */
  chunkBatch: Map<number, number>;
  /** Meshes of a volume the body no longer has, left on screen until the new volume's first meshes arrive. */
  retiredMeshes: Mesh[];
  /** Batch of the whole-body re-mesh still on its way, or 0. */
  pendingFullBatch: number;
  /** Chunks edited while a whole-body re-mesh was on its way; they are re-meshed once more after it lands. */
  deferredChunks: Set<number>;
}

interface StaticRegionRecord {
  readonly chunkIndices: Set<number>;
  mesh: Mesh | null;
}

/** Static opaque chunks are merged into 4x4x4 super-chunk regions to cut G-Buffer draw calls by ~20x. */
const STATIC_REGION_SHIFT = 2;

function encodeRegionKey(cx: number, cy: number, cz: number): number {
  const rx = cx >> STATIC_REGION_SHIFT;
  const ry = cy >> STATIC_REGION_SHIFT;
  const rz = cz >> STATIC_REGION_SHIFT;
  return (ry << 20) | (rz << 10) | rx;
}

export class ChunkMeshManager {
  readonly rootGroup = new Group();
  readonly staticGroup = new Group();
  readonly dynamicGroup = new Group();
  /**
   * See-through (glass) meshes of the static chunks and the dynamic bodies. Kept out of `rootGroup`: it belongs
   * in a scene of its own that is drawn in a separate pass.
   */
  readonly transmissiveRoot = new Group();

  private readonly material: Material;
  private readonly staticMaterial: Material;
  private readonly transmissiveMaterial: Material;
  private readonly registry: MaterialRegistry;
  private materialUvLut: Float32Array;
  private materialUvLutVersion = 1;
  private enableVertexAO: boolean;

  private readonly workers: Worker[] = [];
  private readonly workerLutVersions: number[] = [];
  private readonly pendingJobs = new Map<number, PendingJob>();
  private nextJobId = 1;
  private rrWorkerIdx = 0;

  private readonly staticChunkSurfaces = new Map<
    number,
    { regionKey: number; surface: ChunkSurfaceBuffers }
  >();
  private readonly staticRegions = new Map<number, StaticRegionRecord>();
  private readonly dirtyStaticRegions = new Set<number>();
  private deferRegionFlush = false;
  private readonly staticChunkGlassMeshes = new Map<number, Mesh>();
  private readonly staticChunkRevision = new Map<number, number>();

  private readonly dynamicBodyGroups = new Map<number, DynamicBodyRecord>();
  private nextDynamicBatch = 1;

  private totalStaticQuads = 0;
  private readonly chunkQuadCounts = new Map<number, number>();

  constructor(options: ChunkMeshManagerOptions) {
    this.material = options.material;
    this.staticMaterial = options.staticMaterial ?? options.material;
    this.transmissiveMaterial = options.transmissiveMaterial;
    this.registry = options.registry;
    this.materialUvLut = buildMaterialUvLut(this.registry);
    this.enableVertexAO = options.enableVertexAO ?? true;

    this.rootGroup.name = 'VoxelWorldRoot';
    this.rootGroup.userData[SKIP_MESH_GBUFFER_SCAN_FLAG] = true;
    this.staticGroup.name = 'StaticVoxelChunks';
    this.staticGroup.matrixAutoUpdate = false;
    this.dynamicGroup.name = 'DynamicVoxelBodies';
    this.transmissiveRoot.name = 'SeeThroughVoxelSurfaces';
    this.rootGroup.add(this.staticGroup, this.dynamicGroup);

    const desiredWorkers =
      options.workerCount ??
      (typeof navigator !== 'undefined' && navigator.hardwareConcurrency
        ? Math.min(4, Math.max(1, navigator.hardwareConcurrency - 1))
        : 2);

    if (typeof Worker !== 'undefined') {
      try {
        for (let i = 0; i < desiredWorkers; i++) {
          const worker = new Worker(new URL('./mesh-worker.ts', import.meta.url), {
            type: 'module',
          });
          worker.onmessage = (ev: MessageEvent<MeshWorkerResponse>) => {
            const pending = this.pendingJobs.get(ev.data.jobId);
            if (!pending) return;
            this.pendingJobs.delete(ev.data.jobId);
            pending.resolve(ev.data.buffers);
          };
          this.workers.push(worker);
          this.workerLutVersions.push(0);
        }
      } catch {
        // Fallback to synchronous greedy meshing if Worker construction is unavailable
      }
    }
  }

  get activeStaticChunkCount(): number {
    return this.chunkQuadCounts.size;
  }

  get staticQuadCount(): number {
    return this.totalStaticQuads;
  }

  /** True while any chunk or dynamic body has a see-through (glass) mesh. */
  get hasTransmissiveMeshes(): boolean {
    if (this.staticChunkGlassMeshes.size > 0) return true;
    for (const record of this.dynamicBodyGroups.values()) {
      if (record.glassGroup.children.length > 0) return true;
    }
    return false;
  }

  /** True when at least one see-through (glass) mesh intersects `frustum`. */
  hasVisibleTransmissiveMeshes(frustum: Frustum): boolean {
    for (const mesh of this.staticChunkGlassMeshes.values()) {
      if (!mesh.visible) continue;
      const sphere = mesh.geometry.boundingSphere;
      if (!sphere || frustum.intersectsSphere(sphere)) return true;
    }
    for (const record of this.dynamicBodyGroups.values()) {
      const children = record.glassGroup.children;
      if (children.length === 0 || !record.glassGroup.visible) continue;
      record.glassGroup.updateMatrixWorld();
      for (let i = 0; i < children.length; i++) {
        const mesh = children[i] as Mesh;
        if (!mesh.visible) continue;
        const sphere = mesh.geometry.boundingSphere;
        if (!sphere) return true;
        _glassSphere.copy(sphere).applyMatrix4(record.glassGroup.matrixWorld);
        if (frustum.intersectsSphere(_glassSphere)) return true;
      }
    }
    return false;
  }

  get vertexAOEnabled(): boolean {
    return this.enableVertexAO;
  }

  setVertexAOEnabled(enabled: boolean, staticVolume: VoxelVolume): void {
    if (this.enableVertexAO === enabled) return;
    this.enableVertexAO = enabled;
    staticVolume.markAllNonEmptyChunksDirty();
    for (const entry of this.dynamicBodyGroups.values()) {
      entry.builtRevision = -1;
    }
  }

  refreshMaterialRegistry(): void {
    this.materialUvLut = buildMaterialUvLut(this.registry);
    this.materialUvLutVersion++;
  }

  /** Consumes dirty static chunks from `volume` and dispatches Greedy Meshing jobs to Worker pool. */
  syncStaticVolume(volume: VoxelVolume): void {
    const dirty = volume.consumeDirtyChunks();
    if (dirty.length > 0) {
      for (const cIdx of dirty) {
        const rev = (this.staticChunkRevision.get(cIdx) ?? 0) + 1;
        this.staticChunkRevision.set(cIdx, rev);

        const [cx, cy, cz] = volume.decodeChunkIndex(cIdx);
        const padded = extractPaddedChunkVoxels(volume, cx, cy, cz);
        if (!padded) {
          this.removeStaticChunkMesh(cIdx);
          continue;
        }

        const cs = volume.chunkSize;
        const regionKey = encodeRegionKey(cx, cy, cz);
        void this.runMeshJob({
          paddedVoxels: padded,
          chunkSize: cs,
          originVoxelX: cx * cs,
          originVoxelY: cy * cs,
          originVoxelZ: cz * cs,
          uvOriginVoxelX: volume.uvOriginVoxel[0],
          uvOriginVoxelY: volume.uvOriginVoxel[1],
          uvOriginVoxelZ: volume.uvOriginVoxel[2],
          enableVertexAO: this.enableVertexAO,
        }).then((buffers) => {
          if (this.staticChunkRevision.get(cIdx) !== rev) return;
          this.installStaticChunkMesh(cIdx, regionKey, buffers);
        });
      }
    }
    this.flushStaticRegions();
  }

  /**
   * Async version of `syncStaticVolume` that yields periodically during chunk extraction and resolves
   * once all dispatched Worker greedy-meshing jobs have finished installing, reporting incremental progress.
   */
  async syncStaticVolumeAsync(
    volume: VoxelVolume,
    onProgress?: (completed: number, total: number) => void,
  ): Promise<void> {
    const dirty = volume.consumeDirtyChunks();
    const total = dirty.length;
    if (total === 0) {
      this.flushStaticRegions();
      onProgress?.(1, 1);
      return;
    }

    this.deferRegionFlush = true;
    let completed = 0;
    const reportProgress = () => {
      completed++;
      onProgress?.(completed, total);
    };

    const jobs: Array<Promise<void>> = [];
    const cs = volume.chunkSize;
    const yieldEvery = 24;

    try {
      for (let i = 0; i < total; i++) {
        const cIdx = dirty[i];
        const rev = (this.staticChunkRevision.get(cIdx) ?? 0) + 1;
        this.staticChunkRevision.set(cIdx, rev);

        const [cx, cy, cz] = volume.decodeChunkIndex(cIdx);
        const padded = extractPaddedChunkVoxels(volume, cx, cy, cz);
        if (!padded) {
          this.removeStaticChunkMesh(cIdx);
          reportProgress();
        } else {
          const regionKey = encodeRegionKey(cx, cy, cz);
          jobs.push(
            this.runMeshJob({
              paddedVoxels: padded,
              chunkSize: cs,
              originVoxelX: cx * cs,
              originVoxelY: cy * cs,
              originVoxelZ: cz * cs,
              uvOriginVoxelX: volume.uvOriginVoxel[0],
              uvOriginVoxelY: volume.uvOriginVoxel[1],
              uvOriginVoxelZ: volume.uvOriginVoxel[2],
              enableVertexAO: this.enableVertexAO,
            }).then((buffers) => {
              if (this.staticChunkRevision.get(cIdx) === rev) {
                this.installStaticChunkMesh(cIdx, regionKey, buffers);
              }
              reportProgress();
            }),
          );
        }

        if ((i + 1) % yieldEvery === 0) {
          await new Promise<void>((resolve) => setTimeout(resolve, 0));
        }
      }

      await Promise.all(jobs);
    } finally {
      this.deferRegionFlush = false;
      this.flushStaticRegions();
    }
  }

  /** Syncs meshes and interpolated transforms for all active `DynamicVoxelBody` instances. */
  syncDynamicBodies(bodies: readonly DynamicVoxelBody[], alpha: number): void {
    const seen = new Set<number>();

    for (const body of bodies) {
      seen.add(body.entityId);
      let record = this.dynamicBodyGroups.get(body.entityId);
      if (!record) {
        const group = new Group();
        group.name = `DynamicBody_${body.entityId}`;
        this.dynamicGroup.add(group);
        const glassGroup = new Group();
        this.transmissiveRoot.add(glassGroup);
        record = {
          group,
          glassGroup,
          builtRevision: -1,
          builtVolume: null,
          chunkMeshes: new Map(),
          chunkBatch: new Map(),
          retiredMeshes: [],
          pendingFullBatch: 0,
          deferredChunks: new Set(),
        };
        this.dynamicBodyGroups.set(body.entityId, record);
      }

      // Smooth fixed-timestep frame interpolation for Position & Quaternion
      const p0 = body.prevPosition;
      const p1 = body.position;
      record.group.position.set(
        p0[0] + (p1[0] - p0[0]) * alpha,
        p0[1] + (p1[1] - p0[1]) * alpha,
        p0[2] + (p1[2] - p0[2]) * alpha,
      );

      _q0.set(
        body.prevRotation[0],
        body.prevRotation[1],
        body.prevRotation[2],
        body.prevRotation[3],
      );
      _q1.set(body.rotation[0], body.rotation[1], body.rotation[2], body.rotation[3]);
      record.group.quaternion.slerpQuaternions(_q0, _q1, alpha);
      record.glassGroup.position.copy(record.group.position);
      record.glassGroup.quaternion.copy(record.group.quaternion);

      if (record.builtRevision !== body.meshRevision || record.builtVolume !== body.volume) {
        // A new volume (or a forced rebuild) is meshed in full; an edited one only where it changed
        const volumeReplaced = record.builtVolume !== body.volume;
        const full = volumeReplaced || record.builtRevision < 0;
        if (volumeReplaced) {
          for (const meshes of record.chunkMeshes.values()) record.retiredMeshes.push(...meshes);
          record.chunkMeshes.clear();
          record.chunkBatch.clear();
          record.pendingFullBatch = 0;
        }
        record.builtRevision = body.meshRevision;
        record.builtVolume = body.volume;
        this.rebuildDynamicBodyMeshes(body, record, full);
      }
    }

    for (const [entityId, record] of this.dynamicBodyGroups) {
      if (!seen.has(entityId)) {
        this.disposeDynamicBodyMeshes(record);
        this.dynamicGroup.remove(record.group);
        this.transmissiveRoot.remove(record.glassGroup);
        this.dynamicBodyGroups.delete(entityId);
      }
    }
  }

  clearStaticMeshes(): void {
    this.staticChunkSurfaces.clear();
    this.dirtyStaticRegions.clear();
    for (const region of this.staticRegions.values()) {
      if (region.mesh) {
        this.staticGroup.remove(region.mesh);
        region.mesh.geometry.dispose();
        region.mesh = null;
      }
    }
    this.staticRegions.clear();
    for (const mesh of this.staticChunkGlassMeshes.values()) {
      this.transmissiveRoot.remove(mesh);
      mesh.geometry.dispose();
    }
    this.staticChunkGlassMeshes.clear();
    this.chunkQuadCounts.clear();
    this.totalStaticQuads = 0;
  }

  dispose(): void {
    this.clearStaticMeshes();
    for (const record of this.dynamicBodyGroups.values()) {
      this.disposeDynamicBodyMeshes(record);
    }
    this.dynamicBodyGroups.clear();
    for (const w of this.workers) {
      w.terminate();
    }
    this.workers.length = 0;
  }

  /**
   * Re-meshes a dynamic body: every chunk of its volume when `full`, otherwise only the chunks edited since the
   * last call.
   *
   * A whole-body re-mesh is swapped in as one piece. Chunks edited while it is on its way wait for it and are
   * re-meshed again right after, so the body never shows a hole or two versions of a chunk in between.
   */
  private rebuildDynamicBodyMeshes(
    body: DynamicVoxelBody,
    record: DynamicBodyRecord,
    full: boolean,
  ): void {
    const vol = body.volume;
    const dirty = vol.consumeDirtyChunks();
    if (full) {
      record.deferredChunks.clear();
      const all = Array.from(
        { length: vol.chunksX * vol.chunksY * vol.chunksZ },
        (_, cIdx) => cIdx,
      );
      this.dispatchDynamicChunkBatch(body, record, all, true);
    } else if (record.pendingFullBatch !== 0) {
      for (const cIdx of dirty) record.deferredChunks.add(cIdx);
    } else {
      this.dispatchDynamicChunkBatch(body, record, dirty, false);
    }
  }

  private dispatchDynamicChunkBatch(
    body: DynamicVoxelBody,
    record: DynamicBodyRecord,
    chunkIndices: readonly number[],
    full: boolean,
  ): void {
    if (chunkIndices.length === 0) return;
    const vol = body.volume;
    const cs = vol.chunkSize;

    const batch = this.nextDynamicBatch++;
    if (full) record.pendingFullBatch = batch;
    const jobs: Array<Promise<ChunkMeshBuffers | null>> = [];
    for (const cIdx of chunkIndices) {
      record.chunkBatch.set(cIdx, batch);
      const [cx, cy, cz] = vol.decodeChunkIndex(cIdx);
      const padded = extractPaddedChunkVoxels(vol, cx, cy, cz);
      if (!padded) {
        jobs.push(Promise.resolve(null));
        continue;
      }
      jobs.push(
        this.runMeshJob({
          paddedVoxels: padded,
          chunkSize: cs,
          originVoxelX: cx * cs,
          originVoxelY: cy * cs,
          originVoxelZ: cz * cs,
          uvOriginVoxelX: vol.uvOriginVoxel[0],
          uvOriginVoxelY: vol.uvOriginVoxel[1],
          uvOriginVoxelZ: vol.uvOriginVoxel[2],
          enableVertexAO: this.enableVertexAO,
        }),
      );
    }

    void Promise.all(jobs).then((results) => {
      // The body may be gone, or its volume replaced, by the time the meshes arrive
      if (this.dynamicBodyGroups.get(body.entityId) !== record || record.builtVolume !== vol)
        return;
      if (full) {
        // A newer whole-body re-mesh covers everything this one would install
        if (record.pendingFullBatch !== batch) return;
        record.pendingFullBatch = 0;
        this.disposeMeshes(record.retiredMeshes);
      }
      for (let i = 0; i < chunkIndices.length; i++) {
        const cIdx = chunkIndices[i];
        if (record.chunkBatch.get(cIdx) !== batch) continue;
        this.installDynamicChunkMesh(record, cIdx, results[i]);
      }
      if (full && record.deferredChunks.size > 0) {
        const deferred = Array.from(record.deferredChunks);
        record.deferredChunks.clear();
        this.dispatchDynamicChunkBatch(body, record, deferred, false);
      }
    });
  }

  private installDynamicChunkMesh(
    record: DynamicBodyRecord,
    cIdx: number,
    buffers: ChunkMeshBuffers | null,
  ): void {
    const previous = record.chunkMeshes.get(cIdx);
    if (previous) {
      this.disposeMeshes(previous);
      record.chunkMeshes.delete(cIdx);
    }
    if (!buffers) return;

    const meshes: Mesh[] = [];
    if (buffers.quadCount > 0) {
      const mesh = new Mesh(this.buildBufferGeometry(buffers), this.material);
      mesh.frustumCulled = true;
      record.group.add(mesh);
      meshes.push(mesh);
    }
    if (buffers.transmissive) {
      const glassMesh = this.createGlassMesh(buffers.transmissive);
      record.glassGroup.add(glassMesh);
      meshes.push(glassMesh);
    }
    if (meshes.length > 0) record.chunkMeshes.set(cIdx, meshes);
  }

  private disposeDynamicBodyMeshes(record: DynamicBodyRecord): void {
    for (const meshes of record.chunkMeshes.values()) this.disposeMeshes(meshes);
    record.chunkMeshes.clear();
    record.chunkBatch.clear();
    record.deferredChunks.clear();
    this.disposeMeshes(record.retiredMeshes);
  }

  /** Takes the meshes off the scene, frees their geometry and empties the list. */
  private disposeMeshes(meshes: Mesh[]): void {
    for (const mesh of meshes) {
      mesh.removeFromParent();
      mesh.geometry.dispose();
    }
    meshes.length = 0;
  }

  private runMeshJob(input: MeshWorkerRequest['input']): Promise<ChunkMeshBuffers> {
    if (this.workers.length === 0) {
      return Promise.resolve(
        greedyMeshPaddedChunk({
          ...input,
          materialUvLut: input.materialUvLut ?? this.materialUvLut,
        }),
      );
    }

    const jobId = this.nextJobId++;
    const workerSlot = this.rrWorkerIdx % this.workers.length;
    const worker = this.workers[workerSlot];
    this.rrWorkerIdx++;

    let transferList: Transferable[];
    if (this.workerLutVersions[workerSlot] !== this.materialUvLutVersion) {
      const lutCopy = new Float32Array(this.materialUvLut);
      input.materialUvLut = lutCopy;
      this.workerLutVersions[workerSlot] = this.materialUvLutVersion;
      transferList = [input.paddedVoxels.buffer, lutCopy.buffer];
    } else {
      transferList = [input.paddedVoxels.buffer];
    }

    return new Promise<ChunkMeshBuffers>((resolve) => {
      this.pendingJobs.set(jobId, { resolve });
      const msg: MeshWorkerRequest = { jobId, input };
      worker.postMessage(msg, transferList);
    });
  }

  private createGlassMesh(surface: ChunkSurfaceBuffers): Mesh {
    const mesh = new Mesh(this.buildBufferGeometry(surface), this.transmissiveMaterial);
    mesh.frustumCulled = true;
    return mesh;
  }

  private buildBufferGeometry(buffers: ChunkSurfaceBuffers): BufferGeometry {
    const geom = new BufferGeometry();
    geom.setAttribute('position', new BufferAttribute(buffers.positions, 3));
    geom.setAttribute('normal', new BufferAttribute(buffers.normals, 3));
    geom.setAttribute('uv', new BufferAttribute(buffers.uvs, 2));
    geom.setAttribute('aMaterialData', new BufferAttribute(buffers.materialData, 3));
    geom.setIndex(new BufferAttribute(buffers.indices, 1));
    geom.computeBoundingSphere();
    return geom;
  }

  /** Replaces a chunk's opaque and see-through surfaces (either may be empty). */
  private installStaticChunkMesh(cIdx: number, regionKey: number, buffers: ChunkMeshBuffers): void {
    const glassQuads = buffers.transmissive?.quadCount ?? 0;
    const quads = buffers.quadCount + glassQuads;
    const prevQuads = this.chunkQuadCounts.get(cIdx) ?? 0;
    this.totalStaticQuads += quads - prevQuads;
    if (quads > 0) this.chunkQuadCounts.set(cIdx, quads);
    else this.chunkQuadCounts.delete(cIdx);

    this.setStaticChunkOpaqueSurface(cIdx, regionKey, buffers.quadCount > 0 ? buffers : null);

    this.replaceStaticMesh(
      this.staticChunkGlassMeshes,
      this.transmissiveRoot,
      cIdx,
      buffers.transmissive,
      (surface) => {
        const mesh = this.createGlassMesh(surface);
        mesh.matrixAutoUpdate = false;
        return mesh;
      },
    );

    if (!this.deferRegionFlush && this.workers.length === 0) {
      this.flushStaticRegions();
    }
  }

  private setStaticChunkOpaqueSurface(
    cIdx: number,
    regionKey: number,
    surface: ChunkSurfaceBuffers | null,
  ): void {
    const prev = this.staticChunkSurfaces.get(cIdx);
    if (prev && prev.regionKey !== regionKey) {
      const oldRegion = this.staticRegions.get(prev.regionKey);
      if (oldRegion) {
        oldRegion.chunkIndices.delete(cIdx);
        this.dirtyStaticRegions.add(prev.regionKey);
      }
    }
    if (!surface) {
      if (prev) {
        this.staticChunkSurfaces.delete(cIdx);
        const region = this.staticRegions.get(prev.regionKey);
        if (region) {
          region.chunkIndices.delete(cIdx);
          this.dirtyStaticRegions.add(prev.regionKey);
        }
      }
      return;
    }

    let region = this.staticRegions.get(regionKey);
    if (!region) {
      region = { chunkIndices: new Set(), mesh: null };
      this.staticRegions.set(regionKey, region);
    }
    region.chunkIndices.add(cIdx);
    this.staticChunkSurfaces.set(cIdx, { regionKey, surface });
    this.dirtyStaticRegions.add(regionKey);
  }

  private flushStaticRegions(): void {
    if (this.dirtyStaticRegions.size === 0) return;
    for (const regionKey of this.dirtyStaticRegions) {
      this.rebuildStaticRegion(regionKey);
    }
    this.dirtyStaticRegions.clear();
  }

  private rebuildStaticRegion(regionKey: number): void {
    const region = this.staticRegions.get(regionKey);
    if (!region) return;

    if (region.chunkIndices.size === 0) {
      if (region.mesh) {
        this.staticGroup.remove(region.mesh);
        region.mesh.geometry.dispose();
        region.mesh = null;
      }
      this.staticRegions.delete(regionKey);
      return;
    }

    let totalVerts = 0;
    let totalIndices = 0;
    let singleSurface: ChunkSurfaceBuffers | null = null;
    let count = 0;
    for (const cIdx of region.chunkIndices) {
      const entry = this.staticChunkSurfaces.get(cIdx);
      if (!entry) continue;
      singleSurface = entry.surface;
      count++;
      totalVerts += entry.surface.positions.length / 3;
      totalIndices += entry.surface.indices.length;
    }

    if (totalVerts === 0 || totalIndices === 0) {
      if (region.mesh) {
        this.staticGroup.remove(region.mesh);
        region.mesh.geometry.dispose();
        region.mesh = null;
      }
      return;
    }

    let geom: BufferGeometry;
    if (count === 1 && singleSurface) {
      geom = this.buildBufferGeometry(singleSurface);
    } else {
      const positions = new Float32Array(totalVerts * 3);
      const normals = new Float32Array(totalVerts * 3);
      const uvs = new Float32Array(totalVerts * 2);
      const materialData = new Float32Array(totalVerts * 3);
      const indices = new Uint32Array(totalIndices);

      let vOff = 0;
      let iOff = 0;
      for (const cIdx of region.chunkIndices) {
        const entry = this.staticChunkSurfaces.get(cIdx);
        if (!entry) continue;
        const s = entry.surface;
        const vCount = s.positions.length / 3;
        positions.set(s.positions, vOff * 3);
        normals.set(s.normals, vOff * 3);
        uvs.set(s.uvs, vOff * 2);
        materialData.set(s.materialData, vOff * 3);
        const srcIdx = s.indices;
        for (let i = 0; i < srcIdx.length; i++) {
          indices[iOff + i] = srcIdx[i] + vOff;
        }
        vOff += vCount;
        iOff += srcIdx.length;
      }

      geom = new BufferGeometry();
      geom.setAttribute('position', new BufferAttribute(positions, 3));
      geom.setAttribute('normal', new BufferAttribute(normals, 3));
      geom.setAttribute('uv', new BufferAttribute(uvs, 2));
      geom.setAttribute('aMaterialData', new BufferAttribute(materialData, 3));
      geom.setIndex(new BufferAttribute(indices, 1));
      geom.computeBoundingSphere();
    }

    if (region.mesh) {
      region.mesh.geometry.dispose();
      region.mesh.geometry = geom;
    } else {
      const mesh = new Mesh(geom, this.staticMaterial);
      mesh.frustumCulled = true;
      mesh.matrixAutoUpdate = false;
      this.staticGroup.add(mesh);
      region.mesh = mesh;
    }
  }

  private replaceStaticMesh(
    meshes: Map<number, Mesh>,
    parent: Group,
    cIdx: number,
    surface: ChunkSurfaceBuffers | null,
    create: (surface: ChunkSurfaceBuffers) => Mesh,
  ): void {
    const existing = meshes.get(cIdx);
    if (!surface) {
      if (existing) {
        parent.remove(existing);
        existing.geometry.dispose();
        meshes.delete(cIdx);
      }
      return;
    }
    if (existing) {
      existing.geometry.dispose();
      existing.geometry = this.buildBufferGeometry(surface);
    } else {
      const mesh = create(surface);
      parent.add(mesh);
      meshes.set(cIdx, mesh);
    }
  }

  private removeStaticChunkMesh(cIdx: number): void {
    const prevQuads = this.chunkQuadCounts.get(cIdx) ?? 0;
    this.totalStaticQuads -= prevQuads;
    this.chunkQuadCounts.delete(cIdx);

    const prevOpaque = this.staticChunkSurfaces.get(cIdx);
    if (prevOpaque) {
      this.setStaticChunkOpaqueSurface(cIdx, prevOpaque.regionKey, null);
    }
    this.replaceStaticMesh(
      this.staticChunkGlassMeshes,
      this.transmissiveRoot,
      cIdx,
      null,
      () => new Mesh(),
    );
  }
}

const _q0 = new Quaternion();
const _q1 = new Quaternion();
const _glassSphere = new Sphere();
void Vector3;
