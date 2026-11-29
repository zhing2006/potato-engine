import { AIR_MATERIAL_ID, INV_VOXEL_SIZE, VOXEL_SIZE_METERS } from '../constants.ts';
import { BUILTIN_MATERIAL_IDS, type MaterialRegistry } from '../materials/material-registry.ts';
import { VoxelVolume } from '../voxel/voxel-volume.ts';

export interface MeshPrimitiveInput {
  /** Flat xyz vertex positions in meters. */
  positions: Float32Array;
  /** Optional triangle indices; if omitted, sequential triplets from `positions` are used. */
  indices?: Uint32Array | Uint16Array;
  /** Blender / glTF material name (e.g. 'concrete', 'mat_brick', 'wood'). */
  materialName?: string;
  /** Optional fallback linear RGB color if materialName is absent or unrecognized. */
  fallbackLinearColor?: readonly [number, number, number];
  /** Optional explicit inner core material name/ID when `solidFill` fills watertight interiors! */
  innerCoreMaterialId?: number;
  /** Optional mesh instance group ID so multi-material primitives from one closed mesh share interior parity testing. */
  meshGroupId?: number;
}

export interface MeshVoxelizeOptions {
  /** Whether closed watertight meshes automatically fill their hollow interior solid (default true). */
  solidFill?: boolean;
  /** Default inner core material ID if a mesh doesn't specify one (defaults to shell material, or concrete). */
  defaultInnerCoreMaterialId?: number;
  /** Optional padding in voxels around mesh bounding box. */
  paddingVoxels?: number;
}

export interface VoxelizedMeshResult {
  volume: VoxelVolume;
  originMeters: [number, number, number];
  /** Exact logical voxel extents of the input mesh before VoxelVolume's 8-voxel brick storage alignment. */
  logicalSizeVoxels: [number, number, number];
}

/** Akenine-Möller SAT triangle-AABB overlap test centered at origin with half-size `h`. */
function triOverlapsVoxelCenter(
  ax: number,
  ay: number,
  az: number,
  bx: number,
  by: number,
  bz: number,
  cx: number,
  cy: number,
  cz: number,
  px: number,
  py: number,
  pz: number,
  h: number,
): boolean {
  const v0x = ax - px;
  const v0y = ay - py;
  const v0z = az - pz;
  const v1x = bx - px;
  const v1y = by - py;
  const v1z = bz - pz;
  const v2x = cx - px;
  const v2y = cy - py;
  const v2z = cz - pz;

  // 1. Box face axes (X, Y, Z)
  if (Math.min(v0x, v1x, v2x) > h || Math.max(v0x, v1x, v2x) < -h) return false;
  if (Math.min(v0y, v1y, v2y) > h || Math.max(v0y, v1y, v2y) < -h) return false;
  if (Math.min(v0z, v1z, v2z) > h || Math.max(v0z, v1z, v2z) < -h) return false;

  const e0x = v1x - v0x;
  const e0y = v1y - v0y;
  const e0z = v1z - v0z;
  const e1x = v2x - v1x;
  const e1y = v2y - v1y;
  const e1z = v2z - v1z;
  const e2x = v0x - v2x;
  const e2y = v0y - v2y;
  const e2z = v0z - v2z;

  // 2. 9 cross-product edge axes
  const testAxis = (ux: number, uy: number, uz: number): boolean => {
    const p0 = v0x * ux + v0y * uy + v0z * uz;
    const p1 = v1x * ux + v1y * uy + v1z * uz;
    const p2 = v2x * ux + v2y * uy + v2z * uz;
    const r = h * (Math.abs(ux) + Math.abs(uy) + Math.abs(uz));
    return !(Math.min(p0, p1, p2) > r || Math.max(p0, p1, p2) < -r);
  };

  if (!testAxis(0, -e0z, e0y)) return false;
  if (!testAxis(0, -e1z, e1y)) return false;
  if (!testAxis(0, -e2z, e2y)) return false;
  if (!testAxis(e0z, 0, -e0x)) return false;
  if (!testAxis(e1z, 0, -e1x)) return false;
  if (!testAxis(e2z, 0, -e2x)) return false;
  if (!testAxis(-e0y, e0x, 0)) return false;
  if (!testAxis(-e1y, e1x, 0)) return false;
  if (!testAxis(-e2y, e2x, 0)) return false;

  // 3. Triangle normal axis
  const nx = e0y * e1z - e0z * e1y;
  const ny = e0z * e1x - e0x * e1z;
  const nz = e0x * e1y - e0y * e1x;
  const d = v0x * nx + v0y * ny + v0z * nz;
  const r = h * (Math.abs(nx) + Math.abs(ny) + Math.abs(nz));
  return Math.abs(d) <= r;
}

/** Möller-Trumbore ray-triangle intersection along +Axis for interior parity voting. */
function rayIntersectsTriPlusX(
  ox: number,
  oy: number,
  oz: number,
  ax: number,
  ay: number,
  az: number,
  bx: number,
  by: number,
  bz: number,
  cx: number,
  cy: number,
  cz: number,
): boolean {
  // Quick YZ bounding reject
  if (oy < Math.min(ay, by, cy) || oy > Math.max(ay, by, cy)) return false;
  if (oz < Math.min(az, bz, cz) || oz > Math.max(az, bz, cz)) return false;

  const e1x = bx - ax;
  const e1y = by - ay;
  const e1z = bz - az;
  const e2x = cx - ax;
  const e2y = cy - ay;
  const e2z = cz - az;

  // dir = (1, 0, 0) -> pvec = dir x e2 = (0, -e2z, e2y)
  const det = e1y * -e2z + e1z * e2y;
  if (Math.abs(det) < 1e-10) return false;
  const invDet = 1 / det;

  const tx = ox - ax;
  const ty = oy - ay;
  const tz = oz - az;

  const u = (ty * -e2z + tz * e2y) * invDet;
  if (u < 0 || u > 1) return false;

  // qvec = tvec x e1
  const qx = ty * e1z - tz * e1y;
  const qy = tz * e1x - tx * e1z;
  const qz = tx * e1y - ty * e1x;

  // v = (dir . qvec) * invDet = qx * invDet
  const v = qx * invDet;
  if (v < 0 || u + v > 1) return false;

  const t = (e2x * qx + e2y * qy + e2z * qz) * invDet;
  return t > 0;
}

function resolvePrimitiveMaterial(prim: MeshPrimitiveInput, registry: MaterialRegistry): number {
  if (prim.materialName) {
    const byName = registry.getByName(prim.materialName);
    if (byName) return byName.id;
  }
  if (prim.fallbackLinearColor) {
    return registry.findClosestByColor(
      prim.fallbackLinearColor[0],
      prim.fallbackLinearColor[1],
      prim.fallbackLinearColor[2],
    );
  }
  return BUILTIN_MATERIAL_IDS.CONCRETE;
}

/**
 * Voxelizes one or more triangle mesh primitives at 0.1m resolution.
 * Maps material names against MaterialRegistry and optionally fills closed interiors solid!
 */
export function voxelizeMeshPrimitives(
  primitives: readonly MeshPrimitiveInput[],
  registry: MaterialRegistry,
  options: MeshVoxelizeOptions = {},
): VoxelizedMeshResult {
  const solidFill = options.solidFill ?? true;
  const padVox = options.paddingVoxels ?? 0;

  let minX = Number.POSITIVE_INFINITY;
  let minY = Number.POSITIVE_INFINITY;
  let minZ = Number.POSITIVE_INFINITY;
  let maxX = Number.NEGATIVE_INFINITY;
  let maxY = Number.NEGATIVE_INFINITY;
  let maxZ = Number.NEGATIVE_INFINITY;

  for (const prim of primitives) {
    const pos = prim.positions;
    for (let i = 0; i < pos.length; i += 3) {
      const x = pos[i];
      const y = pos[i + 1];
      const z = pos[i + 2];
      if (x < minX) minX = x;
      if (y < minY) minY = y;
      if (z < minZ) minZ = z;
      if (x > maxX) maxX = x;
      if (y > maxY) maxY = y;
      if (z > maxZ) maxZ = z;
    }
  }

  if (!Number.isFinite(minX)) {
    return {
      volume: new VoxelVolume({ sizeX: 8, sizeY: 8, sizeZ: 8 }),
      originMeters: [0, 0, 0],
      logicalSizeVoxels: [1, 1, 1],
    };
  }

  // Scale-adaptive Float32 boundary snap tolerance: handles both [0, 0.8] and translated meshes like [128, 128.8]
  // where Float32(128.8) = 128.80000305 (~3e-5 voxel drift > 1e-5)!
  const maxAbsCoord = Math.max(
    1,
    Math.abs(minX),
    Math.abs(maxX),
    Math.abs(minY),
    Math.abs(maxY),
    Math.abs(minZ),
    Math.abs(maxZ),
  );
  const snapEps = Math.min(1e-2, Math.max(1e-5, maxAbsCoord * INV_VOXEL_SIZE * 1e-6));

  const meshOriginVoxX = Math.floor(minX * INV_VOXEL_SIZE + snapEps);
  const meshOriginVoxY = Math.floor(minY * INV_VOXEL_SIZE + snapEps);
  const meshOriginVoxZ = Math.floor(minZ * INV_VOXEL_SIZE + snapEps);

  const originX = (meshOriginVoxX - padVox) * VOXEL_SIZE_METERS;
  const originY = (meshOriginVoxY - padVox) * VOXEL_SIZE_METERS;
  const originZ = (meshOriginVoxZ - padVox) * VOXEL_SIZE_METERS;

  const coreSpanX = Math.max(
    1,
    Math.ceil((maxX - meshOriginVoxX * VOXEL_SIZE_METERS) * INV_VOXEL_SIZE - snapEps),
  );
  const coreSpanY = Math.max(
    1,
    Math.ceil((maxY - meshOriginVoxY * VOXEL_SIZE_METERS) * INV_VOXEL_SIZE - snapEps),
  );
  const coreSpanZ = Math.max(
    1,
    Math.ceil((maxZ - meshOriginVoxZ * VOXEL_SIZE_METERS) * INV_VOXEL_SIZE - snapEps),
  );

  const logicalSizeX = coreSpanX + padVox * 2;
  const logicalSizeY = coreSpanY + padVox * 2;
  const logicalSizeZ = coreSpanZ + padVox * 2;

  const volume = new VoxelVolume({
    sizeX: logicalSizeX,
    sizeY: logicalSizeY,
    sizeZ: logicalSizeZ,
    initialBrickCapacity: Math.max(
      16,
      Math.ceil((logicalSizeX * logicalSizeY * logicalSizeZ) / 512),
    ),
  });

  // Restrict shell & interior writes strictly to [minMeshVox, maxMeshVox] so outer paddingVoxels stay empty air!
  const minMeshX = padVox;
  const minMeshY = padVox;
  const minMeshZ = padVox;
  const maxMeshX = padVox + coreSpanX - 1;
  const maxMeshY = padVox + coreSpanY - 1;
  const maxMeshZ = padVox + coreSpanZ - 1;

  // Snap near-grid-plane local coordinates within `snapEps` so extent calculation, candidate voxel bounds,
  // and SAT overlap testing all share the exact same boundary coordinates (fixes P1-2 [128, 128.80008] gap!).
  const snapLocalMeters = (localMeters: number): number => {
    const vox = localMeters * INV_VOXEL_SIZE;
    const nearest = Math.round(vox);
    return Math.abs(vox - nearest) <= snapEps ? nearest * VOXEL_SIZE_METERS : localMeters;
  };

  const halfVox = VOXEL_SIZE_METERS * 0.5005;

  interface MeshFillGroup {
    prims: MeshPrimitiveInput[];
    trisChunks: Float32Array[];
    boundMinVoxX: number;
    boundMinVoxY: number;
    boundMinVoxZ: number;
    boundMaxVoxX: number;
    boundMaxVoxY: number;
    boundMaxVoxZ: number;
    minVx: number;
    minVy: number;
    minVz: number;
    maxVx: number;
    maxVy: number;
    maxVz: number;
    coreMatId: number;
  }

  interface RawGroupAccum {
    prims: MeshPrimitiveInput[];
    minLocalX: number;
    minLocalY: number;
    minLocalZ: number;
    maxLocalX: number;
    maxLocalY: number;
    maxLocalZ: number;
    coreMatId: number;
  }

  const rawGroups = new Map<number, RawGroupAccum>();
  let autoGroupId = -1;

  for (const prim of primitives) {
    const pos = prim.positions;
    const indices = prim.indices;
    const triCount = indices ? Math.floor(indices.length / 3) : Math.floor(pos.length / 9);
    if (triCount === 0) continue;

    const shellMatId = resolvePrimitiveMaterial(prim, registry);
    const coreMatId = prim.innerCoreMaterialId ?? options.defaultInnerCoreMaterialId ?? shellMatId;
    const groupKey = prim.meshGroupId ?? autoGroupId--;

    let rg = rawGroups.get(groupKey);
    if (!rg) {
      rg = {
        prims: [],
        minLocalX: Number.POSITIVE_INFINITY,
        minLocalY: Number.POSITIVE_INFINITY,
        minLocalZ: Number.POSITIVE_INFINITY,
        maxLocalX: Number.NEGATIVE_INFINITY,
        maxLocalY: Number.NEGATIVE_INFINITY,
        maxLocalZ: Number.NEGATIVE_INFINITY,
        coreMatId,
      };
      rawGroups.set(groupKey, rg);
    } else if (prim.innerCoreMaterialId !== undefined) {
      rg.coreMatId = prim.innerCoreMaterialId;
    }
    rg.prims.push(prim);

    for (let t = 0; t < triCount; t++) {
      const i0 = indices ? indices[t * 3] * 3 : t * 9;
      const i1 = indices ? indices[t * 3 + 1] * 3 : t * 9 + 3;
      const i2 = indices ? indices[t * 3 + 2] * 3 : t * 9 + 6;
      const vs = [i0, i1, i2];
      for (const vi of vs) {
        const lx = snapLocalMeters(pos[vi] - originX);
        const ly = snapLocalMeters(pos[vi + 1] - originY);
        const lz = snapLocalMeters(pos[vi + 2] - originZ);
        if (lx < rg.minLocalX) rg.minLocalX = lx;
        if (ly < rg.minLocalY) rg.minLocalY = ly;
        if (lz < rg.minLocalZ) rg.minLocalZ = lz;
        if (lx > rg.maxLocalX) rg.maxLocalX = lx;
        if (ly > rg.maxLocalY) rg.maxLocalY = ly;
        if (lz > rg.maxLocalZ) rg.maxLocalZ = lz;
      }
    }
  }

  const groups = new Map<number, MeshFillGroup>();

  for (const [groupKey, rg] of rawGroups) {
    // Per-mesh-instance voxel bounds so baking multiple separated objects (e.g. [0, 0.8]m and [0.9, 1.7]m)
    // assigns each object identical voxel bounds to standalone baking without filling the air gap between them!
    const boundMinVoxX = Math.min(
      maxMeshX,
      Math.max(minMeshX, Math.floor(rg.minLocalX * INV_VOXEL_SIZE + snapEps)),
    );
    const boundMinVoxY = Math.min(
      maxMeshY,
      Math.max(minMeshY, Math.floor(rg.minLocalY * INV_VOXEL_SIZE + snapEps)),
    );
    const boundMinVoxZ = Math.min(
      maxMeshZ,
      Math.max(minMeshZ, Math.floor(rg.minLocalZ * INV_VOXEL_SIZE + snapEps)),
    );
    const boundMaxVoxX = Math.min(
      maxMeshX,
      Math.max(boundMinVoxX, Math.ceil(rg.maxLocalX * INV_VOXEL_SIZE - snapEps) - 1),
    );
    const boundMaxVoxY = Math.min(
      maxMeshY,
      Math.max(boundMinVoxY, Math.ceil(rg.maxLocalY * INV_VOXEL_SIZE - snapEps) - 1),
    );
    const boundMaxVoxZ = Math.min(
      maxMeshZ,
      Math.max(boundMinVoxZ, Math.ceil(rg.maxLocalZ * INV_VOXEL_SIZE - snapEps) - 1),
    );

    const group: MeshFillGroup = {
      prims: rg.prims,
      trisChunks: [],
      boundMinVoxX,
      boundMinVoxY,
      boundMinVoxZ,
      boundMaxVoxX,
      boundMaxVoxY,
      boundMaxVoxZ,
      minVx: boundMaxVoxX,
      minVy: boundMaxVoxY,
      minVz: boundMaxVoxZ,
      maxVx: boundMinVoxX,
      maxVy: boundMinVoxY,
      maxVz: boundMinVoxZ,
      coreMatId: rg.coreMatId,
    };
    groups.set(groupKey, group);

    for (const prim of rg.prims) {
      const shellMatId = resolvePrimitiveMaterial(prim, registry);
      const pos = prim.positions;
      const indices = prim.indices;
      const triCount = indices ? Math.floor(indices.length / 3) : Math.floor(pos.length / 9);

      // Flat cached triangles [ax,ay,az, bx,by,bz, cx,cy,cz] in volume-local meters
      const tris = new Float32Array(triCount * 9);

      for (let t = 0; t < triCount; t++) {
        const i0 = indices ? indices[t * 3] * 3 : t * 9;
        const i1 = indices ? indices[t * 3 + 1] * 3 : t * 9 + 3;
        const i2 = indices ? indices[t * 3 + 2] * 3 : t * 9 + 6;

        const ax = snapLocalMeters(pos[i0] - originX);
        const ay = snapLocalMeters(pos[i0 + 1] - originY);
        const az = snapLocalMeters(pos[i0 + 2] - originZ);
        const bx = snapLocalMeters(pos[i1] - originX);
        const by = snapLocalMeters(pos[i1 + 1] - originY);
        const bz = snapLocalMeters(pos[i1 + 2] - originZ);
        const cx = snapLocalMeters(pos[i2] - originX);
        const cy = snapLocalMeters(pos[i2 + 1] - originY);
        const cz = snapLocalMeters(pos[i2 + 2] - originZ);

        const base = t * 9;
        tris[base] = ax;
        tris[base + 1] = ay;
        tris[base + 2] = az;
        tris[base + 3] = bx;
        tris[base + 4] = by;
        tris[base + 5] = bz;
        tris[base + 6] = cx;
        tris[base + 7] = cy;
        tris[base + 8] = cz;

        // Triangle face normal chooses inward voxel side for grid-plane faces, further clamped to [boundMinVox, boundMaxVox]
        const abx = bx - ax;
        const aby = by - ay;
        const abz = bz - az;
        const acx = cx - ax;
        const acy = cy - ay;
        const acz = cz - az;
        const nx = aby * acz - abz * acy;
        const ny = abz * acx - abx * acz;
        const nz = abx * acy - aby * acx;

        const rvx0 = Math.floor(Math.min(ax, bx, cx) * INV_VOXEL_SIZE + snapEps);
        const rvx1 = Math.floor(Math.max(ax, bx, cx) * INV_VOXEL_SIZE - snapEps);
        const rvy0 = Math.floor(Math.min(ay, by, cy) * INV_VOXEL_SIZE + snapEps);
        const rvy1 = Math.floor(Math.max(ay, by, cy) * INV_VOXEL_SIZE - snapEps);
        const rvz0 = Math.floor(Math.min(az, bz, cz) * INV_VOXEL_SIZE + snapEps);
        const rvz1 = Math.floor(Math.max(az, bz, cz) * INV_VOXEL_SIZE - snapEps);

        const loX =
          rvx0 <= rvx1
            ? Math.min(boundMaxVoxX, Math.max(boundMinVoxX, rvx0))
            : Math.min(boundMaxVoxX, Math.max(boundMinVoxX, nx > 1e-12 ? rvx1 : rvx0));
        const hiX =
          rvx0 <= rvx1 ? Math.max(loX, Math.min(boundMaxVoxX, Math.max(boundMinVoxX, rvx1))) : loX;

        const loY =
          rvy0 <= rvy1
            ? Math.min(boundMaxVoxY, Math.max(boundMinVoxY, rvy0))
            : Math.min(boundMaxVoxY, Math.max(boundMinVoxY, ny > 1e-12 ? rvy1 : rvy0));
        const hiY =
          rvy0 <= rvy1 ? Math.max(loY, Math.min(boundMaxVoxY, Math.max(boundMinVoxY, rvy1))) : loY;

        const loZ =
          rvz0 <= rvz1
            ? Math.min(boundMaxVoxZ, Math.max(boundMinVoxZ, rvz0))
            : Math.min(boundMaxVoxZ, Math.max(boundMinVoxZ, nz > 1e-12 ? rvz1 : rvz0));
        const hiZ =
          rvz0 <= rvz1 ? Math.max(loZ, Math.min(boundMaxVoxZ, Math.max(boundMinVoxZ, rvz1))) : loZ;

        if (loX < group.minVx) group.minVx = loX;
        if (loY < group.minVy) group.minVy = loY;
        if (loZ < group.minVz) group.minVz = loZ;
        if (hiX > group.maxVx) group.maxVx = hiX;
        if (hiY > group.maxVy) group.maxVy = hiY;
        if (hiZ > group.maxVz) group.maxVz = hiZ;

        // 1. Surface SAT voxelization -> sets shellMatId
        for (let vz = loZ; vz <= hiZ; vz++) {
          const pz = (vz + 0.5) * VOXEL_SIZE_METERS;
          for (let vy = loY; vy <= hiY; vy++) {
            const py = (vy + 0.5) * VOXEL_SIZE_METERS;
            for (let vx = loX; vx <= hiX; vx++) {
              const px = (vx + 0.5) * VOXEL_SIZE_METERS;
              if (triOverlapsVoxelCenter(ax, ay, az, bx, by, bz, cx, cy, cz, px, py, pz, halfVox)) {
                volume.setVoxel(vx, vy, vz, shellMatId);
              }
            }
          }
        }
      }

      group.trisChunks.push(tris);
    }
  }

  // 2. Solid interior fill per complete mesh group (unifies multi-material primitives of one closed mesh!)
  if (solidFill) {
    // Slightly irrational sub-voxel offset avoids grazing exact triangle vertices/edges!
    const jx = 0.5137 * VOXEL_SIZE_METERS;
    const jy = 0.4871 * VOXEL_SIZE_METERS;
    const jz = 0.5293 * VOXEL_SIZE_METERS;

    for (const group of groups.values()) {
      if (
        group.maxVx <= group.minVx + 1 ||
        group.maxVy <= group.minVy + 1 ||
        group.maxVz <= group.minVz + 1
      ) {
        continue;
      }

      for (let vz = group.minVz + 1; vz < group.maxVz; vz++) {
        const oz = vz * VOXEL_SIZE_METERS + jz;
        for (let vy = group.minVy + 1; vy < group.maxVy; vy++) {
          const oy = vy * VOXEL_SIZE_METERS + jy;
          for (let vx = group.minVx + 1; vx < group.maxVx; vx++) {
            if (volume.getVoxel(vx, vy, vz) !== AIR_MATERIAL_ID) continue;
            const ox = vx * VOXEL_SIZE_METERS + jx;

            let hitsPlusX = 0;
            let hitsPlusY = 0;
            let hitsPlusZ = 0;

            for (const tris of group.trisChunks) {
              for (let b = 0; b < tris.length; b += 9) {
                const ax = tris[b];
                const ay = tris[b + 1];
                const az = tris[b + 2];
                const bx = tris[b + 3];
                const by = tris[b + 4];
                const bz = tris[b + 5];
                const cx = tris[b + 6];
                const cy = tris[b + 7];
                const cz = tris[b + 8];

                if (rayIntersectsTriPlusX(ox, oy, oz, ax, ay, az, bx, by, bz, cx, cy, cz)) {
                  hitsPlusX++;
                }
                // Permute (Y,Z,X) to test +Y ray with identical routine
                if (rayIntersectsTriPlusX(oy, oz, ox, ay, az, ax, by, bz, bx, cy, cz, cx)) {
                  hitsPlusY++;
                }
                // Permute (Z,X,Y) to test +Z ray
                if (rayIntersectsTriPlusX(oz, ox, oy, az, ax, ay, bz, bx, by, cz, cx, cy)) {
                  hitsPlusZ++;
                }
              }
            }

            const oddVotes = (hitsPlusX & 1) + (hitsPlusY & 1) + (hitsPlusZ & 1);
            if (oddVotes >= 2) {
              volume.setVoxel(vx, vy, vz, group.coreMatId);
            }
          }
        }
      }
    }
  }

  return {
    volume,
    originMeters: [originX, originY, originZ],
    logicalSizeVoxels: [logicalSizeX, logicalSizeY, logicalSizeZ],
  };
}
