import {
  AIR_MATERIAL_ID,
  BRICK_SIZE,
  BRICK_VOXEL_COUNT,
  CELL_EMPTY,
  CELL_SOLID,
  decodeCellKind,
  decodeCellValue,
  VOXEL_SIZE_METERS,
} from '../constants.ts';
import type { MaterialRegistry } from '../materials/material-registry.ts';
import { type LightTransmissionTrace, raycastVolume } from '../raycast/dda.ts';
import type { VoxelVolume } from '../voxel/voxel-volume.ts';
import type { DynamicVoxelBody, LightVisibility } from './physics-types.ts';

export function rotateByQuat(
  vx: number,
  vy: number,
  vz: number,
  qx: number,
  qy: number,
  qz: number,
  qw: number,
): [number, number, number] {
  const tx = 2 * (qy * vz - qz * vy);
  const ty = 2 * (qz * vx - qx * vz);
  const tz = 2 * (qx * vy - qy * vx);
  return [
    vx + qw * tx + (qy * tz - qz * ty),
    vy + qw * ty + (qz * tx - qx * tz),
    vz + qw * tz + (qx * ty - qy * tx),
  ];
}

export function worldToBodyLocal(
  wx: number,
  wy: number,
  wz: number,
  body: Pick<DynamicVoxelBody, 'position' | 'rotation'>,
): [number, number, number] {
  const dx = wx - body.position[0];
  const dy = wy - body.position[1];
  const dz = wz - body.position[2];
  const [qx, qy, qz, qw] = body.rotation;
  return rotateByQuat(dx, dy, dz, -qx, -qy, -qz, qw);
}

export function rayReachesAabb(
  ox: number,
  oy: number,
  oz: number,
  dx: number,
  dy: number,
  dz: number,
  maxDist: number,
  aabb: readonly [number, number, number, number, number, number],
): boolean {
  let tMin = 0;
  let tMax = maxDist;
  const o = [ox, oy, oz];
  const d = [dx, dy, dz];
  for (let axis = 0; axis < 3; axis++) {
    const lo = aabb[axis];
    const hi = aabb[axis + 3];
    if (Math.abs(d[axis]) < 1e-12) {
      if (o[axis] < lo || o[axis] > hi) return false;
      continue;
    }
    const invD = 1 / d[axis];
    let t1 = (lo - o[axis]) * invD;
    let t2 = (hi - o[axis]) * invD;
    if (t1 > t2) {
      const tmp = t1;
      t1 = t2;
      t2 = tmp;
    }
    if (t1 > tMin) tMin = t1;
    if (t2 < tMax) tMax = t2;
    if (tMin > tMax) return false;
  }
  return true;
}

/**
 * Traces light from a point along a unit direction across the static world and the given dynamic bodies.
 * Unlike a physics ray, see-through voxels do not stop it: they tint it by the chord travelled through them.
 * The ray only asks whether anything opaque is in the way, so the order bodies are visited in does not matter.
 *
 * `transmissionLut` is `MaterialRegistry.getTransmissionLut()` of the registry all the volumes use.
 */
export function traceLightVisibility(
  staticVolume: VoxelVolume,
  dynamicBodies: readonly DynamicVoxelBody[],
  transmissionLut: Float32Array,
  originX: number,
  originY: number,
  originZ: number,
  dirX: number,
  dirY: number,
  dirZ: number,
  maxDistanceMeters: number,
): LightVisibility {
  const light: LightTransmissionTrace = { lut: transmissionLut, opticalDepth: [0, 0, 0] };
  const blockedResult: LightVisibility = { blocked: true, transmittance: [0, 0, 0] };

  if (
    raycastVolume(
      staticVolume,
      originX,
      originY,
      originZ,
      dirX,
      dirY,
      dirZ,
      maxDistanceMeters,
      light,
    )
  ) {
    return blockedResult;
  }

  for (const body of dynamicBodies) {
    if (
      !rayReachesAabb(
        originX,
        originY,
        originZ,
        dirX,
        dirY,
        dirZ,
        maxDistanceMeters,
        body.worldAabb,
      )
    ) {
      continue;
    }
    const [lx, ly, lz] = worldToBodyLocal(originX, originY, originZ, body);
    const [qx, qy, qz, qw] = body.rotation;
    const [ldx, ldy, ldz] = rotateByQuat(dirX, dirY, dirZ, -qx, -qy, -qz, qw);
    if (raycastVolume(body.volume, lx, ly, lz, ldx, ldy, ldz, maxDistanceMeters, light)) {
      return blockedResult;
    }
  }

  return {
    blocked: false,
    transmittance: [
      Math.exp(-light.opticalDepth[0]),
      Math.exp(-light.opticalDepth[1]),
      Math.exp(-light.opticalDepth[2]),
    ],
  };
}

export function bodyLocalToWorld(
  lx: number,
  ly: number,
  lz: number,
  body: Pick<DynamicVoxelBody, 'position' | 'rotation'>,
): [number, number, number] {
  const [qx, qy, qz, qw] = body.rotation;
  const [rx, ry, rz] = rotateByQuat(lx, ly, lz, qx, qy, qz, qw);
  return [body.position[0] + rx, body.position[1] + ry, body.position[2] + rz];
}

export function computeBodyWorldAabb(
  body: DynamicVoxelBody,
): [number, number, number, number, number, number] {
  const sx = body.volume.sizeX * VOXEL_SIZE_METERS;
  const sy = body.volume.sizeY * VOXEL_SIZE_METERS;
  const sz = body.volume.sizeZ * VOXEL_SIZE_METERS;

  let minX = Number.POSITIVE_INFINITY;
  let minY = Number.POSITIVE_INFINITY;
  let minZ = Number.POSITIVE_INFINITY;
  let maxX = Number.NEGATIVE_INFINITY;
  let maxY = Number.NEGATIVE_INFINITY;
  let maxZ = Number.NEGATIVE_INFINITY;

  for (let cz = 0; cz <= 1; cz++) {
    for (let cy = 0; cy <= 1; cy++) {
      for (let cx = 0; cx <= 1; cx++) {
        const [wx, wy, wz] = bodyLocalToWorld(cx * sx, cy * sy, cz * sz, body);
        if (wx < minX) minX = wx;
        if (wy < minY) minY = wy;
        if (wz < minZ) minZ = wz;
        if (wx > maxX) maxX = wx;
        if (wy > maxY) maxY = wy;
        if (wz > maxZ) maxZ = wz;
      }
    }
  }

  return [minX, minY, minZ, maxX, maxY, maxZ];
}

export function computeDominantAlbedo(
  volume: VoxelVolume,
  registry: MaterialRegistry,
): [number, number, number] {
  let r = 0;
  let g = 0;
  let b = 0;
  let count = 0;
  const indirection = volume.indirection;
  const pool16 = volume.brickPool16;
  const bricksX = volume.bricksX;
  const bricksY = volume.bricksY;
  const bricksZ = volume.bricksZ;

  // Albedo per material id (4 floats: r, g, b, 1 when it counts), so the sampling loop reads an array.
  // Air is left out, which makes the loop skip empty voxels along with unknown ids.
  const albedoLut = new Float32Array((registry.getMaxId() + 1) * 4);
  for (const def of registry.getAll()) {
    if (def.id === AIR_MATERIAL_ID) continue;
    albedoLut[def.id * 4] = def.albedo[0];
    albedoLut[def.id * 4 + 1] = def.albedo[1];
    albedoLut[def.id * 4 + 2] = def.albedo[2];
    albedoLut[def.id * 4 + 3] = 1;
  }
  const lutLength = albedoLut.length;

  for (let bz = 0; bz < bricksZ; bz++) {
    for (let by = 0; by < bricksY; by++) {
      const bRow = bricksX * (by + bricksY * bz);
      for (let bx = 0; bx < bricksX; bx++) {
        const entry = indirection[bx + bRow];
        if (entry === CELL_EMPTY) continue;
        const kind = decodeCellKind(entry);
        if (kind === CELL_SOLID) {
          const at = decodeCellValue(entry) * 4;
          if (at < lutLength && albedoLut[at + 3] > 0) {
            // Equivalent to 4x4x4 = 64 stride-2 samples inside an 8x8x8 solid brick
            r += albedoLut[at] * 64;
            g += albedoLut[at + 1] * 64;
            b += albedoLut[at + 2] * 64;
            count += 64;
          }
        } else {
          const base = decodeCellValue(entry) * BRICK_VOXEL_COUNT;
          for (let lz = 0; lz < BRICK_SIZE; lz += 2) {
            const zShift = lz << 6;
            for (let ly = 0; ly < BRICK_SIZE; ly += 2) {
              const yzShift = zShift | (ly << 3);
              for (let lx = 0; lx < BRICK_SIZE; lx += 2) {
                const at = pool16[base + (yzShift | lx)] * 4;
                if (at < lutLength && albedoLut[at + 3] > 0) {
                  r += albedoLut[at];
                  g += albedoLut[at + 1];
                  b += albedoLut[at + 2];
                  count++;
                }
              }
            }
          }
        }
      }
    }
  }
  if (count === 0) return [0.6, 0.6, 0.6];
  return [r / count, g / count, b / count];
}
