import {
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

  if (Math.abs(dx) < 1e-12) {
    if (ox < aabb[0] || ox > aabb[3]) return false;
  } else {
    const invD = 1 / dx;
    let t1 = (aabb[0] - ox) * invD;
    let t2 = (aabb[3] - ox) * invD;
    if (t1 > t2) {
      const tmp = t1;
      t1 = t2;
      t2 = tmp;
    }
    if (t1 > tMin) tMin = t1;
    if (t2 < tMax) tMax = t2;
    if (tMin > tMax) return false;
  }

  if (Math.abs(dy) < 1e-12) {
    if (oy < aabb[1] || oy > aabb[4]) return false;
  } else {
    const invD = 1 / dy;
    let t1 = (aabb[1] - oy) * invD;
    let t2 = (aabb[4] - oy) * invD;
    if (t1 > t2) {
      const tmp = t1;
      t1 = t2;
      t2 = tmp;
    }
    if (t1 > tMin) tMin = t1;
    if (t2 < tMax) tMax = t2;
    if (tMin > tMax) return false;
  }

  if (Math.abs(dz) < 1e-12) {
    if (oz < aabb[2] || oz > aabb[5]) return false;
  } else {
    const invD = 1 / dz;
    let t1 = (aabb[2] - oz) * invD;
    let t2 = (aabb[5] - oz) * invD;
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

/**
 * Exact world AABB of a rotated `[0..sx] x [0..sy] x [0..sz]` OBB via 3x3 rotation matrix abs-extents
 * (zero intermediate array allocations; replaces 8 corner quaternion transforms).
 */
export function computeBodyWorldAabb(
  body: DynamicVoxelBody,
): [number, number, number, number, number, number] {
  const hx = body.volume.sizeX * (VOXEL_SIZE_METERS * 0.5);
  const hy = body.volume.sizeY * (VOXEL_SIZE_METERS * 0.5);
  const hz = body.volume.sizeZ * (VOXEL_SIZE_METERS * 0.5);

  const [qx, qy, qz, qw] = body.rotation;
  const x2 = qx + qx;
  const y2 = qy + qy;
  const z2 = qz + qz;
  const xx = qx * x2;
  const xy = qx * y2;
  const xz = qx * z2;
  const yy = qy * y2;
  const yz = qy * z2;
  const zz = qz * z2;
  const wx = qw * x2;
  const wy = qw * y2;
  const wz = qw * z2;

  const r00 = 1 - (yy + zz);
  const r01 = xy - wz;
  const r02 = xz + wy;
  const r10 = xy + wz;
  const r11 = 1 - (xx + zz);
  const r12 = yz - wx;
  const r20 = xz - wy;
  const r21 = yz + wx;
  const r22 = 1 - (xx + yy);

  const cx = body.position[0] + r00 * hx + r01 * hy + r02 * hz;
  const cy = body.position[1] + r10 * hx + r11 * hy + r12 * hz;
  const cz = body.position[2] + r20 * hx + r21 * hy + r22 * hz;

  const ex = Math.abs(r00) * hx + Math.abs(r01) * hy + Math.abs(r02) * hz;
  const ey = Math.abs(r10) * hx + Math.abs(r11) * hy + Math.abs(r12) * hz;
  const ez = Math.abs(r20) * hx + Math.abs(r21) * hy + Math.abs(r22) * hz;

  return [cx - ex, cy - ey, cz - ez, cx + ex, cy + ey, cz + ez];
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

  const albedoLut = registry.getCpuTables().albedo4;
  const lutLength = albedoLut.length;

  for (let bz = 0; bz < bricksZ; bz++) {
    for (let by = 0; by < bricksY; by++) {
      const bRow = bricksX * (by + bricksY * bz);
      for (let bx = 0; bx < bricksX; bx++) {
        const entry = indirection[bx + bRow];
        if (entry === CELL_EMPTY) continue;
        const kind = decodeCellKind(entry);
        if (kind === CELL_SOLID) {
          const id = decodeCellValue(entry);
          const at = id * 4;
          if (at < lutLength) {
            if (albedoLut[at + 3] > 0) {
              r += albedoLut[at] * 64;
              g += albedoLut[at + 1] * 64;
              b += albedoLut[at + 2] * 64;
              count += 64;
            }
          } else {
            const def = registry.get(id);
            if (def) {
              r += def.albedo[0] * 64;
              g += def.albedo[1] * 64;
              b += def.albedo[2] * 64;
              count += 64;
            }
          }
        } else {
          const base = decodeCellValue(entry) * BRICK_VOXEL_COUNT;
          for (let lz = 0; lz < BRICK_SIZE; lz += 2) {
            const zShift = lz << 6;
            for (let ly = 0; ly < BRICK_SIZE; ly += 2) {
              const yzShift = zShift | (ly << 3);
              for (let lx = 0; lx < BRICK_SIZE; lx += 2) {
                const id = pool16[base + (yzShift | lx)];
                const at = id * 4;
                if (at < lutLength) {
                  if (albedoLut[at + 3] > 0) {
                    r += albedoLut[at];
                    g += albedoLut[at + 1];
                    b += albedoLut[at + 2];
                    count++;
                  }
                } else {
                  const def = registry.get(id);
                  if (def) {
                    r += def.albedo[0];
                    g += def.albedo[1];
                    b += def.albedo[2];
                    count++;
                  }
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
