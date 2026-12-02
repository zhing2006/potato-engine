import {
  AIR_MATERIAL_ID,
  BRICK_MASK,
  BRICK_SHIFT,
  BRICK_VOXEL_COUNT,
  CELL_EMPTY,
  CELL_SOLID,
  decodeCellKind,
  decodeCellValue,
  INV_VOXEL_SIZE,
  VOXEL_SIZE_METERS,
} from '../constants.ts';
import type { MicroDebrisPiece } from '../destruction/connectivity.ts';
import type { VoxelVolume } from '../voxel/voxel-volume.ts';
import { bodyLocalToWorld } from './body-math.ts';
import type { DebrisParticle } from './physics-types.ts';

export function spawnDebrisFromSamples(
  debrisParticles: DebrisParticle[],
  maxDebrisParticles: number,
  samples: MicroDebrisPiece[],
  originPos: [number, number, number],
  originRot: [number, number, number, number],
  blastCenter: [number, number, number],
  speedScale: number,
): void {
  const sampleLen = samples.length;
  if (sampleLen === 0 || maxDebrisParticles <= 0) return;

  const startIdx = sampleLen > maxDebrisParticles ? sampleLen - maxDebrisParticles : 0;
  const keepCount = sampleLen - startIdx;
  const overflow = debrisParticles.length + keepCount - maxDebrisParticles;
  if (overflow > 0) {
    if (overflow >= debrisParticles.length) {
      debrisParticles.length = 0;
    } else {
      debrisParticles.copyWithin(0, overflow);
      debrisParticles.length -= overflow;
    }
  }

  for (let i = startIdx; i < sampleLen; i++) {
    const s = samples[i];
    const lx = (s.voxelX + 0.5) * VOXEL_SIZE_METERS;
    const ly = (s.voxelY + 0.5) * VOXEL_SIZE_METERS;
    const lz = (s.voxelZ + 0.5) * VOXEL_SIZE_METERS;
    const [wx, wy, wz] = bodyLocalToWorld(lx, ly, lz, {
      position: originPos,
      rotation: originRot,
    });

    const dx = wx - blastCenter[0];
    const dy = wy - blastCenter[1] + 0.15;
    const dz = wz - blastCenter[2];
    const dist = Math.max(0.15, Math.hypot(dx, dy, dz));
    const hash =
      (((s.voxelX * 374761393) ^ (s.voxelY * 668265263) ^ (s.voxelZ * 2147483647)) >>> 0) /
      0xffffffff;
    const speed = Math.min(9.0, (speedScale * 0.28 + 1.5) * (0.6 + hash * 0.8));

    debrisParticles.push({
      x: wx,
      y: wy,
      z: wz,
      vx: (dx / dist) * speed,
      vy: Math.abs((dy / dist) * speed) + 1.2,
      vz: (dz / dist) * speed,
      materialId: s.materialId,
      ageSec: 0,
      lifetimeSec: 2.5 + hash * 2.0,
    });
  }
}

function isSolidVoxelFast(
  indirection: Uint32Array,
  pool16: Uint16Array,
  sizeX: number,
  sizeY: number,
  sizeZ: number,
  bricksX: number,
  bricksY: number,
  x: number,
  y: number,
  z: number,
): boolean {
  if (x < 0 || y < 0 || z < 0 || x >= sizeX || y >= sizeY || z >= sizeZ) {
    return false;
  }
  const entry =
    indirection[
      (x >>> BRICK_SHIFT) + bricksX * ((y >>> BRICK_SHIFT) + bricksY * (z >>> BRICK_SHIFT))
    ];
  if (entry === CELL_EMPTY) return false;
  if (decodeCellKind(entry) === CELL_SOLID) {
    return decodeCellValue(entry) !== AIR_MATERIAL_ID;
  }
  const localIdx = (x & BRICK_MASK) | ((y & BRICK_MASK) << 3) | ((z & BRICK_MASK) << 6);
  return pool16[decodeCellValue(entry) * BRICK_VOXEL_COUNT + localIdx] !== AIR_MATERIAL_ID;
}

export function stepDebrisParticles(
  debrisParticles: DebrisParticle[],
  staticVolume: VoxelVolume,
  dt: number,
): void {
  const len = debrisParticles.length;
  if (len === 0) return;

  const indirection = staticVolume.indirection;
  const pool16 = staticVolume.brickPool16;
  const sizeX = staticVolume.sizeX;
  const sizeY = staticVolume.sizeY;
  const sizeZ = staticVolume.sizeZ;
  const bricksX = staticVolume.bricksX;
  const bricksY = staticVolume.bricksY;
  const gravDv = 9.81 * dt;
  let write = 0;

  for (let i = 0; i < len; i++) {
    const p = debrisParticles[i];
    p.ageSec += dt;
    if (p.ageSec >= p.lifetimeSec) {
      continue;
    }

    p.vy -= gravDv;
    const nx = p.x + p.vx * dt;
    const ny = p.y + p.vy * dt;
    const nz = p.z + p.vz * dt;

    const vx = Math.floor(nx * INV_VOXEL_SIZE);
    const vy = Math.floor(ny * INV_VOXEL_SIZE);
    const vz = Math.floor(nz * INV_VOXEL_SIZE);

    if (isSolidVoxelFast(indirection, pool16, sizeX, sizeY, sizeZ, bricksX, bricksY, vx, vy, vz)) {
      if (
        isSolidVoxelFast(
          indirection,
          pool16,
          sizeX,
          sizeY,
          sizeZ,
          bricksX,
          bricksY,
          vx,
          Math.floor(p.y * INV_VOXEL_SIZE),
          Math.floor(p.z * INV_VOXEL_SIZE),
        )
      ) {
        p.vx *= -0.35;
      } else {
        p.x = nx;
      }
      if (
        isSolidVoxelFast(
          indirection,
          pool16,
          sizeX,
          sizeY,
          sizeZ,
          bricksX,
          bricksY,
          Math.floor(p.x * INV_VOXEL_SIZE),
          vy,
          Math.floor(p.z * INV_VOXEL_SIZE),
        )
      ) {
        p.vy *= -0.3;
        p.vx *= 0.7;
        p.vz *= 0.7;
      } else {
        p.y = ny;
      }
      if (
        isSolidVoxelFast(
          indirection,
          pool16,
          sizeX,
          sizeY,
          sizeZ,
          bricksX,
          bricksY,
          Math.floor(p.x * INV_VOXEL_SIZE),
          Math.floor(p.y * INV_VOXEL_SIZE),
          vz,
        )
      ) {
        p.vz *= -0.35;
      } else {
        p.z = nz;
      }
    } else {
      p.x = nx;
      p.y = ny;
      p.z = nz;
    }

    debrisParticles[write++] = p;
  }

  debrisParticles.length = write;
}

export function removeMatchingDebrisParticles(
  debrisParticles: DebrisParticle[],
  predicate: (particle: DebrisParticle) => boolean,
): number {
  const len = debrisParticles.length;
  if (len === 0) return 0;
  let write = 0;
  for (let i = 0; i < len; i++) {
    const p = debrisParticles[i];
    if (!predicate(p)) {
      debrisParticles[write++] = p;
    }
  }
  debrisParticles.length = write;
  return len - write;
}
