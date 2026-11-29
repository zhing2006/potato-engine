import { AIR_MATERIAL_ID, INV_VOXEL_SIZE, VOXEL_SIZE_METERS } from '../constants.ts';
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
  for (const s of samples) {
    if (debrisParticles.length >= maxDebrisParticles) {
      debrisParticles.shift();
    }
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

export function stepDebrisParticles(
  debrisParticles: DebrisParticle[],
  staticVolume: VoxelVolume,
  dt: number,
): void {
  for (let i = debrisParticles.length - 1; i >= 0; i--) {
    const p = debrisParticles[i];
    p.ageSec += dt;
    if (p.ageSec >= p.lifetimeSec) {
      debrisParticles.splice(i, 1);
      continue;
    }

    p.vy -= 9.81 * dt;
    const nx = p.x + p.vx * dt;
    const ny = p.y + p.vy * dt;
    const nz = p.z + p.vz * dt;

    const vx = Math.floor(nx * INV_VOXEL_SIZE);
    const vy = Math.floor(ny * INV_VOXEL_SIZE);
    const vz = Math.floor(nz * INV_VOXEL_SIZE);

    if (staticVolume.getVoxel(vx, vy, vz) !== AIR_MATERIAL_ID) {
      // Simple axis-wise bounce
      if (
        staticVolume.getVoxel(
          vx,
          Math.floor(p.y * INV_VOXEL_SIZE),
          Math.floor(p.z * INV_VOXEL_SIZE),
        ) !== AIR_MATERIAL_ID
      ) {
        p.vx *= -0.35;
      } else {
        p.x = nx;
      }
      if (
        staticVolume.getVoxel(
          Math.floor(p.x * INV_VOXEL_SIZE),
          vy,
          Math.floor(p.z * INV_VOXEL_SIZE),
        ) !== AIR_MATERIAL_ID
      ) {
        p.vy *= -0.3;
        p.vx *= 0.7;
        p.vz *= 0.7;
      } else {
        p.y = ny;
      }
      if (
        staticVolume.getVoxel(
          Math.floor(p.x * INV_VOXEL_SIZE),
          Math.floor(p.y * INV_VOXEL_SIZE),
          vz,
        ) !== AIR_MATERIAL_ID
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
  }
}

export function removeMatchingDebrisParticles(
  debrisParticles: DebrisParticle[],
  predicate: (particle: DebrisParticle) => boolean,
): number {
  let removed = 0;
  for (let i = debrisParticles.length - 1; i >= 0; i--) {
    if (predicate(debrisParticles[i])) {
      debrisParticles.splice(i, 1);
      removed++;
    }
  }
  return removed;
}
