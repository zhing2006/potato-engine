import { describe, expect, test } from 'vitest';
import {
  BUILTIN_MATERIAL_IDS,
  fillBox,
  MaterialRegistry,
  moveSweptAABB,
  raycastPenetration,
  raycastVolume,
  VoxelVolume,
} from '../src/index.ts';

describe.concurrent('Hierarchical 3D DDA raycast, penetration & swept AABB collision', () => {
  test('skips empty macro cells and empty bricks to hit a 0.1m thin target accurately', () => {
    const vol = new VoxelVolume({ sizeX: 128, sizeY: 64, sizeZ: 128 });
    // Single voxel at (95, 20, 60) -> [9.5m..9.6m, 2.0m..2.1m, 6.0m..6.1m]
    vol.setVoxel(95, 20, 60, BUILTIN_MATERIAL_IDS.DARK_METAL);

    // Shoot from outside negative X (-1.0m) along +X into voxel center
    const hit = raycastVolume(vol, -1.0, 2.05, 6.05, 1, 0, 0, 50);
    expect(hit).not.toBeNull();
    expect(hit!.voxelX).toBe(95);
    expect(hit!.voxelY).toBe(20);
    expect(hit!.voxelZ).toBe(60);
    expect(hit!.materialId).toBe(BUILTIN_MATERIAL_IDS.DARK_METAL);
    expect(hit!.normalX).toBe(-1);
    expect(hit!.distanceMeters).toBeCloseTo(10.5, 3);
  });

  test('raycastPenetration punches through thin wood wall and stops inside thick concrete', () => {
    const registry = new MaterialRegistry(true);
    const vol = new VoxelVolume({ sizeX: 64, sizeY: 32, sizeZ: 32 });

    // 2-voxel (0.2m) wood wall at x = 10..11 (decay = 5 * 2 = 10)
    fillBox(vol, 10, 0, 0, 11, 20, 20, BUILTIN_MATERIAL_IDS.WOOD_PLANK);
    // 6-voxel (0.6m) concrete wall at x = 30..35 (decay = 22 * 6 = 132)
    fillBox(vol, 30, 0, 0, 35, 20, 20, BUILTIN_MATERIAL_IDS.CONCRETE);

    const res = raycastPenetration(vol, registry, 0.2, 1.05, 1.05, 1, 0, 0, 50, 10);
    expect(res.stopped).toBe(true);
    expect(res.segments.length).toBe(2);
    expect(res.segments[0].materialId).toBe(BUILTIN_MATERIAL_IDS.WOOD_PLANK);
    expect(res.segments[0].thicknessMeters).toBeCloseTo(0.2, 3);
    expect(res.segments[1].materialId).toBe(BUILTIN_MATERIAL_IDS.CONCRETE);
    // Remaining 40 energy penetrates 40 / 22 * 0.1m ~= 0.1818m into concrete wall starting at 3.0m
    expect(res.stopPointMeters[0]).toBeCloseTo(3.0 + 40 / 220, 3);
  });

  test('moveSweptAABB auto-steps over 0.2m rubble while blocking against a 0.6m wall', () => {
    const vol = new VoxelVolume({ sizeX: 64, sizeY: 32, sizeZ: 32 });
    // Flat floor y = 0..3 (top at 0.4m)
    fillBox(vol, 0, 0, 0, 63, 3, 31, BUILTIN_MATERIAL_IDS.CONCRETE);
    // 2-voxel (0.2m) rubble step at x = 20..25, y = 4..5 (top at 0.6m)
    fillBox(vol, 20, 4, 0, 25, 5, 31, BUILTIN_MATERIAL_IDS.CONCRETE);
    // 6-voxel (0.6m) tall barrier at x = 35..38, y = 4..9 (top at 1.0m)
    fillBox(vol, 35, 4, 0, 38, 9, 31, BUILTIN_MATERIAL_IDS.CONCRETE);

    // Character box halfY = 0.8m resting on 0.4m floor -> centerY = 1.2m
    const stepMove = moveSweptAABB(
      vol,
      { centerX: 1.65, centerY: 1.2002, centerZ: 1.5, halfX: 0.25, halfY: 0.8, halfZ: 0.25 },
      5.0,
      -0.5,
      0,
      0.12,
      { maxStepHeightMeters: 0.32 },
    );

    expect(stepMove.centerX).toBeGreaterThan(2.1);
    expect(stepMove.centerY).toBeCloseTo(1.4, 2);
    expect(stepMove.steppedHeightMeters).toBeCloseTo(0.2, 2);

    // Approaching the 0.6m barrier at x = 3.5m must block horizontal progress
    const wallMove = moveSweptAABB(
      vol,
      { centerX: 3.2, centerY: 1.2002, centerZ: 1.5, halfX: 0.25, halfY: 0.8, halfZ: 0.25 },
      5.0,
      -0.5,
      0,
      0.2,
      { maxStepHeightMeters: 0.32 },
    );
    expect(wallMove.hitWall).toBe(true);
    expect(wallMove.centerX).toBeLessThanOrEqual(3.26);
  });

  test('diagonal DDA skips zero-length corner grazes and preserves continuous penetration segments & -Y entry normals', () => {
    const registry = new MaterialRegistry(true);
    const vol = new VoxelVolume({ sizeX: 16, sizeY: 16, sizeZ: 16 });

    // Place side voxels that only touch the diagonal path (0.05,0.05) -> (0.35,0.35) at exact grid corners
    vol.setVoxel(1, 0, 4, BUILTIN_MATERIAL_IDS.CONCRETE);
    vol.setVoxel(0, 1, 4, BUILTIN_MATERIAL_IDS.CONCRETE);
    // True diagonal target at (2, 2, 4)
    vol.setVoxel(2, 2, 4, BUILTIN_MATERIAL_IDS.RED_BRICK);

    const diagHit = raycastVolume(vol, 0.05, 0.05, 0.45, 1, 1, 0, 10);
    expect(diagHit).not.toBeNull();
    expect(diagHit!.voxelX).toBe(2);
    expect(diagHit!.voxelY).toBe(2);
    expect(diagHit!.materialId).toBe(BUILTIN_MATERIAL_IDS.RED_BRICK);

    // Continuous diagonal block of wood: (0,0,8), (1,1,8), (2,2,8) -> must form a single segment
    const diagVol = new VoxelVolume({ sizeX: 16, sizeY: 16, sizeZ: 16 });
    fillBox(diagVol, 0, 0, 8, 3, 3, 8, BUILTIN_MATERIAL_IDS.WOOD_PLANK);
    const penDiag = raycastPenetration(diagVol, registry, 0.05, 0.05, 0.85, 1, 1, 0, 200, 10);
    expect(penDiag.segments.length).toBe(1);
    expect(penDiag.segments[0].thicknessMeters).toBeCloseTo(Math.SQRT2 * 0.35, 2);

    // External -Y ray entering solid top voxel layer right along the x = 0 west edge must STILL report [0, 1, 0]
    const topVol = new VoxelVolume({ sizeX: 8, sizeY: 8, sizeZ: 8 });
    fillBox(topVol, 0, 6, 0, 7, 7, 7, BUILTIN_MATERIAL_IDS.WOOD_PLANK);
    const edgeHit = raycastVolume(topVol, 0.0001, 1.5, 0.45, 0, -1, 0, 10);
    expect(edgeHit).not.toBeNull();
    expect([edgeHit!.normalX, edgeHit!.normalY, edgeHit!.normalZ]).toEqual([0, 1, 0]);

    const topPen = raycastPenetration(topVol, registry, 0.0001, 1.5, 0.45, 0, -1, 0, 200, 10);
    expect(topPen.segments.length).toBe(1);
    expect(topPen.segments[0].entryNormal).toEqual([0, 1, 0]);
  });

  test('moveSweptAABB reports grounded = false when stepping off a ledge into air', () => {
    const vol = new VoxelVolume({ sizeX: 32, sizeY: 16, sizeZ: 16 });
    // Platform covers x = 0..9 (0.0m..1.0m), y = 0..3 (top at 0.4m); x >= 1.0m is open air
    fillBox(vol, 0, 0, 0, 9, 3, 15, BUILTIN_MATERIAL_IDS.CONCRETE);

    const ledgeRes = moveSweptAABB(
      vol,
      { centerX: 0.9, centerY: 1.2002, centerZ: 0.8, halfX: 0.2, halfY: 0.8, halfZ: 0.2 },
      6.0,
      -0.1,
      0,
      0.1,
    );
    expect(ledgeRes.centerX).toBeGreaterThan(1.3);
    expect(ledgeRes.grounded).toBe(false);
  });

  test('moveSweptAABB snaps smoothly down <=maxStep stairs while staying grounded, without zeroing velocity on tight step-ups', () => {
    const vol = new VoxelVolume({ sizeX: 32, sizeY: 16, sizeZ: 16 });
    // Lower tread at y = 0..3 (top 0.4m), upper tread at x = 0..9, y = 4..5 (top 0.6m)
    fillBox(vol, 0, 0, 0, 31, 3, 15, BUILTIN_MATERIAL_IDS.CONCRETE);
    fillBox(vol, 0, 4, 0, 9, 5, 15, BUILTIN_MATERIAL_IDS.CONCRETE);

    // Walk off the 0.2m step at x = 1.0m -> should snap cleanly down to 0.4m (centerY = 1.2m) and stay grounded
    const stepDown = moveSweptAABB(
      vol,
      { centerX: 0.9, centerY: 1.4001, centerZ: 0.8, halfX: 0.2, halfY: 0.8, halfZ: 0.2 },
      4.8,
      -0.35,
      0,
      0.1,
      { maxStepHeightMeters: 0.32 },
    );
    expect(stepDown.grounded).toBe(true);
    expect(stepDown.centerY).toBeCloseTo(1.2, 2);
    expect(stepDown.steppedHeightMeters).toBeCloseTo(-0.2, 2);
    expect(stepDown.velocityX).toBeCloseTo(4.8, 3);

    // Approaching a climbable 0.2m riser with a sub-millimeter remaining overlap must step up without wiping velocity
    const tightStepUp = moveSweptAABB(
      vol,
      { centerX: 1.20088, centerY: 1.2001, centerZ: 0.8, halfX: 0.2, halfY: 0.8, halfZ: 0.2 },
      -0.06,
      -0.35,
      0,
      1 / 60,
      { maxStepHeightMeters: 0.32 },
    );
    expect(tightStepUp.grounded).toBe(true);
    expect(tightStepUp.centerY).toBeCloseTo(1.4, 2);
    expect(tightStepUp.velocityX).toBeCloseTo(-0.06, 3);
  });
  test('ray starting exactly on a volume face reports that face as the entry normal even when another axis dominates', () => {
    const registry = new MaterialRegistry(true);
    const vol = new VoxelVolume({ sizeX: 16, sizeY: 16, sizeZ: 16, chunkSize: 16 });
    fillBox(vol, 0, 0, 0, 15, 15, 15, BUILTIN_MATERIAL_IDS.CONCRETE);
    const len = Math.hypot(1, 0.1);

    // Origin on the top face (y = 1.6m), heading mostly along +X and slightly down into the solid top layer
    const hit = raycastVolume(vol, 0.55, 1.6, 0.55, 1 / len, -0.1 / len, 0, 5);
    expect(hit).not.toBeNull();
    expect([hit!.normalX, hit!.normalY, hit!.normalZ]).toEqual([0, 1, 0]);

    const pen = raycastPenetration(vol, registry, 0.55, 1.6, 0.55, 1 / len, -0.1 / len, 0, 500, 5);
    expect(pen.segments[0].entryNormal).toEqual([0, 1, 0]);
  });
});
