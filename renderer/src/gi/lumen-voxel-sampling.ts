import { INV_VOXEL_SIZE } from '@potato-engine/core';
import {
  abs,
  Break,
  clamp,
  dot,
  float,
  floor,
  If,
  int,
  Loop,
  max,
  min,
  select,
  uint,
  vec3,
} from 'three/tsl';
import type { Node } from 'three/webgpu';
import { DYNAMIC_GI_OBB_VEC4_COUNT } from './gpu-voxel-buffer.ts';
import type { LumenPassContext } from './lumen-types.ts';

export function createVoxelSamplingHelpers(ctx: LumenPassContext) {
  const indirection = ctx.gpuBuffers.indirectionNode;
  const _macroMask = ctx.gpuBuffers.macroMaskNode;
  const brickPool = ctx.gpuBuffers.brickPoolNode;
  const dynamicObbs = ctx.gpuBuffers.dynamicObbsNode;
  const dynamicVoxels = ctx.gpuBuffers.dynamicVoxelsNode;

  /** Absorption per voxel of path of a see-through material. */
  const absorptionOf = (mat: Node<'uint'>) => ctx.materialProp(mat, 2).xyz;
  const transmissiveMask = ctx.gpuBuffers.transmissiveMaskNode;
  const transmissiveMaskBits = ctx.gpuBuffers.transmissiveMaskBits;
  /**
   * True for see-through materials. Read from a bit mask in uniforms rather than from the material table:
   * every ray asks this of the solid voxel that ends it.
   */
  const isSeeThroughMat = (mat: Node<'uint'>) => {
    const word = transmissiveMask.element(mat.shiftRight(uint(5))) as unknown as Node<'uint'>;
    return mat.lessThan(uint(transmissiveMaskBits)).and(
      word
        .shiftRight(mat.bitAnd(uint(31)))
        .bitAnd(uint(1))
        .equal(uint(1)),
    );
  };
  /** True for a voxel that stops light: anything but air and see-through materials. */
  const isOpaqueMat = (mat: Node<'uint'>) => mat.notEqual(uint(0)).and(isSeeThroughMat(mat).not());

  const sampleDynamicSparseVoxel = (
    indOff: Node<'uint'>,
    poolOff: Node<'uint'>,
    bDimX: Node<'uint'>,
    bDimY: Node<'uint'>,
    ux: Node<'uint'>,
    uy: Node<'uint'>,
    uz: Node<'uint'>,
  ) => {
    const outMat = uint(0).toVar();
    const bx = ux.shiftRight(uint(3));
    const by = uy.shiftRight(uint(3));
    const bz = uz.shiftRight(uint(3));
    const bIdx = bx.add(bDimX.mul(by.add(bDimY.mul(bz))));
    const entry = dynamicVoxels.element(indOff.add(bIdx)).toUint();

    If(entry.notEqual(uint(0)), () => {
      const kind = entry.shiftRight(uint(30));
      If(kind.equal(uint(1)), () => {
        outMat.assign(entry.bitAnd(uint(0xffff)));
      }).ElseIf(kind.equal(uint(2)), () => {
        const slot = entry.bitAnd(uint(0x3fffffff));
        const lx = ux.bitAnd(uint(7));
        const ly = uy.bitAnd(uint(7)).shiftLeft(uint(3));
        const lz = uz.bitAnd(uint(7)).shiftLeft(uint(6));
        const localIdx = lx.bitOr(ly).bitOr(lz);
        const wordIdx = poolOff.add(slot.mul(uint(256))).add(localIdx.shiftRight(uint(1)));
        const word = dynamicVoxels.element(wordIdx).toUint();
        const shift = localIdx.bitAnd(uint(1)).mul(uint(16));
        outMat.assign(word.shiftRight(shift).bitAnd(uint(0xffff)));
      });
    });
    return outMat;
  };

  const sampleVoxel = (vx: Node<'int'>, vy: Node<'int'>, vz: Node<'int'>) => {
    const res = uint(0).toVar();
    const maxVx = ctx.uWorldVoxDims.x.toInt();
    const maxVy = ctx.uWorldVoxDims.y.toInt();
    const maxVz = ctx.uWorldVoxDims.z.toInt();

    If(
      vx
        .greaterThanEqual(int(0))
        .and(vy.greaterThanEqual(int(0)))
        .and(vz.greaterThanEqual(int(0)))
        .and(vx.lessThan(maxVx))
        .and(vy.lessThan(maxVy))
        .and(vz.lessThan(maxVz)),
      () => {
        const ux = vx.toUint();
        const uy = vy.toUint();
        const uz = vz.toUint();
        const bx = ux.shiftRight(uint(3));
        const by = uy.shiftRight(uint(3));
        const bz = uz.shiftRight(uint(3));

        const bDimX = ctx.uBrickDims.x.toUint();
        const bDimY = ctx.uBrickDims.y.toUint();
        const bIdx = bx.add(bDimX.mul(by.add(bDimY.mul(bz))));
        const entry = indirection.element(bIdx).toUint();

        If(entry.notEqual(uint(0)), () => {
          const kind = entry.shiftRight(uint(30));
          If(kind.equal(uint(1)), () => {
            res.assign(entry.bitAnd(uint(0xffff)));
          }).ElseIf(kind.equal(uint(2)), () => {
            const slot = entry.bitAnd(uint(0x3fffffff));
            const lx = ux.bitAnd(uint(7));
            const ly = uy.bitAnd(uint(7)).shiftLeft(uint(3));
            const lz = uz.bitAnd(uint(7)).shiftLeft(uint(6));
            const localIdx = lx.bitOr(ly).bitOr(lz);
            const wordIdx = slot.mul(uint(256)).add(localIdx.shiftRight(uint(1)));
            const word = brickPool.element(wordIdx).toUint();
            const shift = localIdx.bitAnd(uint(1)).mul(uint(16));
            res.assign(word.shiftRight(shift).bitAnd(uint(0xffff)));
          });
        });
      },
    );
    return res;
  };

  const isDynamicPointOccupied = (worldPosMeters: Node<'vec3'>) => {
    const occupied = uint(0).toVar();
    const dynCount = ctx.uDynamicObbCount.toInt();
    Loop(dynCount, ({ i }) => {
      const baseIdx = int(i).mul(int(DYNAMIC_GI_OBB_VEC4_COUNT)).toUint();
      const sphere = dynamicObbs.element(baseIdx.add(uint(3)));
      const dSphere = worldPosMeters.sub(sphere.xyz);
      If(dot(dSphere, dSphere).lessThanEqual(sphere.w.mul(sphere.w)), () => {
        const posWord = dynamicObbs.element(baseIdx);
        const invQ = dynamicObbs.element(baseIdx.add(uint(1)));
        const brickInfo = dynamicObbs.element(baseIdx.add(uint(2)));
        const sizeVoxF = brickInfo.xyz.mul(8.0);

        const relO = worldPosMeters.sub(posWord.xyz);
        const tO = vec3(
          invQ.y.mul(relO.z).sub(invQ.z.mul(relO.y)),
          invQ.z.mul(relO.x).sub(invQ.x.mul(relO.z)),
          invQ.x.mul(relO.y).sub(invQ.y.mul(relO.x)),
        ).mul(2.0);
        const locVox = relO
          .add(tO.mul(invQ.w))
          .add(
            vec3(
              invQ.y.mul(tO.z).sub(invQ.z.mul(tO.y)),
              invQ.z.mul(tO.x).sub(invQ.x.mul(tO.z)),
              invQ.x.mul(tO.y).sub(invQ.y.mul(tO.x)),
            ),
          )
          .mul(float(INV_VOXEL_SIZE));

        const lv = floor(locVox);
        If(
          lv.x
            .greaterThanEqual(0.0)
            .and(lv.y.greaterThanEqual(0.0))
            .and(lv.z.greaterThanEqual(0.0))
            .and(lv.x.lessThan(sizeVoxF.x))
            .and(lv.y.lessThan(sizeVoxF.y))
            .and(lv.z.lessThan(sizeVoxF.z)),
          () => {
            const dMat = sampleDynamicSparseVoxel(
              posWord.w.toUint(),
              brickInfo.w.toUint(),
              brickInfo.x.toUint(),
              brickInfo.y.toUint(),
              lv.x.toUint(),
              lv.y.toUint(),
              lv.z.toUint(),
            );
            If(isOpaqueMat(dMat), () => {
              occupied.assign(uint(1));
              Break();
            });
          },
        );
      });
    });
    return occupied;
  };

  const isWorldPointOccupied = (worldPosMeters: Node<'vec3'>) => {
    const occupied = uint(0).toVar();
    const pv = floor(worldPosMeters.mul(float(INV_VOXEL_SIZE)));
    If(isOpaqueMat(sampleVoxel(pv.x.toInt(), pv.y.toInt(), pv.z.toInt())), () => {
      occupied.assign(uint(1));
    }).Else(() => {
      occupied.assign(isDynamicPointOccupied(worldPosMeters));
    });
    return occupied;
  };

  /**
   * Sphere-culled dynamic-body-only segment visibility check (used by `computeProbeMasks`
   * after static integer stepping confirms the probe-to-probe axis edge is clear).
   */
  const traceDynamicVisibilitySegment = (
    originMeters: Node<'vec3'>,
    rayDir: Node<'vec3'>,
    maxDistMeters: Node<'float'>,
  ) => {
    const clear = uint(1).toVar();
    const maxVoxT = maxDistMeters.mul(float(INV_VOXEL_SIZE));
    const dynCount = ctx.uDynamicObbCount.toInt();

    Loop(dynCount, ({ i }) => {
      const baseIdx = int(i).mul(int(DYNAMIC_GI_OBB_VEC4_COUNT)).toUint();
      const sphere = dynamicObbs.element(baseIdx.add(uint(3)));
      const oc = sphere.xyz.sub(originMeters);
      const tClosest = clamp(dot(oc, rayDir), float(0.0), maxDistMeters);
      const diff = oc.sub(rayDir.mul(tClosest));

      If(dot(diff, diff).lessThanEqual(sphere.w.mul(sphere.w)), () => {
        const posWord = dynamicObbs.element(baseIdx);
        const invQ = dynamicObbs.element(baseIdx.add(uint(1)));
        const brickInfo = dynamicObbs.element(baseIdx.add(uint(2)));
        const sizeVoxF = brickInfo.xyz.mul(8.0);
        const indOffset = posWord.w.toUint();
        const poolOffset = brickInfo.w.toUint();
        const dbDimX = brickInfo.x.toUint();
        const dbDimY = brickInfo.y.toUint();

        const relO = originMeters.sub(posWord.xyz);
        const tO = vec3(
          invQ.y.mul(relO.z).sub(invQ.z.mul(relO.y)),
          invQ.z.mul(relO.x).sub(invQ.x.mul(relO.z)),
          invQ.x.mul(relO.y).sub(invQ.y.mul(relO.x)),
        ).mul(2.0);
        const locOVox = relO
          .add(tO.mul(invQ.w))
          .add(
            vec3(
              invQ.y.mul(tO.z).sub(invQ.z.mul(tO.y)),
              invQ.z.mul(tO.x).sub(invQ.x.mul(tO.z)),
              invQ.x.mul(tO.y).sub(invQ.y.mul(tO.x)),
            ),
          )
          .mul(float(INV_VOXEL_SIZE));

        const tD = vec3(
          invQ.y.mul(rayDir.z).sub(invQ.z.mul(rayDir.y)),
          invQ.z.mul(rayDir.x).sub(invQ.x.mul(rayDir.z)),
          invQ.x.mul(rayDir.y).sub(invQ.y.mul(rayDir.x)),
        ).mul(2.0);
        const locD = rayDir
          .add(tD.mul(invQ.w))
          .add(
            vec3(
              invQ.y.mul(tD.z).sub(invQ.z.mul(tD.y)),
              invQ.z.mul(tD.x).sub(invQ.x.mul(tD.z)),
              invQ.x.mul(tD.y).sub(invQ.y.mul(tD.x)),
            ),
          );

        const safeLocDx = select(
          abs(locD.x).lessThan(1e-5),
          select(locD.x.greaterThanEqual(0.0), float(1e-5), float(-1e-5)),
          locD.x,
        );
        const safeLocDy = select(
          abs(locD.y).lessThan(1e-5),
          select(locD.y.greaterThanEqual(0.0), float(1e-5), float(-1e-5)),
          locD.y,
        );
        const safeLocDz = select(
          abs(locD.z).lessThan(1e-5),
          select(locD.z.greaterThanEqual(0.0), float(1e-5), float(-1e-5)),
          locD.z,
        );

        const invLocD = vec3(1.0).div(vec3(safeLocDx, safeLocDy, safeLocDz));
        const t0 = vec3(0.0).sub(locOVox).mul(invLocD);
        const t1 = sizeVoxF.sub(locOVox).mul(invLocD);
        const tSmaller = min(t0, t1);
        const tBigger = max(t0, t1);

        const tEntryVox = max(max(tSmaller.x, tSmaller.y), max(tSmaller.z, float(0.0)));
        const tExitVox = min(min(tBigger.x, tBigger.y), min(tBigger.z, maxVoxT));

        If(tEntryVox.lessThan(tExitVox), () => {
          const dt = tEntryVox.add(1e-3).toVar();
          const startP = clamp(
            floor(locOVox.add(vec3(safeLocDx, safeLocDy, safeLocDz).mul(dt))),
            vec3(0.0),
            sizeVoxF.sub(vec3(1.0)),
          );
          const dvx = startP.x.toInt().toVar();
          const dvy = startP.y.toInt().toVar();
          const dvz = startP.z.toInt().toVar();

          const dStepX = select(safeLocDx.greaterThan(0.0), int(1), int(-1));
          const dStepY = select(safeLocDy.greaterThan(0.0), int(1), int(-1));
          const dStepZ = select(safeLocDz.greaterThan(0.0), int(1), int(-1));

          const dtDeltaX = abs(invLocD.x);
          const dtDeltaY = abs(invLocD.y);
          const dtDeltaZ = abs(invLocD.z);

          const dtMaxX = select(
            safeLocDx.greaterThan(0.0),
            dvx.toFloat().add(1.0).sub(locOVox.x).mul(invLocD.x),
            dvx.toFloat().sub(locOVox.x).mul(invLocD.x),
          ).toVar();
          const dtMaxY = select(
            safeLocDy.greaterThan(0.0),
            dvy.toFloat().add(1.0).sub(locOVox.y).mul(invLocD.y),
            dvy.toFloat().sub(locOVox.y).mul(invLocD.y),
          ).toVar();
          const dtMaxZ = select(
            safeLocDz.greaterThan(0.0),
            dvz.toFloat().add(1.0).sub(locOVox.z).mul(invLocD.z),
            dvz.toFloat().sub(locOVox.z).mul(invLocD.z),
          ).toVar();

          const dMaxX = sizeVoxF.x.toInt();
          const dMaxY = sizeVoxF.y.toInt();
          const dMaxZ = sizeVoxF.z.toInt();

          // A rotated OBB's local voxel grid crosses at most sqrt(3) * cellSize voxels along any world axis segment;
          // fail-closed if the step budget runs out before confirming the segment exits unobstructed.
          const dynEdgeSteps = Math.max(
            48,
            Math.ceil(1.8 * ctx.cacheGrid.cellSizeMeters * INV_VOXEL_SIZE) + 12,
          );
          const reachedEnd = uint(0).toVar();

          Loop(dynEdgeSteps, () => {
            If(dt.greaterThan(tExitVox), () => {
              reachedEnd.assign(uint(1));
              Break();
            });
            If(
              dvx
                .lessThan(int(0))
                .or(dvy.lessThan(int(0)))
                .or(dvz.lessThan(int(0)))
                .or(dvx.greaterThanEqual(dMaxX))
                .or(dvy.greaterThanEqual(dMaxY))
                .or(dvz.greaterThanEqual(dMaxZ)),
              () => {
                reachedEnd.assign(uint(1));
                Break();
              },
            );

            const dux = dvx.toUint();
            const duy = dvy.toUint();
            const duz = dvz.toUint();
            const dbx = dux.shiftRight(uint(3));
            const dby = duy.shiftRight(uint(3));
            const dbz = duz.shiftRight(uint(3));
            const dbIdx = dbx.add(dbDimX.mul(dby.add(dbDimY.mul(dbz))));
            const dEntry = dynamicVoxels.element(indOffset.add(dbIdx)).toUint();

            If(dEntry.equal(uint(0)), () => {
              const dbMinX = dbx.mul(uint(8)).toFloat();
              const dbMinY = dby.mul(uint(8)).toFloat();
              const dbMinZ = dbz.mul(uint(8)).toFloat();
              const exX = select(
                safeLocDx.greaterThan(0.0),
                dbMinX.add(8.0).sub(locOVox.x).mul(invLocD.x),
                dbMinX.sub(locOVox.x).mul(invLocD.x),
              );
              const exY = select(
                safeLocDy.greaterThan(0.0),
                dbMinY.add(8.0).sub(locOVox.y).mul(invLocD.y),
                dbMinY.sub(locOVox.y).mul(invLocD.y),
              );
              const exZ = select(
                safeLocDz.greaterThan(0.0),
                dbMinZ.add(8.0).sub(locOVox.z).mul(invLocD.z),
                dbMinZ.sub(locOVox.z).mul(invLocD.z),
              );
              If(exX.lessThanEqual(exY).and(exX.lessThanEqual(exZ)), () => {
                dt.assign(exX);
                dvx.assign(
                  select(
                    safeLocDx.greaterThan(0.0),
                    dbx.mul(uint(8)).add(uint(8)).toInt(),
                    dbx.mul(uint(8)).toInt().sub(int(1)),
                  ),
                );
                dvy.assign(floor(locOVox.y.add(safeLocDy.mul(dt.add(1e-4)))).toInt());
                dvz.assign(floor(locOVox.z.add(safeLocDz.mul(dt.add(1e-4)))).toInt());
              })
                .ElseIf(exY.lessThanEqual(exZ), () => {
                  dt.assign(exY);
                  dvy.assign(
                    select(
                      safeLocDy.greaterThan(0.0),
                      dby.mul(uint(8)).add(uint(8)).toInt(),
                      dby.mul(uint(8)).toInt().sub(int(1)),
                    ),
                  );
                  dvx.assign(floor(locOVox.x.add(safeLocDx.mul(dt.add(1e-4)))).toInt());
                  dvz.assign(floor(locOVox.z.add(safeLocDz.mul(dt.add(1e-4)))).toInt());
                })
                .Else(() => {
                  dt.assign(exZ);
                  dvz.assign(
                    select(
                      safeLocDz.greaterThan(0.0),
                      dbz.mul(uint(8)).add(uint(8)).toInt(),
                      dbz.mul(uint(8)).toInt().sub(int(1)),
                    ),
                  );
                  dvx.assign(floor(locOVox.x.add(safeLocDx.mul(dt.add(1e-4)))).toInt());
                  dvy.assign(floor(locOVox.y.add(safeLocDy.mul(dt.add(1e-4)))).toInt());
                });

              dtMaxX.assign(
                select(
                  safeLocDx.greaterThan(0.0),
                  dvx.toFloat().add(1.0).sub(locOVox.x).mul(invLocD.x),
                  dvx.toFloat().sub(locOVox.x).mul(invLocD.x),
                ),
              );
              dtMaxY.assign(
                select(
                  safeLocDy.greaterThan(0.0),
                  dvy.toFloat().add(1.0).sub(locOVox.y).mul(invLocD.y),
                  dvy.toFloat().sub(locOVox.y).mul(invLocD.y),
                ),
              );
              dtMaxZ.assign(
                select(
                  safeLocDz.greaterThan(0.0),
                  dvz.toFloat().add(1.0).sub(locOVox.z).mul(invLocD.z),
                  dvz.toFloat().sub(locOVox.z).mul(invLocD.z),
                ),
              );
            }).Else(() => {
              const dKind = dEntry.shiftRight(uint(30));
              const dMat = uint(0).toVar();
              If(dKind.equal(uint(1)), () => {
                dMat.assign(dEntry.bitAnd(uint(0xffff)));
              }).Else(() => {
                const dSlot = dEntry.bitAnd(uint(0x3fffffff));
                const dlx = dux.bitAnd(uint(7));
                const dly = duy.bitAnd(uint(7)).shiftLeft(uint(3));
                const dlz = duz.bitAnd(uint(7)).shiftLeft(uint(6));
                const dLocalIdx = dlx.bitOr(dly).bitOr(dlz);
                const dWordIdx = poolOffset
                  .add(dSlot.mul(uint(256)))
                  .add(dLocalIdx.shiftRight(uint(1)));
                const dWord = dynamicVoxels.element(dWordIdx).toUint();
                const dShift = dLocalIdx.bitAnd(uint(1)).mul(uint(16));
                dMat.assign(dWord.shiftRight(dShift).bitAnd(uint(0xffff)));
              });
              If(dMat.notEqual(uint(0)), () => {
                If(isSeeThroughMat(dMat).not(), () => {
                  clear.assign(uint(0));
                  Break();
                });
              });

              If(dtMaxX.lessThan(dtMaxY).and(dtMaxX.lessThan(dtMaxZ)), () => {
                dt.assign(dtMaxX);
                dtMaxX.addAssign(dtDeltaX);
                dvx.addAssign(dStepX);
              })
                .ElseIf(dtMaxY.lessThan(dtMaxZ), () => {
                  dt.assign(dtMaxY);
                  dtMaxY.addAssign(dtDeltaY);
                  dvy.addAssign(dStepY);
                })
                .Else(() => {
                  dt.assign(dtMaxZ);
                  dtMaxZ.addAssign(dtDeltaZ);
                  dvz.addAssign(dStepZ);
                });
            });
          });
          If(reachedEnd.equal(uint(0)), () => {
            clear.assign(uint(0));
          });
        });
      });
      If(clear.equal(uint(0)), () => {
        Break();
      });
    });

    return clear;
  };

  return {
    absorptionOf,
    isSeeThroughMat,
    isOpaqueMat,
    sampleDynamicSparseVoxel,
    sampleVoxel,
    isDynamicPointOccupied,
    isWorldPointOccupied,
    traceDynamicVisibilitySegment,
  };
}

export type VoxelSamplingHelpers = ReturnType<typeof createVoxelSamplingHelpers>;
