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
  const macroMask = ctx.gpuBuffers.macroMaskNode;
  const brickPool = ctx.gpuBuffers.brickPoolNode;
  const dynamicObbs = ctx.gpuBuffers.dynamicObbsNode;
  const dynamicVoxels = ctx.gpuBuffers.dynamicVoxelsNode;

  /** Absorption per voxel of path of a see-through material. */
  const absorptionOf = (mat: Node<'uint'>) => ctx.materialProp(mat, 2).xyz;

  // Build a zero-uniform compile-time bit-test for see-through materials
  const nonZeroMaskWords: Array<{ wordIdx: number; mask: number }> = [];
  ctx.gpuBuffers.transmissiveMaskWords.forEach((word, wordIdx) => {
    if (word !== 0) nonZeroMaskWords.push({ wordIdx, mask: word >>> 0 });
  });

  const isSeeThroughMat = (mat: Node<'uint'>): Node<'bool'> => {
    if (nonZeroMaskWords.length === 0) {
      return uint(0).equal(uint(1));
    }
    if (nonZeroMaskWords.length === 1 && nonZeroMaskWords[0].wordIdx === 0) {
      const m0 = uint(nonZeroMaskWords[0].mask);
      return mat.lessThan(uint(32)).and(m0.shiftRight(mat).bitAnd(uint(1)).equal(uint(1)));
    }
    let expr: Node<'bool'> | null = null;
    for (const { wordIdx, mask } of nonZeroMaskWords) {
      const clause = mat
        .shiftRight(uint(5))
        .equal(uint(wordIdx))
        .and(
          uint(mask)
            .shiftRight(mat.bitAnd(uint(31)))
            .bitAnd(uint(1))
            .equal(uint(1)),
        );
      expr = expr ? expr.or(clause) : clause;
    }
    return expr!;
  };

  /** True for a voxel that stops light: anything but air and see-through materials. */
  const isOpaqueMat = (mat: Node<'uint'>) => mat.notEqual(uint(0)).and(isSeeThroughMat(mat).not());

  /** Checks whether a ray `[originMeters + rayDir * t]` for `t in [0, maxDist]` hits `[uDynUnionMin, uDynUnionMax]`. */
  const rayHitsDynamicUnion = (
    originMeters: Node<'vec3'>,
    invRayDir: Node<'vec3'>,
    maxDistMeters: Node<'float'>,
  ) => {
    const t0 = ctx.uDynUnionMin.sub(originMeters).mul(invRayDir);
    const t1 = ctx.uDynUnionMax.sub(originMeters).mul(invRayDir);
    const tLo = min(t0, t1);
    const tHi = max(t0, t1);
    const tEnter = max(max(tLo.x, tLo.y), max(tLo.z, float(0.0)));
    const tLeave = min(min(tHi.x, tHi.y), min(tHi.z, maxDistMeters));
    return tEnter.lessThanEqual(tLeave);
  };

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

        // Check macroMask bit first before touching indirection
        const mx = bx.shiftRight(uint(2));
        const my = by.shiftRight(uint(2));
        const mz = bz.shiftRight(uint(2));
        const mDimX = ctx.uMacroDims.x.toUint();
        const mDimY = ctx.uMacroDims.y.toUint();
        const mBits = macroMask.element(mx.add(mDimX.mul(my.add(mDimY.mul(mz)))));
        const bitIdx = bx
          .bitAnd(uint(3))
          .bitOr(by.bitAnd(uint(3)).shiftLeft(uint(2)))
          .bitOr(bz.bitAnd(uint(3)).shiftLeft(uint(4)));
        const mWord = select(bitIdx.lessThan(uint(32)), mBits.x, mBits.y);

        If(
          mWord
            .shiftRight(bitIdx.bitAnd(uint(31)))
            .bitAnd(uint(1))
            .notEqual(uint(0)),
          () => {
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
      },
    );
    return res;
  };

  const isDynamicPointOccupied = (worldPosMeters: Node<'vec3'>) => {
    const occupied = uint(0).toVar();
    const dynCount = ctx.uDynamicObbCount.toInt();
    const inUnion = worldPosMeters.x
      .greaterThanEqual(ctx.uDynUnionMin.x)
      .and(worldPosMeters.y.greaterThanEqual(ctx.uDynUnionMin.y))
      .and(worldPosMeters.z.greaterThanEqual(ctx.uDynUnionMin.z))
      .and(worldPosMeters.x.lessThanEqual(ctx.uDynUnionMax.x))
      .and(worldPosMeters.y.lessThanEqual(ctx.uDynUnionMax.y))
      .and(worldPosMeters.z.lessThanEqual(ctx.uDynUnionMax.z));

    If(dynCount.greaterThan(int(0)).and(inUnion), () => {
      Loop(dynCount, ({ i }) => {
        const baseIdx = int(i).mul(int(DYNAMIC_GI_OBB_VEC4_COUNT)).toUint();
        const sphere = dynamicObbs.element(baseIdx.add(uint(3)));
        const dSphere = worldPosMeters.sub(sphere.xyz);
        If(dot(dSphere, dSphere).lessThanEqual(sphere.w.mul(sphere.w)), () => {
          const posWord = dynamicObbs.element(baseIdx);
          const invQ = dynamicObbs.element(baseIdx.add(uint(1)));
          const brickInfo = dynamicObbs.element(baseIdx.add(uint(2)));
          const minVox = dynamicObbs.element(baseIdx.add(uint(4))).xyz;
          const maxVox = dynamicObbs.element(baseIdx.add(uint(5))).xyz;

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
              .greaterThanEqual(minVox.x)
              .and(lv.y.greaterThanEqual(minVox.y))
              .and(lv.z.greaterThanEqual(minVox.z))
              .and(lv.x.lessThan(maxVox.x))
              .and(lv.y.lessThan(maxVox.y))
              .and(lv.z.lessThan(maxVox.z)),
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

    const safeWorldDx = select(
      abs(rayDir.x).lessThan(1e-5),
      select(rayDir.x.greaterThanEqual(0.0), float(1e-5), float(-1e-5)),
      rayDir.x,
    );
    const safeWorldDy = select(
      abs(rayDir.y).lessThan(1e-5),
      select(rayDir.y.greaterThanEqual(0.0), float(1e-5), float(-1e-5)),
      rayDir.y,
    );
    const safeWorldDz = select(
      abs(rayDir.z).lessThan(1e-5),
      select(rayDir.z.greaterThanEqual(0.0), float(1e-5), float(-1e-5)),
      rayDir.z,
    );
    const invWorldDir = vec3(1.0).div(vec3(safeWorldDx, safeWorldDy, safeWorldDz));

    If(
      dynCount
        .greaterThan(int(0))
        .and(rayHitsDynamicUnion(originMeters, invWorldDir, maxDistMeters)),
      () => {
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
            const minVoxF = dynamicObbs.element(baseIdx.add(uint(4))).xyz;
            const maxVoxF = dynamicObbs.element(baseIdx.add(uint(5))).xyz;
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
            const t0 = minVoxF.sub(locOVox).mul(invLocD);
            const t1 = maxVoxF.sub(locOVox).mul(invLocD);
            const tSmaller = min(t0, t1);
            const tBigger = max(t0, t1);

            const tEntryVox = max(max(tSmaller.x, tSmaller.y), max(tSmaller.z, float(0.0)));
            const tExitVox = min(min(tBigger.x, tBigger.y), min(tBigger.z, maxVoxT));

            If(tEntryVox.lessThan(tExitVox), () => {
              const dt = tEntryVox.add(1e-3).toVar();
              const startP = clamp(
                floor(locOVox.add(vec3(safeLocDx, safeLocDy, safeLocDz).mul(dt))),
                minVoxF,
                maxVoxF.sub(vec3(1.0)),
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

              const dMinX = minVoxF.x.toInt();
              const dMinY = minVoxF.y.toInt();
              const dMinZ = minVoxF.z.toInt();
              const dMaxX = maxVoxF.x.toInt();
              const dMaxY = maxVoxF.y.toInt();
              const dMaxZ = maxVoxF.z.toInt();

              const dynEdgeSteps = Math.max(
                48,
                Math.ceil(1.8 * ctx.cacheGrid.cellSizeMeters * INV_VOXEL_SIZE) + 12,
              );
              const reachedEnd = uint(0).toVar();
              const dCachedBIdx = uint(0xffffffff).toVar();
              const dCachedEntry = uint(0).toVar();

              Loop(dynEdgeSteps, () => {
                If(dt.greaterThan(tExitVox), () => {
                  reachedEnd.assign(uint(1));
                  Break();
                });
                If(
                  dvx
                    .lessThan(dMinX)
                    .or(dvy.lessThan(dMinY))
                    .or(dvz.lessThan(dMinZ))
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
                If(dbIdx.notEqual(dCachedBIdx), () => {
                  dCachedBIdx.assign(dbIdx);
                  dCachedEntry.assign(dynamicVoxels.element(indOffset.add(dbIdx)).toUint());
                });
                const dEntry = dCachedEntry;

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
      },
    );

    return clear;
  };

  return {
    absorptionOf,
    isSeeThroughMat,
    isOpaqueMat,
    rayHitsDynamicUnion,
    sampleDynamicSparseVoxel,
    sampleVoxel,
    isDynamicPointOccupied,
    isWorldPointOccupied,
    traceDynamicVisibilitySegment,
  };
}

export type VoxelSamplingHelpers = ReturnType<typeof createVoxelSamplingHelpers>;
