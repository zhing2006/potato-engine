import { INV_VOXEL_SIZE } from '@potato-engine/core';
import {
  abs,
  Break,
  clamp,
  dot,
  exp,
  float,
  floor,
  fract,
  If,
  int,
  Loop,
  max,
  min,
  select,
  sqrt,
  uint,
  vec3,
} from 'three/tsl';
import type { Node, StorageBufferNode } from 'three/webgpu';
import { DYNAMIC_GI_OBB_VEC4_COUNT } from './gpu-voxel-buffer.ts';
import type { LumenPassContext, ProbeCacheSampleConfig } from './lumen-types.ts';
import type { VoxelSamplingHelpers } from './lumen-voxel-sampling.ts';

/**
 * How far from a ray's origin, in voxels, a run of glass may begin and still count as the glass the ray starts
 * at (see `traceVisibilityRay`). The composite starts its ray 2cm in front of the pane's face.
 */
const NEAR_RUN_START_VOXELS = 1.5;

export function createVisibilityTraceHelpers(
  ctx: LumenPassContext,
  sampling: VoxelSamplingHelpers,
  cacheReadNode: StorageBufferNode<'vec4'>,
) {
  const indirection = ctx.gpuBuffers.indirectionNode;
  const macroMask = ctx.gpuBuffers.macroMaskNode;
  const brickPool = ctx.gpuBuffers.brickPoolNode;
  const dynamicObbs = ctx.gpuBuffers.dynamicObbsNode;
  const dynamicVoxels = ctx.gpuBuffers.dynamicVoxelsNode;
  const { absorptionOf, isSeeThroughMat, rayHitsDynamicUnion } = sampling;

  /**
   * Lightweight visibility ray for sun shadows, local light shadows, and probe anchor checks.
   * Checks L1-resident `macroMask` first so air steps skip `indirection` loads completely,
   * jumps uniform glass bricks in 1 step, and culls dynamic bodies via `rayHitsDynamicUnion` + tight OBBs.
   *
   * With `nearRun`, `nearTransmittance` is what the glass the ray starts at lets through on its own: the
   * unbroken run of see-through voxels that begins within `NEAR_RUN_START_VOXELS` of the origin, in the static
   * world or in a dynamic body. Glass the ray crosses further on is left out of it.
   */
  const traceVisibilityRay = (
    originMeters: Node<'vec3'>,
    rayDir: Node<'vec3'>,
    maxDistMeters: Node<'float'>,
    maxSteps: number,
    tintOnly = false,
    nearRun = false,
  ) => {
    const clear = uint(0).toVar();
    const opticalDepth = vec3(0.0).toVar();
    // Of the run of glass the ray starts at: 0 before reaching it, 1 inside it, 2 past it
    const nearState = uint(0).toVar();
    const nearDepth = vec3(0.0).toVar();

    const ox = originMeters.x.mul(float(INV_VOXEL_SIZE));
    const oy = originMeters.y.mul(float(INV_VOXEL_SIZE));
    const oz = originMeters.z.mul(float(INV_VOXEL_SIZE));
    const maxVoxT = maxDistMeters.mul(float(INV_VOXEL_SIZE));

    const safeDx = select(
      abs(rayDir.x).lessThan(float(1e-5)),
      select(rayDir.x.greaterThanEqual(0.0), float(1e-5), float(-1e-5)),
      rayDir.x,
    );
    const safeDy = select(
      abs(rayDir.y).lessThan(float(1e-5)),
      select(rayDir.y.greaterThanEqual(0.0), float(1e-5), float(-1e-5)),
      rayDir.y,
    );
    const safeDz = select(
      abs(rayDir.z).lessThan(float(1e-5)),
      select(rayDir.z.greaterThanEqual(0.0), float(1e-5), float(-1e-5)),
      rayDir.z,
    );

    const invDx = float(1.0).div(safeDx);
    const invDy = float(1.0).div(safeDy);
    const invDz = float(1.0).div(safeDz);

    const tDeltaX = abs(invDx);
    const tDeltaY = abs(invDy);
    const tDeltaZ = abs(invDz);

    const stepX = select(safeDx.greaterThan(0.0), int(1), int(-1));
    const stepY = select(safeDy.greaterThan(0.0), int(1), int(-1));
    const stepZ = select(safeDz.greaterThan(0.0), int(1), int(-1));

    const t = float(0.05).toVar();
    const vx = floor(ox.add(safeDx.mul(t)))
      .toInt()
      .toVar();
    const vy = floor(oy.add(safeDy.mul(t)))
      .toInt()
      .toVar();
    const vz = floor(oz.add(safeDz.mul(t)))
      .toInt()
      .toVar();

    const tMaxX = select(
      safeDx.greaterThan(0.0),
      vx.toFloat().add(1.0).sub(ox).mul(invDx),
      vx.toFloat().sub(ox).mul(invDx),
    ).toVar();
    const tMaxY = select(
      safeDy.greaterThan(0.0),
      vy.toFloat().add(1.0).sub(oy).mul(invDy),
      vy.toFloat().sub(oy).mul(invDy),
    ).toVar();
    const tMaxZ = select(
      safeDz.greaterThan(0.0),
      vz.toFloat().add(1.0).sub(oz).mul(invDz),
      vz.toFloat().sub(oz).mul(invDz),
    ).toVar();

    const maxVx = ctx.uWorldVoxDims.x.toInt();
    const maxVy = ctx.uWorldVoxDims.y.toInt();
    const maxVz = ctx.uWorldVoxDims.z.toInt();
    const bDimX = ctx.uBrickDims.x.toUint();
    const bDimY = ctx.uBrickDims.y.toUint();
    const mDimX = ctx.uMacroDims.x.toUint();
    const mDimY = ctx.uMacroDims.y.toUint();

    const jumpCell = (
      cMinXu: Node<'uint'>,
      cMinYu: Node<'uint'>,
      cMinZu: Node<'uint'>,
      cSizeU: Node<'uint'>,
    ) => {
      const cSizeF = cSizeU.toFloat();
      const cMinX = cMinXu.toFloat();
      const cMinY = cMinYu.toFloat();
      const cMinZ = cMinZu.toFloat();
      const cMaxX = min(cMinX.add(cSizeF), ctx.uWorldVoxDims.x);
      const cMaxY = min(cMinY.add(cSizeF), ctx.uWorldVoxDims.y);
      const cMaxZ = min(cMinZ.add(cSizeF), ctx.uWorldVoxDims.z);
      const exX = select(
        safeDx.greaterThan(0.0),
        cMaxX.sub(ox).mul(invDx),
        cMinX.sub(ox).mul(invDx),
      );
      const exY = select(
        safeDy.greaterThan(0.0),
        cMaxY.sub(oy).mul(invDy),
        cMinY.sub(oy).mul(invDy),
      );
      const exZ = select(
        safeDz.greaterThan(0.0),
        cMaxZ.sub(oz).mul(invDz),
        cMinZ.sub(oz).mul(invDz),
      );

      If(exX.lessThanEqual(exY).and(exX.lessThanEqual(exZ)), () => {
        t.assign(exX);
        vx.assign(
          select(safeDx.greaterThan(0.0), cMinXu.add(cSizeU).toInt(), cMinXu.toInt().sub(int(1))),
        );
        vy.assign(floor(oy.add(safeDy.mul(t.add(1e-4)))).toInt());
        vz.assign(floor(oz.add(safeDz.mul(t.add(1e-4)))).toInt());
      })
        .ElseIf(exY.lessThanEqual(exZ), () => {
          t.assign(exY);
          vy.assign(
            select(safeDy.greaterThan(0.0), cMinYu.add(cSizeU).toInt(), cMinYu.toInt().sub(int(1))),
          );
          vx.assign(floor(ox.add(safeDx.mul(t.add(1e-4)))).toInt());
          vz.assign(floor(oz.add(safeDz.mul(t.add(1e-4)))).toInt());
        })
        .Else(() => {
          t.assign(exZ);
          vz.assign(
            select(safeDz.greaterThan(0.0), cMinZu.add(cSizeU).toInt(), cMinZu.toInt().sub(int(1))),
          );
          vx.assign(floor(ox.add(safeDx.mul(t.add(1e-4)))).toInt());
          vy.assign(floor(oy.add(safeDy.mul(t.add(1e-4)))).toInt());
        });

      tMaxX.assign(
        select(
          safeDx.greaterThan(0.0),
          vx.toFloat().add(1.0).sub(ox).mul(invDx),
          vx.toFloat().sub(ox).mul(invDx),
        ),
      );
      tMaxY.assign(
        select(
          safeDy.greaterThan(0.0),
          vy.toFloat().add(1.0).sub(oy).mul(invDy),
          vy.toFloat().sub(oy).mul(invDy),
        ),
      );
      tMaxZ.assign(
        select(
          safeDz.greaterThan(0.0),
          vz.toFloat().add(1.0).sub(oz).mul(invDz),
          vz.toFloat().sub(oz).mul(invDz),
        ),
      );
    };

    Loop(maxSteps, () => {
      If(t.greaterThan(maxVoxT), () => {
        clear.assign(uint(1));
        Break();
      });

      If(
        vx
          .lessThan(int(0))
          .or(vy.lessThan(int(0)))
          .or(vz.lessThan(int(0)))
          .or(vx.greaterThanEqual(maxVx))
          .or(vy.greaterThanEqual(maxVy))
          .or(vz.greaterThanEqual(maxVz)),
        () => {
          clear.assign(uint(1));
          Break();
        },
      );

      const ux = vx.toUint();
      const uy = vy.toUint();
      const uz = vz.toUint();
      const bx = ux.shiftRight(uint(3));
      const by = uy.shiftRight(uint(3));
      const bz = uz.shiftRight(uint(3));

      // Check L1-resident 4x4x4-brick `macroMask` first so empty space skips `indirection` entirely
      const mx = bx.shiftRight(uint(2));
      const my = by.shiftRight(uint(2));
      const mz = bz.shiftRight(uint(2));
      const mBits = macroMask.element(mx.add(mDimX.mul(my.add(mDimY.mul(mz)))));
      const bitIdx = bx
        .bitAnd(uint(3))
        .bitOr(by.bitAnd(uint(3)).shiftLeft(uint(2)))
        .bitOr(bz.bitAnd(uint(3)).shiftLeft(uint(4)));
      const mWord = select(bitIdx.lessThan(uint(32)), mBits.x, mBits.y);
      const brickOccupied = mWord
        .bitAnd(uint(1).shiftLeft(bitIdx.bitAnd(uint(31))))
        .notEqual(uint(0));

      If(brickOccupied.not(), () => {
        if (nearRun) {
          If(nearState.equal(uint(1)), () => {
            nearState.assign(uint(2));
          });
        }
        const isMacroEmpty = mBits.x.bitOr(mBits.y).equal(uint(0));
        const cMinXu = select(isMacroEmpty, mx.shiftLeft(uint(5)), bx.shiftLeft(uint(3)));
        const cMinYu = select(isMacroEmpty, my.shiftLeft(uint(5)), by.shiftLeft(uint(3)));
        const cMinZu = select(isMacroEmpty, mz.shiftLeft(uint(5)), bz.shiftLeft(uint(3)));
        const cSizeU = select(isMacroEmpty, uint(32), uint(8));
        jumpCell(cMinXu, cMinYu, cMinZu, cSizeU);
      }).Else(() => {
        const bIdx = bx.add(bDimX.mul(by.add(bDimY.mul(bz))));
        const entry = indirection.element(bIdx).toUint();
        const kind = entry.shiftRight(uint(30));
        const mat = uint(0).toVar();

        If(kind.equal(uint(1)), () => {
          mat.assign(entry.bitAnd(uint(0xffff)));
        }).Else(() => {
          const slot = entry.bitAnd(uint(0x3fffffff));
          const localIdx = ux
            .bitAnd(uint(7))
            .bitOr(uy.bitAnd(uint(7)).shiftLeft(uint(3)))
            .bitOr(uz.bitAnd(uint(7)).shiftLeft(uint(6)));
          const word = brickPool
            .element(slot.shiftLeft(uint(8)).add(localIdx.shiftRight(uint(1))))
            .toUint();
          mat.assign(word.shiftRight(localIdx.bitAnd(uint(1)).mul(uint(16))).bitAnd(uint(0xffff)));
        });

        const hitOpaque = uint(0).toVar();
        If(mat.notEqual(uint(0)), () => {
          If(isSeeThroughMat(mat).not(), () => {
            hitOpaque.assign(uint(1));
          }).Else(() => {
            const chord = max(min(min(tMaxX, tMaxY), min(tMaxZ, maxVoxT)).sub(t), float(0.0));
            const absorbed = absorptionOf(mat).mul(chord).toVar();
            opticalDepth.addAssign(absorbed);
            if (nearRun) {
              If(nearState.equal(uint(0)), () => {
                nearState.assign(select(t.lessThanEqual(NEAR_RUN_START_VOXELS), uint(1), uint(2)));
              });
              If(nearState.equal(uint(1)), () => {
                nearDepth.addAssign(absorbed);
              });
            }
          });
        });
        if (nearRun) {
          If(mat.equal(uint(0)).and(nearState.equal(uint(1))), () => {
            nearState.assign(uint(2));
          });
        }

        If(hitOpaque.equal(uint(1)), () => {
          Break();
        });

        If(tMaxX.lessThan(tMaxY).and(tMaxX.lessThan(tMaxZ)), () => {
          t.assign(tMaxX);
          tMaxX.addAssign(tDeltaX);
          vx.addAssign(stepX);
        })
          .ElseIf(tMaxY.lessThan(tMaxZ), () => {
            t.assign(tMaxY);
            tMaxY.addAssign(tDeltaY);
            vy.addAssign(stepY);
          })
          .Else(() => {
            t.assign(tMaxZ);
            tMaxZ.addAssign(tDeltaZ);
            vz.addAssign(stepZ);
          });
      });
    });

    // 2. Dynamic bodies: cull against global union AABB first before iterating `dynCount`
    const dynCount = ctx.uDynamicObbCount.toInt();
    const invWorldDir = vec3(invDx, invDy, invDz);
    const shouldCheckDyn = tintOnly
      ? dynCount.greaterThan(int(0))
      : clear.equal(uint(1)).and(dynCount.greaterThan(int(0)));

    If(shouldCheckDyn.and(rayHitsDynamicUnion(originMeters, invWorldDir, maxDistMeters)), () => {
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

          const tEntryVox = max(max(tSmaller.x, tSmaller.y), max(tSmaller.z, float(0.05)));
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

            const dynStepCap = Math.max(maxSteps, 384);
            const dynSteps = min(
              float(dynStepCap),
              floor(tExitVox.sub(tEntryVox).mul(1.8)).add(12.0),
            ).toInt();
            const reachedEnd = uint(0).toVar();
            // As `nearState`, for this body's own glass
            const bodyNearState = uint(0).toVar();

            Loop(dynSteps, () => {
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
              const dEntry = dynamicVoxels.element(indOffset.add(dbIdx)).toUint();

              const stepBrick8 = () => {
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
              };

              if (nearRun) {
                If(dEntry.equal(uint(0)).and(bodyNearState.equal(uint(1))), () => {
                  bodyNearState.assign(uint(2));
                });
              }
              If(dEntry.equal(uint(0)), stepBrick8).Else(() => {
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
                  const dChord = max(
                    min(min(dtMaxX, dtMaxY), min(dtMaxZ, tExitVox)).sub(dt),
                    float(0.0),
                  );
                  const dAbsorbed = absorptionOf(dMat).mul(dChord).toVar();
                  opticalDepth.addAssign(dAbsorbed);
                  if (nearRun) {
                    If(bodyNearState.equal(uint(0)), () => {
                      bodyNearState.assign(
                        select(dt.lessThanEqual(NEAR_RUN_START_VOXELS), uint(1), uint(2)),
                      );
                    });
                    If(bodyNearState.equal(uint(1)), () => {
                      nearDepth.addAssign(dAbsorbed);
                    });
                  }
                });
                if (nearRun) {
                  If(dMat.equal(uint(0)).and(bodyNearState.equal(uint(1))), () => {
                    bodyNearState.assign(uint(2));
                  });
                }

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
        if (!tintOnly) {
          If(clear.equal(uint(0)), () => {
            Break();
          });
        }
      });
    });

    return {
      clear,
      transmittance: exp(opticalDepth.negate()),
      nearTransmittance: exp(nearDepth.negate()),
    };
  };

  /**
   * Low-register single-anchor world probe cache sampler:
   * 1. Iterates `k = uint(i) ^ nearestCorner` inside ONE loop (single `traceVisibilityRay` call site) and
   *    `Break()`s immediately on `i == 0` (`nearestCorner`, strictly maximal trilinear weight) when visible.
   * 2. Propagates 8-corner connectivity via branchless 3-axis SWAR bit-shifts (`openX`, `openY`, `openZ`)
   *    without keeping `8 x vec4` probe entries live across registers.
   */
  const sampleProbeCache = (
    surfacePosMeters: Node<'vec3'>,
    surfaceNormal: Node<'vec3'>,
    config: ProbeCacheSampleConfig,
  ) => {
    const samplePos = surfacePosMeters.add(surfaceNormal.mul(config.sampleOffsetMeters));
    const rayOrigin = surfacePosMeters.add(surfaceNormal.mul(config.rayOriginOffsetMeters));
    const nx = ctx.uCacheDims.x.toUint();
    const ny = ctx.uCacheDims.y.toUint();
    const normLen2 = dot(surfaceNormal, surfaceNormal);

    const rel = samplePos.sub(ctx.uCacheOrigin).div(ctx.uCacheCellMeters).sub(vec3(0.5));
    const g = clamp(rel, vec3(0.0), ctx.uCacheDims.sub(vec3(1.001)));
    const base = floor(g).toVar();
    const baseNext = clamp(base.add(vec3(1.0)), vec3(0.0), ctx.uCacheDims.sub(vec3(1.0))).toVar();
    const f = fract(g).toVar();

    const cornerCoord = (k: Node<'uint'>) =>
      vec3(
        select(k.bitAnd(uint(1)).notEqual(uint(0)), baseNext.x, base.x),
        select(k.bitAnd(uint(2)).notEqual(uint(0)), baseNext.y, base.y),
        select(k.bitAnd(uint(4)).notEqual(uint(0)), baseNext.z, base.z),
      );
    const cornerTriWeight = (k: Node<'uint'>) =>
      select(k.bitAnd(uint(1)).notEqual(uint(0)), f.x, float(1.0).sub(f.x))
        .mul(select(k.bitAnd(uint(2)).notEqual(uint(0)), f.y, float(1.0).sub(f.y)))
        .mul(select(k.bitAnd(uint(4)).notEqual(uint(0)), f.z, float(1.0).sub(f.z)));
    const probeIndex = (coord: Node<'vec3'>) =>
      coord.x.toUint().add(nx.mul(coord.y.toUint().add(ny.mul(coord.z.toUint()))));
    const probeCenter = (coord: Node<'vec3'>) =>
      ctx.uCacheOrigin.add(coord.add(vec3(0.5)).mul(ctx.uCacheCellMeters));

    const nearestCorner = select(f.x.greaterThan(0.5), uint(1), uint(0))
      .bitOr(select(f.y.greaterThan(0.5), uint(2), uint(0)))
      .bitOr(select(f.z.greaterThan(0.5), uint(4), uint(0)))
      .toVar();

    const anchorTriW = float(-1.0).toVar();
    const anchorCorner = uint(0).toVar();
    const anchorRaySteps = Math.ceil(3 * ctx.cacheGrid.cellSizeMeters * INV_VOXEL_SIZE) + 8;

    Loop(8, ({ i }) => {
      const k = uint(i).bitXor(nearestCorner);
      const triW = cornerTriWeight(k);
      If(triW.greaterThan(anchorTriW), () => {
        const coord = cornerCoord(k);
        const wFlag = cacheReadNode.element(probeIndex(coord)).w;
        If(wFlag.greaterThan(0.5).and(wFlag.lessThan(64.5)), () => {
          const toProbe = probeCenter(coord).sub(rayOrigin);
          const dist = sqrt(dot(toProbe, toProbe));
          const clear = uint(1).toVar();
          If(dist.greaterThanEqual(0.04), () => {
            clear.assign(
              traceVisibilityRay(rayOrigin, toProbe.div(dist), dist.sub(0.03), anchorRaySteps)
                .clear,
            );
          });
          If(clear.equal(uint(1)), () => {
            anchorTriW.assign(triW);
            anchorCorner.assign(k);
          });
        });
      });
      // Iteration 0 tested `nearestCorner` (strictly highest trilinear weight); if it succeeded, no corner can beat it.
      If(uint(i).equal(uint(0)).and(anchorTriW.greaterThanEqual(0.0)), () => {
        Break();
      });
    });

    const outIrr = vec3(0.0).toVar();
    If(anchorTriW.greaterThanEqual(0.0), () => {
      const maskPlusX = uint(0).toVar();
      const maskMinusX = uint(0).toVar();
      const maskPlusY = uint(0).toVar();
      const maskMinusY = uint(0).toVar();
      const maskPlusZ = uint(0).toVar();
      const maskMinusZ = uint(0).toVar();
      const historyMask = uint(0).toVar();

      Loop(8, ({ i }) => {
        const k = uint(i);
        const coord = cornerCoord(k);
        const wFlag = cacheReadNode.element(probeIndex(coord)).w;
        const pm = select(
          wFlag.greaterThan(0.5),
          max(float(0.0), floor(wFlag.sub(0.5)))
            .toUint()
            .bitAnd(uint(63)),
          uint(0),
        );
        const bit = uint(1).shiftLeft(k);
        maskPlusX.bitOrAssign(select(pm.bitAnd(uint(1)).notEqual(uint(0)), bit, uint(0)));
        maskMinusX.bitOrAssign(select(pm.bitAnd(uint(2)).notEqual(uint(0)), bit, uint(0)));
        maskPlusY.bitOrAssign(select(pm.bitAnd(uint(4)).notEqual(uint(0)), bit, uint(0)));
        maskMinusY.bitOrAssign(select(pm.bitAnd(uint(8)).notEqual(uint(0)), bit, uint(0)));
        maskPlusZ.bitOrAssign(select(pm.bitAnd(uint(16)).notEqual(uint(0)), bit, uint(0)));
        maskMinusZ.bitOrAssign(select(pm.bitAnd(uint(32)).notEqual(uint(0)), bit, uint(0)));
        historyMask.bitOrAssign(
          select(wFlag.greaterThan(0.5).and(wFlag.lessThan(64.5)), bit, uint(0)),
        );
      });

      const openX = maskPlusX.bitAnd(uint(0x55)).bitAnd(maskMinusX.shiftRight(uint(1)));
      const openY = maskPlusY.bitAnd(uint(0x33)).bitAnd(maskMinusY.shiftRight(uint(2)));
      const openZ = maskPlusZ.bitAnd(uint(0x0f)).bitAnd(maskMinusZ.shiftRight(uint(4)));

      const reachable = uint(1).shiftLeft(anchorCorner).toVar();
      Loop(7, () => {
        const rx = reachable
          .bitOr(reachable.bitAnd(openX).shiftLeft(uint(1)))
          .bitOr(reachable.shiftRight(uint(1)).bitAnd(openX));
        const ry = rx
          .bitOr(rx.bitAnd(openY).shiftLeft(uint(2)))
          .bitOr(rx.shiftRight(uint(2)).bitAnd(openY));
        const rz = ry
          .bitOr(ry.bitAnd(openZ).shiftLeft(uint(4)))
          .bitOr(ry.shiftRight(uint(4)).bitAnd(openZ));
        If(rz.equal(reachable), () => {
          Break();
        });
        reachable.assign(rz);
      });

      const blendable = reachable.bitAnd(historyMask);
      const accumColor = vec3(0.0).toVar();
      const accumWeight = float(0.0).toVar();

      Loop(8, ({ i }) => {
        const k = uint(i);
        If(blendable.bitAnd(uint(1).shiftLeft(k)).notEqual(uint(0)), () => {
          const coord = cornerCoord(k);
          const toCorner = probeCenter(coord).sub(surfacePosMeters);
          const dist = sqrt(dot(toCorner, toCorner));
          const frontWeight = select(
            normLen2.greaterThan(0.1).and(dist.greaterThan(0.02)),
            clamp(
              dot(toCorner.div(max(dist, float(1e-4))), surfaceNormal).add(config.frontBias),
              float(0.0),
              float(1.0),
            ),
            float(1.0),
          );
          If(frontWeight.greaterThan(0.01), () => {
            const w = max(cornerTriWeight(k), float(1e-4)).mul(frontWeight);
            accumColor.addAssign(cacheReadNode.element(probeIndex(coord)).xyz.mul(w));
            accumWeight.addAssign(w);
          });
        });
      });

      If(accumWeight.greaterThan(0.0), () => {
        outIrr.assign(accumColor.div(accumWeight));
      });
    });

    return outIrr;
  };

  return {
    traceVisibilityRay,
    sampleProbeCache,
  };
}
