import { INV_VOXEL_SIZE, VOXEL_SIZE_METERS } from '@potato-engine/core';
import {
  abs,
  Break,
  clamp,
  dot,
  exp,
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
import type { Node, StorageBufferNode } from 'three/webgpu';
import { DYNAMIC_GI_OBB_VEC4_COUNT } from './gpu-voxel-buffer.ts';
import { createLocalLightHelpers } from './lumen-local-lights.ts';
import type { LumenPassContext } from './lumen-types.ts';
import { createVisibilityTraceHelpers } from './lumen-visibility-trace.ts';
import { createVoxelSamplingHelpers, type VoxelSamplingHelpers } from './lumen-voxel-sampling.ts';

export function createTraceRayHelper(ctx: LumenPassContext, sampling: VoxelSamplingHelpers) {
  const indirection = ctx.gpuBuffers.indirectionNode;
  const macroMask = ctx.gpuBuffers.macroMaskNode;
  const brickPool = ctx.gpuBuffers.brickPoolNode;
  const dynamicObbs = ctx.gpuBuffers.dynamicObbsNode;
  const dynamicVoxels = ctx.gpuBuffers.dynamicVoxelsNode;
  const { absorptionOf, isSeeThroughMat, rayHitsDynamicUnion } = sampling;

  /**
   * Exact Watertight Integer Amanatides & Woo Voxel DDA across Static World (`macroMask`-first
   * L1-resident 3.2m / 0.8m empty-space skip + 1-step uniform glass brick skip), followed by
   * union-AABB + sphere + tight-OBB culled Rotated DynamicVoxelBodies.
   */
  const traceRay = (
    originMeters: Node<'vec3'>,
    rayDir: Node<'vec3'>,
    maxDistMeters: Node<'float'>,
    maxSteps: number,
  ) => {
    const hitMat = uint(0).toVar();
    const escapedSky = uint(0).toVar();
    const outOfBounds = uint(0).toVar();
    const hitDist = maxDistMeters.toVar();
    const hitNormal = vec3(0.0, 1.0, 0.0).toVar();
    const hitDynAlbedo = vec3(-1.0).toVar();
    const opticalDepth = vec3(0.0).toVar();
    const firstGlassDist = float(1e9).toVar();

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

    const lastAxis = int(1).toVar();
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
        lastAxis.assign(int(0));
        vx.assign(
          select(safeDx.greaterThan(0.0), cMinXu.add(cSizeU).toInt(), cMinXu.toInt().sub(int(1))),
        );
        vy.assign(floor(oy.add(safeDy.mul(t.add(1e-4)))).toInt());
        vz.assign(floor(oz.add(safeDz.mul(t.add(1e-4)))).toInt());
      })
        .ElseIf(exY.lessThanEqual(exZ), () => {
          t.assign(exY);
          lastAxis.assign(int(1));
          vy.assign(
            select(safeDy.greaterThan(0.0), cMinYu.add(cSizeU).toInt(), cMinYu.toInt().sub(int(1))),
          );
          vx.assign(floor(ox.add(safeDx.mul(t.add(1e-4)))).toInt());
          vz.assign(floor(oz.add(safeDz.mul(t.add(1e-4)))).toInt());
        })
        .Else(() => {
          t.assign(exZ);
          lastAxis.assign(int(2));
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

    const assignHitSurface = (mat: Node<'uint'>) => {
      hitMat.assign(mat);
      hitDist.assign(t.mul(float(VOXEL_SIZE_METERS)));
      hitDynAlbedo.assign(vec3(-1.0));
      If(lastAxis.equal(int(0)), () => {
        hitNormal.assign(vec3(stepX.negate().toFloat(), 0.0, 0.0));
      })
        .ElseIf(lastAxis.equal(int(1)), () => {
          hitNormal.assign(vec3(0.0, stepY.negate().toFloat(), 0.0));
        })
        .Else(() => {
          hitNormal.assign(vec3(0.0, 0.0, stepZ.negate().toFloat()));
        });
    };

    Loop(maxSteps, () => {
      If(t.greaterThan(maxVoxT), () => {
        escapedSky.assign(uint(1));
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
          escapedSky.assign(uint(1));
          outOfBounds.assign(uint(1));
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
            assignHitSurface(mat);
            hitOpaque.assign(uint(1));
          }).Else(() => {
            const chord = max(min(min(tMaxX, tMaxY), min(tMaxZ, maxVoxT)).sub(t), float(0.0));
            opticalDepth.addAssign(absorptionOf(mat).mul(chord));
            firstGlassDist.assign(min(firstGlassDist, t.mul(float(VOXEL_SIZE_METERS))));
          });
        });

        If(hitOpaque.equal(uint(1)), () => {
          Break();
        });

        If(tMaxX.lessThan(tMaxY).and(tMaxX.lessThan(tMaxZ)), () => {
          t.assign(tMaxX);
          tMaxX.addAssign(tDeltaX);
          vx.addAssign(stepX);
          lastAxis.assign(int(0));
        })
          .ElseIf(tMaxY.lessThan(tMaxZ), () => {
            t.assign(tMaxY);
            tMaxY.addAssign(tDeltaY);
            vy.addAssign(stepY);
            lastAxis.assign(int(1));
          })
          .Else(() => {
            t.assign(tMaxZ);
            tMaxZ.addAssign(tDeltaZ);
            vz.addAssign(stepZ);
            lastAxis.assign(int(2));
          });
      });
    });

    const staticOpticalDepth = opticalDepth.toConst();

    // 2. Dynamic bodies: cull against global union AABB first before iterating `dynCount`
    const dynCount = ctx.uDynamicObbCount.toInt();
    const invWorldDir = vec3(invDx, invDy, invDz);

    If(
      dynCount.greaterThan(int(0)).and(rayHitsDynamicUnion(originMeters, invWorldDir, hitDist)),
      () => {
        Loop(dynCount, ({ i }) => {
          const baseIdx = int(i).mul(int(DYNAMIC_GI_OBB_VEC4_COUNT)).toUint();
          const sphere = dynamicObbs.element(baseIdx.add(uint(3)));
          const oc = sphere.xyz.sub(originMeters);
          const tClosest = clamp(dot(oc, rayDir), float(0.0), hitDist);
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
            const tExitVox = min(
              min(tBigger.x, tBigger.y),
              min(tBigger.z, hitDist.mul(float(INV_VOXEL_SIZE))),
            );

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

              const dLastAxis = int(1).toVar();
              If(tEntryVox.equal(tSmaller.x), () => {
                dLastAxis.assign(int(0));
              })
                .ElseIf(tEntryVox.equal(tSmaller.y), () => {
                  dLastAxis.assign(int(1));
                })
                .ElseIf(tEntryVox.equal(tSmaller.z), () => {
                  dLastAxis.assign(int(2));
                });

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
              const dynResolved = uint(0).toVar();
              const bodyOpticalDepth = vec3(0.0).toVar();

              Loop(dynSteps, () => {
                If(dt.greaterThan(tExitVox), () => {
                  dynResolved.assign(uint(1));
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
                    dynResolved.assign(uint(1));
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
                    dLastAxis.assign(int(0));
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
                      dLastAxis.assign(int(1));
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
                      dLastAxis.assign(int(2));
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

                  If(dMat.notEqual(uint(0)).and(isSeeThroughMat(dMat)), () => {
                    const dChord = max(
                      min(min(dtMaxX, dtMaxY), min(dtMaxZ, tExitVox)).sub(dt),
                      float(0.0),
                    );
                    bodyOpticalDepth.addAssign(absorptionOf(dMat).mul(dChord));
                    If(dtMaxX.lessThan(dtMaxY).and(dtMaxX.lessThan(dtMaxZ)), () => {
                      dt.assign(dtMaxX);
                      dtMaxX.addAssign(dtDeltaX);
                      dvx.addAssign(dStepX);
                      dLastAxis.assign(int(0));
                    })
                      .ElseIf(dtMaxY.lessThan(dtMaxZ), () => {
                        dt.assign(dtMaxY);
                        dtMaxY.addAssign(dtDeltaY);
                        dvy.addAssign(dStepY);
                        dLastAxis.assign(int(1));
                      })
                      .Else(() => {
                        dt.assign(dtMaxZ);
                        dtMaxZ.addAssign(dtDeltaZ);
                        dvz.addAssign(dStepZ);
                        dLastAxis.assign(int(2));
                      });
                  })
                    .ElseIf(dMat.notEqual(uint(0)), () => {
                      dynResolved.assign(uint(1));
                      const hitMeters = dt.mul(float(VOXEL_SIZE_METERS));
                      If(hitMeters.lessThan(hitDist), () => {
                        If(hitMeters.lessThan(firstGlassDist), () => {
                          opticalDepth.subAssign(staticOpticalDepth);
                          firstGlassDist.assign(0.0);
                        });
                        hitDist.assign(hitMeters);
                        hitMat.assign(dMat);
                        escapedSky.assign(uint(0));
                        outOfBounds.assign(uint(0));
                        hitDynAlbedo.assign(vec3(-1.0));

                        const locN = vec3(0.0, 1.0, 0.0).toVar();
                        If(dLastAxis.equal(int(0)), () => {
                          locN.assign(vec3(dStepX.negate().toFloat(), 0.0, 0.0));
                        })
                          .ElseIf(dLastAxis.equal(int(1)), () => {
                            locN.assign(vec3(0.0, dStepY.negate().toFloat(), 0.0));
                          })
                          .Else(() => {
                            locN.assign(vec3(0.0, 0.0, dStepZ.negate().toFloat()));
                          });

                        const qConj = vec3(0.0).sub(invQ.xyz);
                        const tN = vec3(
                          qConj.y.mul(locN.z).sub(qConj.z.mul(locN.y)),
                          qConj.z.mul(locN.x).sub(qConj.x.mul(locN.z)),
                          qConj.x.mul(locN.y).sub(qConj.y.mul(locN.x)),
                        ).mul(2.0);
                        hitNormal.assign(
                          locN
                            .add(tN.mul(invQ.w))
                            .add(
                              vec3(
                                qConj.y.mul(tN.z).sub(qConj.z.mul(tN.y)),
                                qConj.z.mul(tN.x).sub(qConj.x.mul(tN.z)),
                                qConj.x.mul(tN.y).sub(qConj.y.mul(tN.x)),
                              ),
                            ),
                        );
                      });
                      Break();
                    })
                    .Else(() => {
                      If(dtMaxX.lessThan(dtMaxY).and(dtMaxX.lessThan(dtMaxZ)), () => {
                        dt.assign(dtMaxX);
                        dtMaxX.addAssign(dtDeltaX);
                        dvx.addAssign(dStepX);
                        dLastAxis.assign(int(0));
                      })
                        .ElseIf(dtMaxY.lessThan(dtMaxZ), () => {
                          dt.assign(dtMaxY);
                          dtMaxY.addAssign(dtDeltaY);
                          dvy.addAssign(dStepY);
                          dLastAxis.assign(int(1));
                        })
                        .Else(() => {
                          dt.assign(dtMaxZ);
                          dtMaxZ.addAssign(dtDeltaZ);
                          dvz.addAssign(dStepZ);
                          dLastAxis.assign(int(2));
                        });
                    });
                });
              });

              If(dynResolved.equal(uint(0)), () => {
                hitDist.assign(min(hitDist, dt.mul(float(VOXEL_SIZE_METERS))));
                hitMat.assign(uint(0));
                escapedSky.assign(uint(0));
                outOfBounds.assign(uint(0));
              });
              opticalDepth.addAssign(bodyOpticalDepth);
            });
          });
        });
      },
    );

    const transmittance = exp(opticalDepth.negate());
    return {
      hitMat,
      escapedSky,
      outOfBounds,
      hitDist,
      hitNormal,
      hitDynAlbedo,
      transmittance,
    };
  };

  return traceRay;
}

export function createGpuRayHelpers(
  ctx: LumenPassContext,
  cacheReadNode: StorageBufferNode<'vec4'>,
) {
  const sampling = createVoxelSamplingHelpers(ctx);
  const traceRay = createTraceRayHelper(ctx, sampling);
  const { traceVisibilityRay, sampleProbeCache } = createVisibilityTraceHelpers(
    ctx,
    sampling,
    cacheReadNode,
  );
  const { forEachLocalLight, sampleOneLocalLight } = createLocalLightHelpers(
    ctx,
    traceVisibilityRay,
  );

  return {
    forEachLocalLight,
    sampleOneLocalLight,
    isDynamicPointOccupied: sampling.isDynamicPointOccupied,
    isOpaqueMat: sampling.isOpaqueMat,
    isWorldPointOccupied: sampling.isWorldPointOccupied,
    sampleVoxel: sampling.sampleVoxel,
    sampleProbeCache,
    traceDynamicVisibilitySegment: sampling.traceDynamicVisibilitySegment,
    traceRay,
    traceVisibilityRay,
  };
}
