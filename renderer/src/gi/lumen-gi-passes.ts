import { INV_VOXEL_SIZE, VOXEL_SIZE_METERS } from '@potato-engine/core';
import {
  abs,
  Break,
  clamp,
  cos,
  dot,
  Fn,
  float,
  floor,
  fract,
  globalId,
  If,
  instanceIndex,
  int,
  ivec2,
  Loop,
  max,
  min,
  mix,
  normalize,
  select,
  sin,
  sqrt,
  textureLoad,
  textureStore,
  uint,
  uvec2,
  vec3,
  vec4,
} from 'three/tsl';
import type { Node, StorageBufferNode } from 'three/webgpu';
import { cloudSunShadow } from './lumen-cloud-shadow.ts';
import {
  LOCAL_LIGHT_GI_SHADOW_STEPS,
  LOCAL_LIGHT_SHADOW_STEPS,
  LOCAL_LIGHT_VEC4_COUNT,
  localLightPickNoise,
} from './lumen-local-lights.ts';
import { createGpuRayHelpers } from './lumen-ray-trace.ts';
import {
  ATROUS_KERNEL_1D,
  type GiTextureSet,
  type GuideTexturePair,
  LUMEN_PROBE_SAMPLE_CONFIG,
  type LumenPassContext,
  pow24,
} from './lumen-types.ts';

/**
 * Most light one screen GI ray brings back from a surface, per channel: a tiny grazing patch of sunlight that
 * one ray in many meets would otherwise show as a firefly.
 */
const SCREEN_GI_RAY_RADIANCE_MAX = 4.5;

/**
 * Emission of a material that a GI ray met, as it lights the scene: none from a glow-only material (see
 * `VoxelMaterialDef.glowOnly`), whose light comes from a local light instead.
 */
function createSceneEmission(ctx: LumenPassContext) {
  return (mat: Node<'uint'>, mat1: Node<'vec4'>): Node<'vec3'> => {
    const emission = mat1.xyz.toVar();
    If(dot(emission, vec3(1.0)).greaterThan(0.0), () => {
      emission.mulAssign(ctx.materialProp(mat, 3).z);
    });
    return emission;
  };
}

/**
 * Lightweight Lumen-only Compute Pass (runs BEFORE WorldCache when world/dynamic layout changes):
 * Updates `cache.w` in-place across all probes using exact integer voxel stepping along all 6 cardinal axes.
 * Encoding: 0 = solid, 1..64 = air with valid history (1 + passMask), 65..128 = fresh no-history air (65 + passMask).
 * See-through voxels count as air here: a probe inside glass is lit, and glass between two probes lets them blend.
 */
export function createProbeMaskComputeFn(
  ctx: LumenPassContext,
  cacheNode: StorageBufferNode<'vec4'>,
  totalProbes: number,
) {
  const { isDynamicPointOccupied, isOpaqueMat, sampleVoxel, traceDynamicVisibilitySegment } =
    createGpuRayHelpers(ctx, cacheNode);

  return Fn(() => {
    const idx = instanceIndex;
    If(idx.lessThan(uint(totalProbes)), () => {
      const nxU = ctx.uCacheDims.x.toUint();
      const nyU = ctx.uCacheDims.y.toUint();
      const nzU = ctx.uCacheDims.z.toUint();
      const nxI = nxU.toInt();
      const nyI = nyU.toInt();
      const nzI = nzU.toInt();

      const px = idx.mod(nxU);
      const rem = idx.div(nxU);
      const py = rem.mod(nyU);
      const pz = rem.div(nyU);

      const probePos = ctx.uCacheOrigin.add(
        vec3(px.toFloat().add(0.5), py.toFloat().add(0.5), pz.toFloat().add(0.5)).mul(
          ctx.uCacheCellMeters,
        ),
      );
      If(
        probePos.x
          .greaterThanEqual(ctx.uProbeUpdateMin.x)
          .and(probePos.x.lessThanEqual(ctx.uProbeUpdateMax.x))
          .and(probePos.y.greaterThanEqual(ctx.uProbeUpdateMin.y))
          .and(probePos.y.lessThanEqual(ctx.uProbeUpdateMax.y))
          .and(probePos.z.greaterThanEqual(ctx.uProbeUpdateMin.z))
          .and(probePos.z.lessThanEqual(ctx.uProbeUpdateMax.z)),
        () => {
          const epsPos = probePos.add(vec3(1e-4));
          const p0F = floor(epsPos.mul(float(INV_VOXEL_SIZE)));
          const p0x = p0F.x.toInt();
          const p0y = p0F.y.toInt();
          const p0z = p0F.z.toInt();

          const isSolid = uint(0).toVar();
          If(isOpaqueMat(sampleVoxel(p0x, p0y, p0z)), () => {
            isSolid.assign(uint(1));
          }).Else(() => {
            If(isDynamicPointOccupied(epsPos).notEqual(uint(0)), () => {
              isSolid.assign(uint(1));
            });
          });

          If(isSolid.notEqual(uint(0)), () => {
            cacheNode.element(idx).assign(vec4(0.0, 0.0, 0.0, 0.0));
          }).Else(() => {
            const passMask = uint(0).toVar();
            const dynCount = ctx.uDynamicObbCount.toInt();

            Loop(6, ({ i: dirIdx }) => {
              const dIdx = int(dirIdx);
              const dx = select(
                dIdx.equal(int(0)),
                int(1),
                select(dIdx.equal(int(1)), int(-1), int(0)),
              );
              const dy = select(
                dIdx.equal(int(2)),
                int(1),
                select(dIdx.equal(int(3)), int(-1), int(0)),
              );
              const dz = select(
                dIdx.equal(int(4)),
                int(1),
                select(dIdx.equal(int(5)), int(-1), int(0)),
              );

              const npx = px.toInt().add(dx);
              const npy = py.toInt().add(dy);
              const npz = pz.toInt().add(dz);

              If(
                npx
                  .greaterThanEqual(int(0))
                  .and(npy.greaterThanEqual(int(0)))
                  .and(npz.greaterThanEqual(int(0)))
                  .and(npx.lessThan(nxI))
                  .and(npy.lessThan(nyI))
                  .and(npz.lessThan(nzI)),
                () => {
                  const dirF = vec3(dx.toFloat(), dy.toFloat(), dz.toFloat());
                  const neighborEpsPos = probePos
                    .add(dirF.mul(ctx.uCacheCellMeters))
                    .add(vec3(1e-4));
                  const p1F = floor(neighborEpsPos.mul(float(INV_VOXEL_SIZE)));
                  const p1x = p1F.x.toInt();
                  const p1y = p1F.y.toInt();
                  const p1z = p1F.z.toInt();

                  const numSteps = select(
                    dx.notEqual(int(0)),
                    dx.mul(p1x.sub(p0x)),
                    select(dy.notEqual(int(0)), dy.mul(p1y.sub(p0y)), dz.mul(p1z.sub(p0z))),
                  );

                  const edgeClear = uint(1).toVar();
                  Loop(numSteps, ({ i: stepI }) => {
                    const st = int(stepI).add(int(1));
                    const mat = sampleVoxel(
                      p0x.add(dx.mul(st)),
                      p0y.add(dy.mul(st)),
                      p0z.add(dz.mul(st)),
                    );
                    If(isOpaqueMat(mat), () => {
                      edgeClear.assign(uint(0));
                      Break();
                    });
                  });

                  If(edgeClear.equal(uint(1)).and(dynCount.greaterThan(int(0))), () => {
                    edgeClear.assign(
                      traceDynamicVisibilitySegment(epsPos, dirF, ctx.uCacheCellMeters),
                    );
                  });

                  If(edgeClear.equal(uint(1)), () => {
                    passMask.bitOrAssign(uint(1).shiftLeft(dIdx.toUint()));
                  });
                },
              );
            });

            const cur = cacheNode.element(idx);
            const noHistory = cur.w.lessThan(0.5).or(cur.w.greaterThanEqual(64.5));
            If(noHistory, () => {
              cacheNode.element(idx).assign(vec4(0.0, 0.0, 0.0, passMask.toFloat().add(65.0)));
            }).Else(() => {
              cacheNode.element(idx).assign(vec4(cur.xyz, passMask.toFloat().add(1.0)));
            });
          });
        },
      );
    });
  });
}

export const FOREGROUND_LOCAL_LIGHT_COUNT = 4;
export const FOREGROUND_PROBE_VEC4_COUNT = 2 + FOREGROUND_LOCAL_LIGHT_COUNT * 2;

export function createForegroundProbeSampleComputeFn(
  ctx: LumenPassContext,
  cacheReadNode: StorageBufferNode<'vec4'>,
  targetWriteNode: StorageBufferNode<'vec4'>,
) {
  const { sampleProbeCache, traceVisibilityRay } = createGpuRayHelpers(ctx, cacheReadNode);
  const lumaWeights = vec3(0.2126, 0.7152, 0.0722);
  return Fn(() => {
    // One thread looks up indirect irradiance and traces direct sun visibility on GPU (zero CPU raycast)
    const irr = sampleProbeCache(ctx.uFgAnchor, vec3(0.0), LUMEN_PROBE_SAMPLE_CONFIG);
    targetWriteNode.element(uint(0)).assign(vec4(irr, float(1.0)));

    // If the anchor is outside the static voxel world (e.g. free-fly camera), advance the sun ray to the
    // world-box entry face so walls and colored glass inside the map still shadow or tint the foreground.
    const worldMax = ctx.uWorldVoxDims.mul(float(VOXEL_SIZE_METERS));
    const safeSunDir = vec3(
      select(
        abs(ctx.uSunDir.x).lessThan(float(1e-5)),
        select(ctx.uSunDir.x.greaterThanEqual(0.0), float(1e-5), float(-1e-5)),
        ctx.uSunDir.x,
      ),
      select(
        abs(ctx.uSunDir.y).lessThan(float(1e-5)),
        select(ctx.uSunDir.y.greaterThanEqual(0.0), float(1e-5), float(-1e-5)),
        ctx.uSunDir.y,
      ),
      select(
        abs(ctx.uSunDir.z).lessThan(float(1e-5)),
        select(ctx.uSunDir.z.greaterThanEqual(0.0), float(1e-5), float(-1e-5)),
        ctx.uSunDir.z,
      ),
    );
    const invSunDir = vec3(1.0).div(safeSunDir);
    const t0 = vec3(0.0).sub(ctx.uFgAnchor).mul(invSunDir);
    const t1 = worldMax.sub(ctx.uFgAnchor).mul(invSunDir);
    const tMinV = min(t0, t1);
    const tMaxV = max(t0, t1);
    const tEnter = max(max(tMinV.x, tMinV.y), tMinV.z);
    const tExit = min(min(tMaxV.x, tMaxV.y), tMaxV.z);
    const tAdvance = select(
      tEnter.greaterThan(0.0).and(tEnter.lessThan(tExit)).and(tEnter.lessThan(140.0)),
      tEnter,
      float(0.0),
    );
    const sunOrigin = ctx.uFgAnchor.add(ctx.uSunDir.mul(tAdvance));
    const sunMaxDist = max(float(0.0), float(140.0).sub(tAdvance));

    // 140m / 0.1m * sqrt(3) ~= 2425 worst-case 3D DDA steps; guarantees a 1-thread foreground sun ray
    // grazing along mixed-brick walls never runs out of steps and falsely snaps the viewmodel into shadow.
    const sunVis = traceVisibilityRay(sunOrigin, ctx.uSunDir, sunMaxDist, 2432);
    // The same sunlight a surface of the scene gets: the foreground goes through the scene's exposure and tone
    // curve, so an object held up looks like one of the same colour standing in the world
    const directSun = select(
      sunVis.clear.equal(uint(1)),
      ctx.uSunColor.mul(sunVis.transmittance).mul(cloudSunShadow(ctx, ctx.uFgAnchor)),
      vec3(0.0),
    );
    targetWriteNode.element(uint(1)).assign(vec4(directSun, float(1.0)));

    // Clear the foreground local-light slots before collecting up to 4 strongest visible local lights.
    Loop({ start: int(0), end: int(FOREGROUND_LOCAL_LIGHT_COUNT) }, ({ i }) => {
      const slotBase = uint(2).add(i.toUint().mul(uint(2)));
      targetWriteNode.element(slotBase).assign(vec4(0.0, 1.0, 0.0, 0.0));
      targetWriteNode.element(slotBase.add(uint(1))).assign(vec4(0.0, 0.0, 0.0, 0.0));
    });

    const lightCount = ctx.uLocalLightCount.toInt();
    Loop({ start: int(0), end: lightCount }, ({ i }) => {
      const base = i.mul(int(LOCAL_LIGHT_VEC4_COUNT)).toUint();
      const v0 = ctx.localLights.element(base);
      const v1 = ctx.localLights.element(base.add(uint(1)));
      const v2 = ctx.localLights.element(base.add(uint(2)));
      const v3 = ctx.localLights.element(base.add(uint(3)));

      const toLight = v0.xyz.sub(ctx.uFgAnchor).toVar();
      const dist2 = max(dot(toLight, toLight), float(1e-8)).toVar();
      const dist = sqrt(dist2).toVar();
      const dir = toLight.div(dist).toVar();

      const rangeRatio2 = dist2.mul(v0.w);
      const win = max(float(1.0).sub(rangeRatio2.mul(rangeRatio2)), float(0.0));
      const falloff = win.mul(win).div(max(dist2, float(0.05 * 0.05)));

      const cosAngle = dot(dir.negate(), v2.xyz);
      const cone = clamp(cosAngle.sub(v2.w).mul(v3.x), float(0.0), float(1.0));
      const unoccluded = v1.xyz.mul(falloff.mul(cone.mul(cone)).mul(v3.w)).toVar();
      const estLuma = dot(unoccluded, lumaWeights).toVar();

      If(estLuma.greaterThan(1e-4), () => {
        // Find the weakest existing slot; only trace a visibility ray if this light can beat it.
        const minSlot = int(0).toVar();
        const minLuma = targetWriteNode.element(uint(3)).w.toVar();
        Loop({ start: int(1), end: int(FOREGROUND_LOCAL_LIGHT_COUNT) }, ({ i: sIdx }) => {
          const sLuma = targetWriteNode.element(uint(3).add(sIdx.toUint().mul(uint(2)))).w.toVar();
          If(sLuma.lessThan(minLuma), () => {
            minLuma.assign(sLuma);
            minSlot.assign(sIdx);
          });
        });

        If(estLuma.greaterThan(minLuma), () => {
          const vis = vec3(1.0).toVar();
          If(v3.y.greaterThan(0.5), () => {
            const ray = traceVisibilityRay(
              ctx.uFgAnchor,
              dir,
              max(dist.sub(float(0.03)), float(0.0)),
              LOCAL_LIGHT_SHADOW_STEPS,
            );
            vis.assign(select(ray.clear.equal(uint(1)), ray.transmittance, vec3(0.0)));
          });
          const rad = unoccluded.mul(vis).toVar();
          const finalLuma = dot(rad, lumaWeights).toVar();
          If(finalLuma.greaterThan(minLuma), () => {
            const slotBase = uint(2).add(minSlot.toUint().mul(uint(2)));
            targetWriteNode.element(slotBase).assign(vec4(dir, float(1.0)));
            targetWriteNode.element(slotBase.add(uint(1))).assign(vec4(rad, finalLuma));
          });
        });
      });
    });
  });
}

/**
 * Compute Pass 1: World-Space Radiance Cache Multi-Bounce Updater.
 * Uses 3D [4, 4, 4] workgroup tiling (each thread owns 4 adjacent X probes -> 16x4x4 coherent 3D block per workgroup)
 * and unrolls the inactive slice copies so the active probe raytracer runs outside any outer dynamic loop.
 */
export function createWorldCacheComputeFn(
  ctx: LumenPassContext,
  cacheReadNode: StorageBufferNode<'vec4'>,
  cacheWriteNode: StorageBufferNode<'vec4'>,
) {
  const { sampleOneLocalLight, sampleProbeCache, traceRay, traceVisibilityRay } =
    createGpuRayHelpers(ctx, cacheReadNode);
  const sceneEmission = createSceneEmission(ctx);

  return Fn(() => {
    const nx = ctx.uCacheDims.x.toUint();
    const ny = ctx.uCacheDims.y.toUint();
    const nz = ctx.uCacheDims.z.toUint();
    const gx = globalId.x;
    const py = globalId.y;
    const pz = globalId.z;
    const pxBase = gx.mul(uint(4));

    If(pxBase.lessThan(nx).and(py.lessThan(ny)).and(pz.lessThan(nz)), () => {
      const activeSlice = ctx.uFrameIndex.toUint().sub(py).sub(pz).bitAnd(uint(3));
      const rowBase = nx.mul(py.add(ny.mul(pz)));

      for (let s = 0; s < 4; s++) {
        const pxS = pxBase.add(uint(s));
        If(uint(s).notEqual(activeSlice).and(pxS.lessThan(nx)), () => {
          const idxS = rowBase.add(pxS);
          cacheWriteNode.element(idxS).assign(cacheReadNode.element(idxS));
        });
      }

      const px = pxBase.add(activeSlice);
      If(px.lessThan(nx), () => {
        const idx = rowBase.add(px);
        const prevVal = cacheReadNode.element(idx);

        If(prevVal.w.lessThan(0.5), () => {
          cacheWriteNode.element(idx).assign(vec4(0.0, 0.0, 0.0, 0.0));
        }).Else(() => {
          const probePos = ctx.uCacheOrigin.add(
            vec3(px.toFloat().add(0.5), py.toFloat().add(0.5), pz.toFloat().add(0.5)).mul(
              ctx.uCacheCellMeters,
            ),
          );

          const accumRadiance = vec3(0.0).toVar();
          const rayCount = 8;
          const goldenAngle = float(2.39996323);
          // Low-discrepancy R2 temporal rotation
          const frameMod = fract(ctx.uFrameIndex.mul(0.2763932));
          const probeJitter = fract(
            px
              .toFloat()
              .mul(0.75487766)
              .add(py.toFloat().mul(0.56984029))
              .add(pz.toFloat().mul(0.4301597)),
          );
          const rotPhase = fract(frameMod.add(probeJitter)).mul(6.2831853);

          Loop(rayCount, ({ i: rIdx }) => {
            const fi = float(rIdx).add(0.5).div(float(rayCount));
            const zCos = float(1.0).sub(fi.mul(2.0));
            const rSin = sqrt(max(float(0.0), float(1.0).sub(zCos.mul(zCos))));
            const theta = float(rIdx).mul(goldenAngle).add(rotPhase);
            const dir = vec3(cos(theta).mul(rSin), zCos, sin(theta).mul(rSin));

            const hit = traceRay(probePos, dir, float(40.0), 180);
            If(hit.hitMat.equal(uint(0)), () => {
              If(hit.escapedSky.equal(uint(1)), () => {
                accumRadiance.addAssign(ctx.sky.probeLookup(dir).mul(hit.transmittance));
              });
            }).Else(() => {
              const mat0 = ctx.materialProp(hit.hitMat, 0);
              const mat1 = ctx.materialProp(hit.hitMat, 1);
              const albedo = select(
                hit.hitDynAlbedo.x.greaterThanEqual(0.0),
                hit.hitDynAlbedo,
                mat0.xyz,
              );
              const emissive = sceneEmission(hit.hitMat, mat1);
              const hitSurface = probePos.add(dir.mul(hit.hitDist));
              const hitPos = hitSurface.add(hit.hitNormal.mul(0.08));

              const nDotS = max(float(0.0), dot(hit.hitNormal, ctx.uSunDir));
              const directLit = vec3(0.0).toVar();
              If(nDotS.greaterThan(0.01), () => {
                const sunVis = traceVisibilityRay(hitPos, ctx.uSunDir, float(72.0), 160);
                If(sunVis.clear.equal(uint(1)), () => {
                  directLit.assign(
                    ctx.uSunColor
                      .mul(nDotS)
                      .mul(sunVis.transmittance)
                      .mul(cloudSunShadow(ctx, hitPos)),
                  );
                });
              });
              directLit.addAssign(
                sampleOneLocalLight(
                  { position: hitSurface, normal: hit.hitNormal, shadowOrigin: hitPos },
                  localLightPickNoise(idx.mul(uint(rayCount)).add(uint(rIdx)), ctx.uFrameIndex),
                  LOCAL_LIGHT_GI_SHADOW_STEPS,
                ),
              );

              const prevBounce = sampleProbeCache(hitPos, hit.hitNormal, LUMEN_PROBE_SAMPLE_CONFIG);
              const surfaceRad = emissive.add(albedo.mul(directLit.add(prevBounce.mul(0.82))));
              accumRadiance.addAssign(surfaceRad.mul(hit.transmittance));
            });
          });

          const newIrradiance = min(accumRadiance.div(float(rayCount)), vec3(8.0));
          const hasHistory = prevVal.w.lessThan(64.5);
          const blended = select(
            hasHistory,
            mix(prevVal.xyz, newIrradiance, ctx.uCacheBlendAlpha),
            newIrradiance,
          );
          const outW = select(hasHistory, prevVal.w, prevVal.w.sub(64.0));
          cacheWriteNode.element(idx).assign(vec4(blended, outW));
        });
      });
    });
  });
}

/**
 * Compute Pass 2: IGN Low-Discrepancy Screen-Space Radiance Probes + Sub-Pixel Plane-Validated Temporal Accumulation.
 *
 * Besides the irradiance the diffuse term uses, each ray's light is also filed by where it came from, for the
 * rough reflections of the composite: the share that came straight from the sky with the sky's visibility,
 * and the mean direction of the light bounced by the scene and of the sky's visibility (see `GiTextureSet`).
 */
export function createScreenGiComputeFn(
  ctx: LumenPassContext,
  cacheReadNode: StorageBufferNode<'vec4'>,
  curGuide: GuideTexturePair,
  prevGuide: GuideTexturePair,
  history: GiTextureSet,
  write: GiTextureSet,
) {
  const { sampleOneLocalLight, sampleProbeCache, traceRay, traceVisibilityRay } =
    createGpuRayHelpers(ctx, cacheReadNode);
  const sceneEmission = createSceneEmission(ctx);

  const gVelocityTex = ctx.gbuffer.textures[3];
  const curRelPosTex = curGuide.worldPos;
  const curNormalTex = curGuide.normal;
  const prevRelPosTex = prevGuide.worldPos;
  const prevNormalTex = prevGuide.normal;

  return Fn(() => {
    const giW = ctx.uGiSize.x.toUint();
    const giH = ctx.uGiSize.y.toUint();
    const px = globalId.x;
    const py = globalId.y;

    If(px.lessThan(giW).and(py.lessThan(giH)), () => {
      const giCoord = ivec2(px.toInt(), py.toInt());
      const relSample = textureLoad(curRelPosTex, giCoord);

      If(relSample.w.lessThan(0.5), () => {
        textureStore(write.total, uvec2(px, py), vec4(0.0)).toWriteOnly();
      }).Else(() => {
        const worldNormal = textureLoad(curNormalTex, giCoord).xyz;
        const worldPos = relSample.xyz.add(ctx.uCameraPos);
        const rayOrigin = worldPos.add(worldNormal.mul(0.065));

        // Orthonormal tangent basis around `worldNormal`
        const upRef = select(
          abs(worldNormal.y).lessThan(0.92),
          vec3(0.0, 1.0, 0.0),
          vec3(1.0, 0.0, 0.0),
        );
        const tangent = normalize(
          vec3(
            upRef.y.mul(worldNormal.z).sub(upRef.z.mul(worldNormal.y)),
            upRef.z.mul(worldNormal.x).sub(upRef.x.mul(worldNormal.z)),
            upRef.x.mul(worldNormal.y).sub(upRef.y.mul(worldNormal.x)),
          ),
        );
        const bitangent = vec3(
          worldNormal.y.mul(tangent.z).sub(worldNormal.z.mul(tangent.y)),
          worldNormal.z.mul(tangent.x).sub(worldNormal.x.mul(tangent.z)),
          worldNormal.x.mul(tangent.y).sub(worldNormal.y.mul(tangent.x)),
        );

        // Jorge Jimenez Interleaved Gradient Noise (IGN) + long-period R2 golden-ratio temporal offset
        const frameCycle = ctx.uFrameIndex.mod(float(4096.0));
        const ign = fract(
          float(52.9829189).mul(
            fract(
              px
                .toFloat()
                .mul(0.06711056)
                .add(py.toFloat().mul(0.00583715))
                .add(frameCycle.mul(0.38196601)),
            ),
          ),
        );
        const ign2 = fract(
          float(52.9829189).mul(
            fract(
              px
                .toFloat()
                .mul(0.00583715)
                .add(py.toFloat().mul(0.06711056))
                .add(frameCycle.mul(0.61803399)),
            ),
          ),
        );

        // Long 22m trace range so room interiors hit actual walls directly without mid-air cache truncation
        const probeRange = float(22.0);
        // Light the scene sent back; with the sky's below it adds up to the irradiance
        const sceneSum = vec3(0.0).toVar();
        // Light straight from the sky in rgb, the sky's visibility in a
        const skySum = vec4(0.0).toVar();
        // Ray directions weighted by the luminance the scene sent back along them
        const sceneDirSum = vec3(0.0).toVar();
        // Ray directions weighted by the sky's visibility along them
        const skyDirSum = vec3(0.0).toVar();
        // Rays per pixel, set by the quality preset (`LumenGiOptions.screenGiRays`)
        const numRays = ctx.uScreenGiRays.toInt();
        const numRaysF = numRays.toFloat();

        Loop(numRays, ({ i }) => {
          const u1 = fract(float(i).add(ign2).div(numRaysF));
          const r = sqrt(u1);
          const phi = float(i).mul(2.39996323).add(ign.mul(6.2831853));
          const localX = r.mul(cos(phi));
          const localZ = r.mul(sin(phi));
          const localY = sqrt(max(float(0.02), float(1.0).sub(u1)));

          const rayDir = normalize(
            tangent.mul(localX).add(worldNormal.mul(localY)).add(bitangent.mul(localZ)),
          );

          const hit = traceRay(rayOrigin, rayDir, probeRange, 160);
          const needProbeSample = uint(0).toVar();
          const isHitSurface = uint(0).toVar();
          const probeSamplePos = vec3(0.0).toVar();
          const probeSampleNormal = vec3(0.0).toVar();
          // Where the ray met a surface; `probeSamplePos` is that point lifted off it
          const hitSurfacePos = vec3(0.0).toVar();
          const hitAlbedo = vec3(0.0).toVar();
          const hitBaseRad = vec3(0.0).toVar();
          // What the ray brings back, and whether it is the sky seen directly. The sums are updated once per
          // ray from these, after the branches: measured faster than updating them inside each branch.
          const rayLight = vec3(0.0).toVar();
          const fromSky = float(0.0).toVar();
          // How much of the sky gets through along the ray: the luminance of the glass's transmittance
          const skyVisibility = float(0.0).toVar();
          const lumaWeights = vec3(0.2126, 0.7152, 0.0722);

          If(hit.hitMat.equal(uint(0)), () => {
            If(hit.outOfBounds.equal(uint(1)), () => {
              rayLight.assign(ctx.sky.probeLookup(rayDir).mul(hit.transmittance));
              fromSky.assign(1.0);
              skyVisibility.assign(dot(hit.transmittance, lumaWeights));
            }).ElseIf(hit.escapedSky.equal(uint(1)), () => {
              // Out of range in open air. The rest of the way to the world's edge tells whether the sky lies
              // ahead (light the rough reflections take from the prefiltered sky) or something else does,
              // whose light the cache stands in for
              const rayEnd = rayOrigin.add(rayDir.mul(probeRange));
              const beyond = traceVisibilityRay(rayEnd, rayDir, float(1e4), 32);
              If(beyond.clear.equal(uint(1)), () => {
                // Glass may lie on either stretch of the ray
                const transmittance = hit.transmittance.mul(beyond.transmittance);
                rayLight.assign(ctx.sky.probeLookup(rayDir).mul(transmittance));
                fromSky.assign(1.0);
                skyVisibility.assign(dot(transmittance, lumaWeights));
              }).Else(() => {
                needProbeSample.assign(uint(1));
                probeSamplePos.assign(rayEnd);
                probeSampleNormal.assign(vec3(0.0));
              });
            });
          }).Else(() => {
            const mat0 = ctx.materialProp(hit.hitMat, 0);
            const mat1 = ctx.materialProp(hit.hitMat, 1);
            const albedo = select(
              hit.hitDynAlbedo.x.greaterThanEqual(0.0),
              hit.hitDynAlbedo,
              mat0.xyz,
            );
            const emissive = sceneEmission(hit.hitMat, mat1);
            const hitSurface = rayOrigin.add(rayDir.mul(hit.hitDist));
            const hitPos = hitSurface.add(hit.hitNormal.mul(0.08));

            const hNdotS = max(float(0.0), dot(hit.hitNormal, ctx.uSunDir));
            const bounceSun = vec3(0.0).toVar();
            If(hNdotS.greaterThan(0.01), () => {
              const sunVis = traceVisibilityRay(hitPos, ctx.uSunDir, float(72.0), 160);
              If(sunVis.clear.equal(uint(1)), () => {
                bounceSun.assign(
                  ctx.uSunColor
                    .mul(hNdotS)
                    .mul(sunVis.transmittance)
                    .mul(cloudSunShadow(ctx, hitPos)),
                );
              });
            });

            needProbeSample.assign(uint(1));
            isHitSurface.assign(uint(1));
            probeSamplePos.assign(hitPos);
            probeSampleNormal.assign(hit.hitNormal);
            hitSurfacePos.assign(hitSurface);
            hitAlbedo.assign(albedo);
            hitBaseRad.assign(emissive.add(albedo.mul(bounceSun)));
          });

          // Single unified sampleProbeCache call site for both surface bounces and in-world truncated rays
          If(needProbeSample.equal(uint(1)), () => {
            const cacheIrr = sampleProbeCache(
              probeSamplePos,
              probeSampleNormal,
              LUMEN_PROBE_SAMPLE_CONFIG,
            );
            If(isHitSurface.equal(uint(1)), () => {
              const unclamped = hitBaseRad.add(hitAlbedo.mul(cacheIrr.mul(0.85))).toVar();
              // The local lights come last, once everything else the ray brings back is known: one light is
              // picked per ray, the noise left to the temporal accumulation, but only where no pick can reach
              // the clamp. Where one could, the clamp would cut the picks that came out high and leave the
              // ones that came out low, so every light is summed there instead.
              const localLight = sampleOneLocalLight(
                {
                  position: hitSurfacePos,
                  normal: probeSampleNormal,
                  shadowOrigin: probeSamplePos,
                },
                localLightPickNoise(
                  py.mul(giW).add(px).mul(numRays.toUint()).add(uint(i)),
                  ctx.uFrameIndex,
                ),
                LOCAL_LIGHT_GI_SHADOW_STEPS,
                {
                  albedo: hitAlbedo,
                  headroom: vec3(SCREEN_GI_RAY_RADIANCE_MAX).sub(unclamped),
                },
              );
              const rayContrib = min(
                unclamped.add(hitAlbedo.mul(localLight)),
                vec3(SCREEN_GI_RAY_RADIANCE_MAX),
              );
              rayLight.assign(rayContrib.mul(hit.transmittance));
            }).Else(() => {
              rayLight.assign(cacheIrr.mul(hit.transmittance));
            });
          });

          const sceneLight = rayLight.mul(float(1.0).sub(fromSky));
          sceneSum.addAssign(sceneLight);
          skySum.addAssign(vec4(rayLight.mul(fromSky), skyVisibility));
          skyDirSum.addAssign(rayDir.mul(skyVisibility));
          sceneDirSum.addAssign(rayDir.mul(dot(sceneLight, vec3(0.2126, 0.7152, 0.0722))));
        });

        const rawSky = skySum.div(numRaysF);
        const rawGi = sceneSum.div(numRaysF).add(rawSky.xyz);
        const rawSceneDir = sceneDirSum.div(numRaysF);
        const rawSkyDir = skyDirSum.div(numRaysF);
        const rawLuma = dot(rawGi, vec3(0.2126, 0.7152, 0.0722));
        const rawLumaSq = rawLuma.mul(rawLuma);

        // Exact Sub-Pixel 2x2 Bilinear Motion-Vector Reprojection with Plane-Distance & Normal Disocclusion Check
        const fullCoord = ivec2(px.mul(uint(2)).toInt(), py.mul(uint(2)).toInt());
        const vel = textureLoad(gVelocityTex, fullCoord).xy;
        const fullPixX = px.mul(uint(2)).toFloat().add(0.5);
        const fullPixY = py.mul(uint(2)).toFloat().add(0.5);

        const ndcCurX = fullPixX.div(ctx.uScreenSize.x).mul(2.0).sub(1.0);
        const ndcCurY = float(1.0).sub(fullPixY.div(ctx.uScreenSize.y).mul(2.0));
        const ndcPrevX = ndcCurX.sub(vel.x);
        const ndcPrevY = ndcCurY.sub(vel.y);

        const prevScreenX = ndcPrevX.mul(0.5).add(0.5).mul(ctx.uScreenSize.x);
        const prevScreenY = float(0.5).sub(ndcPrevY.mul(0.5)).mul(ctx.uScreenSize.y);
        const prevGiX = prevScreenX.sub(0.5).mul(0.5);
        const prevGiY = prevScreenY.sub(0.5).mul(0.5);

        const maxGiX = ctx.uGiSize.x.sub(1.0);
        const maxGiY = ctx.uGiSize.y.sub(1.0);

        const outGi = rawGi.toVar();
        const outSky = rawSky.toVar();
        const outSceneDir = rawSceneDir.toVar();
        const outSkyDir = rawSkyDir.toVar();
        const outHistLen = float(1.0).toVar();
        const outMom2 = rawLumaSq.toVar();

        If(
          prevGiX
            .greaterThanEqual(-0.4)
            .and(prevGiX.lessThanEqual(maxGiX.add(0.4)))
            .and(prevGiY.greaterThanEqual(-0.4))
            .and(prevGiY.lessThanEqual(maxGiY.add(0.4)))
            .and(ctx.uFrameIndex.greaterThan(1.0))
            .and(ctx.uResetScreenHistory.equal(0)),
          () => {
            const bx0 = floor(clamp(prevGiX, float(0.0), maxGiX));
            const by0 = floor(clamp(prevGiY, float(0.0), maxGiY));
            const bx1 = min(maxGiX, bx0.add(1.0));
            const by1 = min(maxGiY, by0.add(1.0));

            const fx = clamp(prevGiX.sub(bx0), float(0.0), float(1.0));
            const fy = clamp(prevGiY.sub(by0), float(0.0), float(1.0));

            const sumHistGi = vec3(0.0).toVar();
            const sumHistSky = vec4(0.0).toVar();
            const sumHistSceneDir = vec3(0.0).toVar();
            const sumHistSkyDir = vec3(0.0).toVar();
            const sumHistLen = float(0.0).toVar();
            const sumMom2 = float(0.0).toVar();
            const sumW = float(0.0).toVar();

            const prevCamDelta = ctx.uPrevCameraPos.sub(ctx.uCameraPos);
            const evalTap = (txF: Node<'float'>, tyF: Node<'float'>, biW: Node<'float'>) => {
              const tc = ivec2(txF.toInt(), tyF.toInt());
              const pRel = textureLoad(prevRelPosTex, tc);
              If(pRel.w.greaterThan(0.5), () => {
                const pNorm = textureLoad(prevNormalTex, tc);
                const planeErr = abs(
                  dot(worldNormal, pRel.xyz.add(prevCamDelta).sub(relSample.xyz)),
                );
                const normDot = dot(worldNormal, pNorm.xyz);
                If(planeErr.lessThan(0.18).and(normDot.greaterThan(0.85)), () => {
                  const hSample = textureLoad(history.total, tc);
                  If(hSample.w.greaterThan(0.5), () => {
                    const sceneDirSample = textureLoad(history.sceneDir, tc);
                    const w = max(biW, float(1e-4));
                    sumHistGi.addAssign(hSample.xyz.mul(w));
                    sumHistSky.addAssign(textureLoad(history.sky, tc).mul(w));
                    sumHistSceneDir.addAssign(sceneDirSample.xyz.mul(w));
                    sumHistSkyDir.addAssign(textureLoad(history.skyDir, tc).xyz.mul(w));
                    sumHistLen.addAssign(hSample.w.mul(w));
                    sumMom2.addAssign(sceneDirSample.w.mul(w));
                    sumW.addAssign(w);
                  });
                });
              });
            };

            const fx0 = float(1.0).sub(fx);
            const fy0 = float(1.0).sub(fy);
            evalTap(bx0, by0, fx0.mul(fy0));
            evalTap(bx1, by0, fx.mul(fy0));
            evalTap(bx0, by1, fx0.mul(fy));
            evalTap(bx1, by1, fx.mul(fy));

            If(sumW.greaterThan(0.01), () => {
              const invW = float(1.0).div(sumW);
              const nextLen = min(ctx.uMaxHistoryFrames, sumHistLen.mul(invW).add(1.0));
              const alpha = float(1.0).div(nextLen);
              outGi.assign(mix(sumHistGi.mul(invW), rawGi, alpha));
              outSky.assign(mix(sumHistSky.mul(invW), rawSky, alpha));
              outSceneDir.assign(mix(sumHistSceneDir.mul(invW), rawSceneDir, alpha));
              outSkyDir.assign(mix(sumHistSkyDir.mul(invW), rawSkyDir, alpha));
              outMom2.assign(mix(sumMom2.mul(invW), rawLumaSq, alpha));
              outHistLen.assign(nextLen);
            });
          },
        );

        // The first luminance moment is the luminance of the accumulated irradiance: both are the same
        // weighted mean of the same samples
        const outMom1 = dot(outGi, vec3(0.2126, 0.7152, 0.0722));
        const temporalVar = max(float(0.0), outMom2.sub(outMom1.mul(outMom1)));
        const youngFactor = clamp(
          float(6.0).sub(outHistLen).div(float(6.0)),
          float(0.0),
          float(1.0),
        );
        const outVar = max(temporalVar, youngFactor.mul(outMom1.mul(outMom1).add(0.02)));

        textureStore(write.total, uvec2(px, py), vec4(outGi, outHistLen)).toWriteOnly();
        textureStore(write.sky, uvec2(px, py), outSky).toWriteOnly();
        textureStore(write.sceneDir, uvec2(px, py), vec4(outSceneDir, outMom2)).toWriteOnly();
        textureStore(write.skyDir, uvec2(px, py), vec4(outSkyDir, outVar)).toWriteOnly();
      });
    });
  });
}

/**
 * Downsamples this frame's half-resolution camera-relative position and unit world normal before ScreenGI.
 * ScreenGI, all SVGF A-Trous passes, and the Composite upsampler read this contiguous half-res pair directly
 * instead of repeating stride-2 full-res G-Buffer loads and normalizations, while next frame's ScreenGI reads it
 * as `prevGuide` via ping-pong swap.
 */
export function createGuideHistoryComputeFn(ctx: LumenPassContext, writeGuide: GuideTexturePair) {
  const gAlbedoTex = ctx.gbuffer.textures[0];
  const gNormalTex = ctx.gbuffer.textures[1];
  const gWorldRelTex = ctx.gbuffer.textures[2];
  const worldPosWriteTex = writeGuide.worldPos;
  const normalWriteTex = writeGuide.normal;

  return Fn(() => {
    const px = globalId.x;
    const py = globalId.y;

    If(px.lessThan(ctx.uGiSize.x.toUint()).and(py.lessThan(ctx.uGiSize.y.toUint())), () => {
      const fullCoord = ivec2(px.mul(uint(2)).toInt(), py.mul(uint(2)).toInt());
      const worldPosOut = vec4(0.0).toVar();
      const normalOut = vec4(0.0, 1.0, 0.0, 0.0).toVar();
      If(textureLoad(gAlbedoTex, fullCoord).w.greaterThanEqual(0.05), () => {
        const worldNormal = normalize(textureLoad(gNormalTex, fullCoord).xyz.mul(2.0).sub(1.0));
        worldPosOut.assign(vec4(textureLoad(gWorldRelTex, fullCoord).xyz, 1.0));
        normalOut.assign(vec4(worldNormal, 1.0));
      });
      textureStore(worldPosWriteTex, uvec2(px, py), worldPosOut).toWriteOnly();
      textureStore(normalWriteTex, uvec2(px, py), normalOut).toWriteOnly();
    });
  });
}

/**
 * Compute Pass 3..7: Variance-Guided Edge-Stopping SVGF 3x3 Ā-Trous Wavelet Filter (`stepSize = 1, 2, 4, 8, 16`).
 * Uses Plane-Distance (`abs(dot(nCenter, posTap - posCenter))`), Normal^24, and SVGF variance-normalized luminance weights.
 * The weights come from the irradiance alone and filter all four textures of the set, so the sky's share
 * stays an exact part of the irradiance. `fromHistory` is the first pass, which reads the temporal pass's
 * layout (variance in `skyDir.a`); later passes carry the variance in `total.a`.
 */
export function createAtrousComputeFn(
  ctx: LumenPassContext,
  curGuide: GuideTexturePair,
  input: GiTextureSet,
  output: GiTextureSet,
  stepSize: number,
  fromHistory = false,
  isLastPass = false,
) {
  const guideRelPosTex = curGuide.worldPos;
  const guideNormalTex = curGuide.normal;

  return Fn(() => {
    const giW = ctx.uGiSize.x.toUint();
    const giH = ctx.uGiSize.y.toUint();
    const px = globalId.x;
    const py = globalId.y;

    If(px.lessThan(giW).and(py.lessThan(giH)), () => {
      const centerGiCoord = ivec2(px.toInt(), py.toInt());
      const cRelSample = textureLoad(guideRelPosTex, centerGiCoord);

      If(cRelSample.w.lessThan(0.5), () => {
        if (isLastPass) {
          textureStore(output.total, uvec2(px, py), vec4(0.0)).toWriteOnly();
          textureStore(output.sky, uvec2(px, py), vec4(0.0)).toWriteOnly();
          textureStore(output.sceneDir, uvec2(px, py), vec4(0.0)).toWriteOnly();
          textureStore(output.skyDir, uvec2(px, py), vec4(0.0)).toWriteOnly();
        }
      }).Else(() => {
        const cGiSample = textureLoad(input.total, centerGiCoord);
        const cSkyDirSample = textureLoad(input.skyDir, centerGiCoord);
        const cRelPos = cRelSample.xyz;
        const cNorm = textureLoad(guideNormalTex, centerGiCoord).xyz;
        const cVar = fromHistory ? cSkyDirSample.w : cGiSample.w;
        const cLuma = dot(cGiSample.xyz, vec3(0.2126, 0.7152, 0.0722));

        // Variance-normalized luminance denominator: opens smoothly across noisy dim flat walls while
        // `wPlane` and `wNorm` strictly stop across 0.1m voxel steps, corners, and doorways.
        const sigma = sqrt(max(float(0.0), cVar));
        const lumaDenom = max(
          sigma.mul(ctx.uAtrousSigmaScale).add(cLuma.mul(ctx.uAtrousRelFloor)),
          float(0.015),
        );

        const maxGiXF = ctx.uGiSize.x.sub(1.0);
        const maxGiYF = ctx.uGiSize.y.sub(1.0);
        const pxF = px.toFloat();
        const pyF = py.toFloat();

        const sumIrr = vec3(0.0).toVar();
        const sumSky = vec4(0.0).toVar();
        const sumSceneDir = vec3(0.0).toVar();
        const sumSkyDir = vec3(0.0).toVar();
        const sumW = float(0.0).toVar();
        const sumVarW2 = float(0.0).toVar();

        for (let ky = -1; ky <= 1; ky++) {
          for (let kx = -1; kx <= 1; kx++) {
            const kw = ATROUS_KERNEL_1D[kx + 1] * ATROUS_KERNEL_1D[ky + 1];

            if (kx === 0 && ky === 0) {
              const w0 = float(kw);
              sumIrr.addAssign(cGiSample.xyz.mul(w0));
              sumSky.addAssign(textureLoad(input.sky, centerGiCoord).mul(w0));
              sumSceneDir.addAssign(textureLoad(input.sceneDir, centerGiCoord).xyz.mul(w0));
              sumSkyDir.addAssign(cSkyDirSample.xyz.mul(w0));
              sumW.addAssign(w0);
              sumVarW2.addAssign(cVar.mul(w0).mul(w0));
              continue;
            }

            const rawTx = pxF.add(float(kx * stepSize));
            const rawTy = pyF.add(float(ky * stepSize));
            If(
              rawTx
                .greaterThanEqual(0.0)
                .and(rawTx.lessThanEqual(maxGiXF))
                .and(rawTy.greaterThanEqual(0.0))
                .and(rawTy.lessThanEqual(maxGiYF)),
              () => {
                const tapGiCoord = ivec2(rawTx.toInt(), rawTy.toInt());
                const tRelSample = textureLoad(guideRelPosTex, tapGiCoord);

                If(tRelSample.w.greaterThan(0.5), () => {
                  const tNorm = textureLoad(guideNormalTex, tapGiCoord).xyz;
                  const nDot = dot(cNorm, tNorm);
                  const planeDist = abs(dot(cNorm, tRelSample.xyz.sub(cRelPos)));

                  If(nDot.greaterThan(0.45).and(planeDist.lessThan(1.0)), () => {
                    const tGi = textureLoad(input.total, tapGiCoord);
                    const tSkyDir = textureLoad(input.skyDir, tapGiCoord);
                    const tVar = fromHistory ? tSkyDir.w : tGi.w;

                    // True Plane-Distance metric: 0.0 everywhere across flat walls & floors at any grazing angle
                    const wPlane = float(1.0).div(
                      float(1.0).add(planeDist.mul(planeDist).mul(220.0)),
                    );
                    const wNorm = pow24(max(float(0.0), nDot));

                    const tLuma = dot(tGi.xyz, vec3(0.2126, 0.7152, 0.0722));
                    const lumaRatio = abs(tLuma.sub(cLuma)).div(lumaDenom);
                    const wLuma = float(1.0).div(float(1.0).add(lumaRatio.mul(lumaRatio)));

                    const w = float(kw).mul(wPlane).mul(wNorm).mul(wLuma);
                    sumIrr.addAssign(tGi.xyz.mul(w));
                    sumSky.addAssign(textureLoad(input.sky, tapGiCoord).mul(w));
                    sumSceneDir.addAssign(textureLoad(input.sceneDir, tapGiCoord).xyz.mul(w));
                    sumSkyDir.addAssign(tSkyDir.xyz.mul(w));
                    sumW.addAssign(w);
                    sumVarW2.addAssign(tVar.mul(w).mul(w));
                  });
                });
              },
            );
          }
        }

        const invW = float(1.0).div(max(sumW, float(1e-5)));
        const filteredVar = sumVarW2.mul(invW).mul(invW);
        textureStore(
          output.total,
          uvec2(px, py),
          vec4(sumIrr.mul(invW), filteredVar),
        ).toWriteOnly();
        textureStore(output.sky, uvec2(px, py), sumSky.mul(invW)).toWriteOnly();
        textureStore(
          output.sceneDir,
          uvec2(px, py),
          vec4(sumSceneDir.mul(invW), 0.0),
        ).toWriteOnly();
        textureStore(output.skyDir, uvec2(px, py), vec4(sumSkyDir.mul(invW), 0.0)).toWriteOnly();
      });
    });
  });
}
