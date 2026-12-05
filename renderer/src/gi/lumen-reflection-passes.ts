import {
  abs,
  clamp,
  cos,
  cross,
  dot,
  Fn,
  float,
  floor,
  fract,
  globalId,
  If,
  ivec2,
  length,
  max,
  min,
  mix,
  normalize,
  reflect,
  select,
  sin,
  smoothstep,
  sqrt,
  textureLoad,
  textureStore,
  uint,
  uvec2,
  vec2,
  vec3,
  vec4,
} from 'three/tsl';
import type { Node, StorageBufferNode, StorageTexture } from 'three/webgpu';
import { cloudSunShadow } from './lumen-cloud-shadow.ts';
import { LOCAL_LIGHT_GI_SHADOW_STEPS, localLightPickNoise } from './lumen-local-lights.ts';
import { createGpuRayHelpers } from './lumen-ray-trace.ts';
import {
  decodeGlossyNormal,
  encodeGlossyNormal,
  GLOSSY_ANTI_LAG_MOTION_PX,
  GLOSSY_ANTI_LAG_SIGMAS,
  GLOSSY_ANTI_LAG_SIGMAS_STILL,
  GLOSSY_BLOCK_OFFSETS,
  GLOSSY_FAST_HISTORY_FRAMES,
  GLOSSY_FILTER_LOBE_SCALE,
  GLOSSY_FILTER_MAX_RADIUS_PX,
  GLOSSY_FILTER_TAPS,
  GLOSSY_FIREFLY_SIGMAS,
  GLOSSY_HISTORY_MAX_FRAMES,
  GLOSSY_PENDING_DISTANCE,
  GLOSSY_PENDING_THRESHOLD,
  GLOSSY_POST_BLUR_FULL_FRAMES,
  GLOSSY_POST_BLUR_RADIUS_SCALE,
  GLOSSY_POST_BLUR_TAPS,
  GLOSSY_RAY_LUMINANCE_MAX,
  GLOSSY_VARIANCE_FRAMES,
  LUMEN_PROBE_SAMPLE_CONFIG,
  type LumenPassContext,
  MIRROR_MAX_ROUGHNESS,
  pixelNoise2,
  pow16,
  REFLECTION_RAY_RANGE,
  REFLECTION_SKY_DISTANCE,
  REFLECTION_TRACE_MAX_ROUGHNESS,
  type ReflectionHistory,
} from './lumen-types.ts';

/**
 * Reflection rays, for the opaque surface when its finish is smooth enough or for the nearest glass surface in
 * front of it, which takes the ray over. They are traced in two passes over the same texture:
 * - The mirror pass (`glossyPass` false) runs for every pixel. Mirror-like finishes and glass trace the mirror
 *   direction; a glossy finish is only marked pending.
 * - The glossy pass runs for one pixel of each 2x2 block, a different one each frame, and traces a direction
 *   drawn from the finish's GGX lobe. Glossy rays scatter, which makes them several times dearer than mirror
 *   rays on a GPU, and the two passes after this one filter and accumulate them anyway.
 *
 * A ray writes the radiance it brings back (the sky where it escapes, otherwise the surface it meets lit by the
 * Sun and the radiance cache, with no texture detail and no further bounce) and in a the distance it
 * travelled: positive for a mirror ray, negative for a glossy one, 0 for a pixel with no ray.
 */
export function createReflectionComputeFn(
  ctx: LumenPassContext,
  cacheReadNode: StorageBufferNode<'vec4'>,
  reflectionWriteTex: StorageTexture,
  glossyPass: boolean,
) {
  const { forEachLocalLight, sampleOneLocalLight, sampleProbeCache, traceRay, traceVisibilityRay } =
    createGpuRayHelpers(ctx, cacheReadNode);

  const gAlbedoTex = ctx.gbuffer.textures[0];
  const gNormalTex = ctx.gbuffer.textures[1];
  const gWorldRelTex = ctx.gbuffer.textures[2];
  const glassTex = ctx.glassTarget.texture;

  const computeViewDir = (px: Node<'uint'>, py: Node<'uint'>) => {
    const ndcX = px.toFloat().add(0.5).div(ctx.uScreenSize.x).mul(2.0).sub(1.0);
    const ndcY = float(1.0).sub(py.toFloat().add(0.5).div(ctx.uScreenSize.y).mul(2.0));
    return normalize(
      ctx.uCamForward
        .add(ctx.uCamRight.mul(ndcX.mul(ctx.uAspect).mul(ctx.uTanHalfFov)))
        .add(ctx.uCamUp.mul(ndcY.mul(ctx.uTanHalfFov))),
    );
  };

  return Fn(() => {
    const px = glossyPass
      ? globalId.x.mul(uint(2)).add(ctx.uGlossySampleOffset.x.toUint())
      : globalId.x;
    const py = glossyPass
      ? globalId.y.mul(uint(2)).add(ctx.uGlossySampleOffset.y.toUint())
      : globalId.y;

    If(px.lessThan(ctx.uScreenSize.x.toUint()).and(py.lessThan(ctx.uScreenSize.y.toUint())), () => {
      const pix = ivec2(px.toInt(), py.toInt());
      const traceReflection = uint(0).toVar();
      const reflOrigin = vec3(0.0).toVar();
      const reflDir = vec3(0.0, 1.0, 0.0).toVar();
      // 1 when the reflection is sharp enough to show the discs of the Sun and the Moon themselves
      const reflDiscGain = float(0.0).toVar();
      const glossy = float(0.0).toVar();

      if (glossyPass) {
        // Glass is never glossy, so sky/rough pixels skip full-res G-Buffer normal/worldPos loads
        If(textureLoad(gAlbedoTex, pix).w.greaterThanEqual(0.05), () => {
          const normalSample = textureLoad(gNormalTex, pix);
          const roughness = clamp(normalSample.w, float(0.0), float(1.0));
          If(
            roughness
              .greaterThanEqual(MIRROR_MAX_ROUGHNESS)
              .and(roughness.lessThan(ctx.uTraceMaxRoughness)),
            () => {
              const relPosSample = textureLoad(gWorldRelTex, pix);
              const coveredByGlass = uint(0).toVar();
              If(ctx.uHasGlass.greaterThan(0.5), () => {
                const glassSample = textureLoad(glassTex, pix);
                const opaqueDist = length(relPosSample.xyz);
                If(
                  glassSample.w.greaterThan(0.0).and(glassSample.w.lessThan(opaqueDist.sub(0.004))),
                  () => {
                    coveredByGlass.assign(uint(1));
                  },
                );
              });

              If(coveredByGlass.equal(uint(0)), () => {
                const viewDir = computeViewDir(px, py).toVar();
                const worldNormal = normalize(normalSample.xyz.mul(2.0).sub(1.0)).toVar();
                traceReflection.assign(uint(1));
                glossy.assign(1.0);
                reflOrigin.assign(relPosSample.xyz.add(ctx.uCameraPos).add(worldNormal.mul(0.02)));
                reflDir.assign(reflect(viewDir, worldNormal));

                // The R2 low-discrepancy sequence over the pixel's rays, started at a random point in each
                // pixel: every pixel's own run of samples covers the lobe evenly, so no pattern outlives the
                // accumulation. Both starts are white noise; a structured noise's pattern would show in what
                // the pixel's few rays (one every fourth frame) leave unconverged.
                const frameCycle = floor(ctx.uGlossyFrame.div(GLOSSY_BLOCK_OFFSETS.length)).mod(
                  float(1024.0),
                );
                const startX = pixelNoise2(px.toFloat(), py.toFloat()).y;
                const startY = fract(
                  sin(px.toFloat().mul(39.3468).add(py.toFloat().mul(11.1352))).mul(24634.6345),
                );
                const u1 = fract(startX.add(frameCycle.mul(0.7548776662)));
                const u2 = fract(startY.add(frameCycle.mul(0.569840291)));

                // A microfacet normal drawn from the GGX distribution of normals visible from the viewer
                // (Heitz 2018, "Sampling the GGX Distribution of Visible Normals"), in the surface's frame
                const upRef = select(
                  abs(worldNormal.y).lessThan(0.92),
                  vec3(0.0, 1.0, 0.0),
                  vec3(1.0, 0.0, 0.0),
                );
                const tangent = normalize(cross(upRef, worldNormal)).toVar();
                const bitangent = cross(worldNormal, tangent).toVar();
                const toViewer = viewDir.negate();
                const view = vec3(
                  dot(toViewer, tangent),
                  dot(toViewer, bitangent),
                  max(dot(toViewer, worldNormal), float(1e-3)),
                );
                const alpha = roughness.mul(roughness);
                const stretched = normalize(
                  vec3(view.x.mul(alpha), view.y.mul(alpha), view.z),
                ).toVar();
                const lenSq = stretched.x.mul(stretched.x).add(stretched.y.mul(stretched.y));
                const t1 = select(
                  lenSq.greaterThan(1e-8),
                  vec3(stretched.y.negate(), stretched.x, 0.0).div(sqrt(max(lenSq, float(1e-8)))),
                  vec3(1.0, 0.0, 0.0),
                ).toVar();
                const t2 = cross(stretched, t1);
                const radius = sqrt(u1);
                const phi = u2.mul(6.2831853);
                const p1 = radius.mul(cos(phi)).toVar();
                const s = stretched.z.add(1.0).mul(0.5);
                const p2 = mix(
                  sqrt(max(float(1.0).sub(p1.mul(p1)), float(0.0))),
                  radius.mul(sin(phi)),
                  s,
                );
                const onHemisphere = t1
                  .mul(p1)
                  .add(t2.mul(p2))
                  .add(
                    stretched.mul(
                      sqrt(max(float(1.0).sub(p1.mul(p1)).sub(p2.mul(p2)), float(0.0))),
                    ),
                  );
                const facet = normalize(
                  vec3(
                    onHemisphere.x.mul(alpha),
                    onHemisphere.y.mul(alpha),
                    max(onHemisphere.z, float(0.0)),
                  ),
                );
                const facetWorld = tangent
                  .mul(facet.x)
                  .add(bitangent.mul(facet.y))
                  .add(worldNormal.mul(facet.z));
                const sampled = reflect(viewDir, facetWorld);
                // A direction that ends up under the surface keeps the mirror direction
                If(dot(sampled, worldNormal).greaterThan(0.01), () => {
                  reflDir.assign(sampled);
                });
              });
            },
          );
        });
      } else {
        const isSurface = textureLoad(gAlbedoTex, pix).w.greaterThanEqual(0.05);
        const relPosLoaded = uint(0).toVar();
        const relPosVec = vec3(0.0).toVar();
        const viewDir = vec3(0.0, 0.0, -1.0).toVar();
        const viewDirReady = uint(0).toVar();
        const ensureViewDir = () => {
          If(viewDirReady.equal(uint(0)), () => {
            viewDir.assign(computeViewDir(px, py));
            viewDirReady.assign(uint(1));
          });
        };

        If(isSurface, () => {
          const normalSample = textureLoad(gNormalTex, pix);
          const roughness = clamp(normalSample.w, float(0.0), float(1.0));
          If(roughness.lessThan(ctx.uTraceMaxRoughness), () => {
            If(roughness.lessThan(MIRROR_MAX_ROUGHNESS), () => {
              ensureViewDir();
              const worldNormal = normalize(normalSample.xyz.mul(2.0).sub(1.0));
              const relSample = textureLoad(gWorldRelTex, pix).xyz;
              relPosVec.assign(relSample);
              relPosLoaded.assign(uint(1));
              traceReflection.assign(uint(1));
              reflOrigin.assign(relSample.add(ctx.uCameraPos).add(worldNormal.mul(0.02)));
              reflDir.assign(reflect(viewDir, worldNormal));
              reflDiscGain.assign(1.0);
            }).Else(() => {
              glossy.assign(1.0);
            });
          });
        });

        // The nearest glass surface in front of the opaque one takes the ray over
        If(ctx.uHasGlass.greaterThan(0.5), () => {
          const glassSample = textureLoad(glassTex, pix);
          If(glassSample.w.greaterThan(0.0), () => {
            const opaqueDist = float(1e9).toVar();
            If(isSurface, () => {
              If(relPosLoaded.equal(uint(0)), () => {
                relPosVec.assign(textureLoad(gWorldRelTex, pix).xyz);
              });
              opaqueDist.assign(length(relPosVec));
            });
            If(glassSample.w.lessThan(opaqueDist.sub(0.004)), () => {
              ensureViewDir();
              const glassNormal = normalize(glassSample.xyz);
              traceReflection.assign(uint(1));
              reflOrigin.assign(
                ctx.uCameraPos.add(viewDir.mul(glassSample.w)).add(glassNormal.mul(0.02)),
              );
              reflDir.assign(reflect(viewDir, glassNormal));
              reflDiscGain.assign(1.0);
              glossy.assign(0.0);
            });
          });
        });
      }

      const result = vec4(0.0).toVar();
      if (glossyPass) {
        If(glossy.lessThan(0.5), () => {
          traceReflection.assign(uint(0));
        });
      } else {
        If(glossy.greaterThan(0.5), () => {
          traceReflection.assign(uint(0));
          result.assign(vec4(0.0, 0.0, 0.0, -GLOSSY_PENDING_DISTANCE));
        });
      }
      If(traceReflection.equal(uint(1)), () => {
        const rayDir = normalize(reflDir);
        const reflHit = traceRay(reflOrigin, rayDir, float(REFLECTION_RAY_RANGE), 160);
        const reflRadiance = vec3(0.0).toVar();
        const reflDist = float(REFLECTION_RAY_RANGE).toVar();
        If(reflHit.hitMat.equal(uint(0)), () => {
          If(reflHit.escapedSky.equal(uint(1)), () => {
            // A glossy ray gets the sky without the discs: the Sun's highlight on a glossy finish is the
            // analytic one, and a disc met by one ray in thousands would only be a firefly
            reflRadiance.assign(ctx.sky.skyRadiance(rayDir, ctx.uPixelAngle, reflDiscGain));
            reflDist.assign(REFLECTION_SKY_DISTANCE);
          });
        }).Else(() => {
          const hitMat0 = ctx.materialProp(reflHit.hitMat, 0);
          const hitMat1 = ctx.materialProp(reflHit.hitMat, 1);
          const hitSurface = reflOrigin.add(rayDir.mul(reflHit.hitDist));
          const hitPos = hitSurface.add(reflHit.hitNormal.mul(0.08));
          const hitNDotS = max(float(0.0), dot(reflHit.hitNormal, ctx.uSunDir));
          const hitSun = vec3(0.0).toVar();
          If(hitNDotS.greaterThan(0.01), () => {
            const hitVis = traceVisibilityRay(hitPos, ctx.uSunDir, float(72.0), 128);
            If(hitVis.clear.equal(uint(1)), () => {
              hitSun.assign(
                ctx.uSunColor
                  .mul(hitNDotS)
                  .mul(hitVis.transmittance)
                  .mul(cloudSunShadow(ctx, hitPos)),
              );
            });
          });
          const hitGi = sampleProbeCache(hitPos, reflHit.hitNormal, LUMEN_PROBE_SAMPLE_CONFIG);
          // A glossy ray leaves out the glow of a light's fixture (glowOnly) as it does the Sun's disc: on a
          // glossy finish that light's highlight is the analytic one
          const hitEmission = select(
            reflDiscGain.greaterThan(0.5),
            hitMat1.xyz,
            hitMat1.xyz.mul(ctx.materialProp(reflHit.hitMat, 3).z),
          );
          const baseRad = hitEmission.add(hitMat0.xyz.mul(hitSun.add(hitGi))).toVar();
          if (glossyPass) {
            const localLit = sampleOneLocalLight(
              { position: hitSurface, normal: reflHit.hitNormal, shadowOrigin: hitPos },
              localLightPickNoise(py.mul(ctx.uScreenSize.x.toUint()).add(px), ctx.uGlossyFrame),
              LOCAL_LIGHT_GI_SHADOW_STEPS,
              {
                albedo: hitMat0.xyz.mul(reflHit.transmittance),
                headroomLuma: float(GLOSSY_RAY_LUMINANCE_MAX).sub(
                  dot(baseRad.mul(reflHit.transmittance), vec3(0.2126, 0.7152, 0.0722)),
                ),
              },
            );
            reflRadiance.assign(baseRad.add(hitMat0.xyz.mul(localLit)));
          } else {
            const localSum = vec3(0.0).toVar();
            forEachLocalLight(
              { position: hitSurface, normal: reflHit.hitNormal, shadowOrigin: hitPos },
              LOCAL_LIGHT_GI_SHADOW_STEPS,
              (s, lit) => {
                localSum.addAssign(lit.mul(s.nDotL));
              },
            );
            reflRadiance.assign(baseRad.add(hitMat0.xyz.mul(localSum)));
          }
          reflDist.assign(max(reflHit.hitDist, float(1e-3)));
        });
        const radiance = reflRadiance.mul(reflHit.transmittance).toVar();
        if (glossyPass) {
          // One ray stands for the whole lobe, so a small bright patch it happens to meet is capped
          const luminance = dot(radiance, vec3(0.2126, 0.7152, 0.0722));
          radiance.mulAssign(
            min(float(1.0), float(GLOSSY_RAY_LUMINANCE_MAX).div(max(luminance, float(1e-4)))),
          );
        }
        result.assign(vec4(radiance, select(glossy.greaterThan(0.5), reflDist.negate(), reflDist)));
      });

      if (glossyPass) {
        // Every other pixel keeps what the mirror pass wrote
        If(glossy.greaterThan(0.5), () => {
          textureStore(reflectionWriteTex, uvec2(px, py), result).toWriteOnly();
        });
      } else {
        textureStore(reflectionWriteTex, uvec2(px, py), result).toWriteOnly();
      }
    });
  });
}

/**
 * Spatial filter of the glossy reflection rays, before they are accumulated over time. Only one pixel of each
 * 2x2 block was traced this frame, so each glossy pixel gathers from the traced pixel of its own block and of
 * a few blocks scattered over the footprint its lobe covers on screen, which grows with the roughness and with
 * how far the ray went, and is rotated every frame. Neighbours count by how alike their surface is. A glossy
 * pixel that finds nothing stays pending; every other pixel is copied through.
 */
export function createReflectionFilterComputeFn(
  ctx: LumenPassContext,
  inputTex: StorageTexture,
  outputTex: StorageTexture,
) {
  const gNormalTex = ctx.gbuffer.textures[1];
  const gWorldRelTex = ctx.gbuffer.textures[2];

  return Fn(() => {
    const px = globalId.x;
    const py = globalId.y;

    If(px.lessThan(ctx.uScreenSize.x.toUint()).and(py.lessThan(ctx.uScreenSize.y.toUint())), () => {
      const pix = ivec2(px.toInt(), py.toInt());
      const center = textureLoad(inputTex, pix);
      const result = center.toVar();

      If(center.w.lessThan(0.0), () => {
        const normalSample = textureLoad(gNormalTex, pix);
        const cNormal = normalize(normalSample.xyz.mul(2.0).sub(1.0)).toVar();
        const cRoughness = normalSample.w;
        const cRel = textureLoad(gWorldRelTex, pix).xyz.toVar();
        const viewDist = length(cRel);
        const maxX = ctx.uScreenSize.x.sub(1.0);
        const maxY = ctx.uScreenSize.y.sub(1.0);

        const sum = vec3(0.0).toVar();
        const sumDist = float(0.0).toVar();
        const sumW = float(0.0).toVar();
        // Adds the pixel at (cx, cy), if it was traced this frame, with its weight scaled by `scale`
        const addTraced = (cx: Node<'float'>, cy: Node<'float'>, scale: Node<'float'>) => {
          const tc = ivec2(
            clamp(cx, float(0.0), maxX).toInt(),
            clamp(cy, float(0.0), maxY).toInt(),
          );
          const tap = textureLoad(inputTex, tc);
          If(tap.w.lessThan(0.0).and(tap.w.greaterThan(-GLOSSY_PENDING_THRESHOLD)), () => {
            const tNormalSample = textureLoad(gNormalTex, tc);
            const tNormal = normalize(tNormalSample.xyz.mul(2.0).sub(1.0));
            const tRel = textureLoad(gWorldRelTex, tc).xyz;
            const planeDist = abs(dot(cNormal, tRel.sub(cRel)));
            // A tap off the reflector's plane shows another surface's reflection: however small its
            // weight, it would be all the pixel gets once normalised if nothing else were found
            If(planeDist.lessThan(viewDist.mul(0.01).add(0.06)), () => {
              const wPlane = float(1.0).div(float(1.0).add(planeDist.mul(planeDist).mul(220.0)));
              const wNormal = pow16(max(float(0.0), dot(cNormal, tNormal)));
              const roughDiff = tNormalSample.w.sub(cRoughness).mul(20.0);
              const wRough = float(1.0).div(float(1.0).add(roughDiff.mul(roughDiff)));
              const w = wPlane.mul(wNormal).mul(wRough).mul(scale);
              sum.addAssign(tap.xyz.mul(w));
              sumDist.addAssign(min(tap.w.negate(), float(REFLECTION_RAY_RANGE)).mul(w));
              sumW.addAssign(w);
            });
          });
        };
        // Adds the pixel traced this frame in the 2x2 block that holds (tx, ty)
        const addBlock = (tx: Node<'float'>, ty: Node<'float'>) => {
          addTraced(
            floor(tx.mul(0.5)).mul(2.0).add(ctx.uGlossySampleOffset.x),
            floor(ty.mul(0.5)).mul(2.0).add(ctx.uGlossySampleOffset.y),
            float(1.0),
          );
        };

        // First the traced pixels nearest to this one; their rays tell how far the reflection is, which sets
        // the footprint. They lie on a lattice of spacing 2 that moves every frame, and are interpolated
        // bilinearly: taking the one of the pixel's own block would give its four pixels the same four rays
        // over four frames, and a smooth reflection would accumulate into 2x2 steps.
        const baseX = floor(px.toFloat().sub(ctx.uGlossySampleOffset.x).mul(0.5))
          .mul(2.0)
          .add(ctx.uGlossySampleOffset.x)
          .toVar();
        const baseY = floor(py.toFloat().sub(ctx.uGlossySampleOffset.y).mul(0.5))
          .mul(2.0)
          .add(ctx.uGlossySampleOffset.y)
          .toVar();
        // 0 on a traced column (row), 0.5 halfway between two
        const fx = px.toFloat().sub(baseX).mul(0.5).toVar();
        const fy = py.toFloat().sub(baseY).mul(0.5).toVar();
        addTraced(baseX, baseY, float(1.0).sub(fx).mul(float(1.0).sub(fy)));
        If(fx.greaterThan(0.25), () => {
          addTraced(baseX.add(2.0), baseY, fx.mul(float(1.0).sub(fy)));
        });
        If(fy.greaterThan(0.25), () => {
          addTraced(baseX, baseY.add(2.0), float(1.0).sub(fx).mul(fy));
        });
        If(fx.greaterThan(0.25).and(fy.greaterThan(0.25)), () => {
          addTraced(baseX.add(2.0), baseY.add(2.0), fx.mul(fy));
        });
        const hitDist = select(
          sumW.greaterThan(1e-3),
          sumDist.div(max(sumW, float(1e-3))),
          float(1.0),
        );

        // Radius on screen of the lobe's footprint at the reflected point, seen from the camera
        const alpha = cRoughness.mul(cRoughness);
        const radiusPx = min(
          alpha
            .mul(GLOSSY_FILTER_LOBE_SCALE)
            .mul(hitDist)
            .div(viewDist.add(hitDist))
            .div(ctx.uPixelAngle),
          float(GLOSSY_FILTER_MAX_RADIUS_PX),
        ).toVar();

        If(radiusPx.greaterThan(0.75), () => {
          const rotation = fract(
            pixelNoise2(px.toFloat(), py.toFloat()).y.add(
              ctx.uGlossyFrame.mod(float(1024.0)).mul(0.61803399),
            ),
          ).mul(6.2831853);
          for (let k = 0; k < GLOSSY_FILTER_TAPS; k++) {
            // Vogel spiral: even coverage of the disc for any tap count
            const r = Math.sqrt((k + 0.5) / GLOSSY_FILTER_TAPS);
            const angle = rotation.add(k * 2.39996323);
            const tx = px.toFloat().add(cos(angle).mul(radiusPx.mul(r)));
            const ty = py.toFloat().add(sin(angle).mul(radiusPx.mul(r)));
            If(
              tx
                .greaterThanEqual(0.0)
                .and(tx.lessThanEqual(maxX))
                .and(ty.greaterThanEqual(0.0))
                .and(ty.lessThanEqual(maxY)),
              () => {
                addBlock(tx, ty);
              },
            );
          }
        });

        result.assign(
          select(
            sumW.greaterThan(1e-3),
            vec4(sum.div(max(sumW, float(1e-3))), sumDist.div(max(sumW, float(1e-3))).negate()),
            vec4(0.0, 0.0, 0.0, -GLOSSY_PENDING_DISTANCE),
          ),
        );
      });

      textureStore(outputTex, uvec2(px, py), result).toWriteOnly();
    });
  });
}

/**
 * Temporal accumulation of the filtered glossy reflections. A reflection moves on screen like the image
 * behind the surface, not like the surface, so last frame's value is looked up where the reflected point's
 * virtual image was (the surface point pushed along the view ray by the ray's length); rougher finishes, whose
 * reflection is too blurred to have an image, lean toward where the surface itself was. The history is kept
 * only where last frame showed the same reflector and is cut short while the world is being edited
 * (`uReflectionMaxHistory`).
 *
 * The history is not clamped to the pixel's neighbourhood: with one ray per 2x2 block that neighbourhood is so
 * noisy that the clamp kept dragging the history back to this frame's noise. Instead a short history follows
 * the reflection within a few frames, and the long one is held within a few of the short one's own standard
 * deviations of it (fewer while the reflection moves on screen, see `GLOSSY_ANTI_LAG_SIGMAS`): a reflection
 * that really changes is followed quickly, a still one keeps accumulating.
 *
 * A glossy pixel the filter found nothing for this frame keeps its history as it is. Writes the next history
 * only; the post-blur pass resolves it for the composite.
 */
export function createReflectionTemporalComputeFn(
  ctx: LumenPassContext,
  filteredTex: StorageTexture,
  history: ReflectionHistory,
  write: ReflectionHistory,
) {
  const gNormalTex = ctx.gbuffer.textures[1];
  const gWorldRelTex = ctx.gbuffer.textures[2];
  const gVelocityTex = ctx.gbuffer.textures[3];
  const luma = (c: Node<'vec3'>) => dot(c, vec3(0.2126, 0.7152, 0.0722));

  return Fn(() => {
    const px = globalId.x;
    const py = globalId.y;

    If(px.lessThan(ctx.uScreenSize.x.toUint()).and(py.lessThan(ctx.uScreenSize.y.toUint())), () => {
      const pix = ivec2(px.toInt(), py.toInt());
      const current = textureLoad(filteredTex, pix);
      If(current.w.greaterThanEqual(0.0), () => {
        textureStore(write.surface, uvec2(px, py), vec4(0.0)).toWriteOnly();
      }).Else(() => {
        const normalSample = textureLoad(gNormalTex, pix);
        const worldNormal = normalize(normalSample.xyz.mul(2.0).sub(1.0)).toVar();
        const roughness = normalSample.w;
        const rel = textureLoad(gWorldRelTex, pix).xyz.toVar();
        const worldPos = rel.add(ctx.uCameraPos);
        const viewDist = length(rel);
        // 0 where the filter found no ray for the pixel this frame
        const hasCurrent = select(
          current.w.greaterThan(-GLOSSY_PENDING_THRESHOLD),
          float(1.0),
          float(0.0),
        ).toVar();
        const hitDist = current.w.negate().mul(hasCurrent).toVar();
        const maxX = ctx.uScreenSize.x.sub(1.0);
        const maxY = ctx.uScreenSize.y.sub(1.0);

        // Where the surface was last frame, from its motion vector
        const ndcX = px.toFloat().add(0.5).div(ctx.uScreenSize.x).mul(2.0).sub(1.0);
        const ndcY = float(1.0).sub(py.toFloat().add(0.5).div(ctx.uScreenSize.y).mul(2.0));
        const velocity = textureLoad(gVelocityTex, pix).xy;
        const surfacePrev = vec2(
          ndcX.sub(velocity.x).mul(0.5).add(0.5).mul(ctx.uScreenSize.x),
          float(0.5).sub(ndcY.sub(velocity.y).mul(0.5)).mul(ctx.uScreenSize.y),
        );
        // Where the virtual image of the reflected point was, through last frame's camera. It lies on the
        // exact view ray through the pixel's centre: the G-buffer position, rounded to half precision per
        // axis, is off that ray by up to a few tenths of a pixel, and a still camera would then resample the
        // history by that offset every frame
        const viewDir = normalize(
          ctx.uCamForward
            .add(ctx.uCamRight.mul(ndcX.mul(ctx.uAspect).mul(ctx.uTanHalfFov)))
            .add(ctx.uCamUp.mul(ndcY.mul(ctx.uTanHalfFov))),
        );
        const virtualPoint = ctx.uCameraPos
          .add(viewDir.mul(viewDist.add(hitDist)))
          .sub(ctx.uPrevCameraPos);
        const virtualDepth = max(dot(virtualPoint, ctx.uPrevCamForward), float(1e-3));
        const virtualPrev = vec2(
          dot(virtualPoint, ctx.uPrevCamRight)
            .div(virtualDepth.mul(ctx.uPrevAspect).mul(ctx.uPrevTanHalfFov))
            .mul(0.5)
            .add(0.5)
            .mul(ctx.uScreenSize.x),
          float(0.5)
            .sub(
              dot(virtualPoint, ctx.uPrevCamUp).div(virtualDepth.mul(ctx.uPrevTanHalfFov)).mul(0.5),
            )
            .mul(ctx.uScreenSize.y),
        );
        const glossiness = smoothstep(
          float(MIRROR_MAX_ROUGHNESS),
          float(REFLECTION_TRACE_MAX_ROUGHNESS),
          roughness,
        ).toVar();
        // Without a ray this frame there is no ray length to place the virtual image by
        const prevPix = mix(virtualPrev, surfacePrev, max(glossiness, float(1.0).sub(hasCurrent)))
          .sub(0.5)
          .toVar();

        const sumRadiance = vec3(0.0).toVar();
        const sumLength = float(0.0).toVar();
        const sumHitDist = float(0.0).toVar();
        const sumMoments = vec4(0.0).toVar();
        const sumW = float(0.0).toVar();

        If(
          prevPix.x
            .greaterThanEqual(-0.5)
            .and(prevPix.x.lessThanEqual(maxX.add(0.5)))
            .and(prevPix.y.greaterThanEqual(-0.5))
            .and(prevPix.y.lessThanEqual(maxY.add(0.5)))
            .and(ctx.uFrameIndex.greaterThan(1.0))
            .and(ctx.uResetScreenHistory.equal(0)),
          () => {
            const bx0 = floor(clamp(prevPix.x, float(0.0), maxX));
            const by0 = floor(clamp(prevPix.y, float(0.0), maxY));
            const bx1 = min(maxX, bx0.add(1.0));
            const by1 = min(maxY, by0.add(1.0));
            const fx = clamp(prevPix.x.sub(bx0), float(0.0), float(1.0));
            const fy = clamp(prevPix.y.sub(by0), float(0.0), float(1.0));

            const evalTap = (txF: Node<'float'>, tyF: Node<'float'>, biW: Node<'float'>) => {
              const tc = ivec2(txF.toInt(), tyF.toInt());
              const surface = textureLoad(history.surface, tc);
              // x = distance from the camera, y = ray length, z = roughness, w = 1 where glossy
              If(surface.w.greaterThan(0.5), () => {
                // The tap must lie on the reflector's plane: the virtual image moves across the reflector,
                // so the tap is another point of it, not this one
                const tapNdcX = txF.add(0.5).div(ctx.uScreenSize.x).mul(2.0).sub(1.0);
                const tapNdcY = float(1.0).sub(tyF.add(0.5).div(ctx.uScreenSize.y).mul(2.0));
                const tapDir = normalize(
                  ctx.uPrevCamForward
                    .add(
                      ctx.uPrevCamRight.mul(tapNdcX.mul(ctx.uPrevAspect).mul(ctx.uPrevTanHalfFov)),
                    )
                    .add(ctx.uPrevCamUp.mul(tapNdcY.mul(ctx.uPrevTanHalfFov))),
                );
                const tapPos = ctx.uPrevCameraPos.add(tapDir.mul(surface.x));
                const planeErr = abs(dot(worldNormal, tapPos.sub(worldPos)));
                const roughErr = abs(surface.z.sub(roughness));
                const prevNormal = decodeGlossyNormal(surface.w);
                If(
                  planeErr
                    .lessThan(viewDist.mul(0.01).add(0.06))
                    .and(roughErr.lessThan(0.04))
                    .and(dot(prevNormal, worldNormal).greaterThan(0.85)),
                  () => {
                    const radiance = textureLoad(history.radiance, tc);
                    const w = max(biW, float(1e-4));
                    sumRadiance.addAssign(radiance.xyz.mul(w));
                    sumLength.addAssign(radiance.w.mul(w));
                    sumHitDist.addAssign(surface.y.mul(w));
                    sumMoments.addAssign(textureLoad(history.moments, tc).mul(w));
                    sumW.addAssign(w);
                  },
                );
              });
            };
            const fx0 = float(1.0).sub(fx);
            const fy0 = float(1.0).sub(fy);
            evalTap(bx0, by0, fx0.mul(fy0));
            evalTap(bx1, by0, fx.mul(fy0));
            evalTap(bx0, by1, fx0.mul(fy));
            evalTap(bx1, by1, fx.mul(fy));
          },
        );

        const currentLuma = luma(current.xyz).toVar();
        const outRadiance = current.xyz.toVar();
        const outLength = float(1.0).toVar();
        const outHitDist = hitDist.toVar();
        const outFast = current.xyz.toVar();
        // With no history the spread of what one frame brings in is unknown. Taken to be as large as the
        // value itself, it leaves the long history free until a few frames have measured it.
        const outDeviation = currentLuma.toVar();
        const hasResult = hasCurrent.toVar();
        If(sumW.greaterThan(0.01), () => {
          const invW = float(1.0).div(sumW);
          const prevRadiance = sumRadiance.mul(invW).toVar();
          const prevLength = sumLength.mul(invW);
          const prevHitDist = sumHitDist.mul(invW);
          const prevMoments = sumMoments.mul(invW).toVar();
          If(hasCurrent.greaterThan(0.5), () => {
            const nextLength = min(
              min(float(GLOSSY_HISTORY_MAX_FRAMES), ctx.uReflectionMaxHistory),
              prevLength.add(1.0),
            ).toVar();
            const blend = float(1.0).div(nextLength);
            // A ray that met a small bright patch would otherwise linger in the long history for dozens of
            // frames: a value brighter than the short history by more than `GLOSSY_FIREFLY_SIGMAS` of the
            // measured spread is scaled down to that bound. A real brightening still gets through within a
            // few frames, as each one it lets in widens the measured spread.
            const fastLuma = luma(prevMoments.xyz);
            const ceiling = fastLuma
              .add(prevMoments.w.mul(GLOSSY_FIREFLY_SIGMAS))
              .add(fastLuma.mul(0.05))
              .add(1e-4);
            const kept = current.xyz
              .mul(min(float(1.0), ceiling.div(max(currentLuma, float(1e-6)))))
              .toVar();
            const slow = mix(prevRadiance, kept, blend).toVar();
            const fastBlend = max(blend, float(1 / GLOSSY_FAST_HISTORY_FRAMES)).toVar();
            const fast = mix(prevMoments.xyz, kept, fastBlend).toVar();
            // Measured around the short history, which a real change moves within a few frames, so the change
            // inflates the measured spread only briefly
            const delta = luma(kept).sub(fastLuma);
            const variance = mix(
              prevMoments.w.mul(prevMoments.w),
              delta.mul(delta),
              max(blend, float(1 / GLOSSY_VARIANCE_FRAMES)),
            ).toVar();
            // An exponential average with weight a varies by a / (2 - a) of the variance of its input
            const fastSpread = sqrt(variance.mul(fastBlend).div(float(2.0).sub(fastBlend)));
            // How far the reflection moved on screen since last frame
            const motionPx = length(
              prevPix.add(0.5).sub(vec2(px.toFloat().add(0.5), py.toFloat().add(0.5))),
            );
            const sigmas = mix(
              float(GLOSSY_ANTI_LAG_SIGMAS_STILL),
              float(GLOSSY_ANTI_LAG_SIGMAS),
              clamp(motionPx.div(GLOSSY_ANTI_LAG_MOTION_PX), float(0.0), float(1.0)),
            );
            const window = fastSpread.mul(sigmas).add(luma(fast).mul(0.01)).add(1e-4);
            const excess = abs(luma(slow).sub(luma(fast)))
              .div(window)
              .toVar();
            If(excess.greaterThan(1.0), () => {
              // The reflection changed: the long history goes to the edge of the window and is shortened, so
              // it settles on the new value sooner
              slow.assign(mix(fast, slow, float(1.0).div(excess)));
              nextLength.assign(max(nextLength.div(excess), float(GLOSSY_FAST_HISTORY_FRAMES)));
            });
            outRadiance.assign(slow);
            outLength.assign(nextLength);
            outFast.assign(fast);
            outDeviation.assign(sqrt(variance));
            outHitDist.assign(mix(prevHitDist, hitDist, max(blend, float(0.2))));
          }).Else(() => {
            outRadiance.assign(prevRadiance);
            outLength.assign(prevLength);
            outHitDist.assign(prevHitDist);
            outFast.assign(prevMoments.xyz);
            outDeviation.assign(prevMoments.w);
            hasResult.assign(1.0);
          });
        });

        // With neither a ray nor a history the pixel has no reflection yet; the composite then gives it
        // what a rough finish reflects
        If(hasResult.greaterThan(0.5), () => {
          textureStore(write.radiance, uvec2(px, py), vec4(outRadiance, outLength)).toWriteOnly();
          textureStore(
            write.surface,
            uvec2(px, py),
            vec4(viewDist, outHitDist, roughness, encodeGlossyNormal(worldNormal)),
          ).toWriteOnly();
          textureStore(write.moments, uvec2(px, py), vec4(outFast, outDeviation)).toWriteOnly();
        }).Else(() => {
          textureStore(write.surface, uvec2(px, py), vec4(0.0)).toWriteOnly();
        });
      });
    });
  });
}

/**
 * Light spatial blur of the accumulated glossy reflections, which resolves them for the composite. Its radius
 * is a fraction of the spatial filter's and shrinks as the history grows; the taps are rotated per pixel but
 * not per frame, so the blur adds no flicker of its own. Taps count by how close they lie to the pixel's plane
 * and how alike their roughness and normal are, their positions rebuilt from the history's view distance and
 * their normals from its surface flag. Writes the glossy
 * pixels of the reflection texture; every other pixel keeps what the trace pass wrote there.
 */
export function createReflectionPostBlurComputeFn(
  ctx: LumenPassContext,
  filteredTex: StorageTexture,
  history: ReflectionHistory,
) {
  const gNormalTex = ctx.gbuffer.textures[1];
  // Direction from the camera through pixel (x, y)
  const viewRay = (x: Node<'float'>, y: Node<'float'>) => {
    const ndcX = x.add(0.5).div(ctx.uScreenSize.x).mul(2.0).sub(1.0);
    const ndcY = float(1.0).sub(y.add(0.5).div(ctx.uScreenSize.y).mul(2.0));
    return normalize(
      ctx.uCamForward
        .add(ctx.uCamRight.mul(ndcX.mul(ctx.uAspect).mul(ctx.uTanHalfFov)))
        .add(ctx.uCamUp.mul(ndcY.mul(ctx.uTanHalfFov))),
    );
  };

  return Fn(() => {
    const px = globalId.x;
    const py = globalId.y;

    If(px.lessThan(ctx.uScreenSize.x.toUint()).and(py.lessThan(ctx.uScreenSize.y.toUint())), () => {
      const pix = ivec2(px.toInt(), py.toInt());
      // Glossy pixels are the ones the filter pass wrote a glossy value (a < 0) for
      If(textureLoad(filteredTex, pix).w.lessThan(0.0), () => {
        const surface = textureLoad(history.surface, pix);
        const result = vec4(0.0).toVar();
        If(surface.w.greaterThan(0.5), () => {
          const center = textureLoad(history.radiance, pix);
          const normal = normalize(textureLoad(gNormalTex, pix).xyz.mul(2.0).sub(1.0)).toVar();
          const viewDist = surface.x;
          const hitDist = surface.y;
          const roughness = surface.z;
          const rel = viewRay(px.toFloat(), py.toFloat()).mul(viewDist).toVar();
          const alpha = roughness.mul(roughness);
          const radiusPx = min(
            alpha
              .mul(GLOSSY_FILTER_LOBE_SCALE)
              .mul(hitDist)
              .div(viewDist.add(hitDist))
              .div(ctx.uPixelAngle),
            float(GLOSSY_FILTER_MAX_RADIUS_PX),
          )
            .mul(GLOSSY_POST_BLUR_RADIUS_SCALE)
            .mul(
              clamp(
                sqrt(float(GLOSSY_POST_BLUR_FULL_FRAMES).div(max(center.w, float(1.0)))),
                float(0.5),
                float(1.0),
              ),
            )
            .toVar();
          const sum = center.xyz.toVar();
          const sumW = float(1.0).toVar();

          If(radiusPx.greaterThan(0.75), () => {
            const maxX = ctx.uScreenSize.x.sub(1.0);
            const maxY = ctx.uScreenSize.y.sub(1.0);
            // White noise: the structured noise's pattern would stay on screen, the rotation being fixed
            const rotation = pixelNoise2(px.toFloat(), py.toFloat()).y.mul(6.2831853);
            for (let k = 0; k < GLOSSY_POST_BLUR_TAPS; k++) {
              // Vogel spiral: even coverage of the disc for any tap count
              const r = Math.sqrt((k + 0.5) / GLOSSY_POST_BLUR_TAPS);
              const angle = rotation.add(k * 2.39996323);
              const tx = floor(
                px
                  .toFloat()
                  .add(0.5)
                  .add(cos(angle).mul(radiusPx.mul(r))),
              );
              const ty = floor(
                py
                  .toFloat()
                  .add(0.5)
                  .add(sin(angle).mul(radiusPx.mul(r))),
              );
              If(
                tx
                  .greaterThanEqual(0.0)
                  .and(tx.lessThanEqual(maxX))
                  .and(ty.greaterThanEqual(0.0))
                  .and(ty.lessThanEqual(maxY)),
                () => {
                  const tc = ivec2(tx.toInt(), ty.toInt());
                  const tapSurface = textureLoad(history.surface, tc);
                  If(tapSurface.w.greaterThan(0.5), () => {
                    const tapRel = viewRay(tx, ty).mul(tapSurface.x);
                    const planeDist = abs(dot(normal, tapRel.sub(rel)));
                    const wPlane = float(1.0).div(
                      float(1.0).add(planeDist.mul(planeDist).mul(220.0)),
                    );
                    const roughDiff = tapSurface.z.sub(roughness).mul(20.0);
                    const wRough = float(1.0).div(float(1.0).add(roughDiff.mul(roughDiff)));
                    // Across an edge the other face lies close to this one's plane but shows another
                    // reflection
                    const wNormal = pow16(
                      max(float(0.0), dot(normal, decodeGlossyNormal(tapSurface.w))),
                    );
                    const w = wPlane.mul(wRough).mul(wNormal);
                    sum.addAssign(textureLoad(history.radiance, tc).xyz.mul(w));
                    sumW.addAssign(w);
                  });
                },
              );
            }
          });
          // a > 0: the pixel has a reflection (see `reflectionTex`)
          result.assign(vec4(sum.div(sumW), 1.0));
        });
        textureStore(ctx.reflectionTex, uvec2(px, py), result).toWriteOnly();
      });
    });
  });
}
