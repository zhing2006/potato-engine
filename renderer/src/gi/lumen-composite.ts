import {
  abs,
  clamp,
  dot,
  Fn,
  float,
  floor,
  fract,
  If,
  int,
  ivec2,
  Loop,
  length,
  log,
  max,
  min,
  mix,
  mrt,
  normalize,
  output,
  positionGeometry,
  positionWorld,
  pow,
  property,
  reflect,
  screenCoordinate,
  select,
  smoothstep,
  sqrt,
  step,
  texture,
  textureLoad,
  uint,
  vec3,
  vec4,
} from 'three/tsl';
import {
  type BufferGeometry,
  InstancedMesh,
  Matrix4,
  MeshBasicNodeMaterial,
  type Node,
  QuadMesh,
  type Scene,
  SphereGeometry,
  type StorageBufferNode,
} from 'three/webgpu';
import {
  EXPOSURE_METER_HEIGHT,
  EXPOSURE_METER_LOG_BIAS,
  EXPOSURE_METER_WIDTH,
} from '../sky/auto-exposure.ts';
import { ACES_FIT } from '../sky/tone-curve.ts';
import { cloudSunShadow } from './lumen-cloud-shadow.ts';
import {
  HEIGHT_FOG_SKY_DISTANCE_METERS,
  heightFogInscatter,
  heightFogTransmittance,
} from './lumen-height-fog.ts';
import { localFogAlongRay } from './lumen-local-fog.ts';
import { LOCAL_LIGHT_SHADOW_STEPS } from './lumen-local-lights.ts';
import { nearMeshIvec2 } from './lumen-mesh-ao-passes.ts';
import { sampleMeshSunShadow } from './lumen-mesh-shadow.ts';
import { createGpuRayHelpers } from './lumen-ray-trace.ts';
import {
  DIELECTRIC_F0,
  directionalGain,
  environmentBrdf,
  type GiTextureSet,
  GLOSSY_FADE_START_ROUGHNESS,
  type LumenPassContext,
  MIRROR_MAX_ROUGHNESS,
  multiBounceAo,
  pow5,
  pow16,
  REFLECTION_TRACE_MAX_ROUGHNESS,
  SCENE_LAYER_MAX_DISTANCE,
  TONE_CURVE_TOE,
} from './lumen-types.ts';

/**
 * Final Full-Res Deferred Composite into the linear HDR target:
 * - Voxel-verified 1-pixel T-junction pinhole healing (prevents sky leaks through Greedy Meshing cracks)
 * - Physically based sky behind everything
 * - Native 1:1 full-resolution 0.1m voxel sun shadow ray, tinted by the glass it crosses, times the shadow
 *   map of the meshes
 * - 2x2 Plane-Distance Joint-Bilateral Upsample of SVGF-denoised indirect GI, dimmed by the baked vertex AO
 *   and by the occlusion of meshes
 * - Metallic/roughness shading: a GGX highlight of the Sun, the reflection the reflection pass traced for the
 *   pixel on smooth finishes, and on rough ones the light the screen GI gathered, weighted toward the side the
 *   reflection lobe looks at: the scene's bounced light by its mean direction, the prefiltered sky by the
 *   sky's visibility
 * - The nearest glass surface over the pixel, which tints what is behind it and takes over the reflection ray
 *
 * With `volumeOutputs` the quad is drawn into the three targets of `ctx.sceneLayersTarget` instead, for the
 * frames that have effect volumes to blend in (see `vfx/volume-renderer.ts`). Beside the frame it writes the
 * glass's own reflection with the distance of the glass (0 where there is none), and what the nearest pane lets
 * through with the distance of the opaque surface behind everything.
 */
export function createCompositeQuad(
  ctx: LumenPassContext,
  denoisedGi: GiTextureSet,
  cacheReadNode: StorageBufferNode<'vec4'>,
  volumeOutputs = false,
): QuadMesh {
  const denoisedGiTex = denoisedGi.total;
  const { forEachLocalLight, traceRay, traceVisibilityRay } = createGpuRayHelpers(
    ctx,
    cacheReadNode,
  );

  const gAlbedoTex = ctx.gbuffer.textures[0];
  const gNormalTex = ctx.gbuffer.textures[1];
  const gWorldRelTex = ctx.gbuffer.textures[2];
  const gVelocityTex = ctx.gbuffer.textures[3];
  const glassTex = ctx.glassTarget.texture;
  const reflectionTex = ctx.reflectionTex;

  // Written by the colour node below, read by the extra targets
  const glassReflectionOut = property('vec4', 'glassReflectionOut');
  const glassTransmittanceOut = property('vec4', 'glassTransmittanceOut');

  const mat = new MeshBasicNodeMaterial();
  mat.depthTest = false;
  mat.depthWrite = false;
  // Pin clip-space vertex node explicitly so `renderer.compileAsync(quad, quad.camera)` and
  // `renderer.render(quad, quad.camera)` share the exact same render pipeline cache key.
  mat.vertexNode = vec4(positionGeometry.xy, float(0.0), float(1.0));
  mat.colorNode = Fn(() => {
    const pix = ivec2(screenCoordinate.xy);
    const maxPixXF = ctx.uScreenSize.x.sub(1.0);
    const maxPixYF = ctx.uScreenSize.y.sub(1.0);

    const ndcX = screenCoordinate.x.div(ctx.uScreenSize.x).mul(2.0).sub(1.0);
    const ndcY = float(1.0).sub(screenCoordinate.y.div(ctx.uScreenSize.y).mul(2.0));
    const viewDir = normalize(
      ctx.uCamForward
        .add(ctx.uCamRight.mul(ndcX.mul(ctx.uAspect).mul(ctx.uTanHalfFov)))
        .add(ctx.uCamUp.mul(ndcY.mul(ctx.uTanHalfFov))),
    ).toVar();

    const albedoSample = textureLoad(gAlbedoTex, pix).toVar();
    const normalSample = vec4(0.0).toVar();
    const relPosSample = vec4(0.0).toVar();
    const metallicSample = float(0.0).toVar();
    // Where the reflection pass traced for this surface: the pixel itself, or the neighbour a healed crack
    // borrowed its surface from
    const surfaceReflCoord = pix.toVar();
    const isSurface = uint(0).toVar();
    If(albedoSample.w.greaterThanEqual(0.05), () => {
      isSurface.assign(uint(1));
      normalSample.assign(textureLoad(gNormalTex, pix));
      relPosSample.assign(textureLoad(gWorldRelTex, pix));
      metallicSample.assign(textureLoad(gVelocityTex, pix).z);
    });

    const outColor = vec3(0.0).toVar();

    If(isSurface.equal(uint(0)), () => {
      const pixXF = pix.x.toFloat();
      const pixYF = pix.y.toFloat();
      const cL = ivec2(clamp(pixXF.sub(1.0), float(0.0), maxPixXF).toInt(), pix.y);
      const cR = ivec2(clamp(pixXF.add(1.0), float(0.0), maxPixXF).toInt(), pix.y);
      const cU = ivec2(pix.x, clamp(pixYF.sub(1.0), float(0.0), maxPixYF).toInt());
      const cD = ivec2(pix.x, clamp(pixYF.add(1.0), float(0.0), maxPixYF).toInt());

      // Short-circuit sky neighbor fetches: pure sky pixels only read 2 texels (cL and cU) instead of 4
      const aL = textureLoad(gAlbedoTex, cL);
      const aR = vec4(0.0).toVar();
      const hasOppositeSolid = uint(0).toVar();
      If(aL.w.greaterThanEqual(0.05), () => {
        aR.assign(textureLoad(gAlbedoTex, cR));
        If(aR.w.greaterThanEqual(0.05), () => {
          hasOppositeSolid.assign(uint(1));
        });
      });

      const aU = vec4(0.0).toVar();
      const aD = vec4(0.0).toVar();
      If(hasOppositeSolid.equal(uint(0)), () => {
        aU.assign(textureLoad(gAlbedoTex, cU));
        If(aU.w.greaterThanEqual(0.05), () => {
          aD.assign(textureLoad(gAlbedoTex, cD));
          If(aD.w.greaterThanEqual(0.05), () => {
            hasOppositeSolid.assign(uint(1));
          });
        });
      }).Else(() => {
        aU.assign(textureLoad(gAlbedoTex, cU));
        aD.assign(textureLoad(gAlbedoTex, cD));
      });

      // Require opposite cardinal neighbors to both be geometry so ordinary diagonal sky silhouettes
      // (adjacent L+D / R+U pairs) skip DDA entirely, while horizontal, vertical, and diagonal 1-pixel
      // T-junction cracks are verified against the voxel volume and borrow only matching-surface neighbors.
      If(hasOppositeSolid.equal(uint(1)), () => {
        const crackHit = traceRay(ctx.uCameraPos, viewDir, float(180.0), 180);
        If(crackHit.hitMat.notEqual(uint(0)), () => {
          const hitRel = viewDir.mul(crackHit.hitDist);
          const bestScore = float(0.25).toVar();
          const foundNeighbor = uint(0).toVar();
          const tryNeighbor = (nc: Node<'ivec2'>, nAlb: Node<'vec4'>) => {
            If(nAlb.w.greaterThanEqual(0.05), () => {
              const nRel = textureLoad(gWorldRelTex, nc);
              const nNormPack = textureLoad(gNormalTex, nc);
              const nNorm = normalize(nNormPack.xyz.mul(2.0).sub(1.0));
              const nNormDot = dot(nNorm, crackHit.hitNormal);
              const planeErr = abs(dot(crackHit.hitNormal, nRel.xyz.sub(hitRel)));
              If(nNormDot.greaterThan(0.7).and(planeErr.lessThan(0.05)), () => {
                const score = planeErr.add(float(1.0).sub(nNormDot).mul(0.5));
                If(score.lessThan(bestScore), () => {
                  bestScore.assign(score);
                  albedoSample.assign(nAlb);
                  normalSample.assign(nNormPack);
                  relPosSample.assign(nRel);
                  metallicSample.assign(textureLoad(gVelocityTex, nc).z);
                  surfaceReflCoord.assign(nc);
                  foundNeighbor.assign(uint(1));
                });
              });
            });
          };
          If(aL.w.lessThan(0.05), () => {
            aR.assign(textureLoad(gAlbedoTex, cR));
          });
          tryNeighbor(cL, aL);
          tryNeighbor(cR, aR);
          tryNeighbor(cU, aU);
          tryNeighbor(cD, aD);

          If(foundNeighbor.equal(uint(0)), () => {
            const mat0 = ctx.materialProp(crackHit.hitMat, 0);
            const mat1 = ctx.materialProp(crackHit.hitMat, 1);
            const emLuma = dot(mat1.xyz, vec3(0.333, 0.333, 0.334));
            albedoSample.assign(vec4(mat0.xyz, float(0.85)));
            normalSample.assign(vec4(crackHit.hitNormal.mul(0.5).add(0.5), mat0.w));
            relPosSample.assign(vec4(hitRel, emLuma.add(1.0)));
            metallicSample.assign(mat1.w);
          });
          isSurface.assign(uint(1));
        });
      });

      If(isSurface.equal(uint(0)), () => {
        outColor.assign(ctx.sky.skyRadiance(viewDir, ctx.uPixelAngle));
      });
    });

    // The pixel's one reflection ray is traced by the reflection pass, for the opaque surface or for the glass
    // in front of it. What the opaque surface's reflection adds when the ray is not its own: its reflection
    // weight times what a rough finish reflects.
    const reflFallback = vec3(0.0).toVar();
    // For the debug views: the indirect reflection in the pixel, its weight and the surface roughness
    const debugReflection = vec3(0.0).toVar();
    const debugWeight = vec3(0.0).toVar();
    const debugRoughness = float(0.0).toVar();

    const glassSample = vec4(0.0).toVar();
    const opaqueDist = select(isSurface.equal(uint(1)), length(relPosSample.xyz), float(1e9));
    if (volumeOutputs) {
      glassReflectionOut.assign(vec4(0.0));
      glassTransmittanceOut.assign(
        vec4(vec3(1.0), min(opaqueDist, float(SCENE_LAYER_MAX_DISTANCE))),
      );
    }
    const underGlass = uint(0).toVar();
    If(ctx.uHasGlass.greaterThan(0.5), () => {
      glassSample.assign(textureLoad(glassTex, pix));
      If(glassSample.w.greaterThan(0.0).and(glassSample.w.lessThan(opaqueDist.sub(0.004))), () => {
        underGlass.assign(uint(1));
      });
    });

    If(isSurface.equal(uint(1)), () => {
      const albedo = albedoSample.xyz;
      const vertAo = albedoSample.w;
      const worldNormal = normalize(normalSample.xyz.mul(2.0).sub(1.0)).toVar();
      const roughness = clamp(normalSample.w, float(0.0), float(1.0)).toVar();
      const metallic = clamp(metallicSample, float(0.0), float(1.0)).toVar();
      const worldPos = relPosSample.xyz.add(ctx.uCameraPos);
      const emissiveBoost = max(float(0.0), relPosSample.w.sub(1.0));

      // 1. Native Full-Res Crisp 0.1m Voxel + Dynamic OBB Sun Shadow Ray, tinted by glass on the way, and
      // the shadow map of the meshes
      const nDotL = max(float(0.0), dot(worldNormal, ctx.uSunDir));
      const sunLight = vec3(0.0).toVar();
      If(nDotL.greaterThan(0.005), () => {
        const sunVis = traceVisibilityRay(
          worldPos.add(worldNormal.mul(0.06)),
          ctx.uSunDir,
          float(72.0),
          160,
        );
        If(sunVis.clear.equal(uint(1)), () => {
          const meshLit = sampleMeshSunShadow(ctx, relPosSample.xyz, worldNormal);
          sunLight.assign(
            ctx.uSunColor.mul(sunVis.transmittance).mul(meshLit).mul(cloudSunShadow(ctx, worldPos)),
          );
        });
      });

      // 2. Indirect Irradiance: 2x2 Plane-Distance Joint-Bilateral Upsample of SVGF Denoised GI
      const indirectIrradiance = vec3(0.0).toVar();
      // The split of the irradiance by where it came from (see `GiTextureSet`)
      const giSky = vec4(0.0).toVar();
      const giSceneDir = vec3(0.0).toVar();
      const giSkyDir = vec3(0.0).toVar();
      const giCoordF = screenCoordinate.xy.sub(0.5).mul(0.5);
      const maxGiXF = ctx.uGiSize.x.sub(1.0);
      const maxGiYF = ctx.uGiSize.y.sub(1.0);

      const gx0 = floor(clamp(giCoordF.x, float(0.0), maxGiXF));
      const gy0 = floor(clamp(giCoordF.y, float(0.0), maxGiYF));
      const gx1 = min(maxGiXF, gx0.add(1.0));
      const gy1 = min(maxGiYF, gy0.add(1.0));
      const fx = clamp(giCoordF.x.sub(gx0), float(0.0), float(1.0));
      const fy = clamp(giCoordF.y.sub(gy0), float(0.0), float(1.0));

      const sumGi = vec3(0.0).toVar();
      const sumSky = vec4(0.0).toVar();
      const sumSceneDir = vec3(0.0).toVar();
      const sumSkyDir = vec3(0.0).toVar();
      const sumWeight = float(0.0).toVar();

      const upsampleTap = (uxF: Node<'float'>, uyF: Node<'float'>, biW: Node<'float'>) => {
        const giC = ivec2(uxF.toInt(), uyF.toInt());
        const fullC = ivec2(giC.x.mul(int(2)), giC.y.mul(int(2)));
        const sAlb = textureLoad(gAlbedoTex, fullC);
        If(sAlb.w.greaterThan(0.05), () => {
          const sNorm = normalize(textureLoad(gNormalTex, fullC).xyz.mul(2.0).sub(1.0));
          const nDot = dot(worldNormal, sNorm);
          If(nDot.greaterThan(0.1), () => {
            const sRel = textureLoad(gWorldRelTex, fullC).xyz;
            const planeErr = abs(dot(worldNormal, sRel.sub(relPosSample.xyz)));
            const wPlane = float(1.0).div(float(1.0).add(planeErr.mul(planeErr).mul(300.0)));
            const wNorm = pow16(nDot);
            const w = max(biW, float(0.02)).mul(wPlane).mul(wNorm);
            sumGi.addAssign(textureLoad(denoisedGiTex, giC).xyz.mul(w));
            sumSky.addAssign(textureLoad(denoisedGi.sky, giC).mul(w));
            sumSceneDir.addAssign(textureLoad(denoisedGi.sceneDir, giC).xyz.mul(w));
            sumSkyDir.addAssign(textureLoad(denoisedGi.skyDir, giC).xyz.mul(w));
            sumWeight.addAssign(w);
          });
        });
      };

      const fx0 = float(1.0).sub(fx);
      const fy0 = float(1.0).sub(fy);
      upsampleTap(gx0, gy0, fx0.mul(fy0));
      upsampleTap(gx1, gy0, fx.mul(fy0));
      upsampleTap(gx0, gy1, fx0.mul(fy));
      upsampleTap(gx1, gy1, fx.mul(fy));

      If(sumWeight.greaterThan(1e-5), () => {
        indirectIrradiance.assign(sumGi.div(sumWeight));
        giSky.assign(sumSky.div(sumWeight));
        giSceneDir.assign(sumSceneDir.div(sumWeight));
        giSkyDir.assign(sumSkyDir.div(sumWeight));
      }).Else(() => {
        const nearest = ivec2(gx0.toInt(), gy0.toInt());
        indirectIrradiance.assign(textureLoad(denoisedGiTex, nearest).xyz);
        giSky.assign(textureLoad(denoisedGi.sky, nearest));
        giSceneDir.assign(textureLoad(denoisedGi.sceneDir, nearest).xyz);
        giSkyDir.assign(textureLoad(denoisedGi.skyDir, nearest).xyz);
      });

      // 3. Metallic/roughness shading. Metals have no diffuse colour: their albedo is their specular colour.
      const nDotV = max(dot(worldNormal, viewDir.negate()), float(1e-3));
      const f0 = mix(vec3(DIELECTRIC_F0), albedo, metallic);
      const diffuseAlbedo = albedo.mul(float(1.0).sub(metallic));
      const traced = roughness.lessThan(ctx.uTraceMaxRoughness);
      const mirrors = roughness.lessThan(MIRROR_MAX_ROUGHNESS);

      // Share of the surrounding light the surface reflects; the diffuse term gets the rest
      const envBrdf = environmentBrdf(f0, roughness, nDotV).toVar();

      // GGX highlight of a light from `lightDir`, per unit of the light: the light values are irradiances over
      // pi, so the specular term carries the pi back
      const specularOf = (lightDir: Node<'vec3'>, nDotLight: Node<'float'>, a: Node<'float'>) => {
        const a2 = a.mul(a);
        const halfVec = normalize(lightDir.sub(viewDir));
        const nDotH = max(dot(worldNormal, halfVec), float(0.0));
        const vDotH = max(dot(viewDir.negate(), halfVec), float(0.0));
        const dDenom = nDotH.mul(nDotH).mul(a2.sub(1.0)).add(1.0);
        const distribution = a2.div(dDenom.mul(dDenom).mul(Math.PI));
        const k = a.mul(0.5);
        const visibility = float(0.25).div(
          nDotLight
            .mul(float(1.0).sub(k))
            .add(k)
            .mul(nDotV.mul(float(1.0).sub(k)).add(k)),
        );
        const fresnel = f0.add(
          vec3(1.0)
            .sub(f0)
            .mul(pow5(float(1.0).sub(vDotH))),
        );
        return fresnel.mul(
          min(distribution.mul(visibility).mul(nDotLight).mul(Math.PI), float(4.5e4)),
        );
      };

      // GGX highlight of the Sun; its width has a floor about the Sun's own angular size. Mirror-like finishes
      // show the Sun's disc itself through their reflection ray, so they get no analytic highlight on top.
      const alpha = max(roughness.mul(roughness), float(0.005));
      const sunSpecular = select(
        mirrors,
        vec3(0.0),
        specularOf(ctx.uSunDir, nDotL, alpha).mul(sunLight),
      );

      // Point and spot lights, shadowed by rays toward the strongest few (see `forEachLocalLight`). A
      // highlight widens with the size the bulb looks from the surface; mirror-like finishes get none, as they
      // reflect the glowing fixture itself.
      const localLight = vec3(0.0).toVar();
      const localSpecular = vec3(0.0).toVar();
      forEachLocalLight(
        {
          position: worldPos,
          normal: worldNormal,
          shadowOrigin: worldPos.add(worldNormal.mul(0.06)),
        },
        LOCAL_LIGHT_SHADOW_STEPS,
        (s, lit) => {
          localLight.addAssign(lit.mul(s.nDotL));
          If(mirrors.not(), () => {
            const bulbAlpha = min(alpha.add(s.sourceRadius.div(s.dist.mul(2.0))), float(1.0));
            localSpecular.addAssign(specularOf(s.dir, s.nDotL, bulbAlpha).mul(lit));
          });
        },
      );

      // Voxels occlude through the baked vertex AO, meshes through the mesh occlusion passes. The multi-bounce
      // lift takes the occluder to be as light as the surface it shades, which holds in a crease of one
      // material but not for a mesh on a wall, so the occlusion of meshes is applied as it is.
      const meshAo = float(1.0).toVar();
      If(ctx.uMeshAoEnabled.greaterThan(0.5), () => {
        If(nearMeshIvec2(ctx.meshAoMaskTex, surfaceReflCoord), () => {
          meshAo.assign(textureLoad(ctx.meshAoTex, surfaceReflCoord).x);
        });
      });
      const aoFactor = multiBounceAo(vertAo, albedo).mul(meshAo).toVar();
      const irradiance = indirectIrradiance.mul(aoFactor);

      // What a finish too rough to trace reflects: the light the screen GI gathered, weighted toward the
      // side its reflection lobe looks at
      const roughEnvironment = irradiance.toVar();
      // Dominant direction of a GGX lobe: off the mirror direction toward the normal as it widens
      // (Lagarde & de Rousiers 2014, "Moving Frostbite to Physically Based Rendering")
      const smoothness = float(1.0).sub(alpha);
      const lobeDir = normalize(
        mix(
          worldNormal,
          reflect(viewDir, worldNormal),
          smoothness.mul(sqrt(smoothness).add(alpha)),
        ),
      ).toVar();
      const lobeSpread = mix(float(1.0), float(2 / 3), alpha);

      const sceneLight = max(indirectIrradiance.sub(giSky.xyz), vec3(0.0));
      const sceneGain = directionalGain(
        giSceneDir,
        dot(sceneLight, vec3(0.2126, 0.7152, 0.0722)),
        worldNormal,
        lobeDir,
        lobeSpread,
      );
      const skyVisibility = clamp(
        giSky.w.mul(directionalGain(giSkyDir, giSky.w, worldNormal, lobeDir, lobeSpread)),
        float(0.0),
        float(1.0),
      ).toVar();
      const skyLight = vec3(0.0).toVar();
      If(skyVisibility.greaterThan(0.002), () => {
        skyLight.assign(ctx.sky.prefilteredSky(lobeDir, roughness).mul(skyVisibility));
      });
      roughEnvironment.assign(sceneLight.mul(sceneGain).add(skyLight).mul(aoFactor));

      const diffuse = diffuseAlbedo
        .mul(vec3(1.0).sub(envBrdf))
        .mul(sunLight.mul(nDotL).add(localLight).add(irradiance));
      // Share of the indirect reflection taken from what a rough finish reflects rather than from the traced
      // rays: none until the traced reflection starts fading out, all of it beyond the roughest traced
      const blur = select(
        traced,
        smoothstep(
          float(GLOSSY_FADE_START_ROUGHNESS),
          float(REFLECTION_TRACE_MAX_ROUGHNESS),
          roughness,
        ),
        float(1.0),
      );
      const roughReflection = envBrdf.mul(roughEnvironment).mul(blur);

      outColor.assign(
        diffuse
          .add(sunSpecular)
          .add(localSpecular)
          .add(roughReflection)
          .add(albedo.mul(emissiveBoost)),
      );
      applyScanPulseOverlay(ctx, worldPos, worldNormal, outColor);
      debugReflection.assign(roughReflection);
      debugWeight.assign(envBrdf);
      debugRoughness.assign(roughness);

      If(traced, () => {
        const reflWeight = envBrdf.mul(float(1.0).sub(blur));
        reflFallback.assign(reflWeight.mul(roughEnvironment));
        // A surface behind glass gets the fallback below instead; so does a healed crack with no matching
        // neighbour, which has no ray (a = 0)
        If(underGlass.equal(uint(0)), () => {
          const surfaceRefl = textureLoad(reflectionTex, surfaceReflCoord);
          const tracedReflection = select(
            surfaceRefl.w.greaterThan(0.0),
            reflWeight.mul(surfaceRefl.xyz),
            reflFallback,
          );
          outColor.addAssign(tracedReflection);
          debugReflection.addAssign(tracedReflection);
        });
      });
    });

    // 4. Nearest glass surface in front of what was shaded above
    If(underGlass.equal(uint(1)), () => {
      const glassNormal = normalize(glassSample.xyz);
      const cosView = max(dot(glassNormal, viewDir.negate()), float(0.0));
      const fresnel = float(DIELECTRIC_F0).add(
        float(1.0 - DIELECTRIC_F0).mul(pow5(float(1.0).sub(cosView))),
      );

      // Everything seen through is tinted by the glass crossed between the front face and what lies
      // behind; the ray starts just in front of the face and stops just short of the opaque surface
      const behind = select(isSurface.equal(uint(1)), opaqueDist.sub(glassSample.w), float(180.0));
      const through = traceVisibilityRay(
        ctx.uCameraPos.add(viewDir.mul(glassSample.w.sub(0.02))),
        viewDir,
        behind.add(0.01),
        128,
        true,
        volumeOutputs,
      );
      // The pane takes over the pixel's reflection ray, so a polished surface behind it settles for the
      // fallback instead of going dark
      const behindGlass = through.transmittance.mul(float(1.0).sub(fresnel));
      outColor.assign(outColor.add(reflFallback).mul(behindGlass));

      const glassReflection = textureLoad(reflectionTex, pix).xyz.mul(fresnel).toVar();
      outColor.addAssign(glassReflection);
      if (volumeOutputs) {
        glassReflectionOut.assign(vec4(min(glassReflection, vec3(60000.0)), glassSample.w));
        glassTransmittanceOut.xyz.assign(through.nearTransmittance.mul(float(1.0).sub(fresnel)));
      }
      debugReflection.assign(
        debugReflection.add(reflFallback).mul(behindGlass).add(glassReflection),
      );
      debugWeight.assign(vec3(fresnel));
      debugRoughness.assign(0.0);
    });

    // 5. Fog between the camera and the nearest surface (the glass, when there is one in front): the local fog
    // banks first, then the height fog over everything. The sky is fogged as if it stood far away, and the
    // endless ground below the horizon where a ray meets world height 0. The glass reflection layer is dimmed
    // alike, so the volume resolve that takes it back out of the frame stays consistent.
    const groundDist = max(ctx.uCameraPos.y, float(0.0)).div(max(viewDir.y.negate(), float(1e-4)));
    const skyDist = select(
      viewDir.y.lessThan(0.0),
      min(groundDist, float(HEIGHT_FOG_SKY_DISTANCE_METERS)),
      float(HEIGHT_FOG_SKY_DISTANCE_METERS),
    );
    const fogDistance = select(
      underGlass.equal(uint(1)),
      glassSample.w,
      select(isSurface.equal(uint(1)), opaqueDist, skyDist),
    ).toVar();
    If(ctx.uLocalFogCount.greaterThan(0), () => {
      const banks = localFogAlongRay(ctx, viewDir, fogDistance);
      const bankT = banks.transmittance.toVar();
      outColor.assign(outColor.mul(bankT).add(banks.inscatter.mul(float(1.0).sub(bankT))));
      if (volumeOutputs) {
        glassReflectionOut.xyz.assign(glassReflectionOut.xyz.mul(bankT));
      }
    });
    If(ctx.uFogEnabled.greaterThan(0.5), () => {
      const fogT = heightFogTransmittance(ctx, viewDir, fogDistance).toVar();
      outColor.assign(
        outColor.mul(fogT).add(heightFogInscatter(ctx, viewDir).mul(float(1.0).sub(fogT))),
      );
      if (volumeOutputs) {
        glassReflectionOut.xyz.assign(glassReflectionOut.xyz.mul(fogT));
      }
    });

    // Linear HDR before exposure, kept inside what a half-float target holds. The debug views write what they
    // show in its place: the reflection is tone mapped like the frame, the other two are shown as they are.
    const shown = min(outColor, vec3(60000.0)).toVar();
    If(ctx.uReflectionDebugView.equal(1), () => {
      shown.assign(min(debugReflection, vec3(60000.0)));
    })
      .ElseIf(ctx.uReflectionDebugView.equal(2), () => {
        shown.assign(debugWeight);
      })
      .ElseIf(ctx.uReflectionDebugView.equal(3), () => {
        shown.assign(vec3(debugRoughness));
      });
    return vec4(shown, float(1.0));
  })();
  if (volumeOutputs) {
    mat.mrtNode = mrt({
      output,
      glassReflection: glassReflectionOut,
      glassTransmittance: glassTransmittanceOut,
    });
  }

  return new QuadMesh(mat);
}

/** Night vision and exposure of a linear HDR colour: what the tone curve takes. */
export function exposeHdr(ctx: LumenPassContext, hdr: Node<'vec3'>): Node<'vec3'> {
  return max(ctx.sky.nightVision(hdr).mul(ctx.uExposure), vec3(0.0));
}

/** ACES filmic tone curve (with a gentler shadow toe) of an exposed colour. */
export function toneCurve(x: Node<'vec3'>): Node<'vec3'> {
  const { a, b, c, d, e } = ACES_FIT;
  const aces = x.mul(x.mul(a).add(b)).div(x.mul(x.mul(c).add(d)).add(e));
  const { pivot, pivotValue, gamma } = TONE_CURVE_TOE;
  if (pivot <= 0) return clamp(aces, vec3(0.0), vec3(1.0));
  // Capped at the pivot so the toe stays small where the ACES branch is picked: D3D compiles mix(a, b, t) as
  // a + t * (b - a), and a huge toe there (the Sun's disc at a high exposure) cancels the ACES value to 0
  const toe = pow(clamp(x.div(pivot), vec3(1e-10), vec3(1.0)), vec3(gamma)).mul(pivotValue);
  return clamp(mix(toe, aces, step(vec3(pivot), x)), vec3(0.0), vec3(1.0));
}

/**
 * Exposure meter: each texel of the small target sums a grid of HDR samples from its part of the screen into
 * (sum of weight * (ln(luminance) + bias), sum of weight), with sky pixels weighted down.
 */
export function createMeterQuad(ctx: LumenPassContext): QuadMesh {
  const hdrTex = ctx.hdrTarget.texture;
  const gAlbedoTex = ctx.gbuffer.textures[0];
  const tapsX = 8;
  const tapsY = 6;

  const mat = new MeshBasicNodeMaterial();
  mat.depthTest = false;
  mat.depthWrite = false;
  mat.vertexNode = vec4(positionGeometry.xy, float(0.0), float(1.0));
  mat.colorNode = Fn(() => {
    const cellW = ctx.uScreenSize.x.div(EXPOSURE_METER_WIDTH);
    const cellH = ctx.uScreenSize.y.div(EXPOSURE_METER_HEIGHT);
    const base = floor(screenCoordinate.xy);
    const sumLog = float(0.0).toVar();
    const sumWeight = float(0.0).toVar();

    Loop(tapsX * tapsY, ({ i }) => {
      const tapX = int(i).mod(int(tapsX)).toFloat();
      const tapY = int(i).div(int(tapsX)).toFloat();
      const sx = base.x.add(tapX.add(0.5).div(tapsX)).mul(cellW);
      const sy = base.y.add(tapY.add(0.5).div(tapsY)).mul(cellH);
      const texel = ivec2(
        clamp(sx, float(0.0), ctx.uScreenSize.x.sub(1.0)).toInt(),
        clamp(sy, float(0.0), ctx.uScreenSize.y.sub(1.0)).toInt(),
      );
      const hdr = textureLoad(hdrTex, texel).xyz;
      const isSurface = step(0.05, textureLoad(gAlbedoTex, texel).w);
      const luminance = max(dot(hdr, vec3(0.2126, 0.7152, 0.0722)), float(1e-10));
      const weight = mix(ctx.uMeterSkyWeight, float(1.0), isSurface);
      sumLog.addAssign(log(luminance).add(EXPOSURE_METER_LOG_BIAS).mul(weight));
      sumWeight.addAssign(weight);
    });
    return vec4(sumLog, sumWeight, float(0.0), float(1.0));
  })();

  return new QuadMesh(mat);
}

/**
 * Exposes the HDR frame, adds the bloom and tone maps the sum to the output. The two debug views that are not
 * light (reflection weight and roughness) pass through as the composite wrote them.
 */
export function createPresentQuad(ctx: LumenPassContext): QuadMesh {
  const hdrTex = ctx.hdrTarget.texture;

  const mat = new MeshBasicNodeMaterial();
  mat.depthTest = false;
  mat.depthWrite = false;
  mat.vertexNode = vec4(positionGeometry.xy, float(0.0), float(1.0));
  mat.colorNode = Fn(() => {
    const hdr = textureLoad(hdrTex, ivec2(screenCoordinate.xy)).xyz.toVar();
    const exposed = exposeHdr(ctx, hdr).toVar();
    If(ctx.uBloomIntensity.greaterThan(0.0), () => {
      const bloomUv = screenCoordinate.xy.div(ctx.uScreenSize);
      exposed.addAssign(
        texture(ctx.bloomTexture, bloomUv).level(int(0)).xyz.mul(ctx.uBloomIntensity),
      );
    });
    const shown = toneCurve(exposed).toVar();
    If(ctx.uReflectionDebugView.greaterThanEqual(2), () => {
      shown.assign(hdr);
    });
    return vec4(shown, float(1.0));
  })();

  return new QuadMesh(mat);
}

/** Isolated world-space spherical scanline + voxel grid overlay blended pre-tonemap. */
export function applyScanPulseOverlay(
  ctx: LumenPassContext,
  worldPos: Node<'vec3'>,
  worldNormal: Node<'vec3'>,
  outColor: { addAssign(value: Node<'vec3'>): void },
): void {
  If(ctx.uScanActive.greaterThan(0.5), () => {
    const diff = worldPos.sub(ctx.uScanOrigin);
    const dist = sqrt(max(dot(diff, diff), float(1e-6)));
    const delta = ctx.uScanRadius.sub(dist);

    If(delta.greaterThan(-0.2).and(delta.lessThan(ctx.uScanBandWidth)), () => {
      const frontEdge = max(float(0.0), float(1.0).sub(abs(delta).div(float(0.18))));
      const frontPulse = frontEdge.mul(frontEdge).mul(frontEdge);

      const t = clamp(delta.div(max(ctx.uScanBandWidth, float(0.1))), float(0.0), float(1.0));
      const invT = float(1.0).sub(t);
      const trailEnv = select(
        delta.greaterThanEqual(0.0).and(delta.lessThan(ctx.uScanBandWidth)),
        invT.mul(invT),
        float(0.0),
      );

      const absN = abs(worldNormal);
      const tangentMask = vec3(
        float(1.0).sub(absN.x),
        float(1.0).sub(absN.y),
        float(1.0).sub(absN.z),
      );

      const finePos = fract(worldPos.div(ctx.uScanGridScale));
      const fineDist = min(finePos, vec3(1.0).sub(finePos));
      const fineLine = clamp(vec3(0.065).sub(fineDist).div(float(0.045)), vec3(0.0), vec3(1.0)).mul(
        tangentMask,
      );
      const fineGrid = max(max(fineLine.x, fineLine.y), fineLine.z);

      const macroPos = fract(worldPos.div(ctx.uScanGridScale.mul(8.0)));
      const macroDist = min(macroPos, vec3(1.0).sub(macroPos));
      const macroLine = clamp(
        vec3(0.022).sub(macroDist).div(float(0.015)),
        vec3(0.0),
        vec3(1.0),
      ).mul(tangentMask);
      const macroGrid = max(max(macroLine.x, macroLine.y), macroLine.z);

      const glow = frontPulse
        .mul(1.9)
        .add(trailEnv.mul(float(0.14).add(fineGrid.mul(0.85)).add(macroGrid.mul(0.75))));
      // The colour is authored for the reference exposure: undo the exposure scale, so the pulse is as
      // bright on screen in a dark room as in daylight
      outColor.addAssign(ctx.uScanColor.mul(glow).mul(ctx.uOverlayGain));
    });
  });
}

export function createProbeDebugMesh(
  ctx: LumenPassContext,
  cacheReadANode: StorageBufferNode<'vec4'>,
  mainScene: Scene,
): { mesh: InstancedMesh; scene: Scene } {
  const [nx, ny, nz] = ctx.cacheGrid.dims;
  const stride = 2;
  const sx = Math.ceil(nx / stride);
  const sy = Math.ceil(ny / stride);
  const sz = Math.ceil(nz / stride);
  const count = sx * sy * sz;

  const geom: BufferGeometry = new SphereGeometry(0.11, 8, 6);
  const mat = new MeshBasicNodeMaterial();

  const probeRead = cacheReadANode;
  mat.colorNode = Fn(() => {
    const worldP = positionWorld;
    const rel = clamp(
      floor(worldP.sub(ctx.uCacheOrigin).div(ctx.uCacheCellMeters)),
      vec3(0.0),
      ctx.uCacheDims.sub(vec3(1.0)),
    );
    const ix = rel.x.toUint();
    const iy = rel.y.toUint();
    const iz = rel.z.toUint();
    const pIdx = ix.add(ctx.uCacheDims.x.toUint().mul(iy.add(ctx.uCacheDims.y.toUint().mul(iz))));
    const rad = probeRead.element(pIdx).xyz;
    return vec4(rad.div(rad.add(vec3(1.0))), float(1.0));
  })();

  const inst = new InstancedMesh(geom, mat, count);
  const m4 = new Matrix4();
  const [ox, oy, oz] = ctx.cacheGrid.originMeters;
  const cellM = ctx.cacheGrid.cellSizeMeters;
  let idx = 0;
  for (let z = 0; z < nz; z += stride) {
    for (let y = 0; y < ny; y += stride) {
      for (let x = 0; x < nx; x += stride) {
        m4.makeTranslation(ox + (x + 0.5) * cellM, oy + (y + 0.5) * cellM, oz + (z + 0.5) * cellM);
        inst.setMatrixAt(idx++, m4);
      }
    }
  }
  inst.instanceMatrix.needsUpdate = true;

  const { Scene: ThreeScene } = mainScene.constructor as unknown as {
    Scene?: new () => Scene;
  };
  const debugScene = ThreeScene ? new ThreeScene() : (mainScene.clone(false) as Scene);
  debugScene.add(inst);
  return { mesh: inst, scene: debugScene };
}
