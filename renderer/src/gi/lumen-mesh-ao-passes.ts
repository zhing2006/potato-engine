import {
  abs,
  acos,
  clamp,
  cos,
  cross,
  dot,
  Fn,
  float,
  fract,
  globalId,
  If,
  int,
  ivec2,
  Loop,
  length,
  max,
  min,
  mix,
  normalize,
  select,
  sign,
  sin,
  smoothstep,
  textureLoad,
  textureStore,
  uint,
  uvec2,
  vec2,
  vec4,
} from 'three/tsl';
import type { Node, StorageTexture } from 'three/webgpu';
import type { LumenPassContext } from './lumen-types.ts';

/**
 * Mesh occlusion: the ambient light that textured meshes keep from the surfaces around them and from their own
 * crevices. Every GI ray traces voxels only, so a mesh casts no occlusion through them; these passes add it in
 * screen space, by a horizon search (Jimenez et al. 2016, "Practical Real-Time Strategies for Accurate Indirect
 * Occlusion") that counts mesh pixels alone as occluders. Voxels occluding anything are already in the GI and
 * in the baked vertex AO, so where no mesh is near the result is exactly 1.
 *
 * The search and its blur run at full resolution, but only near meshes: a mask of the screen in tiles of
 * `MESH_AO_TILE_PX` pixels tells which tiles have a mesh pixel within the search radius, and every other pixel
 * is done after one read of it.
 */

/** Side of a mask tile in pixels. */
export const MESH_AO_TILE_PX = 8;

/** How far an occluding mesh surface may be from the pixel, in meters. */
export const MESH_AO_RADIUS_METERS = 0.2;
/** Share of the radius, at its far end, over which an occluder's effect fades out. */
const MESH_AO_FALLOFF_RANGE = 0.6;
/** Screen directions searched per pixel; each is searched to both sides. */
const MESH_AO_SLICES = 2;
/** Samples taken along each side of a slice. */
const MESH_AO_STEPS = 4;
/** The search radius on screen is capped here, which keeps the samples of a close-up pixel in the cache. */
const MESH_AO_MAX_RADIUS_PX = 96;
/** Tiles the mask is spread by to each side, so that it covers the search radius from anywhere in a tile. */
const MESH_AO_MASK_SPREAD_TILES = Math.ceil(MESH_AO_MAX_RADIUS_PX / MESH_AO_TILE_PX);
/** Below this radius on screen the search would only read the pixel's direct neighbours. */
const MESH_AO_MIN_RADIUS_PX = 1.5;
/**
 * How far above the pixel's tangent plane a sample must be to count, in meters: a constant plus a share of the
 * view depth. The G-Buffer holds positions in half precision, about 1/2000 of the distance from the camera, so
 * neighbouring pixels of one flat face sit a little off its plane.
 */
const MESH_AO_HEIGHT_BIAS_METERS = 0.0015;
const MESH_AO_HEIGHT_BIAS_PER_DEPTH = 0.0012;
/** The blur's plane-distance tolerance, in meters: a constant plus a share of the view depth. */
const MESH_AO_BLUR_TOLERANCE_METERS = 0.004;
const MESH_AO_BLUR_TOLERANCE_PER_DEPTH = 0.003;

/** Value of the `velocity` target's w channel on a mesh pixel (`GBUFFER_SURFACE_MESH`), as a threshold. */
const MESH_SURFACE_MIN = 1.5;

function tileInBounds(ctx: LumenPassContext, tx: Node<'uint'>, ty: Node<'uint'>) {
  const tilesX = ctx.uScreenSize.x.div(MESH_AO_TILE_PX).ceil().toUint();
  const tilesY = ctx.uScreenSize.y.div(MESH_AO_TILE_PX).ceil().toUint();
  return tx.lessThan(tilesX).and(ty.lessThan(tilesY));
}

/** Mask pass 1, one thread per tile: writes 1 to `outputTex` (r) where the tile holds a mesh pixel. */
export function createMeshAoTileComputeFn(ctx: LumenPassContext, outputTex: StorageTexture) {
  const gVelocityTex = ctx.gbuffer.textures[3];

  return Fn(() => {
    const tx = globalId.x;
    const ty = globalId.y;

    If(tileInBounds(ctx, tx, ty), () => {
      const maxXI = ctx.uScreenSize.x.toInt().sub(int(1));
      const maxYI = ctx.uScreenSize.y.toInt().sub(int(1));
      const baseXI = tx.toInt().mul(int(MESH_AO_TILE_PX));
      const baseYI = ty.toInt().mul(int(MESH_AO_TILE_PX));
      const found = float(0.0).toVar();
      Loop(MESH_AO_TILE_PX * MESH_AO_TILE_PX, ({ i }) => {
        const uI = uint(i);
        const rawX = baseXI.add(uI.bitAnd(uint(MESH_AO_TILE_PX - 1)).toInt());
        const rawY = baseYI.add(uI.shiftRight(uint(3)).toInt());
        const pix = ivec2(
          select(rawX.lessThan(maxXI), rawX, maxXI),
          select(rawY.lessThan(maxYI), rawY, maxYI),
        );
        found.assign(
          max(found, textureLoad(gVelocityTex, pix).w.greaterThan(MESH_SURFACE_MIN).toFloat()),
        );
      });
      textureStore(outputTex, uvec2(tx, ty), vec4(found, 0.0, 0.0, 1.0)).toWriteOnly();
    });
  });
}

/**
 * Mask passes 2 and 3: spread the mask by `MESH_AO_MASK_SPREAD_TILES` tiles along one axis. Run along x and
 * then along y, a tile ends up 1 where a mesh pixel may be within the search radius of one of its pixels.
 */
export function createMeshAoTileSpreadComputeFn(
  ctx: LumenPassContext,
  inputTex: StorageTexture,
  outputTex: StorageTexture,
  axis: 'x' | 'y',
) {
  return Fn(() => {
    const tx = globalId.x;
    const ty = globalId.y;

    If(tileInBounds(ctx, tx, ty), () => {
      const maxTile = (axis === 'x' ? ctx.uScreenSize.x : ctx.uScreenSize.y)
        .div(MESH_AO_TILE_PX)
        .ceil()
        .toInt()
        .sub(int(1));
      const along = (axis === 'x' ? tx : ty).toInt();
      const found = float(0.0).toVar();
      Loop(MESH_AO_MASK_SPREAD_TILES * 2 + 1, ({ i }) => {
        const rawT = along.add(int(i)).sub(int(MESH_AO_MASK_SPREAD_TILES));
        const posT = select(rawT.greaterThan(int(0)), rawT, int(0));
        const t = select(posT.lessThan(maxTile), posT, maxTile);
        const tile = axis === 'x' ? ivec2(t, ty.toInt()) : ivec2(tx.toInt(), t);
        found.assign(max(found, textureLoad(inputTex, tile).x));
      });
      textureStore(outputTex, uvec2(tx, ty), vec4(found, 0.0, 0.0, 1.0)).toWriteOnly();
    });
  });
}

/** Whether the mask says a mesh pixel may be within the search radius of pixel (`px`, `py`). */
export function nearMesh(maskTex: StorageTexture, px: Node<'uint'>, py: Node<'uint'>) {
  const tile = ivec2(px.shiftRight(uint(3)).toInt(), py.shiftRight(uint(3)).toInt());
  return textureLoad(maskTex, tile).x.greaterThan(0.5);
}

/** Whether the mask says a mesh pixel may be within the search radius of pixel `pix`. */
export function nearMeshIvec2(maskTex: StorageTexture, pix: Node<'ivec2'>) {
  const tile = ivec2(pix.x.div(int(MESH_AO_TILE_PX)), pix.y.div(int(MESH_AO_TILE_PX)));
  return textureLoad(maskTex, tile).x.greaterThan(0.5);
}

/**
 * Search pass: the horizon search. Writes the share of the ambient light left (r), the view depth (g; 0 on the
 * sky and where `maskTex` has no mesh near) and the kind of surface (b; the `velocity` target's w) to
 * `outputTex`. The slice directions and the sample distances are jittered over a 4x4 pixel tile that does
 * not change from frame to frame, which the blur pass averages out.
 */
export function createMeshAoTraceComputeFn(
  ctx: LumenPassContext,
  maskTex: StorageTexture,
  outputTex: StorageTexture,
) {
  const gAlbedoTex = ctx.gbuffer.textures[0];
  const gNormalTex = ctx.gbuffer.textures[1];
  const gWorldRelTex = ctx.gbuffer.textures[2];
  const gVelocityTex = ctx.gbuffer.textures[3];
  const falloffRange = MESH_AO_RADIUS_METERS * MESH_AO_FALLOFF_RANGE;

  return Fn(() => {
    const px = globalId.x;
    const py = globalId.y;

    If(px.lessThan(ctx.uScreenSize.x.toUint()).and(py.lessThan(ctx.uScreenSize.y.toUint())), () => {
      const maskSample = textureLoad(
        maskTex,
        ivec2(px.shiftRight(uint(3)).toInt(), py.shiftRight(uint(3)).toInt()),
      );
      If(maskSample.x.greaterThan(0.5), () => {
        const pix = ivec2(px.toInt(), py.toInt());
        const visibility = float(1.0).toVar();
        const viewDepth = float(0.0).toVar();
        const surfaceKind = float(0.0).toVar();

        If(textureLoad(gAlbedoTex, pix).w.greaterThanEqual(0.05), () => {
          const cRel = textureLoad(gWorldRelTex, pix).xyz.toVar();
          viewDepth.assign(max(dot(cRel, ctx.uCamForward), float(1e-3)));
          surfaceKind.assign(textureLoad(gVelocityTex, pix).w);
          // Angle one pixel spans across and down. They differ when the render resolution is stretched to a
          // window of another shape, so the search works in angles and turns them into pixels per axis.
          const pixelAngleX = ctx.uTanHalfFov.mul(ctx.uAspect).mul(2.0).div(ctx.uScreenSize.x);
          const pixelAngleY = ctx.uTanHalfFov.mul(2.0).div(ctx.uScreenSize.y);
          const finePixelAngle = min(pixelAngleX, pixelAngleY);
          // The search radius as an angle, capped where it reaches the pixel cap along the finer axis
          const radiusAngle = min(
            float(MESH_AO_RADIUS_METERS).div(viewDepth),
            finePixelAngle.mul(MESH_AO_MAX_RADIUS_PX),
          ).toVar();

          If(radiusAngle.div(finePixelAngle).greaterThan(MESH_AO_MIN_RADIUS_PX), () => {
            const normal = normalize(textureLoad(gNormalTex, pix).xyz.mul(2.0).sub(1.0)).toVar();
            const viewVec = normalize(cRel.negate()).toVar();
            const heightBias = viewDepth
              .mul(MESH_AO_HEIGHT_BIAS_PER_DEPTH)
              .add(MESH_AO_HEIGHT_BIAS_METERS)
              .toVar();

            // 4x4 ordered-dither index of the pixel within its tile: 16 evenly spread slice rotations, and the
            // same values in another order for the sample distances
            const tx = px.bitAnd(uint(3));
            const ty = py.bitAnd(uint(3));
            const txy = tx.bitXor(ty);
            const dither = txy
              .bitAnd(uint(1))
              .shiftLeft(uint(3))
              .bitOr(ty.bitAnd(uint(1)).shiftLeft(uint(2)))
              .bitOr(txy.bitAnd(uint(2)))
              .bitOr(ty.shiftRight(uint(1)))
              .toFloat()
              .toVar();
            const sliceJitter = dither.add(0.5).div(16.0);
            const stepJitter = fract(dither.mul(7.0).add(0.5).div(16.0)).toVar();

            const centerX = px.toFloat().add(0.5);
            const centerY = py.toFloat().add(0.5);
            // What the slices let through, and what they would with nothing in the way. A slice's unoccluded
            // share depends on how the surface is tilted within it, so the ratio of the two sums is taken:
            // it is exactly 1 where no slice found an occluder.
            const sumOpen = float(0.0).toVar();
            const sumFree = float(0.0).toVar();

            for (let slice = 0; slice < MESH_AO_SLICES; slice++) {
              const phi = sliceJitter.add(slice).mul(Math.PI / MESH_AO_SLICES);
              // Slice direction on screen (y down) and the same direction in the world
              const omega = vec2(cos(phi), sin(phi)).toVar();
              // Pixels along each axis per radian along the slice
              const pixelsPerAngle = vec2(
                omega.x.div(pixelAngleX),
                omega.y.div(pixelAngleY),
              ).toVar();
              // A sample is at least one pixel away
              const minAngle = float(1.0).div(max(length(pixelsPerAngle), float(1e-6)));
              const sliceDir = ctx.uCamRight.mul(omega.x).sub(ctx.uCamUp.mul(omega.y));
              const orthoDir = sliceDir.sub(viewVec.mul(dot(sliceDir, viewVec))).toVar();
              const axis = normalize(cross(orthoDir, viewVec));
              const projNormal = normal.sub(axis.mul(dot(normal, axis))).toVar();
              const projLength = length(projNormal).toVar();
              const cosNormal = clamp(
                dot(projNormal, viewVec).div(max(projLength, float(1e-4))),
                float(0.0),
                float(1.0),
              ).toVar();
              // Angle from the view vector to the projected normal within the slice
              const n = sign(dot(orthoDir, projNormal)).mul(acos(cosNormal)).toVar();
              const sinN = sin(n).toVar();
              // Cosine of the horizon on each side, starting at the surface's own tangent plane
              const lowHorizon = [sinN.negate(), sinN] as const;
              const horizon = [lowHorizon[0].toVar(), lowHorizon[1].toVar()] as const;

              for (let step = 0; step < MESH_AO_STEPS; step++) {
                const s = stepJitter.add(step).div(MESH_AO_STEPS);
                // Squared, so the samples are denser near the pixel
                const distAngle = max(s.mul(s).mul(radiusAngle), minAngle).toVar();

                for (const side of [0, 1] as const) {
                  const offset = side === 0 ? distAngle : distAngle.negate();
                  const sx = centerX.add(pixelsPerAngle.x.mul(offset));
                  const sy = centerY.add(pixelsPerAngle.y.mul(offset));
                  If(
                    sx
                      .greaterThanEqual(0.0)
                      .and(sx.lessThan(ctx.uScreenSize.x))
                      .and(sy.greaterThanEqual(0.0))
                      .and(sy.lessThan(ctx.uScreenSize.y)),
                    () => {
                      const sc = ivec2(sx.toInt(), sy.toInt());
                      If(textureLoad(gVelocityTex, sc).w.greaterThan(MESH_SURFACE_MIN), () => {
                        const delta = textureLoad(gWorldRelTex, sc).xyz.sub(cRel).toVar();
                        const dist = length(delta).toVar();
                        const weight = clamp(
                          float(MESH_AO_RADIUS_METERS).sub(dist).div(falloffRange),
                          float(0.0),
                          float(1.0),
                        ).mul(smoothstep(heightBias, heightBias.mul(2.0), dot(delta, normal)));
                        const sampleCos = dot(delta, viewVec).div(max(dist, float(1e-5)));
                        horizon[side].assign(
                          max(horizon[side], mix(lowHorizon[side], sampleCos, weight)),
                        );
                      });
                    },
                  );
                }
              }

              // Horizon angles to each side of the view vector, kept within the hemisphere around the normal
              const h0 = n.add(
                clamp(
                  acos(clamp(horizon[1], float(-1.0), float(1.0)))
                    .negate()
                    .sub(n),
                  float(-Math.PI / 2),
                  float(Math.PI / 2),
                ),
              );
              const h1 = n.add(
                clamp(
                  acos(clamp(horizon[0], float(-1.0), float(1.0))).sub(n),
                  float(-Math.PI / 2),
                  float(Math.PI / 2),
                ),
              );
              // Cosine-weighted share of the slice between the view vector and a horizon at angle `h`
              const arc = (h: Node<'float'>) =>
                cosNormal
                  .add(h.mul(2.0).mul(sinN))
                  .sub(cos(h.mul(2.0).sub(n)))
                  .mul(0.25);
              sumOpen.addAssign(projLength.mul(arc(h0).add(arc(h1))));
              sumFree.addAssign(projLength.mul(cosNormal.add(n.mul(sinN))));
            }

            If(sumFree.greaterThan(1e-4), () => {
              visibility.assign(clamp(sumOpen.div(sumFree), float(0.0), float(1.0)));
            });
          });
        });

        textureStore(
          outputTex,
          uvec2(px, py),
          vec4(visibility, viewDepth, surfaceKind, 1.0),
        ).toWriteOnly();
      }).Else(() => {
        textureStore(outputTex, uvec2(px, py), vec4(1.0, 0.0, 0.0, 1.0)).toWriteOnly();
      });
    });
  });
}

/**
 * Blur pass: averages the 4x4 tile the search pass jittered over, among the pixels on the centre pixel's plane
 * that hold the same kind of surface.
 * Each tap's position is rebuilt from the view depth the search pass stored, so the blur reads one texture per
 * tap. Writes the share of the ambient light left to `outputTex` (r).
 */
export function createMeshAoBlurComputeFn(
  ctx: LumenPassContext,
  maskTex: StorageTexture,
  inputTex: StorageTexture,
  outputTex: StorageTexture,
) {
  const gNormalTex = ctx.gbuffer.textures[1];
  const gWorldRelTex = ctx.gbuffer.textures[2];

  return Fn(() => {
    const px = globalId.x;
    const py = globalId.y;

    If(px.lessThan(ctx.uScreenSize.x.toUint()).and(py.lessThan(ctx.uScreenSize.y.toUint())), () => {
      const maskSample = textureLoad(
        maskTex,
        ivec2(px.shiftRight(uint(3)).toInt(), py.shiftRight(uint(3)).toInt()),
      );
      If(maskSample.x.greaterThan(0.5), () => {
        const pix = ivec2(px.toInt(), py.toInt());
        const result = float(1.0).toVar();
        const center = textureLoad(inputTex, pix);
        If(center.y.greaterThan(0.0), () => {
          const cNormal = normalize(textureLoad(gNormalTex, pix).xyz.mul(2.0).sub(1.0)).toVar();
          const planeOffset = dot(cNormal, textureLoad(gWorldRelTex, pix).xyz).toVar();
          const tolerance = center.y
            .mul(MESH_AO_BLUR_TOLERANCE_PER_DEPTH)
            .add(MESH_AO_BLUR_TOLERANCE_METERS)
            .toVar();
          // Along each screen axis, how fast a view ray's dot product with the normal changes per pixel
          const rightDot = dot(cNormal, ctx.uCamRight).mul(ctx.uAspect).mul(ctx.uTanHalfFov);
          const upDot = dot(cNormal, ctx.uCamUp).mul(ctx.uTanHalfFov);
          const forwardDot = dot(cNormal, ctx.uCamForward).toVar();
          const maxX = ctx.uScreenSize.x.sub(1.0);
          const maxY = ctx.uScreenSize.y.sub(1.0);

          const sum = float(0.0).toVar();
          const sumW = float(0.0).toVar();
          for (let ky = -2; ky <= 1; ky++) {
            for (let kx = -2; kx <= 1; kx++) {
              const tapX = clamp(px.toFloat().add(kx), float(0.0), maxX);
              const tapY = clamp(py.toFloat().add(ky), float(0.0), maxY);
              const tap = textureLoad(inputTex, ivec2(tapX.toInt(), tapY.toInt()));
              const ndcX = tapX.add(0.5).div(ctx.uScreenSize.x).mul(2.0).sub(1.0);
              const ndcY = float(1.0).sub(tapY.add(0.5).div(ctx.uScreenSize.y).mul(2.0));
              // The tap's point is its view ray scaled to the stored depth
              const planeDist = abs(
                forwardDot.add(rightDot.mul(ndcX)).add(upDot.mul(ndcY)).mul(tap.y).sub(planeOffset),
              ).div(tolerance);
              // A mesh resting on a voxel surface has its lowest pixels all but on that surface's plane, yet
              // they hold the mesh's own occlusion, so only pixels of the centre's kind are averaged
              const w = float(1.0)
                .div(float(1.0).add(planeDist.mul(planeDist)))
                .mul(tap.y.greaterThan(0.0).toFloat())
                .mul(abs(tap.z.sub(center.z)).lessThan(0.5).toFloat());
              sum.addAssign(tap.x.mul(w));
              sumW.addAssign(w);
            }
          }
          result.assign(
            mix(center.x, sum.div(max(sumW, float(1e-4))), sumW.greaterThan(1e-4).toFloat()),
          );
        });

        textureStore(outputTex, uvec2(px, py), vec4(result, 0.0, 0.0, 1.0)).toWriteOnly();
      });
    });
  });
}
