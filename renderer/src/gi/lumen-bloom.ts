import {
  clamp,
  dot,
  Fn,
  float,
  max,
  min,
  positionGeometry,
  texture,
  uniform,
  uv,
  vec2,
  vec3,
  vec4,
} from 'three/tsl';
import {
  CustomBlending,
  HalfFloatType,
  LinearFilter,
  MeshBasicNodeMaterial,
  type Node,
  OneMinusSrcAlphaFactor,
  QuadMesh,
  RenderTarget,
  SrcAlphaFactor,
  type Texture,
  Vector2,
  type WebGPURenderer,
} from 'three/webgpu';
import type { LumenPassContext } from './lumen-types.ts';

export interface BloomParams {
  /** Exposed luminance (the tone curve's input) above which a pixel blooms; a sunlit white wall is about 3. */
  threshold: number;
  /** Width of the soft transition below the threshold, as a share of it. */
  knee: number;
  /** Share of the blurred light added to the frame. */
  intensity: number;
  /** Share of each coarser blur level blended into the next finer one (0..1); lower keeps the glow tighter. */
  radius: number;
}

export const DEFAULT_BLOOM_PARAMS: BloomParams = {
  threshold: 4,
  knee: 0.5,
  intensity: 0.08,
  radius: 0.6,
};

/** Levels of the blur chain: half the frame's resolution, then half of that five more times. */
const BLOOM_LEVELS = 6;
/** Most exposed luminance one pixel brings into the blur, so the Sun's disc does not flood the frame. */
const BLOOM_MAX_LUMINANCE = 64;
const LUMA = vec3(0.2126, 0.7152, 0.0722);

function createLevelTarget(): RenderTarget {
  const rt = new RenderTarget(1, 1, {
    type: HalfFloatType,
    minFilter: LinearFilter,
    magFilter: LinearFilter,
    generateMipmaps: false,
    depthBuffer: false,
  });
  rt.texture.name = 'bloom';
  return rt;
}

function createTexelUniform() {
  return uniform(new Vector2(1, 1));
}

function createQuadMaterial(): MeshBasicNodeMaterial {
  const mat = new MeshBasicNodeMaterial();
  mat.depthTest = false;
  mat.depthWrite = false;
  mat.vertexNode = vec4(positionGeometry.xy, float(0.0), float(1.0));
  return mat;
}

/**
 * The thirteen bilinear taps of the downsampling filter of Jimenez 2014 ("Next Generation Post Processing in
 * Call of Duty: Advanced Warfare"), as five overlapping 2x2 boxes: the centre one, then the four corners.
 * `texel` is the size of a source texel.
 */
function sampleBoxes(source: Texture, texel: Node<'vec2'>): Node<'vec3'>[] {
  const at = (x: number, y: number) => texture(source, uv().add(texel.mul(vec2(x, y)))).xyz;
  const a = at(-2, -2);
  const b = at(0, -2);
  const c = at(2, -2);
  const d = at(-2, 0);
  const e = at(0, 0);
  const f = at(2, 0);
  const g = at(-2, 2);
  const h = at(0, 2);
  const i = at(2, 2);
  const j = at(-1, -1);
  const k = at(1, -1);
  const l = at(-1, 1);
  const m = at(1, 1);
  return [
    j.add(k).add(l).add(m).mul(0.25),
    a.add(b).add(d).add(e).mul(0.25),
    b.add(c).add(e).add(f).mul(0.25),
    d.add(e).add(g).add(h).mul(0.25),
    e.add(f).add(h).add(i).mul(0.25),
  ];
}

const BOX_WEIGHTS = [0.5, 0.125, 0.125, 0.125, 0.125] as const;

/**
 * Bloom of the linear HDR frame: the parts brighter than a threshold (taken after exposure) are downsampled six
 * times with a 13-tap filter, then blended back up level by level through a 3x3 tent filter. The present pass
 * adds the finest level to the exposed frame before the tone curve.
 */
export class BloomChain {
  private readonly levels: RenderTarget[] = [];
  private readonly texelSizes: Array<ReturnType<typeof createTexelUniform>> = [];
  private readonly sourceTexel = createTexelUniform();
  private prefilterQuad: QuadMesh | null = null;
  private downQuads: QuadMesh[] = [];
  private upQuads: QuadMesh[] = [];
  private enabled = false;
  private width = 1;
  private height = 1;

  constructor() {
    for (let i = 0; i < BLOOM_LEVELS; i++) {
      this.levels.push(createLevelTarget());
      this.texelSizes.push(createTexelUniform());
    }
  }

  /** The blurred light, at half the frame's resolution; one black texel while bloom is off. */
  get texture(): Texture {
    return this.levels[0].texture;
  }

  /** Sizes the chain for a frame of `width` x `height`; off, every level shrinks to one texel. */
  setSize(width: number, height: number, enabled: boolean): void {
    this.width = width;
    this.height = height;
    this.enabled = enabled;
    this.sourceTexel.value.set(1 / width, 1 / height);
    let w = width;
    let h = height;
    for (let i = 0; i < BLOOM_LEVELS; i++) {
      w = Math.max(1, Math.floor(w / 2));
      h = Math.max(1, Math.floor(h / 2));
      this.levels[i].setSize(enabled ? w : 1, enabled ? h : 1);
      this.texelSizes[i].value.set(1 / w, 1 / h);
    }
  }

  setEnabled(enabled: boolean): void {
    if (enabled !== this.enabled) this.setSize(this.width, this.height, enabled);
  }

  /** Builds the passes against the pipeline's current HDR target; call again whenever that is replaced. */
  build(ctx: LumenPassContext): void {
    this.disposeQuads();

    // Threshold and first downsample in one pass. The threshold is taken per 2x2 box of the filter, and what
    // a box keeps is capped, so a few extremely bright texels (the Sun's disc) stay a small glow.
    const prefilter = createQuadMaterial();
    prefilter.fragmentNode = Fn(() => {
      const knee = ctx.uBloomKnee;
      const sum = vec3(0.0).toVar();
      sampleBoxes(ctx.hdrTarget.texture, this.sourceTexel).forEach((box, index) => {
        const exposed = min(box.mul(ctx.uExposure), vec3(60000.0)).toVar();
        const luminance = max(dot(exposed, LUMA), float(1e-6)).toVar();
        const soft = clamp(luminance.sub(ctx.uBloomThreshold).add(knee), float(0.0), knee.mul(2.0));
        const kept = min(
          max(soft.mul(soft).div(knee.mul(4.0).add(1e-6)), luminance.sub(ctx.uBloomThreshold)),
          float(BLOOM_MAX_LUMINANCE),
        );
        sum.addAssign(exposed.mul(kept.div(luminance)).mul(BOX_WEIGHTS[index]));
      });
      return vec4(sum, float(1.0));
    })();
    this.prefilterQuad = new QuadMesh(prefilter);

    for (let i = 1; i < BLOOM_LEVELS; i++) {
      const down = createQuadMaterial();
      const source = this.levels[i - 1].texture;
      const texel = this.texelSizes[i - 1];
      down.fragmentNode = Fn(() => {
        const sum = vec3(0.0).toVar();
        sampleBoxes(source, texel).forEach((box, index) => {
          sum.addAssign(box.mul(BOX_WEIGHTS[index]));
        });
        return vec4(sum, float(1.0));
      })();
      this.downQuads.push(new QuadMesh(down));
    }

    // Coarsest level first: each pass blends the level below into its target through a 3x3 tent filter
    for (let i = BLOOM_LEVELS - 2; i >= 0; i--) {
      const up = createQuadMaterial();
      up.blending = CustomBlending;
      up.blendSrc = SrcAlphaFactor;
      up.blendDst = OneMinusSrcAlphaFactor;
      const source = this.levels[i + 1].texture;
      const texel = this.texelSizes[i + 1];
      up.fragmentNode = Fn(() => {
        const at = (x: number, y: number) => texture(source, uv().add(texel.mul(vec2(x, y)))).xyz;
        const corners = at(-1, -1).add(at(1, -1)).add(at(-1, 1)).add(at(1, 1));
        const edges = at(0, -1).add(at(-1, 0)).add(at(1, 0)).add(at(0, 1));
        const tent = corners
          .add(edges.mul(2.0))
          .add(at(0, 0).mul(4.0))
          .mul(1 / 16);
        return vec4(tent, ctx.uBloomRadius);
      })();
      this.upQuads.push(new QuadMesh(up));
    }
  }

  /** Blurs the HDR frame as it stands; the render target is left for the caller to set again. */
  render(renderer: WebGPURenderer): void {
    if (!this.enabled || !this.prefilterQuad) return;
    const autoClear = renderer.autoClear;
    renderer.autoClear = false;
    renderer.setRenderTarget(this.levels[0]);
    renderer.render(this.prefilterQuad, this.prefilterQuad.camera);
    this.downQuads.forEach((quad, index) => {
      renderer.setRenderTarget(this.levels[index + 1]);
      renderer.render(quad, quad.camera);
    });
    this.upQuads.forEach((quad, index) => {
      renderer.setRenderTarget(this.levels[BLOOM_LEVELS - 2 - index]);
      renderer.render(quad, quad.camera);
    });
    renderer.autoClear = autoClear;
  }

  /** Compiles each pass against the target it draws into; the render target is left for the caller to set again. */
  async compileAsync(renderer: WebGPURenderer): Promise<void> {
    if (!this.prefilterQuad) return;
    renderer.setRenderTarget(this.levels[0]);
    await renderer.compileAsync(this.prefilterQuad, this.prefilterQuad.camera);
    for (let i = 0; i < this.downQuads.length; i++) {
      renderer.setRenderTarget(this.levels[i + 1]);
      await renderer.compileAsync(this.downQuads[i], this.downQuads[i].camera);
    }
    for (let i = 0; i < this.upQuads.length; i++) {
      renderer.setRenderTarget(this.levels[BLOOM_LEVELS - 2 - i]);
      await renderer.compileAsync(this.upQuads[i], this.upQuads[i].camera);
    }
  }

  dispose(): void {
    this.disposeQuads();
    for (const level of this.levels) level.dispose();
  }

  private disposeQuads(): void {
    for (const quad of [this.prefilterQuad, ...this.downQuads, ...this.upQuads]) {
      if (!quad) continue;
      (quad.material as MeshBasicNodeMaterial).dispose();
      quad.dispose();
    }
    this.prefilterQuad = null;
    this.downQuads = [];
    this.upQuads = [];
  }
}
