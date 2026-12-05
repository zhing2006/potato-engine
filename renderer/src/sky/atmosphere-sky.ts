import {
  AtmosphereContext,
  AtmosphereLUTNode,
  AtmosphereParameters,
  getIndirectIlluminance,
  getIndirectLuminance,
  getSolarLuminance,
  getSplitIlluminance,
} from '@takram/three-atmosphere/webgpu';
import {
  abs,
  clamp,
  context,
  cos,
  cross,
  dot,
  Fn,
  float,
  floor,
  If,
  ivec2,
  Loop,
  log2,
  max,
  min,
  mix,
  normalize,
  positionGeometry,
  pow,
  screenCoordinate,
  select,
  sin,
  smoothstep,
  sqrt,
  textureLoad,
  uniform,
  vec2,
  vec3,
  vec4,
} from 'three/tsl';
import {
  FloatType,
  HalfFloatType,
  MeshBasicNodeMaterial,
  NearestFilter,
  type Node,
  QuadMesh,
  type Renderer,
  RenderTarget,
  Vector3,
  type WebGPURenderer,
} from 'three/webgpu';
import { moonPosition, type SkyLocation, sunPosition } from './celestial.ts';
import {
  ATMOSPHERE_NITS_PER_UNIT,
  DEFAULT_SKY_LIGHT_PARAMS,
  resolveSkyLight,
  type SkyLightParams,
  type SkyLightState,
} from './sky-light-model.ts';

/** Side length in texels of the octahedral sky radiance map (about 0.7 degrees per texel). */
export const SKY_PROBE_MAP_SIZE = 256;
/** Rows appended below the octahedral map; row 0 of them carries the light values, one per texel. */
const SKY_PROBE_LIGHT_ROWS = 4;
/**
 * Roughness of each level of the prefiltered sky: the sky and the ground under it averaged over the GGX lobe of
 * that roughness, for reflections too rough to trace. The levels are octahedral maps laid side by side.
 */
const SKY_PREFILTER_ROUGHNESS = [0.25, 0.5, 0.75, 1.0] as const;
/** Side length in texels of one prefiltered level (about 5.6 degrees per texel; the narrowest lobe is wider). */
const SKY_PREFILTER_MAP_SIZE = 32;
const SKY_PREFILTER_SAMPLES = 96;
const LIGHT_TEXEL_KEY = 0;
const LIGHT_TEXEL_SKY = 1;
const LIGHT_TEXEL_BOUNCE = 2;
const LIGHT_TEXEL_SUN_DISC = 3;
const LIGHT_TEXEL_MOON_DISC = 4;
/** Radiance the discs are capped at: the Sun's is several thousand times above what a half-float target holds. */
const DISC_RADIANCE_LIMIT = 30000;

const LUMA = [0.2126, 0.7152, 0.0722] as const;
/**
 * Share of the light a clear day puts on level ground (the sky's and the key body's) that a full cloud deck lets
 * through as its own even light; a thick deck lets through less, a thin bright one more.
 */
const OVERCAST_TRANSMISSION = 0.4;
/** Colour of the cloud deck's light, of luminance 1: a neutral grey with a touch of blue. */
const OVERCAST_TINT = [0.971, 1.001, 1.072] as const;
/** What is left of the Sun's and the Moon's discs behind a full cloud deck. */
const OVERCAST_DISC = 0.2;

/** Palo Alto Airport, the reference site the light model was tuned at. */
export const DEFAULT_SKY_LOCATION: SkyLocation = {
  latitudeDeg: 37.461,
  longitudeDeg: -122.115,
  elevationMeters: 2,
  worldNorthBearingDeg: 0,
};

export const DEFAULT_SKY_DATE_TIME_ISO = '2024-05-20T11:15:00-07:00';

type SkySource =
  | { kind: 'ephemeris'; date: Date }
  | { kind: 'manual'; azimuthRad: number; elevationRad: number };

export interface AtmosphereSkyOptions {
  location?: SkyLocation;
  /** Initial date and time; the Sun and the Moon are placed from it (default 2024-05-20 11:15 PDT). */
  dateTime?: Date;
  lightParams?: Partial<SkyLightParams>;
  /**
   * Engine radiance units per atmosphere radiance unit (default 7.5). Chosen so a mid-morning Sun lands near the
   * direct light level the GI clamps and denoiser thresholds were tuned for.
   */
  unitScale?: number;
  /** Diffuse albedo of the endless ground drawn below the horizon and lighting the scene from below (default 0.3). */
  groundAlbedo?: number;
  /** Height of the scene above the bottom of the atmosphere in meters (default 10). */
  observerAltitudeMeters?: number;
}

type Vec3Node = Node<'vec3'>;
type FloatNode = Node<'float'>;

function signNotZero(v: FloatNode): FloatNode {
  return select(v.greaterThanEqual(0.0), float(1.0), float(-1.0));
}

/** Maps a unit direction (Y up) to octahedral coordinates in [-1, 1]^2. */
function octahedralEncode(dir: Vec3Node): Node<'vec2'> {
  const n = dir.div(abs(dir.x).add(abs(dir.y)).add(abs(dir.z)));
  const folded = vec2(
    float(1.0).sub(abs(n.z)).mul(signNotZero(n.x)),
    float(1.0).sub(abs(n.x)).mul(signNotZero(n.z)),
  );
  return select(n.y.greaterThanEqual(0.0), vec2(n.x, n.z), folded);
}

/** Inverse of `octahedralEncode`. */
function octahedralDecode(f: Node<'vec2'>): Vec3Node {
  const y = float(1.0).sub(abs(f.x)).sub(abs(f.y));
  const t = max(y.negate(), float(0.0));
  const x = f.x.add(select(f.x.greaterThanEqual(0.0), t.negate(), t));
  const z = f.y.add(select(f.y.greaterThanEqual(0.0), t.negate(), t));
  return normalize(vec3(x, y, z));
}

/** The scattering-table node, keeping the promise of the computation it last started so `warmup` can await it. */
class TrackedLutNode extends AtmosphereLUTNode {
  /** Resolves once the tables last started are complete; null until a draw has started them. */
  tablesReady: Promise<void> | null = null;

  override updateTextures(renderer: Renderer): Promise<void> {
    this.tablesReady = super.updateTextures(renderer);
    return this.tablesReady;
  }
}

/**
 * Physically based sky from precomputed atmospheric scattering tables, lit by the Sun and the Moon.
 *
 * The sky only changes when the light does, so it is baked from the scattering tables into an octahedral map
 * whenever the Sun or the Moon moves, and everything drawn per frame reads that map: `skyRadiance` for the
 * visible sky and reflections, `probeLookup` for global illumination rays. The same bake carries the direct
 * light and sky irradiance at ground level, which are read back so CPU code (foreground lighting) uses the very
 * values the GPU draws with.
 *
 * All outputs are in engine radiance units (`unitScale` times the tables' units).
 */
export class AtmosphereSky {
  readonly context: AtmosphereContext;
  readonly unitScale: number;

  /** Direct light on a surface facing the key body, as a luminance factor (E / pi). Updated after each bake. */
  readonly keyLightColor = new Vector3(3.4, 3.3, 3.0);
  /** Sky light on level ground as a luminance factor (E / pi). Updated after each bake. */
  readonly skyAmbientColor = new Vector3(0.35, 0.45, 0.65);
  /** Light the endless ground sends back up, as a luminance factor. Updated after each bake. */
  readonly groundBounceColor = new Vector3(0.3, 0.3, 0.3);

  private readonly lutNode: TrackedLutNode;
  private readonly probeTarget: RenderTarget;
  private readonly bakeQuad: QuadMesh;
  private readonly prefilterTarget: RenderTarget;
  private readonly prefilterQuad: QuadMesh;

  private readonly uObserverUnit = uniform(new Vector3(0, 1, 0));
  private readonly uUnitScale = uniform(7.5);
  private readonly uGroundAlbedo = uniform(0.3);
  private readonly uSkyIntensity = uniform(1);
  private readonly uOvercast = uniform(0);
  private readonly uKeySaturation = uniform(1);

  private readonly uKeyDir = uniform(new Vector3(0, 1, 0));
  private readonly uKeyScale = uniform(1);
  private readonly uSkyDirA = uniform(new Vector3(0, 1, 0));
  private readonly uSkyScaleA = uniform(1);
  private readonly uSkyDirB = uniform(new Vector3(0, 1, 0));
  private readonly uSkyScaleB = uniform(0);
  private readonly uTwilightTint = uniform(new Vector3(1, 1, 1));
  private readonly uTwilightColour = uniform(1);
  private readonly uSunDir = uniform(new Vector3(0, 1, 0));
  private readonly uMoonDir = uniform(new Vector3(0, -1, 0));
  private readonly uSunDisc = uniform(1);
  private readonly uMoonDisc = uniform(0);
  private readonly uMoonFullOverPhase = uniform(1);
  private readonly uGlow = uniform(0);

  private readonly sunAngularRadius: number;
  private previousContextValue: Record<string, unknown> | null = null;
  private attachedRenderer: WebGPURenderer | null = null;

  private location: SkyLocation;
  private lightParams: SkyLightParams;
  private source: SkySource;
  private _revision = 0;

  private bakeDirty = true;
  private bakeSerial = 0;
  private appliedSerial = 0;
  private disposed = false;
  private _lightState!: SkyLightState;

  constructor(options: AtmosphereSkyOptions = {}) {
    this.unitScale = options.unitScale ?? 7.5;
    this.uUnitScale.value = this.unitScale;
    this.uGroundAlbedo.value = options.groundAlbedo ?? 0.3;

    const parameters = new AtmosphereParameters();
    this.lutNode = new TrackedLutNode(parameters);
    this.context = new AtmosphereContext(parameters, this.lutNode);
    // The precomputed 4D scattering table needs no blue-noise fetch and has no per-pixel raymarching noise
    this.context.raymarchScattering = false;

    const { bottomRadius, worldToUnit, sunAngularRadius } = this.context.parameters;
    this.sunAngularRadius = sunAngularRadius;
    const altitude = Math.max(1, options.observerAltitudeMeters ?? 10);
    this.uObserverUnit.value.set(0, (bottomRadius + altitude) * worldToUnit, 0);

    this.probeTarget = new RenderTarget(
      SKY_PROBE_MAP_SIZE,
      SKY_PROBE_MAP_SIZE + SKY_PROBE_LIGHT_ROWS,
      {
        type: FloatType,
        minFilter: NearestFilter,
        magFilter: NearestFilter,
        generateMipmaps: false,
        depthBuffer: false,
      },
    );
    this.probeTarget.texture.name = 'skyProbe';

    const bakeMaterial = new MeshBasicNodeMaterial();
    bakeMaterial.depthTest = false;
    bakeMaterial.depthWrite = false;
    bakeMaterial.vertexNode = vec4(positionGeometry.xy, float(0.0), float(1.0));
    bakeMaterial.colorNode = this.buildBakeNode();
    this.bakeQuad = new QuadMesh(bakeMaterial);

    this.prefilterTarget = new RenderTarget(
      SKY_PREFILTER_MAP_SIZE * SKY_PREFILTER_ROUGHNESS.length,
      SKY_PREFILTER_MAP_SIZE,
      {
        type: HalfFloatType,
        minFilter: NearestFilter,
        magFilter: NearestFilter,
        generateMipmaps: false,
        depthBuffer: false,
      },
    );
    this.prefilterTarget.texture.name = 'skyPrefiltered';
    const prefilterMaterial = new MeshBasicNodeMaterial();
    prefilterMaterial.depthTest = false;
    prefilterMaterial.depthWrite = false;
    prefilterMaterial.vertexNode = vec4(positionGeometry.xy, float(0.0), float(1.0));
    prefilterMaterial.colorNode = this.buildPrefilterNode();
    this.prefilterQuad = new QuadMesh(prefilterMaterial);

    this.location = { ...DEFAULT_SKY_LOCATION, ...options.location };
    this.lightParams = { ...DEFAULT_SKY_LIGHT_PARAMS, ...options.lightParams };
    this.source = {
      kind: 'ephemeris',
      date: options.dateTime ?? new Date(DEFAULT_SKY_DATE_TIME_ISO),
    };
    this.placeLight();
  }

  /** Where the Sun and the Moon are and how their light is drawn. */
  get lightState(): SkyLightState {
    return this._lightState;
  }

  /** Incremented every time the light placement changes. */
  get revision(): number {
    return this._revision;
  }

  /** The date the Sun and the Moon are placed from, or null while the Sun is placed by hand. */
  get dateTime(): Date | null {
    return this.source.kind === 'ephemeris' ? this.source.date : null;
  }

  /** Places the Sun and the Moon by the ephemeris for `date` at the current location. */
  setDateTime(date: Date): void {
    this.source = { kind: 'ephemeris', date };
    this.placeLight();
  }

  setLocation(location: SkyLocation): void {
    this.location = { ...DEFAULT_SKY_LOCATION, ...location };
    this.placeLight();
  }

  /**
   * Places the Sun by hand, with no Moon. The direction toward it is
   * `(cos(azimuth) * cos(elevation), sin(elevation), sin(azimuth) * cos(elevation))` in world axes.
   */
  setManualSun(azimuthRad: number, elevationRad: number): void {
    this.source = { kind: 'manual', azimuthRad, elevationRad };
    this.placeLight();
  }

  setLightParams(params: Partial<SkyLightParams>): void {
    this.lightParams = { ...this.lightParams, ...params };
    this.placeLight();
  }

  /** Luminance in cd/m^2 of one engine radiance unit. */
  get nitsPerEngineUnit(): number {
    return ATMOSPHERE_NITS_PER_UNIT / this.unitScale;
  }

  /** Incremented every time `keyLightColor`, `skyAmbientColor` and `groundBounceColor` are refreshed from the GPU. */
  get lightSerial(): number {
    return this.appliedSerial;
  }

  /**
   * Makes the scattering tables reachable from shaders built by `renderer`, computes them, and bakes the first
   * sky probe. Must resolve before the first frame that draws the sky.
   */
  async warmup(renderer: WebGPURenderer): Promise<void> {
    if (this.attachedRenderer !== renderer) {
      this.detach();
      const previous = (renderer.contextNode.value as Record<string, unknown> | undefined) ?? {};
      this.previousContextValue = previous;
      renderer.contextNode = context({ ...previous, getAtmosphere: () => this.context });
      this.attachedRenderer = renderer;
    }

    await renderer.compileAsync(this.bakeQuad, this.bakeQuad.camera);
    await renderer.compileAsync(this.prefilterQuad, this.prefilterQuad.camera);
    // The first draw makes the table node allocate its textures and start computing them over several idle slices
    this.renderBake(renderer);
    const tablesReady = this.lutNode.tablesReady;
    if (!tablesReady) throw new Error('The first sky bake did not start the scattering tables');
    await tablesReady;
    this.bakeDirty = true;
    await this.update(renderer);
  }

  private placeLight(): void {
    let state: SkyLightState;
    if (this.source.kind === 'ephemeris') {
      const sun = sunPosition(this.source.date, this.location);
      const moon = moonPosition(this.source.date, this.location);
      state = resolveSkyLight(sun, moon, this.lightParams);
    } else {
      const { azimuthRad, elevationRad } = this.source;
      const cosEl = Math.cos(elevationRad);
      state = resolveSkyLight(
        {
          elevationDeg: (elevationRad * 180) / Math.PI,
          direction: [
            Math.cos(azimuthRad) * cosEl,
            Math.sin(elevationRad),
            Math.sin(azimuthRad) * cosEl,
          ],
        },
        null,
        this.lightParams,
      );
    }
    const skyIntensity = this.lightParams.skyIntensity;
    this._revision++;
    this._lightState = state;
    this.uKeyDir.value.set(state.keyDirection[0], state.keyDirection[1], state.keyDirection[2]);
    this.uKeyScale.value = state.keyScale;
    this.uSkyDirA.value.set(state.skyDirectionA[0], state.skyDirectionA[1], state.skyDirectionA[2]);
    this.uSkyScaleA.value = state.skyScaleA;
    this.uSkyDirB.value.set(state.skyDirectionB[0], state.skyDirectionB[1], state.skyDirectionB[2]);
    this.uSkyScaleB.value = state.skyScaleB;
    this.uTwilightTint.value.set(
      state.twilightTint[0],
      state.twilightTint[1],
      state.twilightTint[2],
    );
    this.uTwilightColour.value = state.twilightColour;
    this.uSunDir.value.set(state.sunDirection[0], state.sunDirection[1], state.sunDirection[2]);
    this.uMoonDir.value.set(state.moonDirection[0], state.moonDirection[1], state.moonDirection[2]);
    this.uSunDisc.value = state.sunDisc;
    this.uMoonDisc.value = state.moonDisc;
    this.uMoonFullOverPhase.value = state.moonFullOverPhase;
    this.uGlow.value = state.glow;
    this.uSkyIntensity.value = skyIntensity;
    this.uOvercast.value = Math.max(0, Math.min(1, this.lightParams.overcast));
    this.uKeySaturation.value = Math.max(0, Math.min(1, this.lightParams.keyColorSaturation));
    this.bakeDirty = true;
  }

  /**
   * Re-bakes the sky probe if the light changed and reads the light values back. The GPU probe is current as soon
   * as this returns; the returned promise resolves once the CPU copies are too (`null` when nothing was baked).
   */
  update(renderer: WebGPURenderer): Promise<void> | null {
    if (!this.bakeDirty || this.disposed) return null;
    this.bakeDirty = false;
    const serial = ++this.bakeSerial;
    this.renderBake(renderer);

    return renderer
      .readRenderTargetPixelsAsync(
        this.probeTarget,
        0,
        SKY_PROBE_MAP_SIZE,
        SKY_PROBE_MAP_SIZE,
        SKY_PROBE_LIGHT_ROWS,
      )
      .then((data) => {
        // A newer bake is already in flight; its values supersede these
        if (this.disposed || serial < this.appliedSerial) return;
        this.appliedSerial = serial;
        const px = data as unknown as ArrayLike<number>;
        this.keyLightColor.set(
          px[LIGHT_TEXEL_KEY * 4],
          px[LIGHT_TEXEL_KEY * 4 + 1],
          px[LIGHT_TEXEL_KEY * 4 + 2],
        );
        this.skyAmbientColor.set(
          px[LIGHT_TEXEL_SKY * 4],
          px[LIGHT_TEXEL_SKY * 4 + 1],
          px[LIGHT_TEXEL_SKY * 4 + 2],
        );
        this.groundBounceColor.set(
          px[LIGHT_TEXEL_BOUNCE * 4],
          px[LIGHT_TEXEL_BOUNCE * 4 + 1],
          px[LIGHT_TEXEL_BOUNCE * 4 + 2],
        );
      });
  }

  /**
   * Sky radiance along `rayDir`, with the endless ground below the horizon, read from the baked probe with
   * bilinear filtering: the sky only changes when the light does, so nothing is worked out per pixel but the
   * lookup. With `discEdge` given, the discs of the Sun and the Moon are drawn on top; `discEdge` is the angle
   * one pixel subtends, used to soften their edges, and `discGain` (default 1) scales their brightness.
   */
  skyRadiance(rayDirInput: Vec3Node, discEdge?: FloatNode, discGain?: FloatNode): Vec3Node {
    return Fn(() => {
      const rayDir = normalize(rayDirInput).toConst();
      const aboveGround = this.aboveGround(rayDir).toConst();
      const sky = mix(
        this.lightTexel(LIGHT_TEXEL_BOUNCE),
        this.probeLookupBilinear(rayDir),
        aboveGround,
      ).toVar();

      if (discEdge) {
        If(max(dot(rayDir, this.uSunDir), dot(rayDir, this.uMoonDir)).greaterThan(0.995), () => {
          const threshold = float((1 - Math.cos(this.sunAngularRadius)) * 2);
          const discToward = (body: Vec3Node) => {
            const delta = rayDir.sub(body).toConst();
            const dist2 = dot(delta, delta);
            // d(dist2) across one pixel, in place of fwidth: this runs inside non-uniform control flow
            const edge = max(sqrt(dist2).mul(discEdge).mul(2.0), float(1e-7));
            // 1 inside the disc, 0 outside; smoothstep needs its edges in ascending order
            const outside = smoothstep(threshold.sub(edge), threshold, dist2);
            return { delta, shape: float(1.0).sub(outside) };
          };
          const sunDisc = discToward(this.uSunDir);
          const moonDisc = discToward(this.uMoonDir);
          // The Moon's disc, the size of the Sun's, lit on the side toward the Sun
          const onDisc = moonDisc.delta.div(this.sunAngularRadius).toConst();
          const discNormal = onDisc.sub(
            this.uMoonDir.mul(sqrt(max(float(1.0).sub(dot(onDisc, onDisc)), float(0.0)))),
          );
          const moonLit = smoothstep(-0.02, 0.06, dot(discNormal, this.uSunDir)).mul(
            this.uMoonFullOverPhase,
          );
          const discs = this.lightTexel(LIGHT_TEXEL_SUN_DISC)
            .mul(sunDisc.shape)
            .add(this.lightTexel(LIGHT_TEXEL_MOON_DISC).mul(moonDisc.shape).mul(moonLit));
          // The ground hides a disc below the horizon, as it does the sky
          sky.addAssign(discs.mul(aboveGround).mul(discGain ?? float(1.0)));
        });
      }

      // The Sun's disc is several thousand times above what a half-float target holds
      return min(sky, vec3(DISC_RADIANCE_LIMIT));
    })();
  }

  /**
   * Sky radiance along `dir`, with the endless ground below the horizon, from the nearest texel of the baked
   * probe (no discs). Cheaper than `skyRadiance` and usable in any shader stage; meant for diffuse rays.
   */
  probeLookup(dir: Vec3Node): Vec3Node {
    return Fn(() => {
      const uv = octahedralEncode(dir).mul(0.5).add(0.5);
      const maxTexel = float(SKY_PROBE_MAP_SIZE - 1);
      const tx = clamp(floor(uv.x.mul(SKY_PROBE_MAP_SIZE)), float(0.0), maxTexel).toInt();
      const ty = clamp(floor(uv.y.mul(SKY_PROBE_MAP_SIZE)), float(0.0), maxTexel).toInt();
      const skyCol = textureLoad(this.probeTarget.texture, ivec2(tx, ty)).xyz.toVar();
      If(dir.y.lessThan(0.03), () => {
        skyCol.assign(mix(this.lightTexel(LIGHT_TEXEL_BOUNCE), skyCol, this.aboveGround(dir)));
      });
      return skyCol;
    })();
  }

  /**
   * The sky and the endless ground averaged over the GGX lobe of `roughness` around `dir` (no discs), from the
   * prefiltered levels. Below the roughness of the first level it returns that level.
   */
  prefilteredSky(dir: Vec3Node, roughness: FloatNode): Vec3Node {
    const levels = SKY_PREFILTER_ROUGHNESS.length;
    const first = SKY_PREFILTER_ROUGHNESS[0];
    const step = SKY_PREFILTER_ROUGHNESS[1] - first;
    const level = clamp(roughness.sub(first).div(step), float(0.0), float(levels - 1)).toConst();
    const level0 = floor(level).toConst();
    const level1 = min(level0.add(1.0), float(levels - 1));

    const uv = octahedralEncode(dir).mul(0.5).add(0.5);
    const maxTexel = float(SKY_PREFILTER_MAP_SIZE - 1);
    const p = uv.mul(SKY_PREFILTER_MAP_SIZE).sub(0.5);
    const p0 = floor(p);
    const f = p.sub(p0);
    const x0 = clamp(p0.x, float(0.0), maxTexel).toConst();
    const y0 = clamp(p0.y, float(0.0), maxTexel).toInt().toConst();
    const x1 = clamp(p0.x.add(1.0), float(0.0), maxTexel).toConst();
    const y1 = clamp(p0.y.add(1.0), float(0.0), maxTexel).toInt().toConst();
    const tex = this.prefilterTarget.texture;
    const lookup = (levelIndex: FloatNode): Vec3Node => {
      const offset = levelIndex.mul(SKY_PREFILTER_MAP_SIZE);
      const xa = x0.add(offset).toInt();
      const xb = x1.add(offset).toInt();
      const top = mix(
        textureLoad(tex, ivec2(xa, y0)).xyz,
        textureLoad(tex, ivec2(xb, y0)).xyz,
        f.x,
      );
      const bottom = mix(
        textureLoad(tex, ivec2(xa, y1)).xyz,
        textureLoad(tex, ivec2(xb, y1)).xyz,
        f.x,
      );
      return mix(top, bottom, f.y);
    };
    return mix(lookup(level0), lookup(level1), level.sub(level0));
  }

  /** 0 where a direction looks at the endless ground, 1 where it looks at the sky, blended across the horizon. */
  private aboveGround(dir: Vec3Node): FloatNode {
    return smoothstep(-0.04, 0.03, dir.y);
  }

  /**
   * Bilinear lookup of the baked sky. Directions below the horizon hold the horizon's sky (see `scatteredSky`),
   * so the map has no sharp edge for the filter to stair-step along.
   */
  private probeLookupBilinear(dir: Vec3Node): Vec3Node {
    const uv = octahedralEncode(dir).mul(0.5).add(0.5);
    const maxTexel = float(SKY_PROBE_MAP_SIZE - 1);
    const p = uv.mul(SKY_PROBE_MAP_SIZE).sub(0.5);
    const p0 = floor(p);
    const f = p.sub(p0);
    const x0 = clamp(p0.x, float(0.0), maxTexel).toInt();
    const y0 = clamp(p0.y, float(0.0), maxTexel).toInt();
    const x1 = clamp(p0.x.add(1.0), float(0.0), maxTexel).toInt();
    const y1 = clamp(p0.y.add(1.0), float(0.0), maxTexel).toInt();
    const tex = this.probeTarget.texture;
    const top = mix(textureLoad(tex, ivec2(x0, y0)).xyz, textureLoad(tex, ivec2(x1, y0)).xyz, f.x);
    const bottom = mix(
      textureLoad(tex, ivec2(x0, y1)).xyz,
      textureLoad(tex, ivec2(x1, y1)).xyz,
      f.x,
    );
    return mix(top, bottom, f.y);
  }

  /** One of the light values the bake writes below the octahedral map. */
  private lightTexel(index: number): Vec3Node {
    return textureLoad(this.probeTarget.texture, ivec2(index, SKY_PROBE_MAP_SIZE)).xyz;
  }

  /**
   * Sky radiance along `dir` worked out from the scattering tables, without the discs. Directions below the
   * horizon get the sky at the horizon under them: the ground is blended in when the map is read, where the
   * horizon is exact rather than a row of texels. Only the bake evaluates this.
   */
  private scatteredSky(dir: Vec3Node): Vec3Node {
    const rayDir = normalize(vec3(dir.x, max(dir.y, float(0.0)), dir.z)).toConst();
    const transfer = getIndirectLuminance(
      this.uObserverUnit,
      rayDir,
      vec2(0.0),
      this.uSkyDirA,
    ).toConst();
    const clear = this.scattered(
      vec3(transfer.get('luminance')),
      () =>
        vec3(
          getIndirectLuminance(this.uObserverUnit, rayDir, vec2(0.0), this.uSkyDirB).get(
            'luminance',
          ),
        ),
      this.towardBodyA(rayDir),
    );
    // The cloud deck is the CIE overcast sky: grey, three times as bright overhead as at the horizon, with a
    // zenith of 9/7 of its light on level ground
    const overcast = vec3(...OVERCAST_TINT).mul(
      this.overcastGroundLight()
        .mul(9 / 7)
        .mul(rayDir.y.mul(2.0).add(1.0).div(3.0)),
    );
    const skyLum = mix(clear, overcast, this.uOvercast)
      .mul(this.uSkyIntensity)
      .add(this.skyGlow(rayDir));
    return skyLum.mul(this.uUnitScale);
  }

  /** Radiance of a body's disc seen from the ground: the Sun's own luminance through the air toward `bodyDir`. */
  private discRadiance(bodyDir: Vec3Node, scale: FloatNode): Vec3Node {
    const transmittance = vec3(
      getIndirectLuminance(this.uObserverUnit, bodyDir, vec2(0.0), this.uSkyDirA).get(
        'transmittance',
      ),
    );
    return min(
      vec3(getSolarLuminance()).mul(transmittance).mul(scale).mul(this.uUnitScale),
      vec3(DISC_RADIANCE_LIMIT),
    );
  }

  /**
   * What the eye makes of a colour by its brightness: in the dark the rods see it, without colour and bluer, and
   * from a few cd/m^2 up the cones see it as it is, so a lamp-lit patch keeps its colour beside a moonlit wall.
   */
  nightVision(color: Vec3Node): Vec3Node {
    const y = dot(color, vec3(...LUMA)).toConst();
    const log10Nits = log2(max(y.mul(this.nitsPerEngineUnit), float(1e-8))).mul(0.30103);
    const rodTint = vec3(0.88, 1.0, 1.33);
    return mix(rodTint.mul(y), color, smoothstep(Math.log10(0.3), Math.log10(3), log10Nits));
  }

  dispose(): void {
    this.disposed = true;
    this.detach();
    this.probeTarget.dispose();
    (this.bakeQuad.material as MeshBasicNodeMaterial).dispose();
    this.bakeQuad.dispose();
    this.prefilterTarget.dispose();
    (this.prefilterQuad.material as MeshBasicNodeMaterial).dispose();
    this.prefilterQuad.dispose();
    this.context.dispose();
  }

  private detach(): void {
    if (this.attachedRenderer && this.previousContextValue) {
      this.attachedRenderer.contextNode = context(this.previousContextValue);
    }
    this.attachedRenderer = null;
    this.previousContextValue = null;
  }

  private renderBake(renderer: WebGPURenderer): void {
    const prevTarget = renderer.getRenderTarget();
    const prevMrt = renderer.getMRT();
    renderer.setMRT(null);
    renderer.setRenderTarget(this.probeTarget);
    renderer.render(this.bakeQuad, this.bakeQuad.camera);
    // The prefiltered levels are integrals of the map just baked
    renderer.setRenderTarget(this.prefilterTarget);
    renderer.render(this.prefilterQuad, this.prefilterQuad.camera);
    renderer.setRenderTarget(prevTarget);
    renderer.setMRT(prevMrt);
  }

  /** How far a direction is toward body A: 0 beyond 60 degrees from it, 1 within 18 degrees. */
  private towardBodyA(rayDir: Vec3Node): FloatNode {
    return smoothstep(0.5, 0.95, dot(rayDir, this.uSkyDirA));
  }

  /**
   * Light scattered by the air from both bodies. `first` is body A's, tinted for twilight except toward the body
   * itself; `second` is body B's and is only evaluated while it gives any.
   */
  private scattered(first: Vec3Node, second: () => Vec3Node, towardBody?: FloatNode): Vec3Node {
    return Fn(() => {
      const tinted = first
        .mul(mix(this.uTwilightTint, vec3(1.0), towardBody ?? float(0.0)))
        .toConst();
      const sum = mix(vec3(dot(tinted, vec3(...LUMA))), tinted, this.uTwilightColour)
        .mul(this.uSkyScaleA)
        .toVar();
      If(this.uSkyScaleB.greaterThan(0.0), () => {
        sum.addAssign(second().mul(this.uSkyScaleB));
      });
      return sum;
    })();
  }

  /**
   * The glow of man-made light in the night sky: a bluish grey overhead, warming and brightening toward the
   * horizon. Both colours have a luminance of 1.
   */
  private skyGlow(rayDir: Vec3Node): Vec3Node {
    const low = pow(float(1.0).sub(max(rayDir.y, float(0.0))), 3.0);
    return vec3(0.913, 1.0, 1.25)
      .add(vec3(1.345, 0.941, 0.565).mul(low))
      .mul(this.uGlow);
  }

  /**
   * The clear day's direct light on a surface facing the key body and sky light on level ground, as luminance
   * factors in atmosphere units, before `skyIntensity` and the night glow.
   */
  private clearSurfaceLight(): { key: Vec3Node; sky: Vec3Node } {
    const up = vec3(0.0, 1.0, 0.0);
    const split = getSplitIlluminance(this.uObserverUnit, this.uKeyDir, this.uKeyDir).toConst();
    const key = vec3(split.get('direct')).mul(this.uKeyScale).div(Math.PI).toConst();
    const sky = this.scattered(
      vec3(getIndirectIlluminance(this.uObserverUnit, up, this.uSkyDirA)),
      () => vec3(getIndirectIlluminance(this.uObserverUnit, up, this.uSkyDirB)),
    )
      .div(Math.PI)
      .toConst();
    return { key, sky };
  }

  /**
   * Luminance factor of the cloud deck's light on level ground, before `skyIntensity`: what it lets through of
   * the clear day's sky light and direct light there.
   */
  private overcastGroundLight(): FloatNode {
    const { key, sky } = this.clearSurfaceLight();
    const cosZenith = max(this.uKeyDir.y, float(0.0));
    return dot(key.mul(cosZenith).add(sky), vec3(...LUMA)).mul(OVERCAST_TRANSMISSION);
  }

  /** A body's light with only `keyColorSaturation` of the colour the air gives it, at the same luminance. */
  private keyColour(light: Vec3Node): Vec3Node {
    return mix(vec3(dot(light, vec3(...LUMA))), light, this.uKeySaturation);
  }

  /** What the cloud deck leaves of a disc. */
  private overcastDiscDimming(): FloatNode {
    return mix(float(1.0), float(OVERCAST_DISC), this.uOvercast);
  }

  /** Direct light, sky light and ground bounce at ground level, as luminance factors in atmosphere units. */
  private surfaceLight(): { key: Vec3Node; sky: Vec3Node; bounce: Vec3Node } {
    const clear = this.clearSurfaceLight();
    const key = this.keyColour(clear.key).toConst();
    const clearSky = clear.sky;
    const glowIlluminance = vec3(0.913, 1.0, 1.25)
      .add(vec3(1.345, 0.941, 0.565).mul(0.1))
      .mul(this.uGlow);
    const overcastSky = vec3(...OVERCAST_TINT).mul(this.overcastGroundLight());
    const sky = mix(clearSky, overcastSky, this.uOvercast)
      .mul(this.uSkyIntensity)
      .add(glowIlluminance)
      .toConst();
    const cosZenith = max(this.uKeyDir.y, float(0.0));
    const bounce = key.mul(cosZenith).add(sky).mul(this.uGroundAlbedo).toConst();
    return { key, sky, bounce };
  }

  /**
   * One prefiltered level per `SKY_PREFILTER_MAP_SIZE` columns: each texel integrates the baked sky (with the
   * ground under it) over the GGX lobe of the level's roughness around the texel's direction, by importance
   * sampling the lobe as seen along its own axis.
   */
  private buildPrefilterNode(): Node<'vec4'> {
    return Fn(() => {
      const pix = floor(screenCoordinate.xy);
      const levelIndex = floor(pix.x.div(SKY_PREFILTER_MAP_SIZE));
      const local = vec2(pix.x.sub(levelIndex.mul(SKY_PREFILTER_MAP_SIZE)), pix.y);
      const axis = octahedralDecode(
        local.add(0.5).div(SKY_PREFILTER_MAP_SIZE).mul(2.0).sub(1.0),
      ).toConst();

      const step = SKY_PREFILTER_ROUGHNESS[1] - SKY_PREFILTER_ROUGHNESS[0];
      const roughness = levelIndex.mul(step).add(SKY_PREFILTER_ROUGHNESS[0]);
      const alpha = roughness.mul(roughness);
      const alpha2 = alpha.mul(alpha).toConst();

      const upRef = select(abs(axis.y).lessThan(0.92), vec3(0.0, 1.0, 0.0), vec3(1.0, 0.0, 0.0));
      const tangent = normalize(cross(upRef, axis)).toConst();
      const bitangent = cross(axis, tangent).toConst();

      const sum = vec3(0.0).toVar();
      const sumWeight = float(0.0).toVar();
      Loop(SKY_PREFILTER_SAMPLES, ({ i }) => {
        // Fibonacci lattice over the unit square
        const u1 = float(i).add(0.5).div(SKY_PREFILTER_SAMPLES);
        const phi = float(i).mul(2.39996323);
        const cos2 = float(1.0).sub(u1).div(alpha2.sub(1.0).mul(u1).add(1.0));
        const cosTheta = sqrt(cos2);
        const sinTheta = sqrt(max(float(1.0).sub(cos2), float(0.0)));
        const half = tangent
          .mul(sinTheta.mul(cos(phi)))
          .add(bitangent.mul(sinTheta.mul(sin(phi))))
          .add(axis.mul(cosTheta));
        const light = half.mul(cosTheta.mul(2.0)).sub(axis);
        const weight = cos2.mul(2.0).sub(1.0);
        If(weight.greaterThan(0.0), () => {
          sum.addAssign(this.probeLookup(light).mul(weight));
          sumWeight.addAssign(weight);
        });
      });
      return vec4(sum.div(max(sumWeight, float(1e-4))), float(1.0));
    })();
  }

  private buildBakeNode(): Node<'vec4'> {
    return Fn(() => {
      const pix = floor(screenCoordinate.xy);
      const out = vec3(0.0).toVar();
      If(pix.y.lessThan(float(SKY_PROBE_MAP_SIZE)), () => {
        const f = pix.add(0.5).div(SKY_PROBE_MAP_SIZE).mul(2.0).sub(1.0);
        out.assign(this.scatteredSky(octahedralDecode(f)));
      }).ElseIf(pix.y.lessThan(float(SKY_PROBE_MAP_SIZE + 1)), () => {
        const light = this.surfaceLight();
        If(pix.x.lessThan(LIGHT_TEXEL_KEY + 0.5), () => {
          out.assign(light.key.mul(this.uUnitScale));
        })
          .ElseIf(pix.x.lessThan(LIGHT_TEXEL_SKY + 0.5), () => {
            out.assign(light.sky.mul(this.uUnitScale));
          })
          .ElseIf(pix.x.lessThan(LIGHT_TEXEL_BOUNCE + 0.5), () => {
            out.assign(light.bounce.mul(this.uUnitScale));
          })
          .ElseIf(pix.x.lessThan(LIGHT_TEXEL_SUN_DISC + 0.5), () => {
            out.assign(
              this.keyColour(this.discRadiance(this.uSunDir, this.uSunDisc)).mul(
                this.overcastDiscDimming(),
              ),
            );
          })
          .ElseIf(pix.x.lessThan(LIGHT_TEXEL_MOON_DISC + 0.5), () => {
            out.assign(
              this.keyColour(this.discRadiance(this.uMoonDir, this.uMoonDisc)).mul(
                this.overcastDiscDimming(),
              ),
            );
          });
      });
      return vec4(out, float(1.0));
    })();
  }
}
