import { initPhysicsEngine, type SimulationWorld } from '@potato-engine/core';
import {
  type AutoExposureParams,
  checkWebGPUSupport,
  type EnginePrecompileProgress,
  EngineRenderer,
  type GpuPassTimings,
  LumenGiPipeline,
  type ReflectionDebugView,
  renderWebGPUUnsupportedNotice,
} from '@potato-engine/renderer';
import {
  AnimationClip,
  AnimationMixer,
  BoxGeometry,
  CylinderGeometry,
  DataTexture,
  Group,
  LoopRepeat,
  Mesh,
  Quaternion,
  RepeatWrapping,
  SphereGeometry,
  SRGBColorSpace,
  Vector3,
  VectorKeyframeTrack,
} from 'three/webgpu';
import { SANDBOX_CAMPFIRE, SANDBOX_CAMPFIRE_POSITION } from './sandbox-effects.ts';
import {
  buildSampleGlbSolidBlock,
  buildSampleVoxCrate,
  createSandboxSimulation,
} from './sandbox-scenes.ts';

/**
 * Textured meshes drawn into the voxel G-Buffer, set in the sunlit gallery: one hung 1cm off the west wall,
 * one lying in the window's sunlight and one lying in the room's shade, with an upright block, a ball and a
 * thin rod by the sunlit one. They should be lit like the voxels around them and cast sun shadows.
 */
function addMeshGBufferDemo(engine: EngineRenderer): void {
  const size = 32;
  const pixels = new Uint8Array(size * size * 4);
  for (let y = 0; y < size; y++) {
    for (let x = 0; x < size; x++) {
      const light = ((x >> 2) + (y >> 2)) % 2 === 0;
      const i = (y * size + x) * 4;
      pixels[i] = light ? 196 : 58;
      pixels[i + 1] = light ? 172 : 64;
      pixels[i + 2] = light ? 120 : 72;
      pixels[i + 3] = 255;
    }
  }
  const map = new DataTexture(pixels, size, size);
  map.colorSpace = SRGBColorSpace;
  map.wrapS = RepeatWrapping;
  map.wrapT = RepeatWrapping;
  const material = LumenGiPipeline.createMeshGBufferMaterial({ map, staticWorldSpace: true });

  const floorY = 1.0;
  const hung = new Mesh(new BoxGeometry(0.06, 0.24, 0.9), material);
  hung.position.set(10.3 + 0.01 + 0.03, 2.0, 31.0);
  const sunlit = new Mesh(new BoxGeometry(0.9, 0.06, 0.24), material);
  sunlit.position.set(18.6, floorY + 0.03, 32.5);
  sunlit.rotation.y = 0.4;
  const shaded = new Mesh(new BoxGeometry(0.9, 0.06, 0.24), material);
  shaded.position.set(12.5, floorY + 0.03, 35.0);
  shaded.rotation.y = -0.3;
  const upright = new Mesh(new BoxGeometry(0.12, 0.4, 0.12), material);
  upright.position.set(17.6, floorY + 0.2, 31.2);
  // A ball resting on the floor: the underside curves to within a few centimeters of the voxels
  const ball = new Mesh(new SphereGeometry(0.06, 24, 16), material);
  ball.position.set(17.9, floorY + 0.06, 31.6);
  // A rod as thin as a barrel, held 8cm over the floor: its sun shadow is a thin line apart from it
  const rod = new Mesh(new CylinderGeometry(0.01, 0.01, 0.8, 12), material);
  rod.rotation.z = Math.PI / 2;
  rod.rotation.y = -0.6;
  rod.position.set(18.9, floorY + 0.08, 31.6);
  engine.scene.add(hung, sunlit, shaded, upright, ball, rod);
}

const WORLD_UP = new Vector3(0, 1, 0);
const LOCAL_RIGHT = new Vector3(1, 0, 0);
const MAX_PITCH_RAD = (85 * Math.PI) / 180;
const BASE_POINTER_SPIKE_PX = 520;
const MAX_POINTER_SPIKE_PX = 900;

const SANDBOX_URL_PARAMS = new URLSearchParams(window.location.search);
const SANDBOX_GI_OPTIONS = {
  worldProbeOriginMeters: [6, 0.4, 10] as const,
  worldProbeCellMeters: 1.0,
  worldProbeDims: [34, 10, 30] as const,
  // `?meshAo=0`, `?meshShadow=0` and `?bloom=0` turn the occlusion and the sun shadows of meshes and the
  // bloom off, for comparing a spot with and without them
  meshOcclusion: SANDBOX_URL_PARAMS.get('meshAo') !== '0',
  meshShadows: SANDBOX_URL_PARAMS.get('meshShadow') !== '0',
  bloom: SANDBOX_URL_PARAMS.get('bloom') !== '0',
};

/**
 * The exposure follows the view only from one stop darker to two stops brighter than the reference, the limits
 * the game's firing range uses, so night stays night and the sealed dark room stays dark until it is breached.
 * The stock range lifts them by up to twelve stops, which blows out anything lit in them.
 */
const SANDBOX_AUTO_EXPOSURE: Partial<AutoExposureParams> = { minEv: -1, maxEv: 2 };

// Palo Alto Airport on 20 May, the site and date the sky's light model was tuned at. The world is turned so the
// mid-morning Sun stands where the scene's sunlit walls and the wall-breach demo expect it.
const SANDBOX_SKY_OPTIONS = {
  location: {
    latitudeDeg: 37.461,
    longitudeDeg: -122.115,
    elevationMeters: 2,
    worldNorthBearingDeg: -38.5,
  },
};
const SANDBOX_DATE = '2024-05-20';
const SANDBOX_UTC_OFFSET = '-07:00';

function formatClock(minutesOfDay: number): string {
  const hh = String(Math.floor(minutesOfDay / 60)).padStart(2, '0');
  const mm = String(minutesOfDay % 60).padStart(2, '0');
  return `${hh}:${mm}`;
}

function sandboxDateAt(minutesOfDay: number): Date {
  return new Date(`${SANDBOX_DATE}T${formatClock(minutesOfDay)}:00${SANDBOX_UTC_OFFSET}`);
}

function formatGpuTimings(timings: GpuPassTimings | null): string {
  if (!timings) return 'timestamp-query unavailable';
  const entries = Object.entries(timings).filter(([, ms]) => ms >= 0.005);
  const total = entries.reduce((sum, [, ms]) => sum + ms, 0);
  const parts = entries.map(([label, ms]) => `${label} ${ms.toFixed(2)}`);
  return `${parts.join(' · ')}
total ${total.toFixed(2)}`;
}

function wrapAngleRad(rad: number): number {
  let a = rad % (Math.PI * 2);
  if (a > Math.PI) a -= Math.PI * 2;
  if (a < -Math.PI) a += Math.PI * 2;
  return a;
}

/** Yields one paint + macrotask so DOM progress bar updates render before synchronous CPU work. */
function nextPaint(): Promise<void> {
  return new Promise((resolve) => {
    requestAnimationFrame(() => setTimeout(resolve, 0));
  });
}

async function bootstrap(): Promise<void> {
  const appEl = document.getElementById('app')!;
  const canvas = document.getElementById('viewport') as HTMLCanvasElement;
  const loadingOverlayEl = document.getElementById('loading-overlay')!;
  const loadingStageEl = document.getElementById('loading-stage')!;
  const loadingPctEl = document.getElementById('loading-pct')!;
  const loadingBarEl = document.getElementById('loading-bar')!;
  const loadingDetailEl = document.getElementById('loading-detail')!;

  let isLoading = true;
  const setLoadingProgress = (percent: number, stage: string, detail = '') => {
    const clamped = Math.max(0, Math.min(100, Math.round(percent)));
    loadingOverlayEl.classList.remove('hidden');
    loadingStageEl.textContent = stage;
    loadingPctEl.textContent = `${clamped}%`;
    loadingBarEl.style.width = `${clamped}%`;
    loadingDetailEl.textContent = detail;
  };
  const hideLoadingOverlay = () => {
    isLoading = false;
    loadingOverlayEl.classList.add('hidden');
  };

  setLoadingProgress(
    4,
    'Checking WebGPU support...',
    'Requesting a GPU adapter and device features',
  );
  await nextPaint();

  const gpuCheck = await checkWebGPUSupport();
  if (!gpuCheck.supported) {
    loadingOverlayEl.classList.add('hidden');
    renderWebGPUUnsupportedNotice(appEl, gpuCheck.reason);
    return;
  }

  setLoadingProgress(12, 'Initializing physics...', 'Loading the Rapier3D WASM rigid-body solver');
  await nextPaint();
  await initPhysicsEngine();

  let currentChunkSize: 16 | 32 = 32;

  setLoadingProgress(
    22,
    'Building the voxel test scene...',
    'Generating a 48m x 24m x 48m high-resolution voxel world',
  );
  await nextPaint();
  let simWorld: SimulationWorld = createSandboxSimulation(currentChunkSize);

  const applySandboxExplosion = (
    wx: number,
    wy: number,
    wz: number,
    radiusMeters: number,
    power: number,
    impulseStrength = radiusMeters * 22,
  ) => {
    return simWorld.applyExplosionOrImpact(wx, wy, wz, radiusMeters, { power, impulseStrength });
  };

  setLoadingProgress(
    34,
    'Initializing the WebGPU renderer...',
    'Creating texture arrays, GPU voxel buffers and the GI pipeline',
  );
  await nextPaint();

  let engine: EngineRenderer;
  try {
    engine = await EngineRenderer.create({
      canvas,
      simulation: simWorld,
      giOptions: SANDBOX_GI_OPTIONS,
      skyOptions: SANDBOX_SKY_OPTIONS,
      trackGpuTimings: true,
    });
  } catch (err: unknown) {
    const reason = err instanceof Error ? err.message : String(err);
    loadingOverlayEl.classList.add('hidden');
    renderWebGPUUnsupportedNotice(appEl, reason);
    return;
  }

  // Enforce YXZ rotation order and compose camera orientation strictly via pure quaternions
  // (qYaw * qPitch) so looking near straight up/down never encounters gimbal flips or roll drift!
  engine.camera.rotation.order = 'YXZ';
  const qYaw = new Quaternion();
  const qPitch = new Quaternion();

  // Position camera initially inside the sealed dark room facing the sunlit East wall!
  let yaw = -Math.PI * 0.54;
  let pitch = -0.05;
  let walkMode = false;
  const walkVelocity = new Vector3();
  const playerPos = new Vector3(13.2, 2.5, 17.6);
  // `?cam=x,y,z,yawDeg,pitchDeg` starts the camera somewhere else, for looking at one spot repeatably
  const camParam = new URLSearchParams(window.location.search).get('cam');
  if (camParam) {
    const [cx, cy, cz, yawDeg, pitchDeg] = camParam.split(',').map(Number);
    if ([cx, cy, cz, yawDeg, pitchDeg].every(Number.isFinite)) {
      playerPos.set(cx, cy, cz);
      yaw = (yawDeg * Math.PI) / 180;
      pitch = (pitchDeg * Math.PI) / 180;
    }
  }
  addMeshGBufferDemo(engine);

  const syncCameraTransform = () => {
    engine.camera.position.copy(playerPos);
    qYaw.setFromAxisAngle(WORLD_UP, yaw);
    qPitch.setFromAxisAngle(LOCAL_RIGHT, pitch);
    engine.camera.quaternion.copy(qYaw).multiply(qPitch).normalize();
  };
  syncCameraTransform();

  // Setup E4 Foreground Clear-Depth Test Rig + Keyframe Timeline Sound Trigger (zero game concepts!)
  const fgRigRoot = new Group();
  const fgMat = engine.foreground.createProbeLitMaterial({ baseColor: 0xd8dee9 });
  const fgBlock = new Mesh(new BoxGeometry(0.14, 0.14, 0.36), fgMat);
  fgBlock.position.set(0.28, -0.22, -0.48);
  fgRigRoot.add(fgBlock);
  engine.foreground.add(fgRigRoot);

  const bobTrack = new VectorKeyframeTrack(
    '.position',
    [0, 0.9, 1.8],
    [0.28, -0.22, -0.48, 0.28, -0.17, -0.44, 0.28, -0.22, -0.48],
  );
  const bobClip = new AnimationClip('fg_test_oscillation', 1.8, [bobTrack]);
  const fgMixer = new AnimationMixer(fgBlock);
  const bobAction = fgMixer.clipAction(bobClip);
  bobAction.setLoop(LoopRepeat, Number.POSITIVE_INFINITY);
  bobAction.play();

  let fgSoundEnabled = false;
  engine.timelineEvents.registerAction(bobAction, [{ timeSec: 0.9, payload: 'apex_tick' }], () => {
    if (fgSoundEnabled && fgRigRoot.visible) {
      engine.audio.playProceduralTone(660, 0.025, { volume: 0.05 });
    }
  });

  // UI Elements
  const hudFpsEl = document.getElementById('hud-fps')!;
  const hudFrameTimeEl = document.getElementById('hud-frametime')!;
  const hudStatusDot = document.getElementById('hud-status-dot')!;
  const frameGraphCanvas = document.getElementById('frame-graph') as HTMLCanvasElement;
  const frameGraphCtx = frameGraphCanvas.getContext('2d');
  const mAoEl = document.getElementById('m-ao')!;
  const mChunksEl = document.getElementById('m-chunks')!;
  const mQuadsEl = document.getElementById('m-quads')!;
  const mBricksEl = document.getElementById('m-bricks')!;
  const mDynEl = document.getElementById('m-dyn')!;
  const mMemEl = document.getElementById('m-mem')!;
  const mGpuEl = document.getElementById('m-gpu')!;

  const controlsShell = document.getElementById('controls-shell')!;
  const lockPill = document.getElementById('lock-pill')!;
  const btnCollapse = document.getElementById('btn-collapse') as HTMLButtonElement;
  const btnChunk32 = document.getElementById('chunk-32') as HTMLButtonElement;
  const btnChunk16 = document.getElementById('chunk-16') as HTMLButtonElement;
  const rngTime = document.getElementById('rng-time') as HTMLInputElement;
  const rngGiSmooth = document.getElementById('rng-gi-smooth') as HTMLInputElement;
  const valTime = document.getElementById('val-time')!;
  const valGiSmooth = document.getElementById('val-gi-smooth')!;
  const chkAutoExposure = document.getElementById('chk-auto-exposure') as HTMLInputElement;
  const chkAo = document.getElementById('chk-ao') as HTMLInputElement;
  const chkProbes = document.getElementById('chk-probes') as HTMLInputElement;
  const selReflectionDebug = document.getElementById('sel-reflection-debug') as HTMLSelectElement;
  const chkFg = document.getElementById('chk-fg') as HTMLInputElement;
  const btnTpDark = document.getElementById('btn-tp-dark') as HTMLButtonElement;
  const btnTpPlaza = document.getElementById('btn-tp-plaza') as HTMLButtonElement;
  const btnTpMaterials = document.getElementById('btn-tp-materials') as HTMLButtonElement;
  const btnTpGallery = document.getElementById('btn-tp-gallery') as HTMLButtonElement;
  const btnPunchSun = document.getElementById('btn-punch-sun') as HTMLButtonElement;
  const btnCollapseRoof = document.getElementById('btn-collapse-roof') as HTMLButtonElement;
  const btnSpawnVox = document.getElementById('btn-spawn-vox') as HTMLButtonElement;
  const btnSpawnGlb = document.getElementById('btn-spawn-glb') as HTMLButtonElement;
  const btnWalkToggle = document.getElementById('btn-walk-toggle') as HTMLButtonElement;
  const btnReset = document.getElementById('btn-reset-scene') as HTMLButtonElement;

  const updateTimeFromSlider = () => {
    const minutes = Number(rngTime.value);
    valTime.textContent = formatClock(minutes);
    engine.sky.setDateTime(sandboxDateAt(minutes));
  };

  const updateGiSmoothFromSlider = () => {
    const pct = Number(rngGiSmooth.value);
    const tier = pct < 25 ? 'Fast' : pct < 75 ? 'Balanced' : 'Smooth';
    valGiSmooth.textContent = `${pct}% (${tier})`;
    engine.gi.setGiSmoothness(pct / 100);
  };

  // Exposure held while auto exposure is switched off; a scene rebuild creates a new pipeline that needs it again
  let heldExposure = engine.gi.exposure;

  /** Re-applies all active UI controls to the current GI pipeline (used at startup and after scene rebuilds). */
  const syncControlsToPipeline = () => {
    engine.gi.setProbeDebugEnabled(chkProbes.checked);
    engine.gi.setReflectionDebugView(selReflectionDebug.value as ReflectionDebugView);
    if (chkAutoExposure.checked) engine.gi.setAutoExposure(true, SANDBOX_AUTO_EXPOSURE);
    else engine.gi.setExposure(heldExposure);
    updateTimeFromSlider();
    updateGiSmoothFromSlider();
  };
  syncControlsToPipeline();

  const togglePanelCollapsed = () => {
    const collapsed = controlsShell.classList.toggle('collapsed');
    btnCollapse.textContent = collapsed ? 'Expand (H)' : 'Collapse (H)';
  };
  btnCollapse.addEventListener('click', togglePanelCollapsed);

  // Input Handling with time-aware per-axis Pointer-Lock spike guard
  const keys = new Set<string>();
  let ignoreNextPointerMove = false;
  let lastPointerMoveMs = 0;

  document.addEventListener('pointerlockchange', () => {
    const locked = document.pointerLockElement === canvas;
    document.body.classList.toggle('pointer-locked', locked);
    lockPill.textContent = locked ? 'View locked' : 'Unlocked';
    ignoreNextPointerMove = locked;
    lastPointerMoveMs = performance.now();
    if (!locked) {
      keys.clear();
    }
  });

  window.addEventListener('keydown', (e) => {
    if (isLoading) return;
    if (e.target instanceof HTMLInputElement || e.target instanceof HTMLSelectElement) return;
    keys.add(e.code);
    if (e.repeat) return;
    if (e.code === 'KeyG') {
      toggleWalkMode();
    } else if (e.code === 'KeyH') {
      togglePanelCollapsed();
    }
  });
  window.addEventListener('keyup', (e) => {
    keys.delete(e.code);
  });
  window.addEventListener('blur', () => {
    keys.clear();
  });

  canvas.addEventListener('click', () => {
    if (isLoading) return;
    fgSoundEnabled = true;
    if (document.pointerLockElement !== canvas) {
      try {
        const req = canvas.requestPointerLock({ unadjustedMovement: true } as PointerLockOptions);
        if (req && typeof req.catch === 'function') {
          req.catch(() => {
            void canvas.requestPointerLock();
          });
        }
      } catch {
        void canvas.requestPointerLock();
      }
    }
  });

  window.addEventListener('mousemove', (e) => {
    if (document.pointerLockElement !== canvas) return;
    const now = performance.now();
    if (ignoreNextPointerMove) {
      ignoreNextPointerMove = false;
      lastPointerMoveMs = now;
      return;
    }
    const elapsedMs = Math.max(1, now - lastPointerMoveMs);
    lastPointerMoveMs = now;

    // Allow legitimate fast flick turns while discarding OS/Chromium wraparound spikes independently per axis
    const spikeLimit = Math.min(
      MAX_POINTER_SPIKE_PX,
      Math.max(BASE_POINTER_SPIKE_PX, elapsedMs * 40),
    );
    const dx = e.movementX;
    const dy = e.movementY;
    const sens = 0.0022;
    if (Number.isFinite(dx) && Math.abs(dx) <= spikeLimit) {
      yaw = wrapAngleRad(yaw - dx * sens);
    }
    if (Number.isFinite(dy) && Math.abs(dy) <= spikeLimit) {
      pitch = Math.max(-MAX_PITCH_RAD, Math.min(MAX_PITCH_RAD, pitch - dy * sens));
    }
  });

  window.addEventListener('contextmenu', (e) => e.preventDefault());

  const fireRayTool = (radiusMeters: number, power: number) => {
    syncCameraTransform();
    const forward = new Vector3(0, 0, -1).applyQuaternion(engine.camera.quaternion).normalize();
    const hit = simWorld.raycastAll(
      playerPos.x,
      playerPos.y,
      playerPos.z,
      forward.x,
      forward.y,
      forward.z,
      120,
    );
    if (!hit) return;

    applySandboxExplosion(
      hit.hitPointMeters[0],
      hit.hitPointMeters[1],
      hit.hitPointMeters[2],
      radiusMeters,
      power,
      radiusMeters * 22,
    );
    engine.audio.playProceduralTone(
      radiusMeters > 0.4 ? 140 : 340,
      radiusMeters > 0.4 ? 0.16 : 0.06,
      {
        position: hit.hitPointMeters,
        volume: 0.25,
      },
    );
  };

  window.addEventListener('mousedown', (e) => {
    if (isLoading) return;
    if (document.pointerLockElement !== canvas) return;
    if (e.button === 0) {
      // Left click: precise 0.25m hole punch to let a shaft of sunlight into dark room!
      fireRayTool(0.25, 160);
    } else if (e.button === 2) {
      // Right click: 0.75m demolition blast to sever pillars & collapse walls!
      fireRayTool(0.75, 240);
    }
  });

  let pendingResize = false;
  window.addEventListener('resize', () => {
    if (isLoading) {
      pendingResize = true;
      return;
    }
    engine.resize(window.innerWidth, window.innerHeight);
  });

  const reportPrecompileProgress = (
    p: EnginePrecompileProgress,
    meshRange: readonly [number, number],
    shaderRange: readonly [number, number],
    warmupRange: readonly [number, number],
  ) => {
    if (p.stage === 'meshing') {
      const pct = meshRange[0] + (meshRange[1] - meshRange[0]) * p.fraction;
      setLoadingProgress(
        pct,
        'Meshing static voxels...',
        `Chunk meshes ${p.completed} / ${p.total} (${currentChunkSize}³)`,
      );
    } else if (p.stage === 'shaders') {
      const pct = shaderRange[0] + (shaderRange[1] - shaderRange[0]) * p.fraction;
      setLoadingProgress(
        pct,
        'Compiling WebGPU shader pipelines...',
        `Pipelines ${p.completed} / ${p.total}`,
      );
    } else {
      const pct = warmupRange[0] + (warmupRange[1] - warmupRange[0]) * p.fraction;
      setLoadingProgress(
        pct,
        'Warming up the first GI frame...',
        `Bounce warm-up ${p.completed} / ${p.total}`,
      );
    }
  };

  // Control Handlers
  const rebuildSimulation = async (chunkSize: 16 | 32): Promise<void> => {
    if (isLoading) return;
    isLoading = true;
    keys.clear();
    if (document.pointerLockElement === canvas) {
      document.exitPointerLock?.();
    }

    currentChunkSize = chunkSize;
    btnChunk32.classList.toggle('active', chunkSize === 32);
    btnChunk16.classList.toggle('active', chunkSize === 16);

    try {
      setLoadingProgress(
        10,
        'Rebuilding the voxel scene...',
        `Generating a voxel world with ${chunkSize}³ chunks`,
      );
      await nextPaint();
      simWorld.dispose();
      simWorld = createSandboxSimulation(currentChunkSize);

      setLoadingProgress(
        24,
        'Rebuilding renderer pipelines...',
        'Syncing the GPU voxel mirror pool and probe grid',
      );
      await nextPaint();
      engine.replaceSimulation(simWorld, SANDBOX_GI_OPTIONS);
      syncControlsToPipeline();

      await engine.precompileAsync((p) =>
        reportPrecompileProgress(p, [28, 52], [52, 94], [94, 99]),
      );
      setLoadingProgress(100, 'Ready', 'Scene and shaders are warmed up');
      await nextPaint();
    } finally {
      lastFrameTs = -1;
      hideLoadingOverlay();
      if (pendingResize) {
        pendingResize = false;
        engine.resize(window.innerWidth, window.innerHeight);
      }
    }
  };
  btnChunk32.addEventListener('click', () => {
    if (currentChunkSize !== 32) void rebuildSimulation(32);
  });
  btnChunk16.addEventListener('click', () => {
    if (currentChunkSize !== 16) void rebuildSimulation(16);
  });

  rngTime.addEventListener('input', updateTimeFromSlider);
  rngGiSmooth.addEventListener('input', updateGiSmoothFromSlider);

  chkAutoExposure.addEventListener('change', () => {
    if (chkAutoExposure.checked) {
      engine.gi.setAutoExposure(true, SANDBOX_AUTO_EXPOSURE);
    } else {
      // Hold whatever the meter had settled on
      heldExposure = engine.gi.exposure;
      engine.gi.setExposure(heldExposure);
    }
  });

  chkAo.addEventListener('change', () => {
    engine.chunks.setVertexAOEnabled(chkAo.checked, simWorld.staticVolume);
  });

  chkProbes.addEventListener('change', () => {
    engine.gi.setProbeDebugEnabled(chkProbes.checked);
  });

  selReflectionDebug.addEventListener('change', () => {
    engine.gi.setReflectionDebugView(selReflectionDebug.value as ReflectionDebugView);
  });

  chkFg.addEventListener('change', () => {
    fgRigRoot.visible = chkFg.checked;
    engine.foreground.enabled = chkFg.checked;
  });

  btnTpDark.addEventListener('click', () => {
    playerPos.set(13.2, 2.5, 17.6);
    yaw = -Math.PI * 0.54;
    pitch = -0.05;
    walkVelocity.set(0, 0, 0);
    syncCameraTransform();
  });

  btnTpPlaza.addEventListener('click', () => {
    playerPos.set(23.5, 3.2, 24.8);
    yaw = -Math.PI * 0.28;
    pitch = -0.05;
    walkVelocity.set(0, 0, 0);
    syncCameraTransform();
  });

  btnTpMaterials.addEventListener('click', () => {
    // In front of the finish chart, looking north at it
    playerPos.set(37.2, 2.5, 17.8);
    yaw = 0;
    pitch = -0.1;
    walkVelocity.set(0, 0, 0);
    syncCameraTransform();
  });

  btnTpGallery.addEventListener('click', () => {
    playerPos.set(12.4, 2.6, 30.2);
    yaw = -Math.PI * 0.62;
    pitch = -0.14;
    walkVelocity.set(0, 0, 0);
    syncCameraTransform();
  });

  btnPunchSun.addEventListener('click', () => {
    applySandboxExplosion(21.85, 3.1, 18.8, 0.85, 240, 10);
  });

  btnCollapseRoof.addEventListener('click', () => {
    playerPos.set(23.5, 3.2, 24.8);
    yaw = -Math.PI * 0.28;
    pitch = -0.05;
    walkVelocity.set(0, 0, 0);
    syncCameraTransform();
    applySandboxExplosion(28.2, 2.0, 17.2, 0.9, 260);
    applySandboxExplosion(33.1, 1.7, 17.2, 0.95, 260);
    applySandboxExplosion(28.2, 2.0, 22.1, 0.9, 260);
    applySandboxExplosion(33.1, 1.7, 22.1, 0.95, 260);
  });

  btnSpawnVox.addEventListener('click', () => {
    syncCameraTransform();
    const forward = new Vector3(0, 0, -1).applyQuaternion(engine.camera.quaternion).normalize();
    const spawnPos: [number, number, number] = [
      playerPos.x + forward.x * 2.4,
      playerPos.y + forward.y * 2.4 + 0.4,
      playerPos.z + forward.z * 2.4,
    ];
    const voxVol = buildSampleVoxCrate(simWorld.materials);
    simWorld.spawnDynamicVolume(
      voxVol,
      spawnPos,
      [0, 0, 0, 1],
      [forward.x * 2, 1.2, forward.z * 2],
    );
  });

  btnSpawnGlb.addEventListener('click', () => {
    syncCameraTransform();
    const forward = new Vector3(0, 0, -1).applyQuaternion(engine.camera.quaternion).normalize();
    const spawnPos: [number, number, number] = [
      playerPos.x + forward.x * 2.8,
      playerPos.y + forward.y * 2.8 + 0.6,
      playerPos.z + forward.z * 2.8,
    ];
    const glbVol = buildSampleGlbSolidBlock(simWorld.materials);
    simWorld.spawnDynamicVolume(glbVol, spawnPos, [0.08, 0.15, 0.04, 0.985]);
  });

  function toggleWalkMode(): void {
    walkMode = !walkMode;
    walkVelocity.set(0, 0, 0);
    btnWalkToggle.textContent = walkMode ? 'Walk with collision (G)' : 'Free fly (G)';
  }
  btnWalkToggle.addEventListener('click', toggleWalkMode);

  btnReset.addEventListener('click', () => {
    void rebuildSimulation(currentChunkSize);
  });

  // Frame-time sparkline ring buffer (62 samples)
  const frameHistory = new Float32Array(62).fill(16.67);
  let frameHistoryHead = 0;

  const drawFrameGraph = () => {
    if (!frameGraphCtx) return;
    const w = frameGraphCanvas.width;
    const h = frameGraphCanvas.height;
    frameGraphCtx.clearRect(0, 0, w, h);

    // 16.67ms (60 FPS) guide line
    const maxMs = 40;
    const y60 = h - (16.67 / maxMs) * h;
    frameGraphCtx.strokeStyle = 'rgba(56, 189, 248, 0.25)';
    frameGraphCtx.lineWidth = 1;
    frameGraphCtx.setLineDash([3, 3]);
    frameGraphCtx.beginPath();
    frameGraphCtx.moveTo(0, y60);
    frameGraphCtx.lineTo(w, y60);
    frameGraphCtx.stroke();
    frameGraphCtx.setLineDash([]);

    const stepX = w / (frameHistory.length - 1);
    frameGraphCtx.beginPath();
    for (let i = 0; i < frameHistory.length; i++) {
      const ms = frameHistory[(frameHistoryHead + i) % frameHistory.length];
      const clamped = Math.min(maxMs, Math.max(1, ms));
      const x = i * stepX;
      const y = h - (clamped / maxMs) * (h - 4) - 2;
      if (i === 0) frameGraphCtx.moveTo(x, y);
      else frameGraphCtx.lineTo(x, y);
    }
    frameGraphCtx.strokeStyle = '#38bdf8';
    frameGraphCtx.lineWidth = 1.6;
    frameGraphCtx.stroke();
  };

  // Main Animation Loop (update camera BEFORE renderTick so look/movement have zero 1-frame latency)
  let statsTimer = 0;
  let lastFrameTs = -1;

  const updateCameraMovement = (dt: number) => {
    const clampedDt = Math.min(0.05, Math.max(0, dt));
    const forward = new Vector3(-Math.sin(yaw), 0, -Math.cos(yaw));
    const right = new Vector3(Math.cos(yaw), 0, -Math.sin(yaw));
    const move = new Vector3();

    if (keys.has('KeyW')) move.add(forward);
    if (keys.has('KeyS')) move.sub(forward);
    if (keys.has('KeyD')) move.add(right);
    if (keys.has('KeyA')) move.sub(right);
    if (move.lengthSq() > 0) move.normalize();

    if (!walkMode) {
      const flySpeed = keys.has('ShiftLeft') ? 16 : 7.5;
      playerPos.addScaledVector(move, flySpeed * clampedDt);
      if (keys.has('Space')) playerPos.y += flySpeed * clampedDt;
      if (keys.has('KeyC') || keys.has('ControlLeft')) playerPos.y -= flySpeed * clampedDt;
    } else {
      const walkSpeed = keys.has('ShiftLeft') ? 7.0 : 4.4;
      walkVelocity.x = move.x * walkSpeed;
      walkVelocity.z = move.z * walkSpeed;
      walkVelocity.y -= 18.0 * clampedDt;

      const eyeOffset = 0.72;
      const res = simWorld.moveCharacter(
        {
          centerX: playerPos.x,
          centerY: playerPos.y - eyeOffset * 0.5,
          centerZ: playerPos.z,
          halfX: 0.28,
          halfY: 0.85,
          halfZ: 0.28,
        },
        walkVelocity.x,
        walkVelocity.y,
        walkVelocity.z,
        clampedDt,
        { maxStepHeightMeters: 0.34 },
      );

      playerPos.set(res.centerX, res.centerY + eyeOffset * 0.5, res.centerZ);
      walkVelocity.y = res.velocityY;
      if (res.grounded && keys.has('Space')) {
        walkVelocity.y = 6.5;
      }
    }

    syncCameraTransform();
  };

  const refreshHudTelemetry = () => {
    const t = engine.getTelemetry();
    hudFpsEl.textContent = String(t.fps);
    hudFrameTimeEl.textContent = `(${t.frameTimeMs.toFixed(1)} ms)`;
    hudStatusDot.className = `status-dot${t.fps < 30 ? ' bad' : t.fps < 52 ? ' warn' : ''}`;

    mAoEl.textContent = t.vertexAO ? 'on' : 'off';
    mChunksEl.textContent = `${t.chunkSize}³ · ${t.activeStaticChunks}`;
    mQuadsEl.textContent = t.staticQuads.toLocaleString();
    mBricksEl.textContent = t.allocatedBricks.toLocaleString();
    mDynEl.textContent = `${t.dynamicBodies} / ${t.debrisParticles}`;
    mMemEl.textContent = `${t.cpuVoxelMemoryMiB} / ${t.gpuBufferMemoryMiB} MiB`;
    mGpuEl.textContent = formatGpuTimings(t.gpuTimings);
    drawFrameGraph();
  };

  // Hook for scripted captures and measurements (automated verification drives the sandbox through it)
  (window as unknown as { __potatoSandbox?: unknown }).__potatoSandbox = {
    engine,
    setView(x: number, y: number, z: number, yawRad: number, pitchRad: number): void {
      playerPos.set(x, y, z);
      yaw = wrapAngleRad(yawRad);
      pitch = Math.max(-MAX_PITCH_RAD, Math.min(MAX_PITCH_RAD, pitchRad));
      walkVelocity.set(0, 0, 0);
      syncCameraTransform();
    },
    setTimeMinutes(minutesOfDay: number): void {
      rngTime.value = String(minutesOfDay);
      updateTimeFromSlider();
    },
  };

  // The sample effect burns for the whole session; effects outlive the scene rebuilds
  engine.vfx.play(SANDBOX_CAMPFIRE, { position: SANDBOX_CAMPFIRE_POSITION });

  await engine.precompileAsync((p) => reportPrecompileProgress(p, [42, 62], [62, 95], [95, 99]));
  refreshHudTelemetry();
  setLoadingProgress(100, 'Ready', 'Shaders and first-frame lighting are warmed up');
  await nextPaint();
  hideLoadingOverlay();
  if (pendingResize) {
    pendingResize = false;
    engine.resize(window.innerWidth, window.innerHeight);
  }

  engine.renderer.setAnimationLoop((timestampMs) => {
    if (isLoading) return;
    const rawDt = lastFrameTs >= 0 ? Math.max(0, (timestampMs - lastFrameTs) * 0.001) : 1 / 60;
    lastFrameTs = timestampMs;

    updateCameraMovement(rawDt);
    fgMixer.update(Math.min(0.05, rawDt));

    const dt = engine.renderTick(timestampMs, true);

    frameHistory[frameHistoryHead] = Math.max(0.5, dt * 1000);
    frameHistoryHead = (frameHistoryHead + 1) % frameHistory.length;

    statsTimer += dt;
    if (statsTimer >= 0.16) {
      statsTimer = 0;
      refreshHudTelemetry();
    }
  });
}

bootstrap().catch((err: unknown) => {
  console.error(err);
  const stageEl = document.getElementById('loading-stage');
  const detailEl = document.getElementById('loading-detail');
  if (stageEl) stageEl.textContent = 'Startup failed';
  if (detailEl) detailEl.textContent = err instanceof Error ? err.message : String(err);
});
