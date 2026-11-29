import {
  BRICK_U32_COUNT,
  BUILTIN_MATERIAL_IDS,
  CELL_MIXED,
  decodeCellKind,
  decodeCellValue,
  fillBox,
  initPhysicsEngine,
  MaterialRegistry,
  SimulationWorld,
  VoxelVolume,
} from '@potato-engine/core';
import {
  AnimationClip,
  AnimationMixer,
  LoopOnce,
  LoopRepeat,
  NumberKeyframeTrack,
  Object3D,
} from 'three/webgpu';
import { beforeAll, describe, expect, test } from 'vitest';
import {
  AnimationTimelineDispatcher,
  fireMarkersBetween,
  GpuVoxelBufferSync,
} from '../src/index.ts';

beforeAll(async () => {
  await initPhysicsEngine();
});

describe.concurrent('Renderer animation timeline tracker & GPU voxel buffer', () => {
  test('timeline markers fire once per forward crossing through start, pause, finish, and replay of a one-shot clip', () => {
    const clip = new AnimationClip('reload_once', 1.0, [
      new NumberKeyframeTrack('.position[x]', [0, 1], [0, 1]),
    ]);
    const mixer = new AnimationMixer(new Object3D());
    const action = mixer.clipAction(clip);
    action.setLoop(LoopOnce, 1);
    action.play();

    const dispatcher = new AnimationTimelineDispatcher<string>();
    const fired: string[] = [];
    dispatcher.registerAction(
      action,
      [
        { timeSec: 0.92, payload: 'bolt_release' },
        { timeSec: 0, payload: 'zero_start' },
        { timeSec: 0.3, payload: 'mag_out' },
      ],
      (p) => fired.push(p),
    );

    // Not playing yet: polling must not consume the t = 0 marker
    action.stop();
    dispatcher.update();
    expect(fired).toEqual([]);
    action.play();

    // The very first step already crosses t = 0 (inclusive at a fresh start)
    mixer.update(0.1);
    dispatcher.update();
    expect(fired).toEqual(['zero_start']);

    mixer.update(0.7); // t = 0.8
    dispatcher.update();
    expect(fired).toEqual(['zero_start', 'mag_out']);

    // Standing still (paused, then zero time scale) and seeking backward fire nothing
    action.paused = true;
    mixer.update(0.5);
    dispatcher.update();
    action.paused = false;
    action.timeScale = 0;
    mixer.update(0.5);
    dispatcher.update();
    action.timeScale = 1;
    action.time = 0.6;
    dispatcher.update();
    expect(fired).toEqual(['zero_start', 'mag_out']);

    // The final step overshoots the clip end and stops the action; the tail marker still fires, exactly once
    mixer.update(0.9);
    dispatcher.update();
    dispatcher.update();
    expect(action.isRunning()).toBe(false);
    expect(fired).toEqual(['zero_start', 'mag_out', 'bolt_release']);

    // Backing away from the end in reverse is not a new run: nothing fires
    action.clampWhenFinished = true;
    action.reset().play();
    mixer.update(1.5);
    dispatcher.update();
    fired.length = 0;
    action.paused = false;
    action.timeScale = -1;
    mixer.update(0.2); // t = 0.8
    dispatcher.update();
    expect(fired).toEqual([]);
    action.timeScale = 1;
    action.clampWhenFinished = false;
    mixer.update(0.2); // forward again to the end: crosses 0.92 once more
    dispatcher.update();
    expect(fired).toEqual(['bolt_release']);

    // Replaying a finished action, even when it finishes again within a single frame, reports the whole clip again
    fired.length = 0;
    action.reset().play();
    mixer.update(1.5);
    dispatcher.update();
    expect(fired).toEqual(['zero_start', 'mag_out', 'bolt_release']);
  });

  test('timeline markers on looping clips fire once per crossed cycle and never report cycles before registration', () => {
    const clip = new AnimationClip('idle_loop', 1.0, [
      new NumberKeyframeTrack('.position[x]', [0, 1], [0, 1]),
    ]);
    const markers = [
      { timeSec: 0.1, payload: 'a' },
      { timeSec: 0.8, payload: 'b' },
    ];
    const dispatcher = new AnimationTimelineDispatcher<string>();

    // Endless loop: a wrap fires the old cycle's tail then the new cycle's head; a 2-cycle step fires both cycles
    const loopMixer = new AnimationMixer(new Object3D());
    const loopAction = loopMixer.clipAction(clip);
    loopAction.setLoop(LoopRepeat, Number.POSITIVE_INFINITY);
    loopAction.play();
    const loopFired: string[] = [];
    dispatcher.registerAction(loopAction, markers, (p) => loopFired.push(p));

    loopMixer.update(0.5);
    dispatcher.update();
    expect(loopFired).toEqual(['a']);
    loopMixer.update(0.75); // t = 0.25 of cycle 1
    dispatcher.update();
    expect(loopFired).toEqual(['a', 'b', 'a']);
    loopMixer.update(2.0); // t = 0.25 of cycle 3
    dispatcher.update();
    expect(loopFired).toEqual(['a', 'b', 'a', 'b', 'a', 'b', 'a']);

    // Reverse playback across the wrap fires nothing
    loopAction.timeScale = -1;
    loopMixer.update(0.5); // back to t = 0.75 of cycle 2
    dispatcher.update();
    expect(loopFired.length).toBe(7);

    // Two repetitions, registered at 1.25s: only the last cycle's remaining marker fires when it finishes
    const lateMixer = new AnimationMixer(new Object3D());
    const lateAction = lateMixer.clipAction(clip);
    lateAction.setLoop(LoopRepeat, 2);
    lateAction.play();
    lateMixer.update(1.25);
    const lateFired: string[] = [];
    dispatcher.registerAction(lateAction, markers, (p) => lateFired.push(p));
    lateMixer.update(1.0);
    dispatcher.update();
    expect(lateAction.isRunning()).toBe(false);
    expect(lateFired).toEqual(['b']);

    // Two repetitions exhausted by one giant step (the mixer emits no 'loop' event): both cycles still fire
    const burstMixer = new AnimationMixer(new Object3D());
    const burstAction = burstMixer.clipAction(clip);
    burstAction.setLoop(LoopRepeat, 2);
    burstAction.play();
    const burstFired: string[] = [];
    dispatcher.registerAction(burstAction, markers, (p) => burstFired.push(p));
    burstMixer.update(2.1);
    dispatcher.update();
    expect(burstFired).toEqual(['a', 'b', 'a', 'b']);

    // Pure range helper: half-open at the start, closed at the end
    const ranged: string[] = [];
    fireMarkersBetween(markers, 1.0, 0.1, 0.8, (p) => ranged.push(p));
    expect(ranged).toEqual(['b']);
  });
  test('GpuVoxelBufferSync fixed mirror pool survives small-volume cap clamping, CPU growPool, restoreSnapshot, and tracks dynamicLayoutChanged', () => {
    const registry = new MaterialRegistry(true);

    // 1. Small 32^3 volume (64 bricks) has default CPU initialBrickCapacity=256 > indirection.length=64:
    // mirror pool clamps to 64 bricks without throwing RangeError on init or restoreSnapshot
    const smallVol = new VoxelVolume({ sizeX: 32, sizeY: 32, sizeZ: 32, chunkSize: 16 });
    smallVol.setVoxel(1, 2, 3, BUILTIN_MATERIAL_IDS.RED_BRICK);
    const smallSim = new SimulationWorld({ staticVolume: smallVol, materials: registry });
    try {
      const smallGpu = new GpuVoxelBufferSync(smallVol, registry);
      expect((smallGpu.brickPoolAttr.array as Uint32Array).length).toBe(64 * BRICK_U32_COUNT);

      const snap = smallSim.takeSnapshot();
      smallVol.setVoxel(17, 18, 19, BUILTIN_MATERIAL_IDS.CONCRETE);
      smallGpu.sync(smallSim);

      smallSim.restoreSnapshot(snap);
      smallGpu.sync(smallSim);
      const smallGpuPool = smallGpu.brickPoolAttr.array as Uint32Array;
      for (let i = 0; i < smallVol.indirection.length; i++) {
        const e = smallVol.indirection[i];
        if (decodeCellKind(e) === CELL_MIXED) {
          const slot = decodeCellValue(e);
          const off = slot * BRICK_U32_COUNT;
          expect(smallGpuPool.subarray(off, off + BRICK_U32_COUNT)).toEqual(
            smallVol.brickPool32.subarray(off, off + BRICK_U32_COUNT),
          );
        }
      }
    } finally {
      smallSim.dispose();
    }

    // 2. CPU growPool() syncs into the fixed GPU mirror pool without replacing brickPoolAttr or brickPoolNode
    const growVol = new VoxelVolume({
      sizeX: 64,
      sizeY: 32,
      sizeZ: 64,
      chunkSize: 16,
      initialBrickCapacity: 16,
      maxBricks: 64,
    });
    const growSim = new SimulationWorld({ staticVolume: growVol, materials: registry });
    try {
      const growGpu = new GpuVoxelBufferSync(growVol, registry);
      const initialAttr = growGpu.brickPoolAttr;
      const initialNode = growGpu.brickPoolNode;

      // Touch 24 distinct bricks to force CPU growPool() (16 -> 32)
      for (let bz = 0; bz < 3; bz++) {
        for (let bx = 0; bx < 8; bx++) {
          growVol.setVoxel(bx * 8 + 1, 1, bz * 8 + 1, BUILTIN_MATERIAL_IDS.WOOD_PLANK);
        }
      }
      expect(growVol.currentBrickCapacity).toBeGreaterThan(16);

      growGpu.sync(growSim);
      expect(growGpu.brickPoolAttr).toBe(initialAttr);
      expect(growGpu.brickPoolNode).toBe(initialNode);

      const gpuPool = growGpu.brickPoolAttr.array as Uint32Array;
      for (let i = 0; i < growVol.indirection.length; i++) {
        const e = growVol.indirection[i];
        if (decodeCellKind(e) === CELL_MIXED) {
          const slot = decodeCellValue(e);
          const off = slot * BRICK_U32_COUNT;
          expect(gpuPool.subarray(off, off + BRICK_U32_COUNT)).toEqual(
            growVol.brickPool32.subarray(off, off + BRICK_U32_COUNT),
          );
        }
      }

      // 3. dynamicLayoutChanged detects body spawn, steady idle, camera focus swap across >16 sleeping bodies, and body removal
      expect(growGpu.sync(growSim, [0, 0, 0]).dynamicLayoutChanged).toBe(false);
      for (let i = 0; i < 17; i++) {
        const bv = new VoxelVolume({ sizeX: 8, sizeY: 8, sizeZ: 8, chunkSize: 16 });
        fillBox(bv, 0, 0, 0, 1, 1, 1, BUILTIN_MATERIAL_IDS.CONCRETE);
        growSim.spawnDynamicVolume(bv, [i * 2.0, 2.0, 2.0]);
      }
      expect(growGpu.sync(growSim, [0, 2, 2]).dynamicLayoutChanged).toBe(true);
      expect(growGpu.sync(growSim, [0, 2, 2]).dynamicLayoutChanged).toBe(false);
      // Moving camera focus to the far end swaps which 16 bodies occupy the GPU slots
      expect(growGpu.sync(growSim, [34, 2, 2]).dynamicLayoutChanged).toBe(true);
      expect(growGpu.sync(growSim, [34, 2, 2]).dynamicLayoutChanged).toBe(false);
    } finally {
      growSim.dispose();
    }
  });
});
