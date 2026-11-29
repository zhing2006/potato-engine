import { type AnimationAction, LoopOnce } from 'three/webgpu';

export interface TimelineEventMarker<TPayload = string> {
  /** Time offset in seconds within `[0, clipDuration)`. */
  timeSec: number;
  payload: TPayload;
}

export type TimelineMarkerCallback<TPayload = string> = (
  payload: TPayload,
  markerTimeSec: number,
) => void;

/** Smaller than any meaningful marker spacing; lets "just before 0" and "just before clip end" be expressed as numbers. */
const EPS_SEC = 1e-7;

/**
 * Fires every marker whose unwrapped position `cycle * durationSec + timeSec` (cycle = 0, 1, 2, ...) lies in
 * `(fromExclusiveSec, toInclusiveSec]`, in playback order. Positions are measured from the start of the cycle
 * that contains `fromExclusiveSec`, so a range longer than one clip crosses each marker once per cycle.
 */
export function fireMarkersBetween<TPayload>(
  markers: readonly TimelineEventMarker<TPayload>[],
  durationSec: number,
  fromExclusiveSec: number,
  toInclusiveSec: number,
  onFire: TimelineMarkerCallback<TPayload>,
): void {
  if (!(toInclusiveSec > fromExclusiveSec) || !(durationSec > 0)) return;
  const lastCycle = Math.floor(toInclusiveSec / durationSec);
  for (let cycle = 0; cycle <= lastCycle; cycle++) {
    const base = cycle * durationSec;
    for (const m of markers) {
      const pos = base + m.timeSec;
      if (pos > fromExclusiveSec && pos <= toInclusiveSec) {
        onFire(m.payload, m.timeSec);
      }
    }
  }
}

type MixerEvent = { action?: unknown; direction?: number; loopDelta?: number };

interface BoundActionTrack<TPayload> {
  action: AnimationAction;
  durationSec: number;
  /** Sorted by time, clamped into `[0, duration)`. */
  markers: TimelineEventMarker<TPayload>[];
  callback: TimelineMarkerCallback<TPayload>;
  /** `action.time` at the last poll; markers at or before it have already fired (`-EPS_SEC` = nothing fired yet). */
  prevTimeSec: number;
  /** Signed loop wraps reported by the mixer since the last poll. */
  pendingCycles: number;
  /** Set when the mixer reported a forward finish: whole cycles skipped inside that final step. */
  finishExtraCycles: number | null;
  /** `action.time` where the last run ended; the next time it moves, a new run begins. */
  endedAtTimeSec: number | null;
  detach: () => void;
}

/** The position to resume from when the playhead is placed somewhere without having played up to it. */
function anchorAt(timeSec: number): number {
  return timeSec === 0 ? -EPS_SEC : timeSec;
}

/**
 * Fires timeline markers for registered `AnimationAction`s; call `update()` once per frame after the mixers.
 *
 * Model: each action has one playhead, `action.time` plus the loop wraps the mixer reported since the last poll.
 * Whenever the playhead has moved forward since the last poll, every marker it passed fires, once per cycle
 * crossed. Nothing else fires markers:
 * - standing still (paused, zero time scale, disabled) or moving backward (reverse playback, backward seek) fires
 *   nothing; markers passed again when playing forward afterwards fire again;
 * - registering mid-playback only reports markers passed from then on;
 * - a playhead placed at exactly 0 (fresh `play()`, `reset()`, `stop()`) includes markers at `timeSec === 0`,
 *   which fire once playback actually moves off the start;
 * - a finished action that moves again starts a new run from the beginning, unless it is playing in reverse.
 * Changes are observed once per `update()`, so a `reset()` followed by a mixer step within the same frame is seen
 * as a single jump. `LoopPingPong` is not supported (marker times are compared against `action.time`).
 */
export class AnimationTimelineDispatcher<TPayload = string> {
  private readonly tracks = new Set<BoundActionTrack<TPayload>>();

  registerAction(
    action: AnimationAction,
    markers: readonly TimelineEventMarker<TPayload>[],
    callback: TimelineMarkerCallback<TPayload>,
  ): () => void {
    const durationSec = action.getClip().duration;
    const mixer = action.getMixer();

    const track: BoundActionTrack<TPayload> = {
      action,
      durationSec,
      markers: markers
        .map((m) => ({
          timeSec: Math.max(0, Math.min(durationSec - 2 * EPS_SEC, m.timeSec)),
          payload: m.payload,
        }))
        .sort((a, b) => a.timeSec - b.timeSec),
      callback,
      prevTimeSec: anchorAt(action.time),
      pendingCycles: 0,
      finishExtraCycles: null,
      endedAtTimeSec: null,
      detach: () => {},
    };

    const onLoop = (ev: MixerEvent) => {
      if (ev.action === action) track.pendingCycles += ev.loopDelta ?? 0;
    };
    const onFinished = (ev: MixerEvent) => {
      if (ev.action !== action || (ev.direction ?? 1) < 0) return;
      if (action.loop === LoopOnce) {
        track.finishExtraCycles = 0;
        return;
      }
      // The mixer emits no 'loop' event for the step that ends a finite repeat, and the event does not say how
      // many wraps that step contained. Its own counter still holds the cycle the step started in, and the
      // action always ends in cycle `repetitions - 1`, so the difference is the number of whole cycles skipped.
      const cycleBeforeStep = Math.max(
        0,
        (action as unknown as { _loopCount: number })._loopCount ?? 0,
      );
      track.finishExtraCycles = Math.max(0, action.repetitions - 1 - cycleBeforeStep);
    };
    mixer.addEventListener('loop', onLoop);
    mixer.addEventListener('finished', onFinished);
    track.detach = () => {
      mixer.removeEventListener('loop', onLoop);
      mixer.removeEventListener('finished', onFinished);
    };

    this.tracks.add(track);
    return () => {
      track.detach();
      this.tracks.delete(track);
    };
  }

  update(): void {
    for (const track of this.tracks) {
      const { durationSec, markers, callback } = track;
      const timeSec = track.action.time;

      if (track.endedAtTimeSec !== null) {
        const stillResting =
          timeSec === track.endedAtTimeSec &&
          track.pendingCycles === 0 &&
          track.finishExtraCycles === null;
        if (stillResting) continue;
        // The finished action moved again. Backing away from the end in reverse continues the old run and passes
        // nothing forward; anything else (reset, replay, seek) starts a new run from the beginning.
        const reversing =
          track.finishExtraCycles === null &&
          track.action.getEffectiveTimeScale() * track.action.getMixer().timeScale < 0;
        track.prevTimeSec = reversing ? track.endedAtTimeSec : -EPS_SEC;
        track.endedAtTimeSec = null;
      }

      if (track.finishExtraCycles !== null) {
        // Play out to the very end of the final cycle (markers live in [0, duration), so stop just short of it)
        const endSec = (track.pendingCycles + track.finishExtraCycles + 1) * durationSec - EPS_SEC;
        fireMarkersBetween(markers, durationSec, track.prevTimeSec, endSec, callback);
        track.finishExtraCycles = null;
        track.pendingCycles = 0;
        track.endedAtTimeSec = timeSec;
        track.prevTimeSec = timeSec;
        continue;
      }

      const targetSec = track.pendingCycles * durationSec + timeSec;
      track.pendingCycles = 0;
      // Parked at exactly 0 with nothing fired yet (registered or reset but not playing): markers at 0 belong to
      // the moment playback actually leaves the start, not to an idle poll
      if (targetSec === 0 && track.prevTimeSec < 0) continue;
      if (targetSec > track.prevTimeSec) {
        fireMarkersBetween(markers, durationSec, track.prevTimeSec, targetSec, callback);
        track.prevTimeSec = timeSec;
      } else if (targetSec < track.prevTimeSec) {
        track.prevTimeSec = anchorAt(timeSec);
      }
    }
  }

  clear(): void {
    for (const track of this.tracks) {
      track.detach();
    }
    this.tracks.clear();
  }
}
