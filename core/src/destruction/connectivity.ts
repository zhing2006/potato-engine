import {
  AIR_MATERIAL_ID,
  BRICK_MASK,
  BRICK_SHIFT,
  BRICK_VOXEL_COUNT,
  VOXEL_SIZE_METERS,
} from '../constants.ts';
import { VoxelVolume } from '../voxel/voxel-volume.ts';

export interface DetachedIslandVolume {
  /** Tight local VoxelVolume containing the cut-out voxels (with uvOriginVoxel set!). */
  volume: VoxelVolume;
  /** World-space minimum corner in voxel coordinates where this island was cut from. */
  originVoxelX: number;
  originVoxelY: number;
  originVoxelZ: number;
  /** World-space minimum corner in meters. */
  originMetersX: number;
  originMetersY: number;
  originMetersZ: number;
  voxelCount: number;
}

export interface MicroDebrisPiece {
  voxelX: number;
  voxelY: number;
  voxelZ: number;
  materialId: number;
}

export interface ConnectivitySplitResult {
  islands: DetachedIslandVolume[];
  microDebris: MicroDebrisPiece[];
}

export interface ConnectivitySplitOptions {
  /** Voxel components with <= this many voxels turn into lightweight debris particles instead of Rapier rigid bodies. */
  microDebrisThreshold?: number;
  /**
   * Largest piece that may break loose, in voxels (default 400,000, i.e. 400 cubic meters of material). A component
   * with more voxels than this is treated as anchored and stays where it is, which bounds both the search and the
   * size of the rigid bodies it can create.
   */
  maxIslandVoxels?: number;
  /** Whether y === 0 counts as bedrock ground anchor (true for static world, false for already-detached dynamic bodies). */
  groundAnchorAtYZero?: boolean;
  /**
   * Optional predicate marking permanent structural anchor materials (e.g. indestructible beams/columns).
   * Anchored voxels never detach and keep any destructible component connected to them supported.
   */
  isAnchoredMaterial?: (materialId: number) => boolean;
}

const DEFAULT_MAX_ISLAND_VOXELS = 400_000;

const NEIGHBOR_DX = [0, 1, -1, 0, 0, 0] as const;
const NEIGHBOR_DY = [1, 0, 0, 0, 0, -1] as const;
const NEIGHBOR_DZ = [0, 0, 0, 1, -1, 0] as const;

// Per-voxel search marks
const MARK_UNVISITED = 0;
const MARK_GROUNDED = 1; // anchored, or part of a component known to be anchored
const MARK_DETACHED = 2; // part of a fully enumerated floating component
const MARK_VISITING = 3; // discovered by the search currently running
const MARK_FIRST_GROUP = 4; // free bodies: MARK_FIRST_GROUP + index of the group that claimed the voxel

interface FlatComponent {
  xs: Int32Array;
  ys: Int32Array;
  zs: Int32Array;
  mats: Uint16Array;
  length: number;
}

// All work buffers below are module-level and reused between calls (the search is synchronous and never re-entered).
// They start small and grow with the largest search actually run, not with `maxIslandVoxels`.

// Voxels discovered so far, in discovery order
let visitedX = new Int32Array(4096);
let visitedY = new Int32Array(4096);
let visitedZ = new Int32Array(4096);
let visitedMats = new Uint16Array(4096);
/** Free bodies: group that discovered each voxel. */
let visitedGroup = new Int32Array(4096);
/** Next voxel in the same list of voxels still to expand, or -1. */
let queueNext = new Int32Array(4096);

function growVisited(): void {
  const cap = visitedX.length * 2;
  const grow = <T extends Int32Array | Uint16Array>(src: T, dst: T): T => {
    dst.set(src);
    return dst;
  };
  visitedX = grow(visitedX, new Int32Array(cap));
  visitedY = grow(visitedY, new Int32Array(cap));
  visitedZ = grow(visitedZ, new Int32Array(cap));
  visitedMats = grow(visitedMats, new Uint16Array(cap));
  visitedGroup = grow(visitedGroup, new Int32Array(cap));
  queueNext = grow(queueNext, new Int32Array(cap));
}

// Sparse per-voxel marks: one page of 512 marks per touched 8^3 brick, found through an open-addressing table
let markTableKeys = new Int32Array(1024).fill(-1);
let markTablePages = new Int32Array(1024);
let markTableShift = 22; // 32 - log2(table size)
let markPool = new Int32Array(256 * BRICK_VOXEL_COUNT);
let markPageCount = 0;
let markBricksX = 0;
let markBricksY = 0;
let markLastBrick = -1;
let markLastBase = 0;

function resetMarks(volume: VoxelVolume): void {
  markTableKeys.fill(-1);
  markPageCount = 0;
  markBricksX = volume.bricksX;
  markBricksY = volume.bricksY;
  markLastBrick = -1;
  markLastBase = 0;
}

function growMarkTable(): void {
  const oldKeys = markTableKeys;
  const oldPages = markTablePages;
  const size = oldKeys.length * 2;
  markTableKeys = new Int32Array(size).fill(-1);
  markTablePages = new Int32Array(size);
  markTableShift--;
  const mask = size - 1;
  for (let i = 0; i < oldKeys.length; i++) {
    const key = oldKeys[i];
    if (key < 0) continue;
    let slot = Math.imul(key, 0x9e3779b1) >>> markTableShift;
    while (markTableKeys[slot] >= 0) slot = (slot + 1) & mask;
    markTableKeys[slot] = key;
    markTablePages[slot] = oldPages[i];
  }
}

/** Start of a brick's page inside `markPool`, allocating a zeroed page the first time the brick is touched. */
function markPageBase(brick: number): number {
  const mask = markTableKeys.length - 1;
  let slot = Math.imul(brick, 0x9e3779b1) >>> markTableShift;
  for (;;) {
    const key = markTableKeys[slot];
    if (key === brick) return markTablePages[slot] * BRICK_VOXEL_COUNT;
    if (key < 0) break;
    slot = (slot + 1) & mask;
  }

  // Keep the table at most half full so probe sequences stay short
  if ((markPageCount + 1) * 2 > markTableKeys.length) {
    growMarkTable();
    return markPageBase(brick);
  }
  const page = markPageCount++;
  const base = page * BRICK_VOXEL_COUNT;
  if (base + BRICK_VOXEL_COUNT > markPool.length) {
    const grown = new Int32Array(markPool.length * 2);
    grown.set(markPool);
    markPool = grown;
  } else {
    markPool.fill(0, base, base + BRICK_VOXEL_COUNT);
  }
  markTableKeys[slot] = brick;
  markTablePages[slot] = page;
  return base;
}

/** Index of a voxel's mark inside `markPool` (consecutive lookups mostly land in the same brick). */
function markIndex(x: number, y: number, z: number): number {
  const brick =
    (x >>> BRICK_SHIFT) + markBricksX * ((y >>> BRICK_SHIFT) + markBricksY * (z >>> BRICK_SHIFT));
  if (brick !== markLastBrick) {
    markLastBrick = brick;
    markLastBase = markPageBase(brick);
  }
  return markLastBase + ((x & BRICK_MASK) | ((y & BRICK_MASK) << 3) | ((z & BRICK_MASK) << 6));
}

// `isAnchoredMaterial` answers per material id (0 = not asked yet, 1 = free, 2 = anchored), asked once per call
const anchorMemo = new Uint8Array(65536);
const anchorMemoTouched: number[] = [];

// Static world: one stack of open voxels per height (`queueNext` chains them, newest first)
let levelHead = new Int32Array(0);

// Free bodies: per-group union-find parent, voxel count, open queue and status
const GROUP_LIVE = 0;
const GROUP_FINISHED = 1; // fully enumerated without meeting an anchor
const GROUP_ANCHORED = 2;
let groupParent = new Int32Array(64);
let groupCount = new Int32Array(64);
let groupHead = new Int32Array(64);
let groupTail = new Int32Array(64);
let groupStatus = new Uint8Array(64);

function growGroups(): void {
  const cap = groupParent.length * 2;
  const grow = <T extends Int32Array | Uint8Array>(src: T, dst: T): T => {
    dst.set(src);
    return dst;
  };
  groupParent = grow(groupParent, new Int32Array(cap));
  groupCount = grow(groupCount, new Int32Array(cap));
  groupHead = grow(groupHead, new Int32Array(cap));
  groupTail = grow(groupTail, new Int32Array(cap));
  groupStatus = grow(groupStatus, new Uint8Array(cap));
}

function findGroup(group: number): number {
  let root = group;
  while (groupParent[root] !== root) root = groupParent[root];
  while (groupParent[group] !== root) {
    const next = groupParent[group];
    groupParent[group] = root;
    group = next;
  }
  return root;
}

/** Voxels a free body's group expands before the smallest live group is picked again. */
const GROUP_EXPAND_BATCH = 64;

/**
 * Incremental 3D 6-neighbor connectivity search around a modified bounding box [minX..maxX, minY..maxY, minZ..maxZ].
 * Finds the solid components that lost their support, cuts them from `sourceVolume`, and packages them into
 * detached VoxelVolumes + micro-debris pieces.
 *
 * - With a ground anchor (static world), a component is supported while it reaches y === 0 or an anchored material.
 *   The search always expands the lowest open voxel next (the newest one among equals), so a supported structure is
 *   recognised after walking down one way to the ground instead of flooding the building.
 * - Without one (a dynamic body), the pieces the edit separated are flooded side by side, smallest first, and the
 *   search stops as soon as only the largest is left: that one stays in place and never has to be walked in full.
 *   A hit that does not split the body is recognised from the voxels around the crater alone.
 *
 * Components larger than `maxIslandVoxels` count as anchored.
 */
export function extractDisconnectedIslands(
  sourceVolume: VoxelVolume,
  minX: number,
  minY: number,
  minZ: number,
  maxX: number,
  maxY: number,
  maxZ: number,
  options: ConnectivitySplitOptions = {},
): ConnectivitySplitResult {
  const microThreshold = options.microDebrisThreshold ?? 8;
  const maxIslandVoxels = options.maxIslandVoxels ?? DEFAULT_MAX_ISLAND_VOXELS;
  const groundAnchor = options.groundAnchorAtYZero ?? true;

  // Seeds: every solid voxel within 1 cell of the edited region
  const box: SeedBox = {
    x0: Math.max(0, (minX | 0) - 1),
    y0: Math.max(0, (minY | 0) - 1),
    z0: Math.max(0, (minZ | 0) - 1),
    x1: Math.min(sourceVolume.sizeX - 1, (maxX | 0) + 1),
    y1: Math.min(sourceVolume.sizeY - 1, (maxY | 0) + 1),
    z1: Math.min(sourceVolume.sizeZ - 1, (maxZ | 0) + 1),
  };

  resetMarks(sourceVolume);
  const predicate = options.isAnchoredMaterial;
  const isAnchored = predicate
    ? (materialId: number): boolean => {
        let memo = anchorMemo[materialId];
        if (memo === 0) {
          memo = predicate(materialId) ? 2 : 1;
          anchorMemo[materialId] = memo;
          anchorMemoTouched.push(materialId);
        }
        return memo === 2;
      }
    : null;

  let components: FlatComponent[];
  try {
    components = groundAnchor
      ? findUnsupportedComponents(sourceVolume, box, maxIslandVoxels, isAnchored)
      : findBrokenOffComponents(sourceVolume, box, maxIslandVoxels, isAnchored);
  } finally {
    for (const materialId of anchorMemoTouched) anchorMemo[materialId] = 0;
    anchorMemoTouched.length = 0;
  }

  const islands: DetachedIslandVolume[] = [];
  const microDebris: MicroDebrisPiece[] = [];

  for (const comp of components) {
    const { xs, ys, zs, mats, length } = comp;
    // Cut all voxels of this disconnected component out of sourceVolume via encapsulated batch API
    sourceVolume.clearVoxelsBatch(xs, ys, zs, length);

    if (length <= microThreshold) {
      for (let i = 0; i < length; i++) {
        microDebris.push({ voxelX: xs[i], voxelY: ys[i], voxelZ: zs[i], materialId: mats[i] });
      }
      continue;
    }

    let cMinX = Number.POSITIVE_INFINITY;
    let cMinY = Number.POSITIVE_INFINITY;
    let cMinZ = Number.POSITIVE_INFINITY;
    let cMaxX = Number.NEGATIVE_INFINITY;
    let cMaxY = Number.NEGATIVE_INFINITY;
    let cMaxZ = Number.NEGATIVE_INFINITY;

    for (let i = 0; i < length; i++) {
      const vx = xs[i];
      const vy = ys[i];
      const vz = zs[i];
      if (vx < cMinX) cMinX = vx;
      if (vy < cMinY) cMinY = vy;
      if (vz < cMinZ) cMinZ = vz;
      if (vx > cMaxX) cMaxX = vx;
      if (vy > cMaxY) cMaxY = vy;
      if (vz > cMaxZ) cMaxZ = vz;
    }

    const spanX = cMaxX - cMinX + 1;
    const spanY = cMaxY - cMinY + 1;
    const spanZ = cMaxZ - cMinZ + 1;

    const islandVolume = new VoxelVolume({
      sizeX: spanX,
      sizeY: spanY,
      sizeZ: spanZ,
      chunkSize: 16,
      initialBrickCapacity: Math.max(8, Math.ceil((spanX * spanY * spanZ) / 512)),
      uvOriginVoxel: [
        sourceVolume.uvOriginVoxel[0] + cMinX,
        sourceVolume.uvOriginVoxel[1] + cMinY,
        sourceVolume.uvOriginVoxel[2] + cMinZ,
      ],
    });

    islandVolume.populateVoxelsBatch(xs, ys, zs, mats, length, -cMinX, -cMinY, -cMinZ);

    islands.push({
      volume: islandVolume,
      originVoxelX: cMinX,
      originVoxelY: cMinY,
      originVoxelZ: cMinZ,
      originMetersX: cMinX * VOXEL_SIZE_METERS,
      originMetersY: cMinY * VOXEL_SIZE_METERS,
      originMetersZ: cMinZ * VOXEL_SIZE_METERS,
      voxelCount: length,
    });
  }

  return { islands, microDebris };
}

interface SeedBox {
  x0: number;
  y0: number;
  z0: number;
  x1: number;
  y1: number;
  z1: number;
}

type AnchorTest = ((materialId: number) => boolean) | null;

/**
 * Static world: every component around the seed box that reaches neither y === 0 nor an anchored material.
 * One search per still-unmarked seed; each walks downwards first and ends as soon as it is known to be supported.
 */
function findUnsupportedComponents(
  volume: VoxelVolume,
  box: SeedBox,
  maxIslandVoxels: number,
  isAnchored: AnchorTest,
): FlatComponent[] {
  const sx = volume.sizeX;
  const sy = volume.sizeY;
  const sz = volume.sizeZ;
  const readCursor = volume.createReadCursor();
  const components: FlatComponent[] = [];

  if (levelHead.length < sy) levelHead = new Int32Array(sy).fill(-1);

  for (let seedZ = box.z0; seedZ <= box.z1; seedZ++) {
    for (let seedY = box.y0; seedY <= box.y1; seedY++) {
      for (let seedX = box.x0; seedX <= box.x1; seedX++) {
        const seedMat = readCursor.get(seedX, seedY, seedZ);
        if (seedMat === AIR_MATERIAL_ID) continue;
        const seedMark = markIndex(seedX, seedY, seedZ);
        if (markPool[seedMark] !== MARK_UNVISITED) continue;
        if (isAnchored?.(seedMat)) {
          markPool[seedMark] = MARK_GROUNDED;
          continue;
        }
        markPool[seedMark] = MARK_VISITING;

        visitedX[0] = seedX;
        visitedY[0] = seedY;
        visitedZ[0] = seedZ;
        visitedMats[0] = seedMat;
        queueNext[0] = -1;
        levelHead[seedY] = 0;
        let count = 1;
        let open = 1;
        // Lowest height that may still hold open voxels, and the span of heights whose stacks were used
        let lowY = seedY;
        let usedMinY = seedY;
        let usedMaxY = seedY;
        let grounded = seedY === 0;

        while (open > 0 && !grounded) {
          while (levelHead[lowY] < 0) lowY++;
          const cur = levelHead[lowY];
          levelHead[lowY] = queueNext[cur];
          open--;

          const cx = visitedX[cur];
          const cy = visitedY[cur];
          const cz = visitedZ[cur];

          for (let dir = 0; dir < 6; dir++) {
            const nx = cx + NEIGHBOR_DX[dir];
            const ny = cy + NEIGHBOR_DY[dir];
            const nz = cz + NEIGHBOR_DZ[dir];
            if (nx < 0 || ny < 0 || nz < 0 || nx >= sx || ny >= sy || nz >= sz) continue;
            const nMat = readCursor.get(nx, ny, nz);
            if (nMat === AIR_MATERIAL_ID) continue;
            if (isAnchored?.(nMat)) {
              grounded = true;
              break;
            }

            const mark = markIndex(nx, ny, nz);
            const state = markPool[mark];
            if (state === MARK_GROUNDED) {
              grounded = true;
              break;
            }
            if (state !== MARK_UNVISITED) continue;

            markPool[mark] = MARK_VISITING;
            if (count === visitedX.length) growVisited();
            visitedX[count] = nx;
            visitedY[count] = ny;
            visitedZ[count] = nz;
            visitedMats[count] = nMat;
            queueNext[count] = levelHead[ny];
            levelHead[ny] = count;
            open++;
            count++;
            if (ny < lowY) lowY = ny;
            if (ny < usedMinY) usedMinY = ny;
            if (ny > usedMaxY) usedMaxY = ny;
            if (ny === 0 || count > maxIslandVoxels) {
              grounded = true;
              break;
            }
          }
        }

        levelHead.fill(-1, usedMinY, usedMaxY + 1);

        const finalMark = grounded ? MARK_GROUNDED : MARK_DETACHED;
        for (let i = 0; i < count; i++) {
          markPool[markIndex(visitedX[i], visitedY[i], visitedZ[i])] = finalMark;
        }

        if (!grounded) {
          components.push({
            xs: visitedX.slice(0, count),
            ys: visitedY.slice(0, count),
            zs: visitedZ.slice(0, count),
            mats: visitedMats.slice(0, count),
            length: count,
          });
        }
      }
    }
  }

  return components;
}

/**
 * Dynamic body (nothing counts as ground): the pieces that broke off around the seed box.
 *
 * The solid voxels inside the box are first grouped by their connections within the box. One group and no anchor
 * means the body is still in one piece, and nothing further is searched. Otherwise the groups are flooded outwards,
 * always the smallest one next, merging the ones that meet. A group that runs out of voxels is a complete piece.
 * - No anchored material involved: the largest piece stays in the body and all others break off, so the flood stops
 *   once a single group is left that is already larger than every complete piece.
 * - An anchored material or a piece over `maxIslandVoxels` involved: those pieces stay, every complete piece breaks off.
 */
function findBrokenOffComponents(
  volume: VoxelVolume,
  box: SeedBox,
  maxIslandVoxels: number,
  isAnchored: AnchorTest,
): FlatComponent[] {
  const sx = volume.sizeX;
  const sy = volume.sizeY;
  const sz = volume.sizeZ;
  const readCursor = volume.createReadCursor();

  let total = 0; // voxels recorded in visited*
  let groups = 0;
  let hasAnchor = false;

  // 1. Group the seed voxels by their connections inside the box
  for (let seedZ = box.z0; seedZ <= box.z1; seedZ++) {
    for (let seedY = box.y0; seedY <= box.y1; seedY++) {
      for (let seedX = box.x0; seedX <= box.x1; seedX++) {
        const seedMat = readCursor.get(seedX, seedY, seedZ);
        if (seedMat === AIR_MATERIAL_ID) continue;
        const seedMark = markIndex(seedX, seedY, seedZ);
        if (markPool[seedMark] !== MARK_UNVISITED) continue;
        if (isAnchored?.(seedMat)) {
          markPool[seedMark] = MARK_GROUNDED;
          hasAnchor = true;
          continue;
        }

        if (groups === groupParent.length) growGroups();
        const group = groups++;
        const label = MARK_FIRST_GROUP + group;
        const first = total;
        groupParent[group] = group;
        groupStatus[group] = GROUP_LIVE;
        groupHead[group] = first;

        markPool[seedMark] = label;
        if (total === visitedX.length) growVisited();
        visitedX[total] = seedX;
        visitedY[total] = seedY;
        visitedZ[total] = seedZ;
        visitedMats[total] = seedMat;
        total++;

        // The group's voxels are recorded back to back, so the scan position doubles as its work queue
        for (let scan = first; scan < total; scan++) {
          const cx = visitedX[scan];
          const cy = visitedY[scan];
          const cz = visitedZ[scan];
          for (let dir = 0; dir < 6; dir++) {
            const nx = cx + NEIGHBOR_DX[dir];
            const ny = cy + NEIGHBOR_DY[dir];
            const nz = cz + NEIGHBOR_DZ[dir];
            if (nx < box.x0 || ny < box.y0 || nz < box.z0) continue;
            if (nx > box.x1 || ny > box.y1 || nz > box.z1) continue;
            const nMat = readCursor.get(nx, ny, nz);
            if (nMat === AIR_MATERIAL_ID) continue;
            if (isAnchored?.(nMat)) {
              groupStatus[group] = GROUP_ANCHORED;
              hasAnchor = true;
              continue;
            }
            const mark = markIndex(nx, ny, nz);
            if (markPool[mark] !== MARK_UNVISITED) continue;
            markPool[mark] = label;
            if (total === visitedX.length) growVisited();
            visitedX[total] = nx;
            visitedY[total] = ny;
            visitedZ[total] = nz;
            visitedMats[total] = nMat;
            total++;
          }
        }

        // Queue every voxel of the group for the outward flood
        for (let i = first; i < total; i++) {
          visitedGroup[i] = group;
          queueNext[i] = i + 1 < total ? i + 1 : -1;
        }
        groupTail[group] = total - 1;
        groupCount[group] = total - first;
        if (groupCount[group] > maxIslandVoxels) {
          groupStatus[group] = GROUP_ANCHORED;
          hasAnchor = true;
        }
      }
    }
  }

  // 2. Flood the groups outwards until every piece is told apart
  for (;;) {
    let next = -1;
    let liveCount = 0;
    let largestFinished = 0;
    for (let g = 0; g < groups; g++) {
      if (groupParent[g] !== g) continue;
      const status = groupStatus[g];
      if (status === GROUP_FINISHED) {
        if (groupCount[g] > largestFinished) largestFinished = groupCount[g];
      } else if (status === GROUP_LIVE) {
        liveCount++;
        if (next < 0 || groupCount[g] < groupCount[next]) next = g;
      }
    }
    if (liveCount === 0) break;
    // A single group left that already outgrew every complete piece is the part that stays
    if (liveCount === 1 && !hasAnchor && groupCount[next] > largestFinished) break;

    let group = next;
    for (let step = 0; step < GROUP_EXPAND_BATCH && groupStatus[group] === GROUP_LIVE; step++) {
      const cur = groupHead[group];
      if (cur < 0) {
        groupStatus[group] = GROUP_FINISHED;
        break;
      }
      const after = queueNext[cur];
      groupHead[group] = after;
      if (after < 0) groupTail[group] = -1;

      const cx = visitedX[cur];
      const cy = visitedY[cur];
      const cz = visitedZ[cur];
      for (let dir = 0; dir < 6; dir++) {
        const nx = cx + NEIGHBOR_DX[dir];
        const ny = cy + NEIGHBOR_DY[dir];
        const nz = cz + NEIGHBOR_DZ[dir];
        if (nx < 0 || ny < 0 || nz < 0 || nx >= sx || ny >= sy || nz >= sz) continue;
        const nMat = readCursor.get(nx, ny, nz);
        if (nMat === AIR_MATERIAL_ID) continue;
        if (isAnchored?.(nMat)) {
          groupStatus[group] = GROUP_ANCHORED;
          hasAnchor = true;
          break;
        }

        const mark = markIndex(nx, ny, nz);
        const state = markPool[mark];
        if (state === MARK_UNVISITED) {
          markPool[mark] = MARK_FIRST_GROUP + group;
          if (total === visitedX.length) growVisited();
          visitedX[total] = nx;
          visitedY[total] = ny;
          visitedZ[total] = nz;
          visitedMats[total] = nMat;
          visitedGroup[total] = group;
          queueNext[total] = -1;
          const tail = groupTail[group];
          if (tail < 0) groupHead[group] = total;
          else queueNext[tail] = total;
          groupTail[group] = total;
          total++;
          if (++groupCount[group] > maxIslandVoxels) {
            groupStatus[group] = GROUP_ANCHORED;
            hasAnchor = true;
            break;
          }
          continue;
        }

        const other = findGroup(state - MARK_FIRST_GROUP);
        if (other === group) continue;
        if (groupStatus[other] === GROUP_ANCHORED) {
          groupStatus[group] = GROUP_ANCHORED;
          break;
        }
        // Two live groups met: they are one piece. The earlier-found group absorbs the other, queue and all.
        const keep = Math.min(group, other);
        const gone = Math.max(group, other);
        groupParent[gone] = keep;
        groupCount[keep] += groupCount[gone];
        if (groupHead[gone] >= 0) {
          if (groupTail[keep] < 0) groupHead[keep] = groupHead[gone];
          else queueNext[groupTail[keep]] = groupHead[gone];
          groupTail[keep] = groupTail[gone];
        }
        group = keep;
        if (groupCount[keep] > maxIslandVoxels) {
          groupStatus[keep] = GROUP_ANCHORED;
          hasAnchor = true;
          break;
        }
      }
    }
  }

  // 3. Pick the pieces that break off: every complete one, except the largest when nothing anchors the body
  let live = -1;
  let largestComplete = -1;
  for (let g = 0; g < groups; g++) {
    if (groupParent[g] !== g) continue;
    if (groupStatus[g] === GROUP_LIVE) {
      live = g;
    } else if (groupStatus[g] === GROUP_FINISHED) {
      // Equal sizes: the piece found first stays
      if (largestComplete < 0 || groupCount[g] > groupCount[largestComplete]) largestComplete = g;
    }
  }
  const stays = hasAnchor ? -1 : live >= 0 ? live : largestComplete;

  const componentOfGroup = new Map<number, FlatComponent>();
  const components: FlatComponent[] = [];
  for (let g = 0; g < groups; g++) {
    if (groupParent[g] !== g || groupStatus[g] !== GROUP_FINISHED || g === stays) continue;
    const size = groupCount[g];
    const comp: FlatComponent = {
      xs: new Int32Array(size),
      ys: new Int32Array(size),
      zs: new Int32Array(size),
      mats: new Uint16Array(size),
      length: 0,
    };
    componentOfGroup.set(g, comp);
    components.push(comp);
  }
  if (components.length === 0) return components;

  for (let i = 0; i < total; i++) {
    const comp = componentOfGroup.get(findGroup(visitedGroup[i]));
    if (!comp) continue;
    const at = comp.length++;
    comp.xs[at] = visitedX[i];
    comp.ys[at] = visitedY[i];
    comp.zs[at] = visitedZ[i];
    comp.mats[at] = visitedMats[i];
  }
  return components;
}
