#!/usr/bin/env node
import { BUILTIN_MATERIAL_IDS, MaterialRegistry } from '@potato-engine/core';
import { bakeGlbFileToVmap } from './index.ts';

async function main(): Promise<void> {
  const args = process.argv.slice(2);
  const positional = args.filter((a) => !a.startsWith('--'));
  if (positional.length < 2) {
    console.error(
      'Usage: potato-voxelize <input.glb> <output.vmap> [--hollow] [--core=<material_name>]',
    );
    process.exitCode = 1;
    return;
  }

  const [inputPath, outputPath] = positional;
  const solidFill = !args.includes('--hollow');
  const coreArg = args.find((a) => a.startsWith('--core='))?.slice('--core='.length);

  const registry = new MaterialRegistry(true);
  const coreMatId = coreArg
    ? (registry.getByName(coreArg)?.id ?? BUILTIN_MATERIAL_IDS.CONCRETE)
    : undefined;

  const stats = await bakeGlbFileToVmap(inputPath, outputPath, {
    registry,
    solidFill,
    defaultInnerCoreMaterialId: coreMatId,
  });

  console.log(
    `Baked ${inputPath} -> ${outputPath} (${stats.voxelDims.join('x')} voxels, ${(
      stats.byteLength / 1024
    ).toFixed(1)} KiB)`,
  );
}

const isMain =
  typeof process !== 'undefined' &&
  process.argv[1] !== undefined &&
  process.argv[1].endsWith('voxelize-glb-cli.ts');

if (isMain) {
  main().catch((err: unknown) => {
    console.error(err);
    process.exitCode = 1;
  });
}
