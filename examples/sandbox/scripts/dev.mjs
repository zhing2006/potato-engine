import { spawn } from 'node:child_process';
import { createRequire } from 'node:module';
import { dirname, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';

const sandboxRoot = resolve(dirname(fileURLToPath(import.meta.url)), '..');
const require = createRequire(import.meta.url);
const vitePkgPath = require.resolve('vite/package.json');
const viteBin = resolve(dirname(vitePkgPath), 'bin/vite.js');

const child = spawn(process.execPath, [viteBin, ...process.argv.slice(2)], {
  cwd: sandboxRoot,
  stdio: 'inherit',
});

let interrupted = false;
const onSignal = (signal) => {
  interrupted = true;
  // On POSIX, forward signal if child didn't receive it via process group; on Windows, Ctrl+C reaches both directly.
  if (process.platform !== 'win32' && !child.killed) {
    child.kill(signal);
  }
};

process.on('SIGINT', () => onSignal('SIGINT'));
process.on('SIGTERM', () => onSignal('SIGTERM'));

child.on('exit', (code, signal) => {
  if (interrupted || signal === 'SIGINT' || signal === 'SIGTERM') {
    process.exit(0);
  }
  process.exit(code ?? 1);
});
