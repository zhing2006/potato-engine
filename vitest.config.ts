import { defineConfig } from 'vitest/config';

export default defineConfig({
  test: {
    fileParallelism: true,
    pool: 'threads',
    sequence: {
      concurrent: true,
    },
    projects: [
      {
        test: {
          name: 'core',
          root: './core',
          include: ['test/**/*.test.ts'],
          environment: 'node',
          sequence: { concurrent: true },
        },
      },
      {
        test: {
          name: 'renderer',
          root: './renderer',
          include: ['test/**/*.test.ts'],
          environment: 'node',
          sequence: { concurrent: true },
        },
      },
      {
        test: {
          name: 'tools',
          root: './tools',
          include: ['test/**/*.test.ts'],
          environment: 'node',
          sequence: { concurrent: true },
        },
      },
    ],
  },
});
