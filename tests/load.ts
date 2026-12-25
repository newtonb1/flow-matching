import { readFileSync } from 'node:fs';
import { Kernel } from '../src/math/kernel';

export const loadKernel = () => Kernel.load(readFileSync(new URL('../src/math/kernel.wasm', import.meta.url)));
