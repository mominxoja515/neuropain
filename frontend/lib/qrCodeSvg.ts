'use client';

import React, { useMemo } from 'react';

/**
 * Zero-Dependency Standards-Compliant ISO/IEC 18004 QR Code SVG Generator (Versions 1..8, ECC Level L, Byte Mode).
 * Encodes local LAN URLs (`http://<LAN_IP>:3000/mobile-cam?session=...`) into razor-sharp vector SVG modules.
 */

interface VersionSpec {
  version: number;
  totalCodewords: number;
  ecCodewordsPerBlock: number;
  numBlocks: number;
  alignmentCenters: number[];
}

// ISO/IEC 18004 Table 9 (Error Correction Level L — 7% recovery, maximum capacity up to 192 bytes)
const VERSION_SPECS_L: VersionSpec[] = [
  { version: 1, totalCodewords: 26, ecCodewordsPerBlock: 7, numBlocks: 1, alignmentCenters: [] },
  { version: 2, totalCodewords: 44, ecCodewordsPerBlock: 10, numBlocks: 1, alignmentCenters: [6, 18] },
  { version: 3, totalCodewords: 70, ecCodewordsPerBlock: 15, numBlocks: 1, alignmentCenters: [6, 22] },
  { version: 4, totalCodewords: 100, ecCodewordsPerBlock: 20, numBlocks: 1, alignmentCenters: [6, 26] },
  { version: 5, totalCodewords: 134, ecCodewordsPerBlock: 26, numBlocks: 1, alignmentCenters: [6, 30] },
  { version: 6, totalCodewords: 172, ecCodewordsPerBlock: 18, numBlocks: 2, alignmentCenters: [6, 34] },
  { version: 7, totalCodewords: 196, ecCodewordsPerBlock: 20, numBlocks: 2, alignmentCenters: [6, 22, 38] },
  { version: 8, totalCodewords: 242, ecCodewordsPerBlock: 24, numBlocks: 2, alignmentCenters: [6, 24, 42] },
];

// GF(256) Log/Exp tables with primitive polynomial 0x11D
const GF_EXP = new Uint8Array(512);
const GF_LOG = new Uint8Array(256);
(() => {
  let x = 1;
  for (let i = 0; i < 255; i++) {
    GF_EXP[i] = x;
    GF_LOG[x] = i;
    x <<= 1;
    if (x & 0x100) x ^= 0x11d;
  }
  for (let i = 255; i < 512; i++) {
    GF_EXP[i] = GF_EXP[i - 255];
  }
})();

function gfMul(a: number, b: number): number {
  if (a === 0 || b === 0) return 0;
  return GF_EXP[GF_LOG[a] + GF_LOG[b]];
}

function buildRsGeneratorPoly(degree: number): Uint8Array {
  let poly = new Uint8Array([1]);
  for (let i = 0; i < degree; i++) {
    const next = new Uint8Array(poly.length + 1);
    const root = GF_EXP[i];
    for (let j = 0; j < poly.length; j++) {
      next[j] ^= poly[j];
      next[j + 1] ^= gfMul(poly[j], root);
    }
    poly = next;
  }
  return poly;
}

function computeRsRemainder(data: Uint8Array, ecLen: number): Uint8Array {
  const gen = buildRsGeneratorPoly(ecLen);
  const rem = new Uint8Array(ecLen);
  for (let i = 0; i < data.length; i++) {
    const factor = data[i] ^ rem[0];
    rem.copyWithin(0, 1);
    rem[ecLen - 1] = 0;
    if (factor !== 0) {
      for (let j = 0; j < ecLen; j++) {
        rem[j] ^= gfMul(gen[j + 1], factor);
      }
    }
  }
  return rem;
}

function computeFormatBits(ecLevelBits: number, mask: number): number {
  const data = ((ecLevelBits & 0x03) << 3) | (mask & 0x07);
  let rem = data << 10;
  for (let i = 14; i >= 10; i--) {
    if ((rem >> i) & 1) {
      rem ^= 0x537 << (i - 10);
    }
  }
  return ((data << 10) | rem) ^ 0x5412;
}

function computeVersionBits(version: number): number {
  let rem = version << 12;
  for (let i = 17; i >= 12; i--) {
    if ((rem >> i) & 1) {
      rem ^= 0x1f25 << (i - 12);
    }
  }
  return (version << 12) | rem;
}

export function encodeQrMatrix(text: string): boolean[][] {
  const payload = new TextEncoder().encode(text);

  // Pick smallest version that fits `4 (mode) + 8 (len) + 8 * payload.length` bits
  let spec = VERSION_SPECS_L[VERSION_SPECS_L.length - 1];
  for (const s of VERSION_SPECS_L) {
    const dataCw = s.totalCodewords - s.ecCodewordsPerBlock * s.numBlocks;
    if (payload.length + 2 <= dataCw) {
      spec = s;
      break;
    }
  }

  const totalDataCw = spec.totalCodewords - spec.ecCodewordsPerBlock * spec.numBlocks;
  const bits: number[] = [];
  const pushBits = (val: number, count: number) => {
    for (let i = count - 1; i >= 0; i--) {
      bits.push((val >> i) & 1);
    }
  };

  // Byte Mode indicator (0100) + 8-bit character count
  pushBits(0b0100, 4);
  pushBits(payload.length, 8);
  for (let i = 0; i < payload.length; i++) {
    pushBits(payload[i], 8);
  }

  // Terminator (up to 4 zeros) + byte padding + 0xEC/0x11 pad codewords
  const maxDataBits = totalDataCw * 8;
  const termCount = Math.min(4, maxDataBits - bits.length);
  for (let i = 0; i < termCount; i++) bits.push(0);
  while (bits.length % 8 !== 0) bits.push(0);

  const dataBytes = new Uint8Array(totalDataCw);
  const filledBytes = bits.length >> 3;
  for (let i = 0; i < filledBytes; i++) {
    let b = 0;
    for (let k = 0; k < 8; k++) b = (b << 1) | bits[i * 8 + k];
    dataBytes[i] = b;
  }
  for (let i = filledBytes; i < totalDataCw; i++) {
    dataBytes[i] = (i - filledBytes) % 2 === 0 ? 0xec : 0x11;
  }

  // Split into blocks & compute Reed-Solomon EC codewords
  const blockDataLen = Math.floor(totalDataCw / spec.numBlocks);
  const dataBlocks: Uint8Array[] = [];
  const ecBlocks: Uint8Array[] = [];
  let offset = 0;
  for (let b = 0; b < spec.numBlocks; b++) {
    const blk = dataBytes.slice(offset, offset + blockDataLen);
    offset += blockDataLen;
    dataBlocks.push(blk);
    ecBlocks.push(computeRsRemainder(blk, spec.ecCodewordsPerBlock));
  }

  const finalCodewords: number[] = [];
  for (let i = 0; i < blockDataLen; i++) {
    for (let b = 0; b < spec.numBlocks; b++) finalCodewords.push(dataBlocks[b][i]);
  }
  for (let i = 0; i < spec.ecCodewordsPerBlock; i++) {
    for (let b = 0; b < spec.numBlocks; b++) finalCodewords.push(ecBlocks[b][i]);
  }

  const size = spec.version * 4 + 17;
  const modules: boolean[][] = Array.from({ length: size }, () => Array(size).fill(false));
  const isFunc: boolean[][] = Array.from({ length: size }, () => Array(size).fill(false));

  const setFuncModule = (r: number, c: number, dark: boolean) => {
    if (r >= 0 && r < size && c >= 0 && c < size) {
      modules[r][c] = dark;
      isFunc[r][c] = true;
    }
  };

  // Finder patterns + 1px white separators
  const drawFinder = (topR: number, leftC: number) => {
    for (let dr = -1; dr <= 7; dr++) {
      for (let dc = -1; dc <= 7; dc++) {
        const r = topR + dr;
        const c = leftC + dc;
        const inOuter = dr >= 0 && dr <= 6 && dc >= 0 && dc <= 6;
        const onBorder = dr === 0 || dr === 6 || dc === 0 || dc === 6;
        const inCore = dr >= 2 && dr <= 4 && dc >= 2 && dc <= 4;
        setFuncModule(r, c, inOuter && (onBorder || inCore));
      }
    }
  };
  drawFinder(0, 0);
  drawFinder(0, size - 7);
  drawFinder(size - 7, 0);

  // Timing patterns
  for (let i = 8; i < size - 8; i++) {
    setFuncModule(6, i, i % 2 === 0);
    setFuncModule(i, 6, i % 2 === 0);
  }

  // Alignment patterns
  const centers = spec.alignmentCenters;
  for (const cr of centers) {
    for (const cc of centers) {
      if (
        (cr <= 8 && cc <= 8) ||
        (cr <= 8 && cc >= size - 8) ||
        (cr >= size - 8 && cc <= 8)
      ) {
        continue;
      }
      for (let dr = -2; dr <= 2; dr++) {
        for (let dc = -2; dc <= 2; dc++) {
          const dark = Math.max(Math.abs(dr), Math.abs(dc)) !== 1;
          setFuncModule(cr + dr, cc + dc, dark);
        }
      }
    }
  }

  // Reserve Format Info & Dark Module
  for (let i = 0; i <= 8; i++) {
    if (i !== 6) {
      if (!isFunc[8][i]) setFuncModule(8, i, false);
      if (!isFunc[i][8]) setFuncModule(i, 8, false);
    }
  }
  for (let i = 0; i < 8; i++) {
    setFuncModule(8, size - 1 - i, false);
    if (i < 7) setFuncModule(size - 1 - i, 8, false);
  }
  setFuncModule(4 * spec.version + 9, 8, true);

  // Version info for Version >= 7
  if (spec.version >= 7) {
    const vBits = computeVersionBits(spec.version);
    for (let i = 0; i < 18; i++) {
      const bit = ((vBits >> i) & 1) === 1;
      const a = size - 11 + (i % 3);
      const b = Math.floor(i / 3);
      setFuncModule(b, a, bit);
      setFuncModule(a, b, bit);
    }
  }

  // Zigzag 2-column upward/downward bit placement
  const streamBits: number[] = [];
  for (const cw of finalCodewords) {
    for (let b = 7; b >= 0; b--) streamBits.push((cw >> b) & 1);
  }

  let bitIdx = 0;
  let upward = true;
  for (let right = size - 1; right >= 1; right -= 2) {
    if (right === 6) right = 5;
    for (let step = 0; step < size; step++) {
      const r = upward ? size - 1 - step : step;
      for (let j = 0; j < 2; j++) {
        const c = right - j;
        if (!isFunc[r][c]) {
          const dark = bitIdx < streamBits.length ? streamBits[bitIdx++] === 1 : false;
          // Apply Mask 0: (r + c) % 2 === 0
          modules[r][c] = (r + c) % 2 === 0 ? !dark : dark;
        }
      }
    }
    upward = !upward;
  }

  // Write Format Bits for ECC Level L (`0b01`) and Mask `0`
  const fmt = computeFormatBits(0b01, 0);
  const topCols = [0, 1, 2, 3, 4, 5, 7, 8];
  for (let idx = 0; idx < 8; idx++) {
    modules[8][topCols[idx]] = ((fmt >> (14 - idx)) & 1) === 1;
  }
  const leftRows = [7, 5, 4, 3, 2, 1, 0];
  for (let idx = 0; idx < 7; idx++) {
    modules[leftRows[idx]][8] = ((fmt >> (6 - idx)) & 1) === 1;
  }
  for (let idx = 0; idx < 7; idx++) {
    modules[size - 1 - idx][8] = ((fmt >> (14 - idx)) & 1) === 1;
  }
  for (let idx = 0; idx < 8; idx++) {
    modules[8][size - 8 + idx] = ((fmt >> (7 - idx)) & 1) === 1;
  }

  return modules;
}

export interface QRCodeSvgProps {
  value: string;
  size?: number;
  className?: string;
}

export function QRCodeSvg({ value, size = 216, className = '' }: QRCodeSvgProps) {
  const { pathData, viewBoxSize } = useMemo(() => {
    const matrix = encodeQrMatrix(value || 'http://localhost:3000');
    const n = matrix.length;
    const quiet = 3;
    const vb = n + quiet * 2;
    let d = '';
    for (let r = 0; r < n; r++) {
      for (let c = 0; c < n; c++) {
        if (matrix[r][c]) {
          d += `M${c + quiet},${r + quiet}h1v1h-1z`;
        }
      }
    }
    return { pathData: d, viewBoxSize: vb };
  }, [value]);

  return React.createElement(
    'svg',
    {
      width: size,
      height: size,
      viewBox: `0 0 ${viewBoxSize} ${viewBoxSize}`,
      shapeRendering: 'crispEdges',
      className,
      role: 'img',
      'aria-label': 'Mobile Camera Pairing QR Code',
    },
    React.createElement('rect', {
      width: viewBoxSize,
      height: viewBoxSize,
      fill: '#FFFFFF',
      rx: 1.5,
    }),
    React.createElement('path', {
      d: pathData,
      fill: '#0F172A',
    })
  );
}
