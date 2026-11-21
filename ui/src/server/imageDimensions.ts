import fs from 'fs';

export interface ImageSize {
  width: number;
  height: number;
}

// Reading the first chunk is enough for PNG/JPEG/WebP headers. We deliberately
// avoid a full image decode: the evaluation index may cover thousands of files.
const HEADER_BYTES = 128 * 1024;

const readUInt24LE = (buffer: Buffer, offset: number): number =>
  buffer[offset] | (buffer[offset + 1] << 8) | (buffer[offset + 2] << 16);

const pngSize = (b: Buffer): ImageSize | null => {
  if (b.length < 24) return null;
  if (b.readUInt32BE(0) !== 0x89504e47 || b.readUInt32BE(4) !== 0x0d0a1a0a) return null;
  const width = b.readUInt32BE(16);
  const height = b.readUInt32BE(20);
  return width && height ? { width, height } : null;
};

const gifSize = (b: Buffer): ImageSize | null => {
  if (b.length < 10 || b.toString('ascii', 0, 3) !== 'GIF') return null;
  return { width: b.readUInt16LE(6), height: b.readUInt16LE(8) };
};

const bmpSize = (b: Buffer): ImageSize | null => {
  if (b.length < 26 || b.toString('ascii', 0, 2) !== 'BM') return null;
  return { width: Math.abs(b.readInt32LE(18)), height: Math.abs(b.readInt32LE(22)) };
};

const JPEG_SOF = new Set([0xc0, 0xc1, 0xc2, 0xc3, 0xc5, 0xc6, 0xc7, 0xc9, 0xca, 0xcb, 0xcd, 0xce, 0xcf]);

const jpegSize = (b: Buffer): ImageSize | null => {
  if (b.length < 4 || b[0] !== 0xff || b[1] !== 0xd8) return null;
  let offset = 2;
  while (offset + 3 < b.length) {
    if (b[offset] !== 0xff) {
      offset += 1;
      continue;
    }
    let marker = b[offset + 1];
    offset += 2;
    // Fill bytes / standalone markers carry no length.
    while (marker === 0xff && offset < b.length) marker = b[offset++];
    if (marker === 0xd8 || marker === 0xd9 || (marker >= 0xd0 && marker <= 0xd7) || marker === 0x01) continue;
    if (offset + 1 >= b.length) break;
    const length = b.readUInt16BE(offset);
    if (length < 2 || offset + length > b.length) break;
    if (JPEG_SOF.has(marker)) {
      if (offset + 7 > b.length) break;
      return {
        height: b.readUInt16BE(offset + 3),
        width: b.readUInt16BE(offset + 5),
      };
    }
    offset += length;
  }
  return null;
};

const webpSize = (b: Buffer): ImageSize | null => {
  if (b.length < 30 || b.toString('ascii', 0, 4) !== 'RIFF' || b.toString('ascii', 8, 12) !== 'WEBP') return null;
  const kind = b.toString('ascii', 12, 16);
  if (kind === 'VP8X') {
    return { width: 1 + readUInt24LE(b, 24), height: 1 + readUInt24LE(b, 27) };
  }
  if (kind === 'VP8 ') {
    // frame tag (3 bytes) + start code 9d 01 2a, then 14-bit dimensions
    if (b.length < 30 || b[23] !== 0x9d || b[24] !== 0x01 || b[25] !== 0x2a) return null;
    return {
      width: b.readUInt16LE(26) & 0x3fff,
      height: b.readUInt16LE(28) & 0x3fff,
    };
  }
  if (kind === 'VP8L') {
    if (b.length < 25 || b[20] !== 0x2f) return null;
    const bits = b.readUInt32LE(21);
    return {
      width: (bits & 0x3fff) + 1,
      height: ((bits >> 14) & 0x3fff) + 1,
    };
  }
  return null;
};

export const parseImageSize = (buffer: Buffer): ImageSize | null =>
  pngSize(buffer) || jpegSize(buffer) || gifSize(buffer) || bmpSize(buffer) || webpSize(buffer);

export const readImageSize = async (filePath: string): Promise<ImageSize | null> => {
  let handle: fs.promises.FileHandle | null = null;
  try {
    handle = await fs.promises.open(filePath, 'r');
    const buffer = Buffer.alloc(HEADER_BYTES);
    const { bytesRead } = await handle.read(buffer, 0, HEADER_BYTES, 0);
    return parseImageSize(buffer.subarray(0, bytesRead));
  } catch {
    return null;
  } finally {
    await handle?.close().catch(() => {});
  }
};
