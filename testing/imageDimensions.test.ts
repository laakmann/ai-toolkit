import test from 'node:test';
import assert from 'node:assert/strict';
import { parseImageSize } from '../ui/src/server/imageDimensions.ts';

test('reads PNG dimensions from the IHDR header', () => {
  const png = Buffer.alloc(24);
  png.writeUInt32BE(0x89504e47, 0);
  png.writeUInt32BE(0x0d0a1a0a, 4);
  png.writeUInt32BE(768, 16);
  png.writeUInt32BE(512, 20);
  assert.deepEqual(parseImageSize(png), { width: 768, height: 512 });
});

test('scans JPEG segments for the SOF dimensions', () => {
  const jpeg = Buffer.alloc(48);
  jpeg[0] = 0xff;
  jpeg[1] = 0xd8;
  jpeg[2] = 0xff;
  jpeg[3] = 0xe0;
  jpeg.writeUInt16BE(16, 4);
  jpeg[20] = 0xff;
  jpeg[21] = 0xc0;
  jpeg.writeUInt16BE(17, 22);
  jpeg[24] = 8;
  jpeg.writeUInt16BE(100, 25);
  jpeg.writeUInt16BE(200, 27);
  assert.deepEqual(parseImageSize(jpeg), { width: 200, height: 100 });
});

test('reads WebP VP8X dimensions', () => {
  const webp = Buffer.alloc(30);
  webp.write('RIFF', 0, 'ascii');
  webp.writeUInt32LE(22, 4);
  webp.write('WEBP', 8, 'ascii');
  webp.write('VP8X', 12, 'ascii');
  webp.writeUInt32LE(10, 16);
  webp[24] = 0xe7;
  webp[25] = 0x03;
  webp[26] = 0x00; // 999 + 1
  webp[27] = 0xf3;
  webp[28] = 0x01;
  webp[29] = 0x00; // 499 + 1
  assert.deepEqual(parseImageSize(webp), { width: 1000, height: 500 });
});

test('returns null for unknown data', () => {
  assert.equal(parseImageSize(Buffer.from('not an image')), null);
});
