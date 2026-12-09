import assert from 'node:assert/strict';
import test from 'node:test';
import { onlineReleaseIdentity } from '../online-release-identity.mjs';

test('one supplied real clock produces exact installer/runtime/suite identities', () => {
  assert.deepEqual(onlineReleaseIdentity('2026-11-05T19:47:57.289Z', 'suite-20261105T194757.289Z'), {
    version: '20261105T194757.289Z', releaseVersion: '2026-11-05T19:47:57.289Z',
    suiteVersion: 'suite-20261105T194757.289Z',
  });
  assert.equal(onlineReleaseIdentity('2024-02-29T00:00:00.000Z').version, '20240229T000000.000Z');
});

test('invalid dates, lossy precision and ambiguous timezone labels refuse', () => {
  for (const value of [null, true, '', '0.0.1', '20261105T194757.289Z',
    '2026-11-05T19:47:57Z', '2026-11-05T19:47:57.28Z', '2026-11-05T19:47:57.2890Z',
    '2026-11-05T19:47:57.289+00:00', '2026-11-05T19:47:57.289-08:00',
    '2026-02-29T00:00:00.000Z', '2026-13-05T19:47:57.289Z', '2026-11-05T24:00:00.000Z']) {
    assert.throws(() => onlineReleaseIdentity(value), /timestamp|canonical/);
  }
});

test('different suite clock, semver or missing prefix cannot silently ship', () => {
  for (const suite of ['suite-20261105T194757.288Z', 'suite-20261105T194757.290Z',
    'suite-20261030T074117.435Z', '20261105T194757.289Z', '', false, 0]) {
    assert.throws(() => onlineReleaseIdentity('2026-11-05T19:47:57.289Z', suite), /same millisecond/);
  }
});
