/** One UTC clock value owns the runtime, suite and installer release labels. */
export function onlineReleaseIdentity(runtimeVersion, suiteVersion = null) {
  if (typeof runtimeVersion !== 'string'
      || !/^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}\.\d{3}Z$/.test(runtimeVersion)) {
    throw Error('Online release requires the canonical millisecond UTC runtime timestamp');
  }
  const time = Date.parse(runtimeVersion);
  if (!Number.isFinite(time) || new Date(time).toISOString() !== runtimeVersion) {
    throw Error('Online release runtime timestamp is not a real canonical UTC date');
  }
  const version = runtimeVersion.replace(/[-:]/g, '');
  const expectedSuite = `suite-${version}`;
  if (suiteVersion !== null && suiteVersion !== expectedSuite) {
    throw Error('Online installer and suite must use the same millisecond UTC release timestamp');
  }
  return { version, releaseVersion: runtimeVersion, suiteVersion: suiteVersion === null ? null : expectedSuite };
}
