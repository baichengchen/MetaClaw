(function installMetaClawControlAuthentication() {
  "use strict";

  const storageKey = "metaclaw.control.token";
  const fragmentKey = "metaclaw_token";
  const headerName = "X-MetaClaw-Control-Token";
  let memoryToken = "";

  function validToken(value) {
    return typeof value === "string" && value.length >= 32 && value.length <= 512;
  }

  try {
    const fragment = window.location.hash.startsWith("#")
      ? window.location.hash.slice(1)
      : "";
    const fragmentParams = new URLSearchParams(fragment);
    const supplied = fragmentParams.get(fragmentKey) || "";
    if (validToken(supplied)) {
      memoryToken = supplied;
      try {
        window.sessionStorage.setItem(storageKey, supplied);
      } catch (_) {
        // Keep the current-page token and still scrub its URL when storage is denied.
      }
    }
    if (fragmentParams.has(fragmentKey)) {
      // Remove the capability from address-bar history immediately. URL
      // fragments never reach Flask and are not included in HTTP logs.
      fragmentParams.delete(fragmentKey);
      const remaining = fragmentParams.toString();
      window.history.replaceState(null, document.title, window.location.pathname + window.location.search + (remaining ? "#" + remaining : ""));
    }
  } catch (_) {
    // History can be unavailable in hardened browser modes.
  }

  if (!memoryToken) {
    try {
      const stored = window.sessionStorage.getItem(storageKey) || "";
      if (validToken(stored)) memoryToken = stored;
    } catch (_) {
      // The in-memory token remains available for the current page.
    }
  }

  // Expose only readiness/authentication state. Never expose the capability
  // itself through a global object that unrelated page code could enumerate.
  // "authenticated" reports token presence; the server accepts tokenless
  // loopback requests by default, so pages must not gate API calls on it.
  window.MetaClawControlAuth = Object.freeze({
    ready: true,
    authenticated: Boolean(memoryToken),
  });

  const nativeFetch = window.fetch.bind(window);
  window.fetch = function authenticatedFetch(input, init) {
    const requestUrl = new URL(
      input instanceof Request ? input.url : String(input),
      window.location.href,
    );
    if (
      memoryToken &&
      requestUrl.origin === window.location.origin &&
      requestUrl.pathname.startsWith("/api/")
    ) {
      const options = Object.assign({}, init || {});
      const headers = new Headers(
        options.headers || (input instanceof Request ? input.headers : undefined),
      );
      headers.set(headerName, memoryToken);
      options.headers = headers;
      if (input instanceof Request) {
        return nativeFetch(new Request(input, options));
      }
      return nativeFetch(input, options);
    }
    // Without a token the request is forwarded untouched: the loopback-only
    // control plane serves unauthenticated local requests by default and
    // enforces bearer tokens only when METACLAW_REQUIRE_CONTROL_AUTH is set.
    return nativeFetch(input, init);
  };
})();
