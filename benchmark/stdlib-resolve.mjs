// The microbench harness links Scala.js to an ES module, and Node refuses directory imports from ES modules. vecxt's
// facades import directories (`@stdlib/blas/base/dgemm/lib`), as bundlers and CommonJS allow, so point those at the
// `index.js` inside. Loaded with `node --import`; needs Node 22.15 or newer for `registerHooks`.
import { registerHooks } from "node:module";

registerHooks({
  resolve(specifier, context, nextResolve) {
    const isStdlibDir = /^@stdlib\/.+\/lib$/.test(specifier);
    return nextResolve(isStdlibDir ? `${specifier}/index.js` : specifier, context);
  },
});
