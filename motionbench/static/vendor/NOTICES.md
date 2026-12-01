# Offline dependencies

- **three.js r170 / npm `three@0.170.0`**: core module, OrbitControls, GLTFLoader, FBXLoader, NURBSCurve, NURBSUtils and BufferGeometryUtils. Copyright © 2010–2024 three.js authors. MIT license: [LICENSE](./LICENSE). Upstream: <https://github.com/mrdoob/three.js/tree/r170>.
- **fflate 0.8.2**, bundled by three.js: lossless decompression of standard FBX binary arrays. Copyright © 2023 Arjun Barrett. MIT license: [fflate.LICENSE](./addons/libs/fflate.LICENSE). Upstream: <https://github.com/101arrowz/fflate/tree/v0.8.2>.

JavaScript files were copied from the workspace's `work/studio-dev/vendor` r170 distribution. Only the distributed copy of `FBXLoader.js` is adapted for MotionBench: a synchronous pre-parse hook runs before resource loading, parsed scene state is released, source-key times are kept separate from generated rotation samples, and unrolled rotations retain their winding and final key. These changes do not modify the original workspace distribution. The BVH parser is implemented in the application module, not an upstream BVHLoader copy.

These source/credit URLs are documentation only. The application does not request modules or scene dependencies from a CDN at runtime.
