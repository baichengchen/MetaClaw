if (typeof module === 'object' && module.exports) require('./yaml-data.js');
/* Meter-scale architectural scene viewer. Geometry comes from the house contract;
 * propagation paths and coverage are never calculated by this presentation module. */
(function (global) {
  'use strict';

  const PALETTE = {
    background: 0xe9eeec, slab: 0xb8c2b8, wall: 0xeeece3,
    wallEdge: 0x829083, timber: 0xb7a581, linen: 0xf2eee5,
    cabinet: 0xd1d2c4, white: 0xfafbf7, metal: 0x75817a,
    router: 0x3873c9, ue: 0xc38123, metasurface: 0x088f87,
    baseline: 0x8d69b2, tile: 0xb8d3c9,
  };
  const validPoint = point => Array.isArray(point) && point.length === 3 && point.every(Number.isFinite);
  const vector = (T, point) => new T.Vector3(point[0], point[2], -point[1]);

  function create(options) {
    const T = global.THREE;
    if (!T || !T.OrbitControls) throw new Error('The bundled 3D renderer could not be loaded.');
    const { canvas, container, definition, onSelect, onRisPreview, onRisChange } = options || {};
    if (!canvas || !container || !definition) throw new Error('A canvas, container and house definition are required.');
    const outdoor = definition.environment === 'outdoor';
    const sceneScale = outdoor ? Math.max(...definition.roomSizeM.slice(0,2))/25 : 1;

    const scene = new T.Scene();
    const linearColor = color => new T.Color(color).convertSRGBToLinear();
    scene.background = linearColor(PALETTE.background);
    const renderer = new T.WebGLRenderer({ canvas, antialias: true, alpha: false, preserveDrawingBuffer: false });
    renderer.setPixelRatio(Math.min(global.devicePixelRatio || 1, 2));
    renderer.outputEncoding = T.sRGBEncoding;
    renderer.toneMapping = T.ACESFilmicToneMapping;
    renderer.toneMappingExposure = 0.95;
    renderer.shadowMap.enabled = true;
    renderer.shadowMap.type = T.PCFSoftShadowMap;

    const camera = new T.PerspectiveCamera(38, 1, 0.05, 180*sceneScale);
    const controls = new T.OrbitControls(camera, canvas);
    controls.enableDamping = true;
    controls.dampingFactor = 0.1;
    controls.screenSpacePanning = true;
    controls.minDistance = 2.1;
    controls.maxDistance = 90*sceneScale;
    controls.maxPolarAngle = Math.PI / 2 - 0.025;
    controls.mouseButtons = { LEFT: T.MOUSE.ROTATE, MIDDLE: T.MOUSE.DOLLY, RIGHT: T.MOUSE.PAN };
    controls.touches = { ONE: T.TOUCH.ROTATE, TWO: T.TOUCH.DOLLY_PAN };

    const groups = {};
    ['floor', 'fullWalls', 'cutWalls', 'openings', 'furniture', 'devices', 'baseline', 'metasurface', 'coverage', 'dimensions'].forEach(name => {
      const group = new T.Group();
      group.name = name;
      groups[name] = group;
      scene.add(group);
    });
    const materials = new Map();
    const labels = [];
    const selectable = [];
    const deviceRecords = new Map();
    const pathCounts = { baseline: 0, metasurface: 0 };
    const state = { view: 'perspective', wallMode: 'cutaway', coverageSampleCount: 0, nativePaths: false, disposed: false, labelsVisible: true, editing: false, dragging: false, frequencyHz: definition.frequencyHz };
    let transform = null;
    let risDragChanged = false;
    const labelLayer = document.createElement('div');
    labelLayer.className = 'house-scene-label-layer';
    Object.assign(labelLayer.style, { position: 'absolute', inset: '0', pointerEvents: 'none', overflow: 'hidden', zIndex: '2' });
    container.appendChild(labelLayer);
    const originalTouchAction = canvas.style.touchAction;
    canvas.style.touchAction = 'none';

    const ambient = new T.HemisphereLight(0xffffff, 0xb3bcae, 0.7);
    scene.add(ambient);
    const sun = new T.DirectionalLight(0xfffcf0, 0.78);
    sun.position.set(-5, 18, 8);
    sun.castShadow = true;
    sun.shadow.mapSize.set(2048, 2048);
    Object.assign(sun.shadow.camera, { left: -18, right: 18, top: 18, bottom: -18, near: 0.5, far: 60 });
    sun.shadow.normalBias = 0.025;
    sun.shadow.bias = -0.0001;
    scene.add(sun);
    const fill = new T.DirectionalLight(0xd1e0ea, 0.25);
    fill.position.set(15, 8, -16);
    scene.add(fill);

    function material(color, overrides) {
      const key = `${color}:${globalThis.MetaClawYaml.serialize(overrides || {})}`;
      if (!materials.has(key)) materials.set(key, new T.MeshStandardMaterial({ color: linearColor(color), roughness: 0.84, metalness: 0, ...overrides }));
      return materials.get(key);
    }
    function box(parent, centerM, sizeM, color, opts) {
      if (!validPoint(centerM) || !validPoint(sizeM) || sizeM.some(v => v <= 0)) return null;
      const mesh = new T.Mesh(new T.BoxGeometry(sizeM[0], sizeM[2], sizeM[1]), material(color, opts));
      mesh.position.copy(vector(T, centerM));
      mesh.castShadow = true;
      mesh.receiveShadow = true;
      parent.add(mesh);
      return mesh;
    }
    function localBox(parent, x, y, z, width, depth, height, color, opts) {
      return box(parent, [x, y, z], [width, depth, height], color, opts);
    }
    function outline(mesh, color, opacity) {
      if (!mesh) return;
      const edge = new T.LineSegments(new T.EdgesGeometry(mesh.geometry), new T.LineBasicMaterial({ color: linearColor(color || PALETTE.wallEdge), transparent: true, opacity: opacity === undefined ? 0.5 : opacity }));
      mesh.add(edge);
    }
    function line(parent, pointsM, color, opacity) {
      const geometry = new T.BufferGeometry().setFromPoints(pointsM.map(point => vector(T, point)));
      const mesh = new T.Line(geometry, new T.LineBasicMaterial({ color: linearColor(color), transparent: true, opacity: opacity === undefined ? 1 : opacity }));
      parent.add(mesh);
      return mesh;
    }
    function cylinderBetween(parent, a, b, radius, color) {
      const start = vector(T, a);
      const end = vector(T, b);
      const direction = end.clone().sub(start);
      if (direction.length() < 0.0001) return null;
      const mesh = new T.Mesh(new T.CylinderGeometry(radius, radius, direction.length(), 8), material(color));
      mesh.position.copy(start).add(end).multiplyScalar(0.5);
      mesh.quaternion.setFromUnitVectors(new T.Vector3(0, 1, 0), direction.normalize());
      parent.add(mesh);
      return mesh;
    }
    function sphere(parent, pointM, radius, color) {
      const mesh = new T.Mesh(new T.SphereGeometry(radius, 16, 10), material(color));
      mesh.position.copy(vector(T, pointM));
      parent.add(mesh);
      return mesh;
    }
    function label(text, pointM, kind, subtitle) {
      const element = document.createElement('div');
      element.className = `house-scene-label house-scene-label-${kind}`;
      Object.assign(element.style, { position: 'absolute', top: '0', left: '0', whiteSpace: 'nowrap', textAlign: 'center', fontFamily: 'inherit', lineHeight: '1.3', userSelect: 'none', willChange: 'transform' });
      if (kind === 'room') {
        Object.assign(element.style, { fontSize: '11px', fontWeight: '650', letterSpacing: '0.045em', color: '#4c5b55', textTransform: 'uppercase', textShadow: '0 1px 4px #fff, 0 -1px 4px #fff' });
      } else if (kind === 'dimension') {
        Object.assign(element.style, { fontSize: '11px', fontWeight: '600', color: '#718077', background: 'rgba(233,238,236,.88)', borderRadius: '4px', padding: '1px 4px' });
      } else {
        const color = kind === 'router' ? '#3165ab' : kind === 'ue' ? '#955e12' : '#087b75';
        Object.assign(element.style, { fontSize: '11px', fontWeight: '700', color, padding: '5px 8px', borderRadius: '5px', border: `1px solid ${color}35`, background: 'rgba(255,255,252,.94)', boxShadow: '0 2px 8px #24433a10' });
      }
      element.textContent = text;
      if (subtitle) {
        const small = document.createElement('span');
        small.textContent = subtitle;
        Object.assign(small.style, { display: 'block', fontWeight: '450', letterSpacing: '0', textTransform: 'none', fontSize: '10px', opacity: '.8', marginTop: '2px' });
        element.appendChild(small);
      }
      labelLayer.appendChild(element);
      const record = { element, position: vector(T, pointM), kind, visible: true, fullText: text };
      labels.push(record);
      return record;
    }

    function destroyGroup(group) {
      group.traverse(object => {
        if (object.geometry) object.geometry.dispose();
        if (object.material && ![...materials.values()].includes(object.material)) {
          if (Array.isArray(object.material)) object.material.forEach(item => item.dispose());
          else object.material.dispose();
        }
      });
      while (group.children.length) group.remove(group.children[0]);
    }

    // Geometry-specific construction is deliberately separate from path/result layers.
    const dims = definition.roomSizeM || definition.dimensionsM || [14, 9.2, 2.7];
    const width = Array.isArray(dims) ? dims[0] : (dims.width || dims.x || 14);
    const depth = Array.isArray(dims) ? dims[1] : (dims.depth || dims.y || 9.2);
    const height = Array.isArray(dims) ? dims[2] : (dims.height || dims.z || 2.7);
    const center = new T.Vector3(width / 2, outdoor?height*.18:.15, -depth / 2);
    box(groups.floor, [width / 2, depth / 2, -0.16], [width + 0.12, depth + 0.12, 0.3], PALETTE.slab);
    box(groups.floor, [width / 2, depth / 2, -0.009], [width, depth, 0.018], outdoor?0xabb6b9:0xded0b8);
    const ground = box(groups.floor, [width / 2, depth / 2, -0.35], [Math.max(100,width+80), Math.max(100,depth+80), 0.06], PALETTE.background);
    ground.castShadow = false;
    if(outdoor){
      for(const [index,x] of definition.streets.avenues.entries()){
        for(let y=3;y<depth;y+=10)line(groups.floor,[[x,y,.04],[x,Math.min(y+4,depth),.04]],0xf7e9b7,.75);
        label('Avenue '+String.fromCharCode(65+index),[x,depth-4,.1],'street');
      }
      for(const [index,y] of definition.streets.crossStreets.entries()){
        for(let x=3;x<width;x+=10)line(groups.floor,[[x,y,.05],[Math.min(x+4,width),y,.05]],0xf7e9b7,.75);
        label((60+index)+'th Street',[15,y,.1],'street');
      }
    }

    function roomBounds(room) {
      if (Array.isArray(room.boundsM) && Array.isArray(room.boundsM[0])) return [room.boundsM[0][0], room.boundsM[1][0], room.boundsM[0][1], room.boundsM[1][1]];
      if (Array.isArray(room.boundsM)) return room.boundsM;
      if (room.boundsM && room.boundsM.min && room.boundsM.max) return [...room.boundsM.min.slice(0, 2), ...room.boundsM.max.slice(0, 2)];
      if (room.centerM && room.sizeM) return [room.centerM[0] - room.sizeM[0] / 2, room.centerM[1] - room.sizeM[1] / 2, room.centerM[0] + room.sizeM[0] / 2, room.centerM[1] + room.sizeM[1] / 2];
      if (room.polygonM && room.polygonM.length) return [Math.min(...room.polygonM.map(p => p[0])), Math.min(...room.polygonM.map(p => p[1])), Math.max(...room.polygonM.map(p => p[0])), Math.max(...room.polygonM.map(p => p[1]))];
      return null;
    }

    (definition.rooms || []).forEach(room => {
      const bounds = roomBounds(room);
      if (!bounds) return;
      const [x0, y0, x1, y1] = bounds;
      if(outdoor){label(room.name||room.id,room.labelPositionM||[(x0+x1)/2,(y0+y1)/2,.1],'room');return;}
      const bath = /bath/.test(`${room.id} ${room.name} ${room.kind}`);
      const color = bath ? PALETTE.tile : /bed/.test(`${room.id} ${room.name}`) ? 0xddcbb1 : /kitchen/.test(`${room.id} ${room.name}`) ? 0xd5d5c3 : 0xded0b8;
      box(groups.floor, [(x0 + x1) / 2, (y0 + y1) / 2, 0.008], [x1 - x0, y1 - y0, 0.014], color);
      const step = bath ? 0.45 : 0.23;
      for (let y = y0 + step; y < y1; y += step) line(groups.floor, [[x0, y, 0.019], [x1, y, 0.019]], bath ? 0xb8cbc2 : 0xd5c9b8, 0.35);
      if (bath) for (let x = x0 + step; x < x1; x += step) line(groups.floor, [[x, y0, 0.019], [x, y1, 0.019]], 0xb8cbc2, 0.35);
      label(room.name || room.label || room.id, room.labelPositionM || [(x0 + x1) / 2, (y0 + y1) / 2, 0.07], 'room');
    });

    function buildWallPiece(centerM, sizeM, wallId) {
      const full = box(groups.fullWalls, centerM, sizeM, PALETTE.wall);
      if (!full) return;
      full.userData = { kind: 'wall', id: wallId, centerM: centerM.slice(), sizeM: sizeM.slice() };
      outline(full, PALETTE.wallEdge, 0.7);
      const bottom = centerM[2] - sizeM[2] / 2;
      const top = Math.min(0.78, centerM[2] + sizeM[2] / 2);
      if (top > bottom) {
        const cut = box(groups.cutWalls, [centerM[0], centerM[1], (top + bottom) / 2], [sizeM[0], sizeM[1], top - bottom], PALETTE.wall);
        cut.userData = full.userData;
        outline(cut, PALETTE.wallEdge, 0.82);
        box(groups.cutWalls, [centerM[0], centerM[1], top + 0.004], [sizeM[0], sizeM[1], 0.008], 0xb9c2b5);
      }
    }

    function addWall(wall) {
      if (wall.centerM && wall.sizeM) return buildWallPiece(wall.centerM, wall.sizeM, wall.id);
      const start = wall.startM || wall.aM;
      const end = wall.endM || wall.bM;
      if (!start || !end) return;
      const alongX = Math.abs(end[0] - start[0]) >= Math.abs(end[1] - start[1]);
      const length = Math.hypot(end[0] - start[0], end[1] - start[1]);
      const thickness = wall.thicknessM || 0.14;
      const wallHeight = wall.heightM || height;
      const openings = (wall.openings || []).slice().sort((a, b) => (a.offsetM || a.startM || 0) - (b.offsetM || b.startM || 0));
      function piece(a, b, bottom, top) {
        if (b <= a || top <= bottom) return;
        const t = (a + b) / (2 * length);
        const p = [start[0] + (end[0] - start[0]) * t, start[1] + (end[1] - start[1]) * t, (bottom + top) / 2];
        buildWallPiece(p, alongX ? [b - a, thickness, top - bottom] : [thickness, b - a, top - bottom], wall.id);
      }
      let cursor = 0;
      openings.forEach(opening => {
        const a = opening.offsetM || opening.startM || 0;
        const b = Math.min(length, a + opening.widthM);
        const bottom = opening.sillHeightM || opening.bottomM || 0;
        const top = bottom + (opening.heightM || 2.1);
        piece(cursor, a, 0, wallHeight);
        piece(a, b, 0, bottom);
        piece(a, b, top, wallHeight);
        // The floor arc is an opening symbol, not an extra closed RF door.
        if (opening.kind === 'door') {
          const tangent = [(end[0] - start[0]) / length, (end[1] - start[1]) / length];
          const normal = [-tangent[1], tangent[0]];
          const hinge = [start[0] + tangent[0] * a, start[1] + tangent[1] * a];
          const arc = [];
          for (let i = 0; i <= 20; i++) {
            const angle = i / 20 * Math.PI / 2;
            arc.push([hinge[0] + (tangent[0] * Math.cos(angle) + normal[0] * Math.sin(angle)) * (b - a), hinge[1] + (tangent[1] * Math.cos(angle) + normal[1] * Math.sin(angle)) * (b - a), 0.028]);
          }
          line(groups.openings, arc, 0xaba086, 0.65);
          line(groups.openings, [[hinge[0], hinge[1], 0.028], arc[arc.length - 1]], 0xa4987e, 0.8);
        }
        // Door frames follow the exact aperture and remain clipped in cutaway view.
        [a, b].forEach(offset => {
          const t = offset / length;
          const px = start[0] + (end[0] - start[0]) * t;
          const py = start[1] + (end[1] - start[1]) * t;
          const w = alongX ? 0.022 : thickness + 0.012;
          const d = alongX ? thickness + 0.012 : 0.022;
          box(groups.fullWalls, [px, py, (bottom + top) / 2], [w, d, top - bottom], PALETTE.timber);
          const cutTop = Math.min(0.78, top);
          if (cutTop > bottom) box(groups.cutWalls, [px, py, (bottom + cutTop) / 2], [w, d, cutTop - bottom], PALETTE.timber);
        });
        cursor = b;
      });
      piece(cursor, length, 0, wallHeight);
    }
    (definition.wallSegments || definition.walls || []).forEach(addWall);

    function furniture(item) {
      const bounds = item.boundsM;
      const p = item.centerM || item.positionM || (bounds && bounds.map(pair => (pair[0] + pair[1]) / 2));
      if (!p) return;
      let size = item.sizeM || (bounds && bounds.map(pair => pair[1] - pair[0])) || [1, 1, 0.7];
      const kind = (item.kind || item.type || item.id || '').toLowerCase();
      const group = new T.Group();
      group.name = `furniture:${item.id || kind}`;
      group.position.copy(vector(T, [p[0], p[1], 0]));
      let rotation = item.rotationDeg || 0;
      if ((/bed/.test(kind) && size[0] > size[1]) || (/sofa/.test(kind) && size[0] < size[1])) {
        size = [size[1], size[0], size[2]];
        rotation += 90;
      }
      group.rotation.y = rotation * Math.PI / 180;
      group.userData = { kind: 'furniture', id: item.id, nativeBoundsM: bounds || null, decorativeDetail: true };
      groups.furniture.add(group);
      const w = size[0], d = size[1];
      const b = (x, y, z, bw, bd, bh, color) => localBox(group, x, y, z, bw, bd, bh, color);
      if (kind==='building') {
        const body=b(0,0,size[2]/2,w,d,size[2],0xd5d3c7);
        outline(body,0x778287,.65);
        b(0,0,size[2]-.15,w-.6,d-.6,.3,0xa7b2ae);
        for(let z=4;z<size[2]-1;z+=4){
          line(group,[[-w/2,-d/2-.01,z],[w/2,-d/2-.01,z]],0x829695,.35);
          line(group,[[w/2+.01,-d/2,z],[w/2+.01,d/2,z]],0x829695,.35);
        }
      } else if (/bed/.test(kind)) {
        b(0, 0, 0.18, w, d, 0.28, PALETTE.timber);
        b(0, 0, 0.39, w - 0.07, d - 0.06, 0.24, PALETTE.linen);
        b(0, d * 0.12, 0.523, w - 0.05, d * 0.71, 0.028, 0xb2bbae);
        b(-w * 0.24, -d * 0.33, 0.54, w * 0.37, d * 0.22, 0.12, PALETTE.white);
        if (w > 1.1) b(w * 0.24, -d * 0.33, 0.54, w * 0.37, d * 0.22, 0.12, PALETTE.white);
        b(0, -d / 2, 0.48, w + 0.04, 0.08, 0.88, PALETTE.timber);
      } else if (/sofa/.test(kind)) {
        b(0, 0, 0.27, w, d, 0.35, 0xa1b1a3);
        b(0, -d * 0.38, 0.61, w, d * 0.22, 0.48, 0x9dac9e);
        b(-w * 0.46, 0, 0.51, w * 0.08, d, 0.35, 0x9dac9e);
        b(w * 0.46, 0, 0.51, w * 0.08, d, 0.35, 0x9dac9e);
        for (let i = 0; i < 3; i++) b((i - 1) * w * 0.28, d * 0.08, 0.48, w * 0.265, d * 0.65, 0.13, 0xb4c0b1);
      } else if (/dining|table|desk/.test(kind)) {
        const h = /coffee/.test(kind) ? 0.4 : 0.76;
        b(0, 0, h, w, d, 0.07, PALETTE.timber);
        [-1, 1].forEach(sx => [-1, 1].forEach(sy => b(sx * (w / 2 - 0.1), sy * (d / 2 - 0.1), h / 2, 0.07, 0.07, h, 0x9b917a)));
        if (/dining/.test(kind)) {
          [-1, 1].forEach(sx => [-1, 1].forEach(sy => {
            const x = sx * w * 0.28, y = sy * (d / 2 + 0.31);
            b(x, y, 0.46, 0.42, 0.42, 0.08, 0xcccebb);
            b(x, y + sy * 0.18, 0.7, 0.43, 0.06, 0.46, 0xc1c5b1);
            [-1, 1].forEach(lx => [-1, 1].forEach(ly => b(x + lx * 0.15, y + ly * 0.15, 0.23, 0.04, 0.04, 0.44, PALETTE.timber)));
          }));
        }
      } else if (/toilet/.test(kind)) {
        const base = sphere(group, [0, 0.08, 0.25], 0.25, PALETTE.white);
        base.scale.set(0.72, 0.75, 1.1);
        b(0, -d * 0.35, 0.48, w * 0.9, d * 0.27, 0.65, PALETTE.white);
        const seat = new T.Mesh(new T.TorusGeometry(0.18, 0.035, 8, 32), material(PALETTE.white));
        seat.rotation.x = -Math.PI / 2;
        seat.position.set(0, 0.43, -0.06);
        seat.scale.set(0.78, 1.12, 1);
        group.add(seat);
      } else if (/shower|bath|tub/.test(kind)) {
        b(0, 0, 0.065, w, d, 0.12, PALETTE.white);
        b(0, 0, 0.13, w - 0.12, d - 0.12, 0.015, 0xdde8e3);
        b(-w / 2 + 0.015, 0, 0.54, 0.03, d, 0.88, 0xc3ded9);
        cylinderBetween(group, [0, -d / 2 + 0.06, 0.95], [0, -d / 2 + 0.06, 1.8], 0.017, PALETTE.metal);
      } else if (/sink|vanity/.test(kind)) {
        b(0, 0, 0.4, w, d, 0.8, PALETTE.cabinet);
        b(0, 0, 0.83, w + 0.02, d + 0.02, 0.06, PALETTE.white);
        b(0, 0, 0.863, w * 0.62, d * 0.55, 0.007, 0xb5c5c0);
        cylinderBetween(group, [0, -d * 0.35, 0.86], [0, -d * 0.35, 1.02], 0.018, PALETTE.metal);
        cylinderBetween(group, [0, -d * 0.35, 1.02], [0, -d * 0.15, 1.02], 0.018, PALETTE.metal);
      } else if (/stove|hob/.test(kind)) {
        b(0, 0, 0.43, w, d, 0.86, PALETTE.cabinet);
        b(0, 0, 0.88, w + 0.02, d + 0.02, 0.04, 0x68746e);
        [-1, 1].forEach(sx => [-1, 1].forEach(sy => {
          const ring = new T.Mesh(new T.TorusGeometry(Math.min(w, d) * 0.15, 0.011, 6, 24), material(0xb5bdb5));
          ring.rotation.x = -Math.PI / 2;
          ring.position.set(sx * w * 0.24, 0.91, sy * d * 0.24);
          group.add(ring);
        }));
      } else if (/rug/.test(kind)) {
        b(0, 0, 0.029, w, d, 0.016, 0xd7d6c6);
      } else {
        const h = size[2] || (/wardrobe|fridge/.test(kind) ? 1.9 : 0.86);
        b(0, 0, h / 2, w, d, h, PALETTE.cabinet);
        b(0, 0, h + 0.018, w + 0.018, d + 0.018, 0.035, PALETTE.linen);
        if (w > 0.8) line(group, [[0, d / 2 + 0.003, 0.08], [0, d / 2 + 0.003, h - 0.07]], 0xa3ad9e, 0.6);
      }
      // Parametric detail is fitted inside its RF volume, so furniture placement
      // and total extent stay bound to the same source as the native mesh.
      if (bounds) {
        const savedPosition = group.position.clone();
        const savedRotation = group.rotation.y;
        group.position.set(0, 0, 0);
        group.rotation.y = 0;
        group.updateMatrixWorld(true);
        const extent = new T.Box3().setFromObject(group);
        const current = extent.getSize(new T.Vector3());
        const midpoint = extent.getCenter(new T.Vector3());
        group.children.forEach(child => child.position.sub(new T.Vector3(midpoint.x, extent.min.y, midpoint.z)));
        group.scale.set(size[0] / current.x, size[2] / current.y, size[1] / current.z);
        group.position.copy(savedPosition);
        group.position.y = bounds[2][0];
        group.rotation.y = savedRotation;
        group.updateMatrixWorld(true);
      }
    }
    (definition.furniture || definition.volumes || []).forEach(furniture);

    function risYaw(record) {
      if (record.yawDeg !== undefined) {
        if (!Number.isFinite(record.yawDeg)) throw new Error('The RIS facing angle must be finite.');
        return record.yawDeg;
      }
      if (record.orientationRad !== undefined) {
        if (!validPoint(record.orientationRad) || Math.abs(record.orientationRad[1]) > 1e-9 || Math.abs(record.orientationRad[2]) > 1e-9) throw new Error('The placement viewer requires an upright RIS with finite yaw.');
        return record.orientationRad[0] * 180 / Math.PI;
      }
      const normal = record.normalM || record.normal || [0, 1, 0];
      if (!validPoint(normal) || Math.abs(normal[2]) > 1e-9 || Math.hypot(normal[0], normal[1]) < 1e-9) throw new Error('The upright RIS requires a nonzero horizontal normal.');
      return Math.atan2(normal[1], normal[0]) * 180 / Math.PI;
    }
    function risShape(record) {
      const size = record.sizeM || [0.72, 0.72];
      const widthM = record.widthM || size[0];
      const heightM = record.heightM || (size.length === 2 ? size[1] : size[2]);
      const columns = record.columns || record.array?.columns || 8;
      const rows = record.rows || record.array?.rows || 8;
      if (![widthM, heightM].every(v => Number.isFinite(v) && v > 0) || ![rows, columns].every(v => Number.isInteger(v) && v > 0 && v <= 256)) throw new Error('The RIS needs positive physical dimensions and integer array counts up to 256.');
      const thicknessM = Number.isFinite(record.thicknessM) && record.thicknessM > 0 ? record.thicknessM : Math.min(0.02, widthM * 0.05);
      return { widthM, heightM, columns, rows, thicknessM };
    }
    function populateRis(group, record) {
      const { widthM: pw, heightM: ph, columns, rows, thicknessM } = risShape(record);
      const yaw = risYaw(record) * Math.PI / 180;
      const normal = [Math.cos(yaw), Math.sin(yaw), 0];
      group.quaternion.setFromUnitVectors(new T.Vector3(0, 0, 1), vector(T, normal));
      const backing = new T.Mesh(new T.BoxGeometry(pw, ph, thicknessM), material(0x28675f, { metalness: 0.25 }));
      backing.name = 'ris-physical-backing';
      group.add(backing);
      const tileDepth = Math.min(0.002, thicknessM * 0.15);
      const tiles = new T.InstancedMesh(new T.BoxGeometry(pw / columns * 0.87, ph / rows * 0.87, tileDepth), material(0x39bab0, { metalness: 0.42, roughness: 0.45 }), columns * rows);
      tiles.name = 'ris-physical-cells';
      const matrix = new T.Matrix4();
      for (let row = 0; row < rows; row++) for (let col = 0; col < columns; col++) {
        matrix.makeTranslation(-pw / 2 + (col + 0.5) * pw / columns, -ph / 2 + (row + 0.5) * ph / rows, thicknessM / 2 + tileDepth / 2);
        tiles.setMatrixAt(row * columns + col, matrix);
      }
      group.add(tiles);
      group.userData.physicalSizeM = [pw, thicknessM + tileDepth, ph];
      group.userData.yawDeg = risYaw(record);
      group.userData.normalM = normal;
    }
    function buildDevice(kind, sourceRecord) {
      const record = sourceRecord && { ...sourceRecord, positionM: sourceRecord.positionM?.slice() };
      if (!record || !validPoint(record.positionM)) return;
      const point = record.positionM;
      const group = new T.Group();
      group.name = kind;
      group.position.copy(vector(T, point));
      group.userData = { kind, id: record.id || kind, label: record.name || record.label || kind, positionM: point.slice(), definition: record };
      groups.devices.add(group);
      const color = PALETTE[kind];
      if (kind === 'metasurface') {
        populateRis(group, record);
      } else if (kind === 'router') {
        localBox(group, 0, 0, 0, 0.28, 0.19, 0.065, PALETTE.router);
        [-0.1, 0.1].forEach(x => cylinderBetween(group, [x, -0.07, 0.02], [x, -0.085, 0.23], 0.012, 0x47648d));
        sphere(group, [0.08, 0.098, 0.005], 0.013, 0xb7eddd);
      } else {
        localBox(group, 0, 0, 0, 0.095, 0.022, 0.175, 0x8b681e);
        localBox(group, 0, 0.013, 0.008, 0.079, 0.004, 0.141, 0xf4db9c);
      }
      const hit = new T.Mesh(new T.SphereGeometry((kind === 'metasurface' ? 0.48 : 0.34)*sceneScale, 12, 8), new T.MeshBasicMaterial({ visible: false }));
      hit.userData = group.userData;
      group.add(hit);
      selectable.push(hit);
      const ring = new T.Mesh(new T.TorusGeometry((kind === 'metasurface' ? 0.25 : 0.19)*sceneScale, 0.013*sceneScale, 6, 32), material(color));
      ring.rotation.x = -Math.PI / 2;
      ring.position.copy(vector(T, [point[0], point[1], 0.055]));
      groups.devices.add(ring);
      const stem = line(groups.devices, [[point[0], point[1], 0.06], point], color, 0.45);
      const caption = kind === 'router' ? (outdoor?'Low-band · TX':'Router · TX') : kind === 'ue' ? (outdoor?'Street · UE':'Bathroom · UE') : 'Metasurface';
      const labelHeight = kind === 'metasurface' ? Math.max(risShape(record).heightM / 2 + 0.2, 0.3) : 0.43;
      const deviceLabel = label(caption, [point[0], point[1], point[2] + labelHeight], kind);
      deviceRecords.set(kind, { group, record, label: deviceLabel, hit, ring, stem });
    }
    const devices = definition.devices || {};
    buildDevice('router', devices.router || devices.tx || definition.router || definition.transmitter);
    buildDevice('ue', devices.ue || devices.receiver || definition.ue || definition.receiver);
    buildDevice('metasurface', devices.metasurface || devices.ris || definition.metasurface || definition.ris);
    const mountLine=outdoor && validPoint(definition.ris.mountAnchorM)?line(groups.devices,[definition.ris.mountAnchorM,definition.ris.positionM],PALETTE.metal,.9):null;

    function setPhaseProfile(design){
      const item=deviceRecords.get('metasurface');
      const cells=item?.group.getObjectByName('ris-physical-cells');
      if(!cells)return;
      const {rows,columns}=risShape(item.record),values=design?.phaseWrappedRad;
      if(!Array.isArray(values)||values.length!==rows||values.some(row=>!Array.isArray(row)||row.length!==columns||!row.every(Number.isFinite)))throw new Error('Phase colours must match the current RIS cell grid.');
      cells.material.color.set(0xffffff);
      for(let row=0;row<rows;row++)for(let col=0;col<columns;col++)cells.setColorAt((rows-1-row)*columns+col,new T.Color().setHSL(values[row][col]/(2*Math.PI),.75,.48).convertSRGBToLinear());
      cells.instanceColor.needsUpdate=true;
    }

    function dimension(a, b, caption) {
      line(groups.dimensions, [a, b], 0x94a099, 0.8);
      const dx = b[0] - a[0], dy = b[1] - a[1];
      const length = Math.hypot(dx, dy);
      const tick = [-dy / length * 0.12, dx / length * 0.12];
      [a, b].forEach(p => line(groups.dimensions, [[p[0] - tick[0], p[1] - tick[1], p[2]], [p[0] + tick[0], p[1] + tick[1], p[2]]], 0x94a099, 0.8));
      label(caption, [(a[0] + b[0]) / 2, (a[1] + b[1]) / 2, a[2]], 'dimension');
    }
    dimension([0, depth + 0.6, 0], [width, depth + 0.6, 0], `${width.toFixed(1)} m`);
    dimension([-0.65, 0, 0], [-0.65, depth, 0], `${depth.toFixed(1)} m`);

    function setWallMode(mode) {
      if (!['cutaway', 'full', 'hidden'].includes(mode)) throw new Error(`Unknown wall view: ${mode}`);
      state.wallMode = mode;
      groups.fullWalls.visible = mode === 'full';
      groups.cutWalls.visible = mode === 'cutaway';
      groups.openings.visible = mode !== 'hidden';
      if(outdoor)groups.furniture.visible=mode!=='hidden';
    }
    function fit() {
      controls.target.copy(center);
      const direction = state.view === 'plan' ? new T.Vector3(0, 1, 0.00001) : new T.Vector3(0.52, 1.52, 1.05).normalize();
      const corners = [];
      [-0.85, width + 0.4].forEach(x => [-0.4, depth + 0.85].forEach(y => [0, outdoor?height:state.wallMode === 'full' ? height : 1.9].forEach(z => corners.push(vector(T, [x, y, z])))));
      const test = new T.Vector3();
      let low = 1, high = 90*sceneScale;
      // Fit the projected model, including its real height, at either aspect ratio.
      for (let iteration = 0; iteration < 22; iteration++) {
        const distance = (low + high) / 2;
        camera.position.copy(center).addScaledVector(direction, distance);
        camera.lookAt(center);
        camera.updateMatrixWorld(true);
        const fits = corners.every(corner => {
          test.copy(corner).project(camera);
          return test.z > -1 && test.z < 1 && Math.abs(test.x) < 0.9 && Math.abs(test.y) < 0.84;
        });
        if (fits) high = distance;
        else low = distance;
      }
      camera.position.copy(center).addScaledVector(direction, high);
      camera.lookAt(center);
      controls.update();
    }
    function setView(view) {
      if (!['perspective', 'plan'].includes(view)) throw new Error(`Unknown camera view: ${view}`);
      state.view = view;
      controls.enableRotate = view !== 'plan';
      controls.mouseButtons.LEFT = view === 'plan' ? T.MOUSE.PAN : T.MOUSE.ROTATE;
      controls.touches.ONE = view === 'plan' ? T.TOUCH.PAN : T.TOUCH.ROTATE;
      fit();
    }

    function pathTube(group, points, color, dashed) {
      const segments = [];
      for (let i = 1; i < points.length; i++) {
        const a = vector(T, points[i - 1]), b = vector(T, points[i]);
        const length = a.distanceTo(b);
        if (length < 0.0001) continue;
        const direction = b.clone().sub(a).normalize();
        if (dashed) {
          for (let offset = 0; offset < length; offset += 0.24*sceneScale) {
            const pieceLength = Math.min(0.145*sceneScale, length - offset);
            segments.push({ center: a.clone().addScaledVector(direction, offset + pieceLength / 2), direction, length: pieceLength });
          }
        } else segments.push({ center: a.clone().add(b).multiplyScalar(0.5), direction, length });
      }
      if (segments.length) {
        const mesh = new T.InstancedMesh(new T.CylinderGeometry(0.024*sceneScale, 0.024*sceneScale, 1, 7), material(color, { roughness: 0.5 }), segments.length);
        const dummy = new T.Object3D();
        segments.forEach((segment, i) => {
          dummy.position.copy(segment.center);
          dummy.quaternion.setFromUnitVectors(new T.Vector3(0, 1, 0), segment.direction);
          dummy.scale.set(1, segment.length, 1);
          dummy.updateMatrix();
          mesh.setMatrixAt(i, dummy.matrix);
        });
        group.add(mesh);
      }
      for (let i = 1; i < points.length - 1; i++) {
        sphere(group, points[i], 0.066*sceneScale, color);
      }
      const end = vector(T, points[points.length - 1]);
      const direction = end.clone().sub(vector(T, points[points.length - 2])).normalize();
      if (direction.lengthSq() > 0) {
        const arrow = new T.Mesh(new T.ConeGeometry(0.082, 0.21, 10), material(color));
        arrow.position.copy(end).addScaledVector(direction, -0.17);
        arrow.quaternion.setFromUnitVectors(new T.Vector3(0, 1, 0), direction);
        group.add(arrow);
      }
    }
    function setPaths(result) {
      const source = result || {};
      // Reject the complete update before constructing any mixed old/new layer.
      try {
        for (const name of ['baseline', 'metasurface']) {
          const paths = source[name] || [];
          if (!Array.isArray(paths) || paths.length > 2048) throw new Error('Path data exceeds the viewer contract.');
          paths.forEach(path => {
            const points = path.pointsM;
            if (!Array.isArray(points) || points.length < 2 || points.length > 512 || !points.every(validPoint)) throw new Error('Path coordinates must be finite meter-space triples.');
          });
        }
      } catch (error) {
        ['baseline', 'metasurface'].forEach(name => { destroyGroup(groups[name]); pathCounts[name] = 0; });
        state.nativePaths = false;
        throw error;
      }
      for (const name of ['baseline', 'metasurface']) {
        destroyGroup(groups[name]);
        pathCounts[name] = 0;
        const paths = source[name] || [];
        paths.forEach(path => {
          const points = path.pointsM;
          pathTube(groups[name], points, PALETTE[name], source.native !== true);
          pathCounts[name]++;
        });
        groups[name].userData = { paths: paths.map(path => ({ pointsM: path.pointsM.map(point => point.slice()) })), native: source.native === true };
      }
      state.nativePaths = source.native === true;
    }
    function setCoverage(result) {
      destroyGroup(groups.coverage);
      state.coverageSampleCount = 0;
      if (!result) return;
      const positions = result.positionsM;
      const powers = result.powersDbm;
      if (!Array.isArray(positions) || !Array.isArray(powers) || positions.length !== powers.length || positions.length > 100000 || !positions.every(validPoint) || !powers.every(power => power === null || Number.isFinite(power))) throw new Error('Coverage requires matching finite native positions and finite powers or explicit no-path nulls.');
      const geometry = new T.BufferGeometry();
      const vertexPositions = new Float32Array(positions.length * 3);
      const colors = new Float32Array(positions.length * 3);
      const low = Number.isFinite(result.minDbm) ? result.minDbm : -100;
      const high = Number.isFinite(result.maxDbm) ? result.maxDbm : -35;
      if (high <= low) throw new Error('Coverage color scale must have an increasing dBm range.');
      positions.forEach((point, i) => {
        vector(T, point).toArray(vertexPositions, i * 3);
        if (powers[i] === null) {
          linearColor(0xaab4b0).toArray(colors, i * 3);
          return;
        }
        const fraction = Math.max(0, Math.min(1, (powers[i] - low) / (high - low)));
        new T.Color().setHSL((1 - fraction) * 0.63, 0.8, 0.43).convertSRGBToLinear().toArray(colors, i * 3);
      });
      geometry.setAttribute('position', new T.BufferAttribute(vertexPositions, 3));
      geometry.setAttribute('color', new T.BufferAttribute(colors, 3));
      groups.coverage.add(new T.Points(geometry, new T.PointsMaterial({ size: 0.4*sceneScale, vertexColors: true, transparent: false, opacity: 1, sizeAttenuation: true, toneMapped: false })));
      state.coverageSampleCount = positions.length;
    }
    const houseGeometryKey = value => globalThis.MetaClawYaml.serialize({ roomSizeM: value.roomSizeM || value.dimensionsM, walls: value.walls || value.wallSegments, rooms: value.rooms, volumes: value.volumes || value.furniture });
    const initialHouseGeometryKey = houseGeometryKey(definition);
    function updateDeviceAnchors(item) {
      const point = [item.group.position.x, -item.group.position.z, item.group.position.y];
      item.record.positionM = point;
      item.group.userData.positionM = point.slice();
      item.group.userData.definition = item.record;
      item.ring.position.copy(vector(T, [point[0], point[1], 0.055]));
      const position = item.stem.geometry.getAttribute('position');
      position.setXYZ(0, point[0], 0.06, -point[1]);
      position.setXYZ(1, point[0], point[2], -point[1]);
      position.needsUpdate = true;
      item.stem.geometry.computeBoundingSphere();
      const labelHeight = item.group.userData.kind === 'metasurface' ? Math.max(risShape(item.record).heightM / 2 + 0.2, 0.3) : 0.43;
      item.label.position.copy(vector(T, [point[0], point[1], point[2] + labelHeight]));
      if(mountLine && item.group.userData.kind==='metasurface')mountLine.visible=point.every((value,index)=>Math.abs(value-definition.ris.positionM[index])<1e-6);
    }
    function updateDevice(kind, nextRecord) {
      const item = deviceRecords.get(kind);
      if (!item || !nextRecord || !validPoint(nextRecord.positionM)) throw new Error(`A finite ${kind} position is required.`);
      const changedShape = kind === 'metasurface' && globalThis.MetaClawYaml.serialize(risShape(item.record)) !== globalThis.MetaClawYaml.serialize(risShape(nextRecord));
      item.record = { ...nextRecord, positionM: nextRecord.positionM.slice() };
      item.group.position.copy(vector(T, item.record.positionM));
      if (kind === 'metasurface') {
        if (changedShape) {
          item.group.children.slice().forEach(child => {
            if (child === item.hit) return;
            destroyGroup(child);
            item.group.remove(child);
          });
          populateRis(item.group, item.record);
        } else {
          const yawDeg = risYaw(item.record);
          const angle = yawDeg * Math.PI / 180;
          const normal = [Math.cos(angle), Math.sin(angle), 0];
          item.group.quaternion.setFromUnitVectors(new T.Vector3(0, 0, 1), vector(T, normal));
          item.group.userData.yawDeg = yawDeg;
          item.group.userData.normalM = normal;
        }
      }
      updateDeviceAnchors(item);
    }
    function clearEvidence() {
      setPaths(null);
      setCoverage(null);
    }
    function setDefinition(effectiveDefinition) {
      if (!effectiveDefinition || houseGeometryKey(effectiveDefinition) !== initialHouseGeometryKey) throw new Error('Changing house geometry requires a new viewer; this update accepts device placement and array configuration.');
      if (!Number.isFinite(effectiveDefinition.frequencyHz) || effectiveDefinition.frequencyHz <= 0) throw new Error('The house frequency must be a finite positive value.');
      const source = effectiveDefinition.devices || {};
      const ris = source.metasurface || source.ris || effectiveDefinition.metasurface || effectiveDefinition.ris;
      const router = source.router || source.tx || effectiveDefinition.router || effectiveDefinition.transmitter;
      const ue = source.ue || source.receiver || effectiveDefinition.ue || effectiveDefinition.receiver;
      if (![ris, router, ue].every(item => item && validPoint(item.positionM))) throw new Error('The effective house needs all three device positions.');
      risShape(ris);
      risYaw(ris);
      clearEvidence();
      updateDevice('metasurface', ris);
      updateDevice('router', router);
      updateDevice('ue', ue);
      state.frequencyHz = effectiveDefinition.frequencyHz;
    }
    function setRisPlacement(placement) {
      const item = deviceRecords.get('metasurface');
      if (!item || !placement || !validPoint(placement.positionM) || !Number.isFinite(placement.yawDeg)) throw new Error('RIS placement requires finite x, y, z and facing angle.');
      const angle = placement.yawDeg * Math.PI / 180;
      const next = { ...item.record, positionM: placement.positionM.slice(), yawDeg: placement.yawDeg, normal: [Math.cos(angle), Math.sin(angle), 0], orientationRad: [angle, 0, 0] };
      clearEvidence();
      updateDevice('metasurface', next);
    }
    function currentRisPlacement() {
      const item = deviceRecords.get('metasurface');
      return { positionM: item.record.positionM.slice(), yawDeg: risYaw(item.record) };
    }
    function setEditing(enabled) {
      if (!T.TransformControls && enabled) throw new Error('The bundled placement controls could not be loaded.');
      const item = deviceRecords.get('metasurface');
      if (!item) throw new Error('The scene has no metasurface to move.');
      if (!transform && enabled) {
        transform = new T.TransformControls(camera, canvas);
        transform.name = 'ris-placement-gizmo';
        transform.setMode('translate');
        transform.setSpace('world');
        transform.setSize(0.75);
        transform.addEventListener('dragging-changed', event => {
          state.dragging = Boolean(event.value);
          controls.enabled = !state.dragging;
          if (state.dragging) risDragChanged = false;
        });
        transform.addEventListener('objectChange', () => {
          if (!state.dragging) return;
          updateDeviceAnchors(item);
          clearEvidence();
          risDragChanged = true;
          if (typeof onRisPreview === 'function') onRisPreview(currentRisPlacement());
        });
        transform.addEventListener('mouseUp', () => {
          if (risDragChanged && typeof onRisChange === 'function') onRisChange(currentRisPlacement());
          risDragChanged = false;
        });
        scene.add(transform);
      }
      state.editing = Boolean(enabled);
      if (transform) {
        transform.enabled = state.editing;
        if (state.editing) transform.attach(item.group);
        else transform.detach();
      }
      if (!state.editing) {
        controls.enabled = true;
        state.dragging = false;
      }
      return state.editing;
    }
    function setVisible(layer, visible) {
      if (layer === 'labels') state.labelsVisible = Boolean(visible);
      else if (groups[layer]) groups[layer].visible = Boolean(visible);
      else throw new Error(`Unknown scene layer: ${layer}`);
    }
    function focus(kind) {
      const key = ({ tx: 'router', receiver: 'ue', ris: 'metasurface' })[kind] || kind;
      const record = deviceRecords.get(key);
      if (!record) { fit(); return; }
      const target = vector(T, record.record.positionM);
      controls.target.copy(target);
      let direction = state.view === 'plan' ? new T.Vector3(0, 1, 0.0001) : new T.Vector3(0.52, 1.52, 1.05).normalize();
      if (key === 'metasurface' && state.view !== 'plan') {
        direction = vector(T, record.record.normalM || record.record.normal || [0, 1, 0]).add(new T.Vector3(0, 0.72, 0)).normalize();
      }
      camera.position.copy(target).addScaledVector(direction, outdoor?(key==='metasurface'?10:35):6);
      controls.update();
      if (typeof onSelect === 'function') onSelect({ ...record.group.userData });
    }

    let widthPx = 1, heightPx = 1, frame = 0;
    function resize() {
      const rect = container.getBoundingClientRect();
      const nextWidth = Math.max(1, Math.round(rect.width));
      const nextHeight = Math.max(1, Math.round(rect.height));
      if (nextWidth === widthPx && nextHeight === heightPx) return;
      widthPx = nextWidth;
      heightPx = nextHeight;
      renderer.setSize(widthPx, heightPx, false);
      const oldAspect = camera.aspect;
      camera.aspect = widthPx / heightPx;
      camera.updateProjectionMatrix();
      if (Math.abs(oldAspect - camera.aspect) / oldAspect > 0.2) fit();
    }
    const resizeObserver = typeof ResizeObserver !== 'undefined' ? new ResizeObserver(resize) : null;
    if (resizeObserver) resizeObserver.observe(container);
    global.addEventListener('resize', resize);
    let pointerStart = null;
    const raycaster = new T.Raycaster();
    function pointerDown(event) { pointerStart = { x: event.clientX, y: event.clientY }; }
    function pointerUp(event) {
      if (state.dragging || (transform && transform.axis)) { pointerStart = null; return; }
      if (!pointerStart || Math.hypot(event.clientX - pointerStart.x, event.clientY - pointerStart.y) > 5) return;
      pointerStart = null;
      const rect = canvas.getBoundingClientRect();
      raycaster.setFromCamera(new T.Vector2((event.clientX - rect.left) / rect.width * 2 - 1, -(event.clientY - rect.top) / rect.height * 2 + 1), camera);
      const hit = raycaster.intersectObjects(selectable, false)[0];
      if (hit && typeof onSelect === 'function') onSelect({ ...hit.object.userData });
    }
    canvas.addEventListener('pointerdown', pointerDown);
    canvas.addEventListener('pointerup', pointerUp);
    function contextLost(event) {
      event.preventDefault();
      container.dispatchEvent(new CustomEvent('house-viewer-error', { detail: 'The 3D graphics context was lost. Reload the page to restore the model.' }));
    }
    canvas.addEventListener('webglcontextlost', contextLost);
    const projected = new T.Vector3();
    function draw() {
      if (state.disposed) return;
      frame = global.requestAnimationFrame(draw);
      controls.update();
      renderer.render(scene, camera);
      const small = widthPx < 580;
      labels.forEach(record => {
        projected.copy(record.position).project(camera);
        const hidden = (!state.labelsVisible && record.kind === 'room') || !record.visible || projected.z < -1 || projected.z > 1 || (record.kind === 'dimension' && !groups.dimensions.visible);
        record.element.style.display = hidden ? 'none' : '';
        if (hidden) return;
        record.element.style.fontSize = record.kind === 'room' && small ? '9px' : '11px';
        if (['router', 'ue', 'metasurface'].includes(record.kind)) {
          const text = small ? ({ router: 'TX', ue: 'UE', metasurface: 'RIS' })[record.kind] : record.fullText;
          if (record.element.textContent !== text) record.element.textContent = text;
          record.element.style.padding = small ? '3px 6px' : '5px 8px';
        }
        const x = (projected.x + 1) * widthPx / 2;
        const y = (1 - projected.y) * heightPx / 2 - (state.view === 'perspective' && record.kind === 'ue' ? 26 : 0);
        record.element.style.transform = `translate(${x.toFixed(1)}px,${y.toFixed(1)}px) translate(-50%,-50%)`;
      });
    }
    function stats() {
      let meshCount = 0;
      scene.traverse(object => { if (object.isMesh) meshCount++; });
      return {
        view: state.view, wallMode: state.wallMode, meshCount,
        triangles: renderer.info.render.triangles,
        devicePositionsM: Object.fromEntries([...deviceRecords.entries()].map(([kind, item]) => [kind, item.record.positionM.slice()])),
        pathCounts: { ...pathCounts }, nativePaths: state.nativePaths,
        coverageSampleCount: state.coverageSampleCount,
        dimensionsM: [width, depth, height], renderer: `Three.js ${T.REVISION}`,
        roomCount: (definition.rooms || []).length,
        openingCount: (definition.walls || []).reduce((total, wall) => total + (wall.openings || []).length, 0),
        editing: state.editing, dragging: state.dragging, orbitEnabled: controls.enabled !== false,
        frequencyHz: state.frequencyHz,
        risPlacement: deviceRecords.has('metasurface') ? currentRisPlacement() : null,
        risPhysicalSizeM: deviceRecords.get('metasurface')?.group.userData.physicalSizeM.slice() || null,
      };
    }
    function dispose() {
      if (state.disposed) return;
      state.disposed = true;
      global.cancelAnimationFrame(frame);
      if (resizeObserver) resizeObserver.disconnect();
      global.removeEventListener('resize', resize);
      canvas.removeEventListener('pointerdown', pointerDown);
      canvas.removeEventListener('pointerup', pointerUp);
      canvas.removeEventListener('webglcontextlost', contextLost);
      canvas.style.touchAction = originalTouchAction;
      controls.dispose();
      if (transform) {
        transform.detach();
        transform.dispose();
        scene.remove(transform);
      }
      Object.values(groups).forEach(destroyGroup);
      materials.forEach(item => item.dispose());
      renderer.dispose();
      labelLayer.remove();
    }
    setWallMode('cutaway');
    resize();
    setView('perspective');
    draw();
    return { setView, setWallMode, setPaths, setCoverage, setVisible, setDefinition, setRisPlacement, setPhaseProfile, setEditing, focus, fit, dispose, stats, getScene: () => scene };
  }

  global.MetaClawHouseViewer = Object.freeze({ create });
})(window);
