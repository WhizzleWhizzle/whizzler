import * as THREE from 'three';

// Extrude a rounded profile along Y. The inset profile leaves the playing field open.
function profile(span, radius) {
  const h = span / 2, t = h - radius;
  const shape = new THREE.Shape();
  shape.moveTo(-t, -h);
  shape.lineTo(t, -h);
  shape.quadraticCurveTo(h, -h, h, -t);
  shape.lineTo(h, t);
  shape.quadraticCurveTo(h, h, t, h);
  shape.lineTo(-t, h);
  shape.quadraticCurveTo(-h, h, -h, t);
  shape.lineTo(-h, -t);
  shape.quadraticCurveTo(-h, -h, -t, -h);
  return shape;
}

export function makeFrame(group, style) {
  function layer(span, radius, base, depth, bevel, material, opening) {
    const shape = profile(span, radius);
    if (opening) shape.holes.push(profile(opening, Math.max(.14, radius - (span - opening) / 2)));
    const geo = new THREE.ExtrudeGeometry(shape, {
      depth, curveSegments: 8, bevelSegments: 3, bevelSize: bevel, bevelThickness: bevel,
    });
    geo.rotateX(-Math.PI / 2);
    const part = new THREE.Mesh(geo, material);
    part.position.y = base;
    part.castShadow = part.receiveShadow = true;
    group.add(part);
  }
  const graphite = (color, roughness) => new THREE.MeshStandardMaterial({
    color, roughness, metalness: .32,
  });
  layer(12.85, .6, -.91, .25, .05, graphite(0x090a0c, .7));
  layer(13.52, .68, -.59, .48, .11, graphite(0x24262b, .42));
  layer(13.39, .64, -.02, .16, .055, graphite(0x494b51, .32), 12.55);
  const trim = new THREE.MeshBasicMaterial({color: style.accentHex, toneMapped: false});
  layer(13.11, .5, .19, .024, .012, trim, 13.02);

  // Local bounce light on the table, with a soft falloff around the footprint.
  const spill = new THREE.ShaderMaterial({
    uniforms: { tint: { value: new THREE.Color(style.accentHex) }, power: { value: .08 } },
    transparent: true, depthWrite: false, blending: THREE.AdditiveBlending,
    vertexShader: `
      varying vec2 coord;
      void main() {
        coord = (uv - 0.5) * 20.;
        gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.);
      }`,
    fragmentShader: `
      varying vec2 coord;
      uniform vec3 tint;
      uniform float power;
      void main() {
        float d = max(0., length(max(abs(coord) - 6., 0.)) - .52);
        gl_FragColor = vec4(tint, power * exp(-1.7*d) * (1. - smoothstep(2., 3., d)));
        #include <colorspace_fragment>
      }`,
  });
  const pad = new THREE.Mesh(new THREE.PlaneGeometry(20,20), spill);
  pad.rotation.x = -Math.PI / 2;
  pad.position.y = -.95;
  group.add(pad);
  return {trim, spill};
}

// One indexed conduit follows the recorded cell centres. Equal time per step
// keeps the reveal synchronized with cell order, including tight switchbacks.
export function makeRoute(group, points, y, cellSize, style) {
  const curve = new THREE.CatmullRomCurve3(points.map(p => new THREE.Vector3(p.x, y, p.z)),
    false, 'catmullrom', .35);
  const segments = (points.length - 1) * 4;
  curve.arcLengthDivisions = segments;
  const sides = 6;
  const geometry = new THREE.TubeGeometry(curve, segments, cellSize * .205, sides, false);
  const colors = [];
  const tint = style.tileWaveHot.clone().lerp(new THREE.Color(style.accentHex), .52);
  const normal = geometry.attributes.normal;
  for (let i = 0; i < normal.count; i++) {
    const light = .54 + .54 * Math.max(0, normal.getY(i));
    colors.push(tint.r * light, tint.g * light, tint.b * light);
  }
  geometry.setAttribute('color', new THREE.Float32BufferAttribute(colors, 3));
  group.add(new THREE.Mesh(geometry, new THREE.MeshBasicMaterial({vertexColors:true, toneMapped:false})));
  const tip = new THREE.Mesh(new THREE.SphereGeometry(cellSize * .32, 12, 8),
    new THREE.MeshBasicMaterial({color:style.tileWaveHot, toneMapped:false}));
  group.add(tip);
  return fraction => {
    const end = Math.round(segments * fraction);
    geometry.setDrawRange(0, end * sides * 6);
    tip.visible = end > 0 && end < segments;
    if (tip.visible) curve.getPointAt(end / segments, tip.position);
  };
}
