// Fig. 1a — PRO-cap model atlas workflow (replicates panel a of the v2 artboard).
// Units: pt at final size. Panel letter is added by the Fig. 1 assembler, not here.
export const figure = { width: 94, height: 105.8, name: 'fig1a_schematic', mode: 'replicate', format: 'journal' };

const INK = '#231f20';
const GREY = '#8c8c8c';         // flow arrows between steps
const CARD = '#f2f2f2', CARD_EDGE = '#a6a6a6';
const SENSE = '#e04b4b', SENSE_LINE = '#c02020', ANTI = '#4b7be0', ANTI_LINE = '#2050c0';
const SLATE = '#5d6b78';        // network blocks: neutral (red/blue are strand-only)
const BASE = { A: '#008000', C: '#0000ff', G: '#ffa600', T: '#ff0000' }; // tangermeme
const VIRIDIS = ['#440154', '#3b528b', '#21918c', '#5ec962', '#fde725'];
const T7 = 7, T6 = 6;

export default async function draw(F, L) {
  F.style.font.family = 'Helvetica, Arial, sans-serif';
  const D = await (await fetch('/figure/data/fig1a.json')).json();
  const P = F.panel('a', { x: 0, y: 0, w: 94, h: 105.8, labelFormat: () => '' });
  const vir = (t) => L.ramp(VIRIDIS, Math.max(0, Math.min(1, t)));
  const io = (x, y, head, rest, o = {}) => L.text(P, x, y, `**${head}** ${rest}`, { size: T6, color: INK, ...o });
  const arrow = (a, b, o = {}) => L.arrow(P, a, b, { stroke: INK, width: 0.6, head: 2.6, ...o });
  const circled = (x, y, n) => {
    L.circle(P, x, y, 3.3, { fill: '#fff', stroke: INK, width: 0.5 });
    L.text(P, x, y + 0.1, String(n), { size: T6, anchor: 'middle', valign: 'middle', color: INK });
  };

  // ---------------------------------------------------------------- card stack (one per biosample)
  const card = { x: 14, y: 0, w: 246, h: 145 };
  for (const k of [2, 1]) {
    L.rect(P, card.x + 3 * k, card.y + 3.3 * k, card.w, card.h, { r: 8, fill: CARD, stroke: CARD_EDGE, width: 0.5 });
  }
  L.rect(P, card.x, card.y, card.w, card.h, { r: 8, fill: CARD, stroke: CARD_EDGE, width: 0.5 });
  L.text(P, 8, 145.5, '1', { size: T6, anchor: 'middle', color: INK });
  L.text(P, 12.5, 151.5, '2', { size: T6, anchor: 'middle', color: INK });
  L.text(P, 16.5, 156, '…', { size: T6, anchor: 'middle', color: INK });
  L.text(P, 20, 162, 'N=224', { size: T6, color: INK });
  L.text(P, 1, 156, 'Biosample', { size: T6, color: INK, rotate: 45 });

  // ---------------------------------------------------------------- outputs
  io(26, 9.5, 'OUT:', '');
  L.text(P, 47, 9.5, 'predicted profile', { size: T6, color: INK });
  L.text(P, 104, 9.5, 'predicted counts', { size: T6, color: INK });
  const pb = { x: 45, y: 13.5, w: 55, h: 14 };
  L.rect(P, pb.x, pb.y, pb.w, pb.h, { fill: '#fff', stroke: INK, width: 0.5 });
  L.text(P, pb.x - 2, pb.y + pb.h / 2, '1000 bp', { size: T6, anchor: 'end', valign: 'middle', color: INK });
  // Both strands on one scale (data are / max(sense)), clipped at CLIP of the TSS
  // spike so the secondary sense and antisense structure shows, as 1e clips coverage.
  const CLIP = 0.12, base = pb.y + 8.8, up = 7.6, dn = 4.6, n = D.pred_sense.length;
  const X = (i) => pb.x + 1 + (pb.w - 2) * i / (n - 1);
  const sPts = D.pred_sense.map((v, i) => [X(i), base - up * Math.min(1, v / CLIP)]);
  const aPts = D.pred_anti.map((v, i) => [X(i), base + dn * Math.min(1, v / CLIP)]);
  L.polygon(P, [[X(0), base], ...sPts, [X(n - 1), base]], { fill: SENSE, stroke: 'none' });
  L.polyline(P, sPts, { stroke: SENSE_LINE, width: 0.5 });
  L.polygon(P, [[X(0), base], ...aPts, [X(n - 1), base]], { fill: ANTI, stroke: 'none' });
  L.polyline(P, aPts, { stroke: ANTI_LINE, width: 0.5 });
  L.line(P, [pb.x, base], [pb.x + pb.w, base], { stroke: '#f4b6b6', width: 0.4 });
  // Counts: an open L-axis (left + bottom, arrowhead at the end) holding one bar.
  const cb = { x: 103.5, y: 13.5, w: 36, h: 14 };
  L.line(P, [cb.x, cb.y], [cb.x, cb.y + cb.h], { stroke: INK, width: 0.5 });
  L.arrow(P, [cb.x, cb.y + cb.h], [cb.x + cb.w, cb.y + cb.h], { stroke: INK, width: 0.5, head: 2.6 });
  L.rect(P, cb.x + 0.5, cb.y + 4.2, 26, 6, { fill: '#8c8c8c', stroke: 'none' });

  // DeepLIFT: dashed elbow from the outputs down past BPNet to the contribution logo
  L.polyline(P, [[143, 20.5], [181, 20.5], [181, 42]], { stroke: INK, width: 0.6, dash: '2 1.2' });
  arrow([181, 38], [181, 42.5], { dash: '2 1.2' });
  L.text(P, 184.5, 20, 'DeepLIFT\nprofile and counts', { size: T6, color: INK, valign: 'top', lineGap: 1 });

  // ---------------------------------------------------------------- BPNet
  const bx = { x: 55, y: 43.5, w: 157, h: 36.5 };
  L.rect(P, bx.x, bx.y, bx.w, bx.h, { r: 4, fill: '#e8e8e8', stroke: '#c4c4c4', width: 0.5 });
  const slab = (x, y, w, h, d) => {
    L.polygon(P, [[x, y], [x + d, y - d], [x + w + d, y - d], [x + w, y]], { fill: L.shade(SLATE, 0.35), stroke: INK, width: 0.25 });
    L.polygon(P, [[x + w, y], [x + w + d, y - d], [x + w + d, y + h - d], [x + w, y + h]], { fill: L.shade(SLATE, -0.25), stroke: INK, width: 0.25 });
    L.rect(P, x, y, w, h, { fill: SLATE, stroke: INK, width: 0.25 });
  };
  for (let i = 0; i < 3; i++) slab(60 + i * 3.6, 49.5, 2.6, 28, 1.6);
  for (let i = 0; i < 3; i++) slab(84 + i * 3.1, 55, 2.2, 15, 1.2);
  L.line(P, [73.5, 58], [84, 59.5], { stroke: INK, width: 0.3 });
  L.line(P, [73.5, 61], [84, 62], { stroke: INK, width: 0.3 });
  L.line(P, [95.5, 60], [117.5, 64], { stroke: INK, width: 0.3 });
  L.line(P, [95.5, 62.5], [117.5, 64], { stroke: INK, width: 0.3 });
  const layers = [[121, 5], [128.5, 4], [136, 3]], nodes = [];
  for (const [x, k] of layers) nodes.push(Array.from({ length: k }, (_, j) => [x, 63.5 + (j - (k - 1) / 2) * 4.4]));
  for (let l = 0; l + 1 < nodes.length; l++) for (const a of nodes[l]) for (const b of nodes[l + 1]) L.line(P, a, b, { stroke: INK, width: 0.25 });
  for (const lay of nodes) for (const [x, y] of lay) L.circle(P, x, y, 1.6, { fill: '#fff', stroke: INK, width: 0.35 });
  L.text(P, 143.5, 52.5, 'BPNet\nconvolutional neural\nnetwork', { size: T6, color: INK, valign: 'top', lineGap: 1 });

  arrow([97, 43], [83, 30]);                 // BPNet -> profile
  arrow([101, 43], [113, 30]);               // BPNet -> counts

  // ---------------------------------------------------------------- input sequence and one-hot
  const g = { x: 41, y: 109, c: 4.75, r: 5.5 };
  arrow([86, 92.5], [95, 83.5]);             // sequence -> BPNet
  [...D.seq].forEach((b, j) => L.text(P, g.x + g.c * (j + 0.5), 104, b, { size: T6, weight: 'bold', anchor: 'middle', color: BASE[b] }));
  for (let r = 0; r < 4; r++) {
    L.text(P, g.x - 1.6, g.y + g.r * (r + 0.5), 'ACGT'[r], { size: 5, anchor: 'end', valign: 'middle', color: INK });
    for (let j = 0; j < 20; j++) {
      L.rect(P, g.x + g.c * j, g.y + g.r * r, g.c, g.r, { fill: D.onehot[r][j] ? '#a6a6a6' : '#fff', stroke: INK, width: 0.3 });
    }
  }
  L.rect(P, g.x, g.y, g.c * 20, g.r * 4, { fill: 'none', stroke: INK, width: 0.5 });
  io(g.x + g.c * 10, 138.5, 'IN:', 'DNA sequence (2114 bp)', { anchor: 'middle' });

  // ---------------------------------------------------------------- contribution scores
  const h = { x: 141, y: 109, c: 4.75, r: 5.5 };
  arrow([174, 84], [182, 90.5], { dash: '2 1.2' });   // DeepLIFT -> contribution logo
  await L.svgFile(P, '/figure/art/logo_seq20.svg', h.x, 93, 95, { h: 12 });
  L.line(P, [h.x, 93 + 12 * (1 - D.seq20_baseline_frac)], [h.x + 95, 93 + 12 * (1 - D.seq20_baseline_frac)], { stroke: '#9a9a9a', width: 0.3 });
  for (let r = 0; r < 4; r++) for (let j = 0; j < 20; j++) {
    const v = D.onehot[r][j] ? D.contrib[r][j] : 0;
    L.rect(P, h.x + h.c * j, h.y + h.r * r, h.c, h.r, { fill: vir(v), stroke: INK, width: 0.25 });
  }
  L.rect(P, h.x, h.y, h.c * 20, h.r * 4, { fill: 'none', stroke: INK, width: 0.5 });
  io(h.x + h.c * 10, 138.5, 'OUT:', 'Base-level contribution scores', { anchor: 'middle' });

  // ---------------------------------------------------------------- step labels 1 and 2
  arrow([29, 103], [29, 34], { width: 0.75 });
  L.text(P, 24, 58, '**Training**', { size: T7, anchor: 'middle', valign: 'middle', rotate: -90, color: INK });
  circled(24, 87, 1);
  L.polyline(P, [[254, 34], [254, 100]], { stroke: INK, width: 0.6, dash: '2 1.2' });
  arrow([254, 98], [254, 103.5]);
  L.text(P, 249, 62, '**Interpretation**', { size: T7, anchor: 'middle', valign: 'middle', rotate: -90, color: INK });
  circled(249, 96, 2);

  // ---------------------------------------------------------------- step 3: motif discovery + clustering
  for (const [k, yy, xx] of [[0, 164.5, 250], [1, 170, 250], [2, 175.5, 250]]) {
    const xr = card.x + card.w + 3 * k - 4, yb = card.y + card.h + 3.3 * k;
    L.polyline(P, [[xr, yb], [xr, yy], [xx + 3, yy]], { stroke: GREY, width: 0.5 });
    L.arrow(P, [xx + 4, yy], [xx, yy], { stroke: GREY, width: 0.5, head: 2.4 });
  }
  io(38, 170, 'IN:', 'Profile and counts contribution scores');
  const tr = { x: 50, y: 165, w: 198, h: 22 };
  await L.svgFile(P, '/figure/art/logo_track3_profile.svg', tr.x, tr.y, tr.w, { h: tr.h });
  const trBase = tr.y + tr.h * (1 - D.track_baseline_frac.profile);
  L.line(P, [tr.x, trBase], [tr.x + tr.w, trBase], { stroke: '#bdbdbd', width: 0.3 });
  const tx = (c) => tr.x + tr.w * c / D.track_len;
  const stackX = { SP: 92, TATA: 150, Inr: 190 }, stackW = { SP: 24.2, TATA: 22, Inr: 15.4 };
  for (const m of D.motifs) {
    if (!m.cwm) continue;
    const x0 = tx(m.c0), x1 = tx(m.c1), yb = 189.5;
    L.line(P, [x0, yb], [x1, yb], { stroke: INK, width: 1.8 });
    arrow([(x0 + x1) / 2, yb + 1.8], [stackX[m.cwm] + stackW[m.cwm] / 2 + (m.c0 < 50 ? -3 : 3), 196.5]);
  }
  for (const [key, cw] of Object.entries(D.cwms)) {
    const x = stackX[key], w = stackW[key];
    [[0.5, 0.9], [0, 1], [1.5, 0.8], [0.2, 0.95]].forEach(([o, f], i) =>
      L.line(P, [x + o, 199 + i * 1.8], [x + o + w * f, 199 + i * 1.8], { stroke: INK, width: 0.9 }));
    await L.svgFile(P, `/figure/art/logo_cwm_${key}.svg`, x, 207, w, { h: 8 });
    for (let r = 0; r < 4; r++) for (let j = 0; j < cw.len; j++) {
      L.rect(P, x + 2.2 * j, 215.5 + 2.2 * r, 2.2, 2.2, { fill: vir(cw.heat[r][j]), stroke: INK, width: 0.25 });
    }
    L.rect(P, x, 215.5, 2.2 * cw.len, 8.8, { fill: 'none', stroke: INK, width: 0.4 });
  }
  L.text(P, 214, 199, 'TF-MoDISco +\nMotifCompendium', { size: T6, color: INK, valign: 'top', lineGap: 1 });
  L.text(P, 214, 219.5, 'CWMs', { size: T6, color: INK, valign: 'middle' });
  circled(6.5, 201, 3);
  L.text(P, 2, 208, '**Motif discovery**\n**+ clustering**', { size: T7, color: INK, valign: 'top', lineGap: 1.2 });
  io(44, 236, 'OUT:', 'profile/counts motif databases');

  // ---------------------------------------------------------------- Fi-NeMo
  arrow([161, 226], [172, 245]);
  L.text(P, 172, 236, 'Fi-NeMo', { size: T6, color: INK });
  L.polyline(P, [[196, 234], [256, 234], [256, 240]], { stroke: GREY, width: 0.5 });
  L.arrow(P, [256, 238.5], [256, 242.5], { stroke: GREY, width: 0.5, head: 2.4 });

  // ---------------------------------------------------------------- step 4: motif instance calling
  const c4 = { x: 41, y: 243, w: 218, h: 56 };
  L.rect(P, c4.x, c4.y, c4.w, c4.h, { r: 6, fill: CARD, stroke: CARD_EDGE, width: 0.5 });
  io(45, 251, 'OUT:', 'annotated motif instances');
  const rows = [['profile', 'row4_profile', 253.5], ['counts', 'row4_counts', 276]];
  const rx = (c) => 76 + 180 * c / D.track_len;
  for (const [head, file, y0] of rows) {
    L.text(P, 47, y0 + 7.5, head, { size: T6, color: INK, valign: 'middle' });
    await L.svgFile(P, `/figure/art/logo_${file}.svg`, 76, y0, 180, { h: 12 });
    const yb = y0 + 12 * (1 - D.track_baseline_frac[head]);
    L.line(P, [76, yb], [256, yb], { stroke: '#bdbdbd', width: 0.3 });
    for (const m of D.motifs) if (m.called[head]) {
      const x0 = rx(m.c0), x1 = rx(m.c1);
      L.line(P, [x0, y0 + 14], [x1, y0 + 14], { stroke: INK, width: 1.2 });
      L.text(P, (x0 + x1) / 2, y0 + 20, m.name, { size: T6, anchor: 'middle', color: INK });
    }
  }
  circled(6.5, 250, 4);
  L.text(P, 2, 257, '**Motif**\n**instance**\n**calling**', { size: T7, color: INK, valign: 'top', lineGap: 1.2 });
  L.text(P, 38, 297, '224×', { size: T6, anchor: 'end', color: INK });
}
