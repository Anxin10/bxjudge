// Synthetic /judge/ data in the shape bxjudge.judge_view.build_view writes
// (index.json + data/<key>.json). Geometry aligns with stadium_reference_svg (1280x720).

const FPS = 120;
const W = 1280;
const H = 720;
// No video is attached, so the page draws at currentTime 0. A negative media offset puts
// that at t = 1.0 s (frame 120), where the fixture has boxes, trails and the zone reference.
const MEDIA_OFFSET = -1.0;
const SAMPLE_FRAME = 120;
const BOWL_CX = 640;
const BOWL_CY = 323;

const STAGES = [
  ['detect', '偵測'], ['track', '兩顆追蹤'], ['geometry', '場地幾何'],
  ['identity', '身分'], ['finish', '終結判定'], ['other', '其他'],
];
// Mirrors judge_view.stage_of for the codes used here.
function stageOf(reason) {
  const code = String(reason).split('@', 1)[0];
  const exact = { launch_release_unobserved: 'detect', id_swap_risk: 'identity', position_unknown: 'track' };
  if (exact[code]) return exact[code];
  const prefix = [['after_finish:', 'finish'], ['two_bey_', 'track'], ['track_', 'track'],
    ['calibration_', 'geometry'], ['identity_', 'identity'], ['finish_', 'finish']];
  for (const [p, s] of prefix) if (code.startsWith(p)) return s;
  return code.includes('_stop_') ? 'finish' : 'other';
}
function stages(reasons) {
  const flagged = {};
  for (const r of reasons) (flagged[stageOf(r)] ||= []).push(r);
  return STAGES.filter(([id]) => id !== 'other' || flagged.other)
    .map(([id, label]) => ({ id, label, status: flagged[id] ? 'flag' : 'ok', reasons: flagged[id] || [] }));
}

function circlePoly(cx, cy, r, n = 36) {
  return Array.from({ length: n }, (_, i) => {
    const a = (i / n) * 2 * Math.PI;
    return [Math.round(cx + r * Math.cos(a)), Math.round(cy + r * Math.sin(a))];
  });
}

// Aligned 1:1 with stadium_reference_svg (① Battle Area, ② Over Left/Right, ③ Xtreme).
const ZONES = {
  stadium: [[376, 58], [904, 58], [942, 96], [942, 624], [904, 662], [376, 662], [338, 624], [338, 96]],
  battle_area: circlePoly(BOWL_CX, BOWL_CY, 214, 36),
  over_left: [[370, 446], [456, 512], [422, 630], [396, 630], [370, 602]],
  over_right: [[910, 446], [824, 512], [858, 630], [884, 630], [910, 602]],
  xtreme: [[496, 556], [566, 576], [714, 576], [784, 556], [812, 640], [468, 640]],
};

/** Points [t, x, y, score, track_id, zone, frame, segment] orbiting ① Battle Area. */
function orbit(entity, phase, radius, gapFrames = [], knockOutPocket = false) {
  const points = [];
  let segment = 1;
  for (let frame = 0; frame <= SAMPLE_FRAME; frame += 2) {
    if (gapFrames.includes(frame)) { segment += 1; continue; }
    if (knockOutPocket && frame >= 84) {
      const p = (frame - 84) / (SAMPLE_FRAME - 84);
      const sx = BOWL_CX + radius * Math.cos(phase + 84 / 22);
      const sy = BOWL_CY + radius * Math.sin(phase + 84 / 22);
      points.push([+(frame / FPS).toFixed(4), +(sx + (862 - sx) * p).toFixed(1),
        +(sy + (548 - sy) * p).toFixed(1), 0.9, entity, p > 0.7 ? 'over_right' : 'battle_area', frame, segment]);
      continue;
    }
    const a = phase + frame / 22;
    points.push([+(frame / FPS).toFixed(4), +(BOWL_CX + radius * Math.cos(a)).toFixed(1),
      +(BOWL_CY + radius * Math.sin(a)).toFixed(1), 0.9, entity, 'battle_area', frame, segment]);
  }
  return points;
}
function boxAt(points, label, score) {
  const p = points[points.length - 1];
  return [p[1] - 26, p[2] - 26, p[1] + 26, p[2] + 26, score, 'primary', label];
}

function round({ video, number, state, finish = null, winner = null, points = 0, confidence, reasons,
  reviewed = false, geometry = true, calibrationScore = 0.91, tLaunch = 0.42, tEnd = 18.6, identityKnown = true }) {
  const x = orbit(1, 0.3, 138);
  const b = orbit(2, Math.PI + 0.3, 108, [60, 62], finish === 'over');
  const key = `${video.replace(/\.mp4$/, '')}_r${number}`;
  const frameBoxes = [boxAt(x, identityKnown ? 'X' : '#1 · 身分未知', 0.93), boxAt(b, identityKnown ? 'B' : '#2 · 身分未知', 0.81),
    [876, 126, 916, 166, 0.34, 'candidate', 'low_score_hand']];
  const labels = { spin: '耐久', burst: '爆裂', over: '超出', xtreme: '極限' };
  return {
    video, round: number, state, finish, finish_label: finish ? labels[finish] : '未判定', winner, points,
    confidence, threshold: 0.8, above_threshold: confidence >= 0.8, reasons, reviewed,
    t_launch: tLaunch, t_end: tEnd, key, src: null, fps: FPS, media_offset: MEDIA_OFFSET,
    coordinate_size: [W, H], stages: stages(reasons),
    geometry: geometry
      ? { status: 'launch_reference', zones: ZONES, sample_frame: SAMPLE_FRAME, sample_status: 'temporal_verified' }
      : { status: 'unavailable', zones: {} },
    calibration: { id: 'synthetic-calib', kind: 'autocalib', score: calibrationScore },
    tracks: { X: x, B: b },
    boxes: [[1.0, SAMPLE_FRAME, frameBoxes]],
    detector: { kind: 'yolo', weights: 'synthetic.pt' },
    vlm_note: null,
  };
}

export const rounds = {
  synthetic_match_a_r1: round({ video: 'synthetic_match_a.mp4', number: 1, state: 'judged', finish: 'over',
    winner: 'X', points: 2, confidence: 0.93, reasons: [] }),
  synthetic_match_a_r2: round({ video: 'synthetic_match_a.mp4', number: 2, state: 'review', confidence: 0.41,
    reasons: ['launch_release_unobserved@B', 'id_swap_risk@X:2300', 'X_stop_reversed', 'after_finish:track_lost', 'unmapped_example_code'],
    identityKnown: false }),
  synthetic_match_b_r1: round({ video: 'synthetic_match_b.mp4', number: 1, state: 'review', confidence: 0.66,
    reasons: ['calibration_low_score', 'track_evidence_gap@B:880'], geometry: false, calibrationScore: 0.38 }),
  synthetic_match_b_r2: round({ video: 'synthetic_match_b.mp4', number: 2, state: 'judged', finish: 'spin',
    winner: 'B', points: 1, confidence: 0.88, reasons: [], reviewed: true }),
};

export function index(keys = Object.keys(rounds)) {
  const list = keys.map((k) => rounds[k]).map((r) => ({
    video: r.video, round: r.round, state: r.state, finish_label: r.finish_label, winner: r.winner,
    confidence: r.confidence, reviewed: r.reviewed, key: r.key, reason_count: r.reasons.length,
    stages: r.stages.filter((s) => s.status === 'flag').map((s) => s.id),
  })).sort((a, b) => (a.state !== 'review') - (b.state !== 'review') || b.reason_count - a.reason_count || a.key.localeCompare(b.key));
  return {
    run: 'runs/synthetic-storybook', round_count: list.length,
    review_count: list.filter((r) => r.state === 'review').length, threshold: 0.8, top_reasons: [],
    stores: { 'reid-review': 1, 'identity-audit': 2 }, rounds: list,
  };
}
