// Pressure-injury stage classifier — runs the ONNX model in the browser (no upload).
const MODEL_URL = 'model/pi_classifier_v3.onnx';
const LABELS = ['Stage1', 'Stage2', 'Stage3', 'Stage4', 'Unstageable', 'DTI'];
const LABELS_TH = {
  Stage1: 'ระยะที่ 1 (Stage 1)', Stage2: 'ระยะที่ 2 (Stage 2)', Stage3: 'ระยะที่ 3 (Stage 3)',
  Stage4: 'ระยะที่ 4 (Stage 4)', Unstageable: 'ประเมินระยะไม่ได้ (Unstageable)', DTI: 'เนื้อเยื่อชั้นลึกบาดเจ็บ (DTI)',
};
const SIZE = 224, MEAN = [0.485, 0.456, 0.406], STD = [0.229, 0.224, 0.225];
const LOW_CONF = 0.5; // below this the result is flagged as uncertain

const $ = (id) => document.getElementById(id);
const canvas = $('canvas'), ctx = canvas.getContext('2d');
let session = null, img = null, box = null, drag = null;

ort.env.wasm.wasmPaths = 'https://cdn.jsdelivr.net/npm/onnxruntime-web@1.20.1/dist/';
// the model is stored as two parts (hosting upload limit) and joined in the browser
Promise.all(['model_part0.bin', 'model_part1.bin'].map((u) => fetch(u).then((r) => { if (!r.ok) throw new Error(u + ' ' + r.status); return r.arrayBuffer(); })))
  .then(([a, b]) => { const m = new Uint8Array(a.byteLength + b.byteLength); m.set(new Uint8Array(a), 0); m.set(new Uint8Array(b), a.byteLength);
    return ort.InferenceSession.create(m, { executionProviders: ['wasm'] }); })
  .then((s) => { session = s; setStatus('พร้อมใช้งาน'); updateRun(); })
  .catch((e) => setStatus(location.protocol === 'file:'
    ? 'โหลดโมเดลไม่ได้เพราะเปิดไฟล์ตรง ๆ — ปิดหน้านี้ แล้วดับเบิลคลิกไฟล์ "เปิดเว็บ.bat" ในโฟลเดอร์ webapp แทน'
    : 'โหลดโมเดลไม่สำเร็จ (ตรวจอินเทอร์เน็ต แล้วรีเฟรช): ' + e.message));

function setStatus(t) { $('status').textContent = t; }
function updateRun() { $('run').disabled = !(session && img); }

for (const id of ['cam', 'pick']) $(id).addEventListener('change', (e) => {
  const f = e.target.files && e.target.files[0]; if (!f) return;
  const url = URL.createObjectURL(f); const im = new Image();
  im.onload = () => { img = im; box = null; $('cropCard').hidden = false; $('resultCard').hidden = true; draw(); updateRun(); URL.revokeObjectURL(url); };
  im.src = url; e.target.value = '';
});

function draw() {
  const maxW = 1200, s = Math.min(1, maxW / img.naturalWidth);
  canvas.width = Math.round(img.naturalWidth * s); canvas.height = Math.round(img.naturalHeight * s);
  ctx.drawImage(img, 0, 0, canvas.width, canvas.height);
  if (box) {
    ctx.fillStyle = 'rgba(0,0,0,0.45)';
    ctx.fillRect(0, 0, canvas.width, box.y); ctx.fillRect(0, box.y + box.h, canvas.width, canvas.height - box.y - box.h);
    ctx.fillRect(0, box.y, box.x, box.h); ctx.fillRect(box.x + box.w, box.y, canvas.width - box.x - box.w, box.h);
    ctx.strokeStyle = '#ffd400'; ctx.lineWidth = Math.max(2, canvas.width / 300); ctx.strokeRect(box.x, box.y, box.w, box.h);
  }
}

function toCanvasXY(ev) {
  const r = canvas.getBoundingClientRect();
  return { x: (ev.clientX - r.left) * canvas.width / r.width, y: (ev.clientY - r.top) * canvas.height / r.height };
}
canvas.addEventListener('pointerdown', (ev) => { if (!img) return; canvas.setPointerCapture(ev.pointerId); drag = toCanvasXY(ev); box = null; });
canvas.addEventListener('pointermove', (ev) => {
  if (!drag) return; const p = toCanvasXY(ev);
  box = { x: Math.min(drag.x, p.x), y: Math.min(drag.y, p.y), w: Math.abs(p.x - drag.x), h: Math.abs(p.y - drag.y) }; draw();
});
canvas.addEventListener('pointerup', () => { drag = null; if (box && (box.w < 10 || box.h < 10)) { box = null; draw(); } });
$('clearBox').addEventListener('click', () => { box = null; if (img) draw(); });

// crop (in original-image pixels) -> 224x224 tensor, ImageNet normalisation, NCHW
function preprocess(image, b) {
  const sx = image.naturalWidth / canvas.width, sy = image.naturalHeight / canvas.height;
  const src = b ? [b.x * sx, b.y * sy, b.w * sx, b.h * sy] : [0, 0, image.naturalWidth, image.naturalHeight];
  const c = document.createElement('canvas'); c.width = SIZE; c.height = SIZE;
  const g = c.getContext('2d'); g.imageSmoothingEnabled = true; g.imageSmoothingQuality = 'high';
  g.drawImage(image, src[0], src[1], src[2], src[3], 0, 0, SIZE, SIZE);
  const d = g.getImageData(0, 0, SIZE, SIZE).data, n = SIZE * SIZE, t = new Float32Array(3 * n);
  for (let i = 0; i < n; i++) for (let k = 0; k < 3; k++) t[k * n + i] = (d[i * 4 + k] / 255 - MEAN[k]) / STD[k];
  return new ort.Tensor('float32', t, [1, 3, SIZE, SIZE]);
}

function softmax(a) { const m = Math.max(...a), e = a.map((v) => Math.exp(v - m)), s = e.reduce((x, y) => x + y, 0); return e.map((v) => v / s); }

async function classify(image, b) {
  const out = await session.run({ image: preprocess(image, b) });
  return softmax(Array.from(out.logits.data));
}
window.classify = classify; // used by the automated check

$('run').addEventListener('click', async () => {
  $('run').disabled = true; setStatus('กำลังวิเคราะห์…');
  try {
    const t0 = performance.now(); const p = await classify(img, box); const ms = Math.round(performance.now() - t0);
    showResult(p); setStatus(`วิเคราะห์เสร็จใน ${ms} ms`);
  } catch (e) { setStatus('ผิดพลาด: ' + e.message); }
  updateRun();
});

function showResult(p) {
  const order = p.map((v, i) => [v, i]).sort((a, b) => b[0] - a[0]); const [topP, topI] = order[0];
  $('topLabel').textContent = LABELS_TH[LABELS[topI]];
  $('topConf').textContent = `ความมั่นใจของโมเดล ${(topP * 100).toFixed(0)}%`;
  $('bars').innerHTML = LABELS.map((l, i) =>
    `<div class="bar${i === topI ? ' top' : ''}"><span>${l}</span><div class="track"><div class="fill" style="width:${(p[i] * 100).toFixed(1)}%"></div></div><span>${(p[i] * 100).toFixed(0)}%</span></div>`).join('');
  const w = [];
  if (topP < LOW_CONF) w.push('โมเดลไม่มั่นใจ (ต่ำกว่า 50%) — ควรถ่ายใหม่หรือให้ผู้เชี่ยวชาญประเมิน');
  if (LABELS[topI] === 'DTI' || LABELS[topI] === 'Unstageable') w.push('ผลนี้มาจากคลาสที่มีภาพฝึกน้อย ความแม่นยำกับภาพจากที่อื่นยังไม่ได้พิสูจน์ — ต้องยืนยันโดยผู้เชี่ยวชาญ');
  if (!box) w.push('ไม่ได้ลากกรอบรอบแผล ผลอาจคลาดเคลื่อนเพราะโมเดลฝึกจากภาพที่ครอปเฉพาะแผล');
  $('warn').hidden = !w.length; $('warn').innerHTML = w.map((x) => '• ' + x).join('<br>');
  $('resultCard').hidden = false; $('resultCard').scrollIntoView({ behavior: 'smooth' });
}
