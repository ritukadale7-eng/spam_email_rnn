import os

# Must be set BEFORE keras is imported. JAX is much lighter than TensorFlow,
# which matters on Render's 512 MB free tier.
os.environ.setdefault("KERAS_BACKEND", "jax")

import pickle
import re

import numpy as np
from flask import Flask, jsonify, request, render_template_string

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "rnn.pkl")

# Model facts (from the file): Embedding(5000, 32) -> SimpleRNN(32) -> Dense(1, sigmoid), input length 50
VOCAB_SIZE = 5000
MAX_LEN = 50

app = Flask(__name__)

# ---------- Load model once at startup ----------
with open(MODEL_PATH, "rb") as f:
    model = pickle.load(f)

# ---------- Text -> integer sequence (IMDB-style encoding) ----------
# ASSUMPTION: the model was trained on the Keras IMDB dataset (vocab 5000, maxlen 50).
# If you trained with your own tokenizer, see the note in the README/chat and swap encode_text().
_word_index = None


def get_word_index():
    global _word_index
    if _word_index is None:
        from keras.datasets import imdb
        _word_index = imdb.get_word_index()  # downloaded once, then cached
    return _word_index


def encode_text(text: str) -> np.ndarray:
    wi = get_word_index()
    words = re.findall(r"[a-z0-9']+", text.lower())
    seq = [1]  # start token
    for w in words:
        idx = wi.get(w)
        idx = idx + 3 if idx is not None else 2  # +3 offset; 2 = OOV
        seq.append(idx if idx < VOCAB_SIZE else 2)
    # pad_sequences(maxlen=50): padding='pre', truncating='pre'
    seq = seq[-MAX_LEN:]
    seq = [0] * (MAX_LEN - len(seq)) + seq
    return np.array([seq], dtype="int32")


def predict_from_array(x: np.ndarray) -> dict:
    prob = float(model.predict(x, verbose=0)[0][0])
    return {
        "probability": round(prob, 4),
        "label": "positive" if prob >= 0.5 else "negative",
    }


# ---------- Routes ----------
PAGE = """
<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>RNN Text Classifier</title>
<meta name="viewport" content="width=device-width, initial-scale=1">
<style>
  :root{--bg:#fafafa;--fg:#1a1a1a;--card:#fff;--border:#ddd;--pos:#1a9e5c;--neg:#d6453d;--muted:#777}
  @media (prefers-color-scheme: dark){
    :root{--bg:#161616;--fg:#eee;--card:#222;--border:#3a3a3a;--muted:#999}
  }
  *{box-sizing:border-box}
  body{font-family:system-ui,sans-serif;background:var(--bg);color:var(--fg);max-width:680px;margin:32px auto;padding:0 16px}
  .card{background:var(--card);border:1px solid var(--border);border-radius:12px;padding:16px;margin-bottom:16px}
  textarea{width:100%;height:110px;padding:10px;font-size:16px;border-radius:8px;border:1px solid var(--border);background:var(--bg);color:var(--fg);resize:vertical}
  .row{display:flex;gap:8px;flex-wrap:wrap;margin-top:10px;align-items:center}
  button{padding:8px 14px;font-size:14px;border-radius:8px;border:1px solid var(--border);background:var(--card);color:var(--fg);cursor:pointer}
  button:hover{border-color:var(--fg)}
  .meter{height:22px;border-radius:11px;background:var(--border);overflow:hidden;margin:12px 0 6px}
  .fill{height:100%;width:50%;background:var(--muted);transition:width .35s,background .35s}
  #verdict{font-size:22px;font-weight:600}
  .muted{color:var(--muted);font-size:13px}
  table{width:100%;border-collapse:collapse;font-size:14px}
  td{padding:6px 4px;border-top:1px solid var(--border)}
  .tag{font-weight:600}
</style>
</head>
<body>
<h2>RNN Text Classifier</h2>

<div class="card">
  <textarea id="t" placeholder="Type something, predictions update as you type..."></textarea>
  <div class="row">
    <span class="muted">Try:</span>
    <button class="ex">This movie was absolutely wonderful</button>
    <button class="ex">Terrible, boring and a waste of time</button>
    <button class="ex">It was okay, not great but not bad</button>
    <button id="clear">Clear</button>
  </div>
</div>

<div class="card">
  <div id="verdict">Waiting for input...</div>
  <div class="meter"><div class="fill" id="fill"></div></div>
  <div class="muted"><span id="pct">-</span> · 0% = negative, 100% = positive</div>
</div>

<div class="card">
  <b>History</b>
  <table id="hist"><tbody></tbody></table>
  <div class="muted" id="empty">Nothing yet.</div>
</div>

<script>
const t = document.getElementById('t'), fill = document.getElementById('fill');
const verdict = document.getElementById('verdict'), pct = document.getElementById('pct');
const hist = document.querySelector('#hist tbody'), empty = document.getElementById('empty');
let timer = null, lastText = '', seq = 0;

function show(d){
  const p = d.probability, positive = d.label === 'positive';
  fill.style.width = (p*100).toFixed(1) + '%';
  fill.style.background = positive ? 'var(--pos)' : 'var(--neg)';
  verdict.textContent = positive ? 'Positive' : 'Negative';
  verdict.style.color = positive ? 'var(--pos)' : 'var(--neg)';
  pct.textContent = (p*100).toFixed(1) + '% positive';
}

async function predict(){
  const text = t.value.trim();
  if(!text){ verdict.textContent='Waiting for input...'; verdict.style.color=''; fill.style.width='50%'; fill.style.background='var(--muted)'; pct.textContent='-'; return; }
  if(text === lastText) return;
  lastText = text;
  const mine = ++seq;
  verdict.textContent = 'Thinking...';
  try{
    const r = await fetch('/predict',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({text})});
    const d = await r.json();
    if(mine !== seq) return;               // a newer request superseded this one
    if(d.error){ verdict.textContent = 'Error: ' + d.error; return; }
    show(d);
    addHistory(text, d);
  }catch(e){ verdict.textContent = 'Error: ' + e; }
}

function addHistory(text, d){
  empty.style.display = 'none';
  const tr = document.createElement('tr');
  const cls = d.label === 'positive' ? 'var(--pos)' : 'var(--neg)';
  const c1 = document.createElement('td'); c1.textContent = text.length > 60 ? text.slice(0,60)+'...' : text;
  const c2 = document.createElement('td'); c2.className='tag'; c2.style.color = cls; c2.textContent = d.label + ' ' + (d.probability*100).toFixed(0) + '%';
  tr.append(c1, c2);
  hist.prepend(tr);
  while(hist.children.length > 8) hist.removeChild(hist.lastChild);
}

t.addEventListener('input', () => { clearTimeout(timer); timer = setTimeout(predict, 500); });
document.querySelectorAll('.ex').forEach(b => b.addEventListener('click', () => { t.value = b.textContent; clearTimeout(timer); predict(); }));
document.getElementById('clear').addEventListener('click', () => { t.value=''; lastText=''; predict(); });
</script>
</body>
</html>
"""


@app.get("/")
def home():
    return render_template_string(PAGE)


@app.get("/health")
def health():
    return jsonify(status="ok")


@app.post("/predict")
def predict():
    data = request.get_json(silent=True) or {}
    try:
        if "sequence" in data:  # already-tokenized input: list of 50 ints
            x = np.array([data["sequence"]], dtype="int32")
            if x.shape != (1, MAX_LEN):
                return jsonify(error=f"'sequence' must have exactly {MAX_LEN} integers"), 400
        elif data.get("text", "").strip():
            x = encode_text(data["text"])
        else:
            return jsonify(error="Send JSON with 'text' (string) or 'sequence' (50 ints)"), 400
        return jsonify(predict_from_array(x))
    except Exception as e:
        return jsonify(error=str(e)), 500


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=int(os.environ.get("PORT", 5000)))
