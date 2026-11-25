"use client";
import { useEffect, useRef, useState, useCallback } from "react";
import Link from "next/link";
import Gauge, { STAGE_COLORS } from "../../components/Gauge";
import Dropzone from "../../components/Dropzone";
import { predict } from "../../lib/api";
import {
  STAGES, AGE_BRACKETS, FUN_FACTS, SOURCES,
  stageByLabel, recommendationsFor, ageNote, needsDoctorPrompt, UNKNOWN_AGE_BANNER,
} from "../../lib/content";

const REQUIRED = ["FRONT", "TOP"];
const ALL_VIEWS = ["FRONT", "TOP", "LEFT", "RIGHT", "BACK"];
const VIEW_META = {
  FRONT: { title: "Front of your head", sub: "Face the camera straight on so we can see your hairline.", cue: "Face the camera", like: "Look ahead" },
  TOP: { title: "Top of your head", sub: "Tilt your head down so the camera sees your crown.", cue: "Tilt your head DOWN", like: "Tilt down" },
  LEFT: { title: "Left side", sub: "Turn so your left side faces the camera.", cue: "Turn to your LEFT", like: "Turn left" },
  RIGHT: { title: "Right side", sub: "Turn so your right side faces the camera.", cue: "Turn to your RIGHT", like: "Turn right" },
  BACK: { title: "Back of your head", sub: "Turn around so the back of your head faces the camera.", cue: "Back of your head", like: "Turn around" },
};

function GuideShape() {
  // A clear head-outline guide. The directional cue above the camera carries the orientation.
  return (
    <svg className="guide" viewBox="0 0 220 250" fill="none">
      <ellipse cx="110" cy="120" rx="78" ry="96" stroke="#fff" strokeWidth="3" strokeDasharray="9 11" opacity=".95" />
      <path d="M58 92c7-28 27-44 52-44s45 16 52 44" stroke="#fff" strokeWidth="3" strokeLinecap="round" opacity=".85" />
    </svg>
  );
}

export default function Scan() {
  const [step, setStep] = useState("privacy"); // privacy|age|tips|capture|review|analysing|results|error
  const [age, setAge] = useState(null);
  const [mode, setMode] = useState("camera"); // camera|upload
  const [current, setCurrent] = useState("FRONT");
  const [photos, setPhotos] = useState({}); // view -> {blob,url,rotation}
  const [camError, setCamError] = useState(false);
  const [result, setResult] = useState(null);
  const [errMsg, setErrMsg] = useState("");
  const [fact, setFact] = useState(0);

  const videoRef = useRef(null);
  const streamRef = useRef(null);

  const setPhoto = useCallback((view, blob) => {
    setPhotos((p) => {
      if (p[view]?.url) URL.revokeObjectURL(p[view].url);
      return { ...p, [view]: { blob, url: URL.createObjectURL(blob), rotation: 0 } };
    });
  }, []);

  const clearPhoto = useCallback((view) => {
    setPhotos((p) => {
      if (p[view]?.url) URL.revokeObjectURL(p[view].url);
      const n = { ...p }; delete n[view]; return n;
    });
  }, []);

  // camera lifecycle
  useEffect(() => {
    let active = true;
    async function start() {
      if (step !== "capture" || mode !== "camera") return;
      try {
        const stream = await navigator.mediaDevices.getUserMedia({ video: { facingMode: "user" }, audio: false });
        if (!active) { stream.getTracks().forEach((t) => t.stop()); return; }
        streamRef.current = stream;
        if (videoRef.current) { videoRef.current.srcObject = stream; await videoRef.current.play().catch(() => {}); }
      } catch {
        setCamError(true); setMode("upload");
      }
    }
    start();
    return () => {
      active = false;
      if (streamRef.current) { streamRef.current.getTracks().forEach((t) => t.stop()); streamRef.current = null; }
    };
  }, [step, mode]);

  function capture() {
    const v = videoRef.current;
    if (!v) return;
    const c = document.createElement("canvas");
    c.width = v.videoWidth || 720; c.height = v.videoHeight || 960;
    c.getContext("2d").drawImage(v, 0, 0, c.width, c.height);
    c.toBlob((b) => { if (b) { setPhoto(current, b); const next = ALL_VIEWS.find((x) => !photos[x] && x !== current); if (next) setCurrent(next); } }, "image/jpeg", 0.9);
  }

  function rotate(view) {
    setPhotos((p) => ({ ...p, [view]: { ...p[view], rotation: (p[view].rotation + 90) % 360 } }));
  }

  const haveRequired = REQUIRED.every((v) => photos[v]);

  // run prediction when entering analysing
  useEffect(() => {
    if (step !== "analysing") return;
    let alive = true;
    const id = setInterval(() => setFact((f) => (f + 1) % FUN_FACTS.length), 3500);
    (async () => {
      try {
        const payload = ALL_VIEWS.filter((v) => photos[v]).map((v) => ({ view: v, blob: photos[v].blob, rotation: photos[v].rotation }));
        const r = await predict(payload, "80%");
        if (alive) { setResult(r); setStep("results"); }
      } catch (e) {
        if (alive) { setErrMsg(e.message || "Something went wrong."); setStep("error"); }
      }
    })();
    return () => { alive = false; clearInterval(id); };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [step]);

  function reset() {
    Object.values(photos).forEach((p) => p.url && URL.revokeObjectURL(p.url));
    setPhotos({}); setResult(null); setAge(null); setCurrent("FRONT"); setMode("camera"); setCamError(false); setStep("privacy");
  }

  const STEP_INDEX = { privacy: 0, age: 1, tips: 2, capture: 3, review: 3 };

  return (
    <>
      <header className="appbar">
        <button className="back" onClick={() => (step === "privacy" ? (window.location.href = "/") : setStep(prevStep(step)))}>← Back</button>
        <Link className="brand" href="/"><img src="/assets/logo_navy.png" alt="" /><span><b>Scalp</b>Check</span></Link>
      </header>

      <div className="flow">
        <div className="panelwrap">
          {step in STEP_INDEX && (
            <div className="pill-steps">{[0, 1, 2, 3].map((i) => <i key={i} className={i === STEP_INDEX[step] ? "on" : i < STEP_INDEX[step] ? "on" : ""} />)}</div>
          )}

          {step === "privacy" && (
            <>
              <div className="kicker">YOUR PRIVACY</div>
              <h1>We understand how personal this is</h1>
              <p className="sub">Here is exactly what happens to your photos.</p>
              <div className="panel">
                <Reassure icon="lock" title="Processed, then discarded" text="Your photos are sent over an encrypted connection, read in memory to produce your result, and never written to disk or logged." />
                <Reassure icon="user" title="No account, no names" text="We do not ask who you are. There is no sign-up and no personal details are collected." />
                <Reassure icon="server" title="Nothing is stored" text="Once your result is returned, the images are gone. We keep no copies and build no profile." />
                <Reassure icon="cpu" title="How it works" text="A neural network trained on the clinical Norwood scale reads the hairline and crown, then returns a stage and a confidence range." />
              </div>
              <div className="row"><button className="btn btn-primary btn-lg" onClick={() => setStep("age")}>Continue</button></div>
            </>
          )}

          {step === "age" && (
            <>
              <div className="kicker">A LITTLE CONTEXT</div>
              <h1>What&apos;s your age?</h1>
              <p className="sub">We use an age range, never your exact age, to tailor the next steps.</p>
              <div className="panel">
                <div className="agerange">
                  {AGE_BRACKETS.map((b) => (
                    <button key={b.id} className={"ageopt" + (age === b.id ? " on" : "")} onClick={() => setAge(b.id)}>{b.label}</button>
                  ))}
                </div>
                <div className="whybox">
                  <b>Why it matters.</b> Age influences how quickly hair loss tends to progress and which options fit best. {age ? ageNote(age) : ""}
                </div>
              </div>
              <div className="row"><button className="btn btn-primary btn-lg" disabled={!age} onClick={() => setStep("tips")}>Continue</button></div>
            </>
          )}

          {step === "tips" && (
            <>
              <div className="kicker">BEFORE YOU START</div>
              <h1>Good photos, better result</h1>
              <p className="sub">Thirty seconds of setup makes the read more reliable.</p>
              <div className="panel">
                <Reassure icon="sun" title="Good, natural light" text="Face a window if you can. Even lighting beats a bright lamp behind you." />
                <Reassure icon="sparkle" title="Clean the lens" text="A quick wipe of the camera keeps the photos sharp." />
                <Reassure icon="target" title="Follow the guide and move slowly" text="Line your head up with the on-screen outline, and move slowly so nothing blurs." />
              </div>
              <div className="row">
                <button className="btn btn-primary btn-lg" onClick={() => { setMode("camera"); setStep("capture"); }}>Start scanning</button>
                <button className="btn btn-ghost btn-lg" onClick={() => { setMode("upload"); setStep("capture"); }}>Upload instead</button>
              </div>
            </>
          )}

          {step === "capture" && (
            <>
              <div className="kicker">STEP 3 OF 4 — CAPTURE</div>
              <h1>{VIEW_META[current].title}</h1>
              <p className="sub">{VIEW_META[current].sub}</p>

              {mode === "camera" ? (
                <>
                  <div className="camera">
                    <div className="cue">
                      <svg width="16" height="16" fill="none"><path d="M8 2v10M4 8l4 4 4-4" stroke="currentColor" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round" /></svg>
                      {VIEW_META[current].cue}
                    </div>
                    <video ref={videoRef} playsInline muted />
                    <GuideShape />
                    <div className="example"><svg viewBox="0 0 60 60" width="56" height="56"><g fill="none" stroke="#fff" strokeWidth="3" strokeLinecap="round"><circle cx="30" cy="26" r="14" /><path d="M14 50c3-9 9-13 16-13s13 4 16 13" /></g></svg><small>{VIEW_META[current].like}</small></div>
                    <button className="shot" onClick={capture} aria-label="Capture" />
                  </div>
                  <div className="viewtabs">
                    {ALL_VIEWS.map((v) => (
                      <button key={v} className={"vt" + (photos[v] ? " done" : "") + (v === current ? " on" : "") + (!REQUIRED.includes(v) ? " opt" : "")} onClick={() => setCurrent(v)}>
                        {v[0] + v.slice(1).toLowerCase()} {photos[v] ? "✓" : ""}
                      </button>
                    ))}
                  </div>
                  <p className="hint">Front and top are needed. Left, right and back are optional and sharpen the estimate.</p>
                  <Thumbs photos={photos} onRetake={(v) => { clearPhoto(v); setCurrent(v); }} />
                  <button className="upload" onClick={() => setMode("upload")}>Can&apos;t use your camera? Upload photos instead</button>
                </>
              ) : (
                <div className="panel">
                  {camError && <div className="alert">We couldn&apos;t open your camera. You can upload photos instead.</div>}
                  {ALL_VIEWS.map((v) => (
                    <Dropzone key={v} label={v[0] + v.slice(1).toLowerCase()} required={REQUIRED.includes(v)}
                      file={photos[v]?.file}
                      onFile={(f) => { f.view = v; setPhotos((p) => ({ ...p, [v]: { blob: f, file: f, url: URL.createObjectURL(f), rotation: 0 } })); }}
                      onClear={() => clearPhoto(v)} />
                  ))}
                  <button className="upload" onClick={() => { setCamError(false); setMode("camera"); }}>Use the camera instead</button>
                </div>
              )}

              <div className="row">
                <button className="btn btn-primary btn-lg" disabled={!haveRequired} onClick={() => setStep("review")}>Review &amp; submit</button>
              </div>
            </>
          )}

          {step === "review" && (
            <>
              <div className="kicker">STEP 4 OF 4 — REVIEW</div>
              <h1>Check your photos</h1>
              <p className="sub">Retake anything blurry, or rotate a photo that came out sideways.</p>
              <div className="panel">
                <div className="thumbs" style={{ justifyContent: "flex-start" }}>
                  {ALL_VIEWS.filter((v) => photos[v]).map((v) => (
                    <div key={v} style={{ textAlign: "center" }}>
                      <div className="thumb">
                        <img src={photos[v].url} alt="" style={{ transform: `rotate(${photos[v].rotation}deg)` }} />
                        <button className="rt" onClick={() => rotate(v)} aria-label="Rotate">⟳</button>
                        <span>{v[0] + v.slice(1).toLowerCase()}</span>
                      </div>
                      <button className="upload" style={{ fontSize: ".78rem", marginTop: 4 }} onClick={() => { clearPhoto(v); setStep("capture"); setCurrent(v); setMode("camera"); }}>Retake</button>
                    </div>
                  ))}
                </div>
              </div>
              <div className="row">
                <button className="btn btn-ghost btn-lg" onClick={() => setStep("capture")}>Add more</button>
                <button className="btn btn-primary btn-lg" onClick={() => setStep("analysing")}>Analyse my scan</button>
              </div>
            </>
          )}

          {step === "analysing" && (
            <div className="loading">
              <div className="spinner" />
              <h1 style={{ marginBottom: 14 }}>Reading your scan…</h1>
              <p className="funfact"><b>Did you know?</b> {FUN_FACTS[fact]}</p>
            </div>
          )}

          {step === "error" && (
            <>
              <h1 style={{ marginTop: 40 }}>That didn&apos;t go through</h1>
              <p className="sub">{errMsg}</p>
              <div className="row">
                <button className="btn btn-ghost btn-lg" onClick={() => setStep("review")}>Back to photos</button>
                <button className="btn btn-primary btn-lg" onClick={() => setStep("analysing")}>Try again</button>
              </div>
            </>
          )}

          {step === "results" && result && <Results result={result} age={age} onAgain={reset} />}
        </div>
      </div>
    </>
  );
}

function prevStep(step) {
  const order = ["privacy", "age", "tips", "capture", "review"];
  const i = order.indexOf(step);
  return i > 0 ? order[i - 1] : "privacy";
}

function Reassure({ title, text }) {
  return (
    <div className="reassure">
      <span className="ic"><svg width="20" height="20" fill="none"><rect x="3" y="9" width="14" height="9" rx="2" stroke="currentColor" strokeWidth="2" /><path d="M6 9V6a4 4 0 0 1 8 0v3" stroke="currentColor" strokeWidth="2" /></svg></span>
      <div><b>{title}</b><p>{text}</p></div>
    </div>
  );
}

function Thumbs({ photos, onRetake }) {
  const views = Object.keys(photos);
  if (!views.length) return null;
  return (
    <div className="thumbs">
      {views.map((v) => (
        <div className="thumb" key={v}>
          <img src={photos[v].url} alt="" style={{ transform: `rotate(${photos[v].rotation}deg)` }} />
          <button className="rt" onClick={() => onRetake(v)} aria-label="Retake">↻</button>
          <span>{v[0] + v.slice(1).toLowerCase()}</span>
        </div>
      ))}
    </div>
  );
}

function Results({ result, age, onAgain }) {
  const probs = STAGES.map((s) => result.probabilities[s.label] ?? 0);
  const [lo, hi] = result.range_index;
  const stage = stageByLabel(result.most_likely_stage);
  const recs = recommendationsFor(result.group, age);
  const groupLabel = { mild: "mild", moderate: "moderate", advanced: "advanced" }[result.group] || result.group;
  const rangeLabel = lo === hi ? stage.label : `${STAGES[lo].label}–${STAGES[hi].label}`;
  const sorted = probs.map((p, i) => ({ p, i })).sort((a, b) => b.p - a.p);

  return (
    <div className="result-wrap" style={{ display: "flex", flexDirection: "column", gap: 18 }}>
      {age === "unknown" && <div className="alert">{UNKNOWN_AGE_BANNER}</div>}

      <div className="card gaugecard">
        <div className="kicker">YOUR RESULT</div>
        <div className="gauge"><Gauge probs={probs} rangeLo={lo} rangeHi={hi} /></div>
        <div className="verdict">
          <div><div className="big" style={{ color: STAGE_COLORS[result.most_likely_index] }}>Stage {result.most_likely_stage}</div><div className="lab">most likely</div></div>
          <div><div className="big">{rangeLabel}</div><div className="lab">likely range · {Math.round((result.coverage_target ? parseInt(result.coverage_target) : 80))}% confidence</div></div>
        </div>
        <div className="chips">
          <span className="chip">Group: {groupLabel}</span>
          {result.crown_involved && <span className="chip">Crown involved</span>}
        </div>
      </div>

      <div className="card">
        <div className="sectitle">How confident, stage by stage</div>
        <p className="muted" style={{ fontSize: ".9rem", marginBottom: 6 }}>The model spreads its confidence across nearby stages. The range above covers enough of it to be right about 80% of the time.</p>
        <div className="bars">
          {sorted.map(({ p, i }) => (
            <div className="bar-row" key={i}>
              <div>Stage {STAGES[i].label}</div>
              <div className="bar-track"><div className="bar-fill" style={{ width: `${Math.max(2, p * 100)}%`, background: STAGE_COLORS[i] }} /></div>
              <div style={{ textAlign: "right" }}>{Math.round(p * 100)}%</div>
            </div>
          ))}
        </div>
      </div>

      <div className="card">
        <div className="sectitle">What stage {stage.label} looks like</div>
        <p className="muted">{stage.desc}</p>
      </div>

      <div className="card">
        <div className="sectitle">Recommended next steps</div>
        <p className="muted" style={{ fontSize: ".9rem" }}>{ageNote(age)} General guidance, not a prescription.</p>
        {needsDoctorPrompt(result.group, age) && (
          <div className="alert">Based on this result, seeing a dermatologist is worth it. {age === "under18" ? "Please go with a parent or guardian." : ""} Sudden or patchy loss also needs a doctor.</div>
        )}
        <div className="nexts">
          {recs.map((r, i) => (<div className="next" key={i}><div className="t">{r.t}</div><p>{r.p}</p></div>))}
        </div>
        <p className="disc">
          ScalpCheck is a self-check guide, not a medical diagnosis. It detects male-pattern loss only; patchy loss, loss from tight hairstyles and female-pattern loss need a doctor. Health guidance follows the{" "}
          {SOURCES.map((s, i) => (<span key={i}><a href={s.url} target="_blank" rel="noreferrer" style={{ color: "var(--accent)" }}>{s.name.split("—")[0].trim()}</a>{i < SOURCES.length - 1 ? " and " : "."}</span>))}
        </p>
      </div>

      <div className="row">
        <button className="btn btn-primary btn-lg" onClick={onAgain}>Scan again</button>
        <Link className="btn btn-ghost btn-lg" href="/">Back to home</Link>
      </div>
    </div>
  );
}
