"use client";
import { useRef, useState } from "react";

// Upload slot for one view. Shows a drag-and-drop zone, then the file name with a cancel
// button once a photo is chosen (click the name area or cancel to re-upload).
export default function Dropzone({ label, required, file, onFile, onClear }) {
  const inputRef = useRef(null);
  const [drag, setDrag] = useState(false);

  function handle(files) {
    const f = files && files[0];
    if (f && f.type.startsWith("image/")) onFile(f);
  }

  if (file) {
    const kb = Math.round(file.size / 1024);
    return (
      <div style={{ marginBottom: 12 }}>
        <div style={{ fontWeight: 700, fontSize: ".9rem", marginBottom: 6 }}>
          {label} {required ? "" : <span className="muted" style={{ fontWeight: 500 }}>(optional)</span>}
        </div>
        <div className="filerow">
          <span className="fi"><svg width="18" height="18" fill="none"><path d="M4 13l3-3 3 3 4-5 2 3" stroke="currentColor" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round" /><rect x="2" y="3" width="14" height="12" rx="2" stroke="currentColor" strokeWidth="2" /></svg></span>
          <div style={{ overflow: "hidden" }}>
            <div className="nm">{file.name}</div>
            <div className="sz">{kb} KB</div>
          </div>
          <button className="x" onClick={onClear} aria-label={`Remove ${label} photo`}>✕</button>
        </div>
      </div>
    );
  }

  return (
    <div style={{ marginBottom: 12 }}>
      <div style={{ fontWeight: 700, fontSize: ".9rem", marginBottom: 6 }}>
        {label} {required ? <span className="muted" style={{ fontWeight: 500 }}>(required)</span> : <span className="muted" style={{ fontWeight: 500 }}>(optional)</span>}
      </div>
      <div
        className={"dropzone" + (drag ? " drag" : "")}
        onDragOver={(e) => { e.preventDefault(); setDrag(true); }}
        onDragLeave={() => setDrag(false)}
        onDrop={(e) => { e.preventDefault(); setDrag(false); handle(e.dataTransfer.files); }}
      >
        <div className="inner" onClick={() => inputRef.current?.click()} role="button" tabIndex={0}
          onKeyDown={(e) => { if (e.key === "Enter") inputRef.current?.click(); }}>
          <div className="plus">+</div>
          <b>Upload or drag &amp; drop</b>
          <small>JPG or PNG, up to 15 MB</small>
        </div>
      </div>
      <input ref={inputRef} type="file" accept="image/*" hidden onChange={(e) => handle(e.target.files)} />
    </div>
  );
}
