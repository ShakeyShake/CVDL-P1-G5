import Link from "next/link";

export default function Footer() {
  return (
    <footer>
      <div className="wrap">
        <div className="cols">
          <div style={{ maxWidth: 260 }}>
            <div className="brand"><img src="/assets/logo_white.png" alt="" /><span><b>Scalp</b>Check</span></div>
            <p style={{ color: "#93a8c2", fontSize: ".9rem" }}>
              An AI self-check for male-pattern hair loss. A screening aid, not a diagnosis.
            </p>
          </div>
          <div>
            <h5>Product</h5>
            <Link href="/#features">What you get</Link>
            <Link href="/#how">How it works</Link>
            <Link href="/scan">Start a scan</Link>
          </div>
          <div>
            <h5>The project</h5>
            <Link href="/stages">The Norwood scale</Link>
            <Link href="/about">About &amp; model</Link>
          </div>
          <div>
            <h5>Trust</h5>
            <Link href="/scan">How your data is handled</Link>
            <Link href="/about">Limitations</Link>
          </div>
        </div>
        <div className="legal">
          <span>AAI3001 CVDL group project, Singapore Institute of Technology</span>
          <span>Not medical advice. Male-pattern loss only.</span>
        </div>
      </div>
    </footer>
  );
}
