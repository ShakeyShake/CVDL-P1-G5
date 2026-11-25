import Link from "next/link";
import Nav from "../components/Nav";
import Footer from "../components/Footer";
import HeadIcon, { STAGE_SHAPE } from "../components/HeadIcon";

const STAGE_LABELS = ["1", "2", "3", "3v", "4", "5", "6", "7"];

export default function Home() {
  return (
    <>
      <Nav />

      <section className="hero" style={{ backgroundImage: "url(/assets/nebula.png)" }}>
        <div className="wrap">
          <div>
            <h1>How far along is your hair loss?</h1>
            <p className="lead">
              Take a few photos and get a straight read: your Norwood stage, how sure the model is,
              and what is actually worth doing for your age.
            </p>
            <div className="cta-row">
              <Link className="btn btn-light btn-lg" href="/scan">
                Find out now
                <svg width="18" height="18" fill="none"><path d="M9 3v12M4 10l5 5 5-5" stroke="currentColor" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round" /></svg>
              </Link>
            </div>
            <div className="trust"><span>Free, no account</span><span>Photos never stored</span><span>About 30 seconds</span></div>
          </div>
          <div className="herofig"><div className="glass"><img src="/assets/hero_mirror.png" alt="" /></div></div>
        </div>
        <Link className="scrollcue" href="#features">
          Scroll
          <span className="chev"><svg width="14" height="14" fill="none"><path d="M3 5l4 4 4-4" stroke="currentColor" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round" /></svg></span>
        </Link>
      </section>

      <section id="features" className="features">
        <div className="wrap">
          <div className="center">
            <h2>What you&apos;ll find out</h2>
            <p>No vanity score. ScalpCheck answers the questions it can answer reliably, and tells you how sure it is.</p>
          </div>
          <div className="fgrid">
            <div className="card">
              <div className="ic"><svg width="24" height="24" fill="none"><path d="M3 20c2-7 6-10 9-10s7 3 9 10" stroke="currentColor" strokeWidth="2" strokeLinecap="round" /><circle cx="12" cy="6.5" r="4" stroke="currentColor" strokeWidth="2" /></svg></div>
              <h3>Your Norwood stage</h3>
              <p>Where your hair loss sits on the clinical 1 to 7 scale, with the hairline and crown looked at separately.</p>
            </div>
            <div className="card">
              <div className="ic"><svg width="24" height="24" fill="none"><rect x="6" y="2.5" width="12" height="19" rx="3" stroke="currentColor" strokeWidth="2" /><circle cx="12" cy="17.5" r="1.3" fill="currentColor" /></svg></div>
              <h3>Scan with your phone or laptop</h3>
              <p>A guided camera walks you through each angle, or upload photos you already have.</p>
            </div>
            <div className="card">
              <div className="ic"><svg width="24" height="24" fill="none"><path d="M4 13l4 4 11-11" stroke="currentColor" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round" /></svg></div>
              <h3>What to do next</h3>
              <p>Lifestyle, over-the-counter and doctor-led options matched to your stage and age, with sources.</p>
            </div>
          </div>
        </div>
      </section>

      <section id="how">
        <div className="wrap">
          <div className="center">
            <h2>Scanning takes about 30 seconds</h2>
            <p>Front and top of the head are all we need. Add the sides and back for a sharper read.</p>
          </div>
          <div className="steps">
            <div className="step"><div className="n">1</div><h4>Good light, clean lens</h4><p>Face a window and wipe the camera so the shots are sharp.</p></div>
            <div className="step"><div className="n">2</div><h4>Follow the guide</h4><p>Line your head up with the outline. We tell you when to tilt or turn.</p></div>
            <div className="step"><div className="n">3</div><h4>Capture front and top</h4><p>Tap to take each shot. Sides and back are optional.</p></div>
            <div className="step"><div className="n">4</div><h4>Review and submit</h4><p>Check each photo, retake anything blurry, then send.</p></div>
          </div>
        </div>
      </section>

      <section id="norwood" className="norwood" style={{ backgroundImage: "url(/assets/dark_bg.png)" }}>
        <div className="wrap">
          <span className="pill">THE NORWOOD SCALE</span>
          <h2>One scale, seven stages.</h2>
          <p className="sub">Male-pattern hair loss follows a known progression. ScalpCheck places you on the same clinical scale a dermatologist would use.</p>
          <div className="deckpanel">
            <div className="heads">
              {STAGE_SHAPE.map((s, i) => (
                <div className="headcell" key={i}>
                  <HeadIcon front={s.front} crown={s.crown} />
                  <span>{STAGE_LABELS[i]}</span>
                </div>
              ))}
            </div>
          </div>
          <div className="facts">
            <div className="fact"><span className="b" /><div>Male-pattern baldness is a progressive, common form of hair loss.</div></div>
            <div className="fact"><span className="b" /><div>The Hamilton-Norwood scale is the standard way to categorise its severity.</div></div>
            <div className="fact"><span className="b" /><div>Assessment is a visual read of the hairline and crown, which is what the model learns.</div></div>
          </div>
        </div>
      </section>

      <section className="closing">
        <div className="wrap" style={{ padding: 0 }}>
          <div className="inner"><div className="glass">
            <h2>See where you stand.</h2>
            <p>Your photos are read to produce your result, then thrown away. No account, no names, nothing kept.</p>
            <Link className="btn btn-light btn-lg" href="/scan">Scan my hair</Link>
          </div></div>
        </div>
      </section>

      <Footer />
    </>
  );
}
