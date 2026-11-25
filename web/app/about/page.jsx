import Nav from "../../components/Nav";
import Footer from "../../components/Footer";

export const metadata = { title: "About the model — ScalpCheck" };

export default function AboutPage() {
  return (
    <>
      <Nav />
      <div className="page-head" style={{ backgroundImage: "url(/assets/nebula.png)", backgroundSize: "cover", backgroundPosition: "center" }}>
        <div className="wrap">
          <h1>About ScalpCheck</h1>
          <p>A student project that turns the clinical Norwood scale into a private, honest self-check for male-pattern hair loss.</p>
        </div>
      </div>

      <section>
        <div className="wrap" style={{ maxWidth: 820 }}>
          <h2 style={{ fontSize: "1.6rem", marginBottom: 10 }}>Why we built it</h2>
          <p className="muted" style={{ marginBottom: 28 }}>
            Looking in the mirror gives you a guess, not an answer. ScalpCheck gives a consistent read against the same scale a
            dermatologist uses, so you can tell whether anything is actually changing over time and what is worth doing about it.
            It is a screening aid, not a diagnosis.
          </p>

          <h2 style={{ fontSize: "1.6rem", marginBottom: 10 }}>The dataset</h2>
          <p className="muted" style={{ marginBottom: 28 }}>
            The model was trained on a team-curated set of 1,399 real scalp and head photos, split into training, validation and
            test sets by person so the same face never appears in two splits. Female and female-pattern cases, augmented copies and
            near-duplicates were excluded.
          </p>

          <h2 style={{ fontSize: "1.6rem", marginBottom: 10 }}>The models</h2>
          <p className="muted" style={{ marginBottom: 16 }}>
            Two systems are served from one pipeline. The local, offline app runs a single ConvNeXt-Tiny model. The hosted app runs a
            six-model ConvNeXt-Tiny and DeiT-Small ensemble. Both are exported to ONNX for fast, framework-light inference.
          </p>
          <div className="card" style={{ marginBottom: 28 }}>
            <table style={{ width: "100%", borderCollapse: "collapse", fontSize: ".95rem" }}>
              <thead><tr style={{ textAlign: "left", color: "var(--muted)" }}><th style={{ padding: "6px 8px" }}>System</th><th style={{ padding: "6px 8px" }}>macro-F1</th><th style={{ padding: "6px 8px" }}>Within one stage</th></tr></thead>
              <tbody>
                <tr><td style={{ padding: "6px 8px" }}>Cloud ensemble (6 models)</td><td style={{ padding: "6px 8px" }}>0.522</td><td style={{ padding: "6px 8px" }}>89.5%</td></tr>
                <tr><td style={{ padding: "6px 8px" }}>Local (single ConvNeXt)</td><td style={{ padding: "6px 8px" }}>0.488</td><td style={{ padding: "6px 8px" }}>91.0%</td></tr>
                <tr><td style={{ padding: "6px 8px" }}>Baseline (ResNet-18)</td><td style={{ padding: "6px 8px" }}>0.390</td><td style={{ padding: "6px 8px" }}>76.2%</td></tr>
              </tbody>
            </table>
            <p className="muted" style={{ fontSize: ".82rem", marginTop: 10 }}>Sealed test set, 210 real photos, opened once after all settings were frozen.</p>
          </div>

          <h2 style={{ fontSize: "1.6rem", marginBottom: 10 }}>Limitations</h2>
          <p className="muted" style={{ marginBottom: 28 }}>
            Exact-stage accuracy is bounded by label quality: two trained people grading the same photo agree only about half the
            time, which is why ScalpCheck reports a calibrated range rather than a single confident stage. Labels are not clinician
            verified, rare stages have few examples, and the test photos share sources with training, so real-world accuracy may be
            lower. The model detects male-pattern loss only.
          </p>

          <h2 style={{ fontSize: "1.6rem", marginBottom: 10 }}>Future work</h2>
          <p className="muted">
            Extending beyond male-pattern loss to other conditions such as alopecia areata, traction alopecia and female-pattern hair
            loss, and gathering clinician-verified labels to raise exact-stage reliability.
          </p>
        </div>
      </section>
      <Footer />
    </>
  );
}
