import Nav from "../../components/Nav";
import Footer from "../../components/Footer";
import HeadIcon, { STAGE_SHAPE } from "../../components/HeadIcon";
import { STAGES } from "../../lib/content";

export const metadata = { title: "The Norwood scale — ScalpCheck" };

export default function StagesPage() {
  return (
    <>
      <Nav />
      <div className="page-head" style={{ backgroundImage: "url(/assets/dark_bg.png)", backgroundSize: "cover", backgroundPosition: "center" }}>
        <div className="wrap">
          <h1>The Norwood scale, stage by stage</h1>
          <p>Male-pattern hair loss is described in eight steps, from a full hairline to a horseshoe of hair around the sides. ScalpCheck places you on this same clinical scale.</p>
        </div>
      </div>
      <section>
        <div className="wrap">
          <div className="stagelist">
            {STAGES.map((s, i) => (
              <div className="stagecard" key={s.label}>
                <HeadIcon front={STAGE_SHAPE[i].front} crown={STAGE_SHAPE[i].crown} />
                <div>
                  <h4>{s.title}</h4>
                  <p>{s.desc}</p>
                </div>
              </div>
            ))}
          </div>
        </div>
      </section>
      <Footer />
    </>
  );
}
