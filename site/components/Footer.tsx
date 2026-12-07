import Link from "next/link";

import { site } from "../lib/data";

export default function Footer() {
  return (
    <footer className="site-footer">
      <div className="footer-inner">
        <div>
          <div className="footer-title">UR5e multi-objective reaching</div>
          <p style={{ margin: "0 0 8px" }}>
            A public experiment record. Every figure and table is generated from
            the evaluation logs; the negative results are kept in.
          </p>
          <p style={{ margin: 0 }}>
            Data generated {site.meta.generated_at} from commit{" "}
            <span className="mono">{site.meta.commit}</span>.
          </p>
          <p style={{ margin: "8px 0 0" }}>
            Rahat · Dept. of Mechatronics Engineering, KUET ·{" "}
            <a href="mailto:rahat728@gmail.com">rahat728@gmail.com</a>
          </p>
        </div>
        <div>
          <div className="footer-title">Source</div>
          <p style={{ margin: 0 }}>
            <a href="https://github.com/rahat728/morl-ur5e-manipulation">
              Repository
            </a>
            <br />
            <a href="https://github.com/rahat728/morl-ur5e-manipulation/blob/main/docs/STATE.md">
              Current state
            </a>
            <br />
            <a href="https://github.com/rahat728/morl-ur5e-manipulation/blob/main/docs/RECORD.md">
              Experiment record
            </a>
            <br />
            <a href="https://github.com/rahat728/morl-ur5e-manipulation/blob/main/docs/4-month-plan.md">
              4-month plan
            </a>
            <br />
            <Link href="/timeline">Research record</Link>
            <br />
            <Link href="/glossary">Glossary</Link>
          </p>
        </div>
        <div>
          <div className="footer-title">Reproduce</div>
          <p style={{ margin: 0 }}>
            <code>python3 site/scripts/build_data.py</code>
            <br />
            <code>cd site &amp;&amp; npm run build</code>
            <br />
            <Link href="/glossary">Commands and definitions →</Link>
          </p>
        </div>
      </div>
    </footer>
  );
}
