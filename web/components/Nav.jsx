import Link from "next/link";

// Transparent nav designed to sit over a dark hero or page header.
export default function Nav() {
  return (
    <header className="nav">
      <div className="wrap">
        <Link className="brand" href="/">
          <img src="/assets/logo_white.png" alt="" />
          <span><b>Scalp</b>Check</span>
        </Link>
        <nav className="navlinks">
          <Link href="/#how">How it works</Link>
          <Link href="/#features">What you get</Link>
          <Link href="/stages">The scale</Link>
          <Link href="/about">About</Link>
        </nav>
        <Link className="btn btn-glass" href="/scan">Scan my hair</Link>
      </div>
    </header>
  );
}
