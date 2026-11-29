import { useState } from "react";

/**
 * Renders the `assets` array returned by POST /api/chat.
 *
 *   {msg.assets?.length > 0 && <AssetGallery assets={msg.assets} apiBase={API_BASE} />}
 *
 * - Images are the ORIGINAL PDF region (or whole page) rendered by the PDF service.
 * - Every card shows its source PDF + page and an explicit evidence badge.
 * - Only items a reviewer verified against the source page get the green badge.
 * - "Load more" resumes from the server, so the gallery can reach the complete collection.
 */

const BADGE = {
  human_verified: { text: "Verified against source page", bg: "#e6f4ea", fg: "#14532d" },
  partially_verified: { text: "Partially verified", bg: "#fff4d6", fg: "#7a4b00" },
  rejected: { text: "Rejected by reviewer", bg: "#fde8e8", fg: "#8a1c1c" },
  machine_candidate: { text: "Unverified machine candidate", bg: "#fff4d6", fg: "#7a4b00" },
};

function Card({ item }) {
  const [src, setSrc] = useState(item.image.crop);
  const badge = BADGE[item.evidence?.state] || BADGE.machine_candidate;
  const text = item.kind === "equations" ? item.equationText : item.caption;
  const wholePage = item.image.type === "page";
  return (
    <figure style={{ margin: 0, border: "1px solid #d0d7de", borderRadius: 8, padding: 10, background: "var(--asset-card-bg, #fff)", color: "var(--asset-card-fg, #1f2328)" }}>
      <a href={item.image.page} target="_blank" rel="noreferrer" title="Open the original source page">
        <img
          src={src}
          alt={`${item.kind.slice(0, -1)} from ${item.sourceFile}, PDF page ${item.physicalPdfPage}`}
          loading="lazy"
          onError={() => src !== item.image.page && setSrc(item.image.page)}
          style={{ width: "100%", maxHeight: 320, objectFit: "contain", background: "#fff", borderRadius: 4 }}
        />
      </a>
      <figcaption style={{ fontSize: 13, marginTop: 8, lineHeight: 1.4 }}>
        <span style={{ display: "inline-block", padding: "2px 8px", borderRadius: 999, background: badge.bg, color: badge.fg, fontWeight: 600, fontSize: 12 }}>{badge.text}</span>
        <div style={{ marginTop: 6, fontWeight: 600 }}>{item.sourceFile} · PDF page {item.physicalPdfPage}{item.printedPage ? ` (printed ${item.printedPage})` : ""}</div>
        {wholePage && item.kind !== "equations" && <div style={{ opacity: 0.75 }}>Region not isolated automatically; showing the whole original page.</div>}
        {text && <div style={{ marginTop: 4, overflowWrap: "anywhere", fontFamily: item.kind === "equations" ? "ui-monospace, monospace" : "inherit" }}>{text.length > 220 ? `${text.slice(0, 219)}…` : text}</div>}
        {item.evidence?.reference && <div style={{ opacity: 0.75, marginTop: 4 }}>Reviewer note: {item.evidence.reference}</div>}
      </figcaption>
    </figure>
  );
}

function Section({ section, apiBase }) {
  const [items, setItems] = useState(section.items);
  const [next, setNext] = useState(section.truncated ? section.nextOffset : null);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState("");
  const { counts = {} } = section;

  async function loadMore() {
    setBusy(true);
    setError("");
    try {
      const q = section.query || {};
      const params = new URLSearchParams();
      if (q.sourceFile?.length) params.set("sourceFile", q.sourceFile.join(","));
      if (q.pageStart != null) params.set("pageStart", String(q.pageStart));
      if (q.pageEnd != null) params.set("pageEnd", String(q.pageEnd));
      if (q.label) params.set("label", q.label);
      if (q.evidence && q.evidence !== "all") params.set("evidence", q.evidence);
      params.set("offset", String(next));
      params.set("limit", "60");
      const response = await fetch(`${apiBase || ""}/api/assets/${section.kind}?${params}`);
      if (!response.ok) throw new Error(`HTTP ${response.status}`);
      const page = await response.json();
      setItems((current) => [...current, ...page.items]);
      setNext(page.truncated ? page.nextOffset : null);
    } catch (e) {
      setError(`Could not load more: ${e.message}`);
    } finally {
      setBusy(false);
    }
  }

  return (
    <section style={{ marginTop: 12 }}>
      <div style={{ fontSize: 14, fontWeight: 700, textTransform: "capitalize" }}>
        {section.kind}: {items.length.toLocaleString()} of {(counts.matching ?? items.length).toLocaleString()} shown
      </div>
      <div style={{ fontSize: 12, opacity: 0.8, margin: "2px 0 8px" }}>
        {(counts.humanVerified ?? 0).toLocaleString()} verified · {(counts.machineCandidates ?? 0).toLocaleString()} unverified machine candidates.
        {" "}{section.evidencePolicy}
      </div>
      {section.unavailable?.length > 0 && (
        <div role="alert" style={{ fontSize: 13, padding: 8, background: "#fff4d6", borderRadius: 6, marginBottom: 8 }}>
          Incomplete: {section.unavailable.map((u) => u.sourceFile || u.title).join(", ")} could not be read from the stored assets.
        </div>
      )}
      <div style={{ display: "grid", gridTemplateColumns: "repeat(auto-fill, minmax(240px, 1fr))", gap: 12 }}>
        {items.map((item) => <Card key={item.canonicalId} item={item} />)}
      </div>
      {next != null && (
        <button type="button" onClick={loadMore} disabled={busy} style={{ marginTop: 10, padding: "6px 14px" }}>
          {busy ? "Loading…" : "Load more"}
        </button>
      )}
      {error && <div role="alert" style={{ color: "#8a1c1c", fontSize: 13, marginTop: 6 }}>{error}</div>}
    </section>
  );
}

export default function AssetGallery({ assets, apiBase = "" }) {
  if (!Array.isArray(assets) || assets.length === 0) return null;
  return <div>{assets.map((section) => <Section key={section.kind} section={section} apiBase={apiBase} />)}</div>;
}
