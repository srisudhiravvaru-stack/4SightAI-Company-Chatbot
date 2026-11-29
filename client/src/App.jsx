import { useEffect, useMemo, useRef, useState } from "react";
import ReactMarkdown from "react-markdown";
import remarkGfm from "remark-gfm";
import remarkMath from "remark-math";
import rehypeKatex from "rehype-katex";
import "katex/dist/katex.min.css";
import "./App.css";
import { prepareMathMarkdown } from "./math-markdown.js";
import AssetGallery from "./components/AssetGallery.jsx";

const API_URL = import.meta.env.VITE_API_URL || "http://localhost:5000";
const PDF_API_URL = import.meta.env.VITE_PDF_API_URL || "http://localhost:8100";
const WELCOME = "Welcome to **4SightAI NASA Research Assistant**. I can help you discover the indexed NASA papers, explore their findings, compare research methods, and work through calculations supported by those papers.";
const STARTER_PROMPTS = [
  "What NASA research papers are available?",
  "Find papers about combustion instability",
  "Explain the 2004 nonlinear combustion paper",
  "What equations can I calculate using these papers?",
];

function formatTime(date = new Date()) {
  return date.toLocaleTimeString([], { hour: "2-digit", minute: "2-digit" });
}

function SourceList({ sources = [] }) {
  if (!sources.length) return null;
  return (
    <details className="sources-panel">
      <summary>Research sources ({sources.length})</summary>
      <ul>
        {sources.map((source, index) => (
          <li key={`${source.sourceFile || source.title || "source"}-${index}`}>
            <strong>{source.title || source.sourceFile || "NASA research source"}</strong>
            {source.sourceFile && <span className="source-file">{source.sourceFile}</span>}
            {(source.pageStart || source.page) && (
              <span className="source-pages">
                Page{source.pageEnd && source.pageEnd !== source.pageStart ? "s" : ""}{" "}
                {source.pageStart || source.page}{source.pageEnd && source.pageEnd !== source.pageStart ? `–${source.pageEnd}` : ""}
              </span>
            )}
            {source.category && <span className="source-category">{source.category}</span>}
          </li>
        ))}
      </ul>
    </details>
  );
}

function FollowUpChips({ items, onChoose }) {
  if (!Array.isArray(items) || !items.length) return null;
  return (
    <div className="followup-chips" aria-label="Suggested follow-up questions">
      {items.slice(0, 4).map((item, index) => {
        const label = typeof item === "string" ? item : item.label || item.text || item.query;
        if (!label) return null;
        return <button type="button" key={`${label}-${index}`} onClick={() => onChoose(label)}>{label}</button>;
      })}
    </div>
  );
}


function PdfExtractionPanel() {
  const [files, setFiles] = useState([]);
  const [selectedDoc, setSelectedDoc] = useState(null);
  const [kind, setKind] = useState("tables");
  const [assets, setAssets] = useState([]);
  const [loadingAssets, setLoadingAssets] = useState(false);
  const [error, setError] = useState("");
  const [preview, setPreview] = useState(null);
  const [uploading, setUploading] = useState(false);
  const timers = useRef(new Map());

  useEffect(() => () => {
    for (const timer of timers.current.values()) clearTimeout(timer);
    timers.current.clear();
  }, []);

  async function readJson(response) {
    const data = await response.json().catch(() => ({}));
    if (!response.ok) throw new Error(data.detail || data.message || `PDF service returned ${response.status}`);
    return data;
  }

  async function pollJob(jobId, fileId) {
    try {
      const data = await readJson(await fetch(`${PDF_API_URL}/extraction-jobs/${jobId}`));
      setFiles((current) => current.map((file) => file.localId === fileId ? {
        ...file, status: data.status, percent: data.percent || 0, stage: data.stage,
        message: data.message, candidateCounts: data.candidate_counts || file.candidateCounts,
        jobId: data.job_id,
      } : file));
      if (data.status === "queued" || data.status === "running") {
        const timer = setTimeout(() => pollJob(jobId, fileId), 1100);
        timers.current.set(fileId, timer);
      }
    } catch (err) {
      setFiles((current) => current.map((file) => file.localId === fileId ? { ...file, status: "error", message: err.message } : file));
    }
  }

  async function uploadFiles(event) {
    const picked = Array.from(event.target.files || []);
    event.target.value = "";
    if (!picked.length) return;
    setUploading(true);
    setError("");
    for (const file of picked) {
      const localId = `${file.name}-${file.size}-${file.lastModified}`;
      setFiles((current) => [{ localId, name: file.name, status: "uploading", percent: 0, candidateCounts: {} }, ...current.filter((item) => item.localId !== localId)]);
      try {
        const formData = new FormData();
        formData.append("file", file);
        const metadata = await readJson(await fetch(`${PDF_API_URL}/documents/analyze`, { method: "POST", body: formData }));
        const documentId = metadata.document_id;
        setFiles((current) => current.map((item) => item.localId === localId ? {
          ...item, documentId, pages: metadata.page_count, status: "queued", percent: 0,
          name: metadata.original_filename || file.name,
          scannedPages: (metadata.pages || []).filter((page) => page.likely_scanned).map((page) => page.pdf_page_number),
        } : item));
        const job = await readJson(await fetch(`${PDF_API_URL}/documents/${documentId}/extract`, { method: "POST" }));
        setFiles((current) => current.map((item) => item.localId === localId ? { ...item, jobId: job.job_id, status: job.status || "queued" } : item));
        pollJob(job.job_id, localId);
        setSelectedDoc({ documentId, name: metadata.original_filename || file.name, pages: metadata.page_count });
      } catch (err) {
        setFiles((current) => current.map((item) => item.localId === localId ? { ...item, status: "error", message: err.message } : item));
        setError(err.message);
      }
    }
    setUploading(false);
  }

  async function loadAssets(doc) {
    if (!doc?.documentId) return;
    setLoadingAssets(true);
    setError("");
    try {
      const data = await readJson(await fetch(`${PDF_API_URL}/documents/${doc.documentId}/assets?kind=${kind}`));
      setAssets(Array.isArray(data.items) ? data.items : []);
      setSelectedDoc(doc);
    } catch (err) {
      setAssets([]);
      setError(err.message);
    } finally {
      setLoadingAssets(false);
    }
  }

  async function openPreview(item) {
    const pageIndex = Number.isInteger(item.page_index) ? item.page_index : Math.max(0, Number(item.pdf_page_number || item.page || 1) - 1);
    setPreview({ item, pageIndex, imageUrl: `${PDF_API_URL}/documents/${selectedDoc.documentId}/pages/${pageIndex}/image` });
  }

  async function verifyPreview() {
    if (!preview || !selectedDoc) return;
    const idField = { tables: "table_id", equations: "equation_id", figures: "figure_id" }[kind];
    const assetId = preview.item[idField];
    try {
      await readJson(await fetch(`${PDF_API_URL}/documents/${selectedDoc.documentId}/assets/${kind}/${encodeURIComponent(assetId)}/verify`, {
        method: "POST", headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ verified: true, notes: "Reviewed against the rendered original PDF page in the 4SightAI PDF review panel." }),
      }));
      setAssets((current) => current.map((item) => item[idField] === assetId ? {
        ...item, status: "visually_verified", visual_verification: { status: "verified_by_user", page_image_reviewed: true },
      } : item));
      setPreview(null);
    } catch (err) {
      setError(err.message);
    }
  }

  return (
    <section className="pdf-lab" aria-label="Scientific PDF extraction and verification">
      <div className="pdf-lab-heading">
        <div><h2>Scientific PDF extraction</h2><p>Upload the original PDFs once. Extraction runs in a background worker with per-page progress.</p></div>
        <label className="pdf-upload-button">Add PDFs<input type="file" accept="application/pdf,.pdf" multiple onChange={uploadFiles} disabled={uploading} /></label>
      </div>
      {error && <p className="pdf-error" role="alert">{error}</p>}
      {!!files.length && <div className="pdf-file-list">
        {files.map((file) => <div className="pdf-file-card" key={file.localId}>
          <div className="pdf-file-top"><strong>{file.name}</strong><span>{file.status === "completed" ? "Candidates ready" : file.status}</span></div>
          <div className="pdf-progress-track"><div className="pdf-progress-fill" style={{ width: `${Math.max(0, Math.min(100, file.percent || 0))}%` }} /></div>
          <div className="pdf-progress-meta"><span>{Math.round(file.percent || 0)}% · {file.stage || "upload"}</span><span>{file.pages ? `${file.pages} PDF pages` : "Inspecting PDF"}</span></div>
          {file.message && <p>{file.message}</p>}
          {file.scannedPages?.length > 0 && <p className="pdf-warning">Image-based pages requiring extra OCR/manual review: {file.scannedPages.slice(0, 20).join(", ")}{file.scannedPages.length > 20 ? " …" : ""}</p>}
          {file.candidateCounts && Object.keys(file.candidateCounts).length > 0 && <div className="pdf-counts">{Object.entries(file.candidateCounts).map(([name, count]) => <span key={name}>{name}: <b>{count}</b></span>)}</div>}
          {file.documentId && <button type="button" className="pdf-secondary-button" onClick={() => loadAssets(file)}>Review extracted candidates</button>}
        </div>)}
      </div>}
      {selectedDoc && <div className="pdf-review-area">
        <div className="pdf-review-toolbar">
          <strong>{selectedDoc.name}</strong>
          <select value={kind} onChange={(event) => { setKind(event.target.value); setAssets([]); }} aria-label="Asset type">
            <option value="tables">Tables</option><option value="equations">Equations</option><option value="figures">Figures</option>
          </select>
          <button type="button" className="pdf-secondary-button" onClick={() => loadAssets(selectedDoc)} disabled={loadingAssets}>{loadingAssets ? "Loading…" : "Load candidates"}</button>
        </div>
        <p className="pdf-review-note">Candidates are not considered correct until you open the original page image and confirm them. No automatic “verified” labels are applied.</p>
        <div className="pdf-candidate-list">
          {assets.map((item, index) => {
            const page = item.pdf_page_number || (Number.isInteger(item.page_index) ? item.page_index + 1 : "?");
            const idField = { tables: "table_id", equations: "equation_id", figures: "figure_id" }[kind];
            const isVerified = ["verified_by_user", "verified_from_source_audit"].includes(item.visual_verification?.status) || item.status === "visually_verified";
            return <article className="pdf-candidate" key={item[idField] || index}>
              <div><strong>{kind.slice(0, -1)} {index + 1}</strong><span>PDF page {page}</span></div>
              <p>{item.caption || item.raw_text || (Array.isArray(item.rows) ? item.rows.slice(0, 2).map((row) => row.join(" | ")).join(" / ") : "Candidate visual region; open the source page to inspect.")}</p>
              <small>{item.status || "candidate pending review"}</small>
              <button type="button" className="pdf-secondary-button" onClick={() => openPreview(item)}>{isVerified ? "View verified page" : "Preview source page"}</button>
            </article>;
          })}
          {!assets.length && !loadingAssets && <p className="pdf-empty">No candidates are loaded. Choose an asset type and select “Load candidates”.</p>}
        </div>
      </div>}
      {preview && <div className="pdf-preview-backdrop" role="presentation" onClick={() => setPreview(null)}>
        <div className="pdf-preview-modal" role="dialog" aria-modal="true" aria-label="Original PDF page preview" onClick={(event) => event.stopPropagation()}>
          <div className="pdf-preview-header"><strong>{selectedDoc?.name} · PDF page {preview.pageIndex + 1}</strong><button type="button" onClick={() => setPreview(null)}>Close</button></div>
          <img src={preview.imageUrl} alt={`Original PDF page ${preview.pageIndex + 1} for visual verification`} />
          <div className="pdf-preview-actions"><span>Confirm only when the extracted item matches the page image, including all visible headers, symbols and values.</span><button type="button" onClick={verifyPreview}>Mark visually verified</button></div>
        </div>
      </div>}
    </section>
  );
}

function App() {
  const [input, setInput] = useState("");
  const [loading, setLoading] = useState(false);
  const [showPdfLab, setShowPdfLab] = useState(false);
  const [messages, setMessages] = useState([{
    role: "bot", text: WELCOME, time: formatTime(), sources: [],
  }]);
  const endRef = useRef(null);
  const inputRef = useRef(null);
  const conversationHistory = useMemo(
    () => messages.filter((m) => m.role === "user" || m.role === "bot").slice(-12)
      .map((m) => ({ role: m.role === "bot" ? "assistant" : "user", content: String(m.text || "").replace(/\s+/g, " ").trim().slice(0, 700) })),
    [messages]
  );

  useEffect(() => {
    endRef.current?.scrollIntoView({ behavior: "smooth", block: "end" });
  }, [messages, loading]);

  async function sendMessage(eventOrText) {
    if (typeof eventOrText !== "string") eventOrText?.preventDefault();
    const question = (typeof eventOrText === "string" ? eventOrText : input).trim();
    if (!question || loading) return;

    const historyForRequest = conversationHistory;
    setMessages((current) => [...current, {
      role: "user", text: question, time: formatTime(), sources: [],
    }]);
    setInput("");
    setLoading(true);

    try {
      const response = await fetch(`${API_URL}/api/chat`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        // The backend can use this history to resolve follow-ups such as
        // "that paper", "the second one", and "compare them".
        body: JSON.stringify({ message: question, history: historyForRequest }),
      });
      const data = await response.json().catch(() => ({}));
      if (!response.ok) throw new Error(data.reply || `Server returned ${response.status}`);
      setMessages((current) => [...current, {
        role: "bot",
        text: data.reply || "I couldn't generate a response.",
        time: formatTime(),
        sources: Array.isArray(data.sources) ? data.sources : [],
        followUps: Array.isArray(data.followUps) ? data.followUps : Array.isArray(data.suggestions) ? data.suggestions : [],
        meta: data.meta || null,
        assets: Array.isArray(data.assets) ? data.assets : [],
      }]);
    } catch (error) {
      setMessages((current) => [...current, {
        role: "bot",
        text: `I couldn't reach the 4SightAI server. ${error.message || "Check that the backend is running."}`,
        time: formatTime(),
        sources: [],
      }]);
    } finally {
      setLoading(false);
      inputRef.current?.focus();
    }
  }

  function resetChat() {
    if (loading) return;
    setMessages([{ role: "bot", text: WELCOME, time: formatTime(), sources: [] }]);
    setInput("");
    inputRef.current?.focus();
  }

  return (
    <main className="page-wrapper">
      <section className="chat-widget" aria-label="4SightAI NASA Research Copilot">
        <header className="chat-header">
          <div className="brand-info">
            <div className="bot-avatar">4S</div>
            <div>
              <h1>4SightAI Research Copilot</h1>
              <div className="status-badge"><span className="status-dot" /> NASA research assistant</div>
            </div>
          </div>
          <div className="chat-header-actions">
            <button className="clear-btn" type="button" onClick={() => setShowPdfLab((value) => !value)}>{showPdfLab ? "Hide PDF lab" : "PDF extraction"}</button>
            <button className="clear-btn" type="button" onClick={resetChat} disabled={loading}>New chat</button>
          </div>
        </header>

        <div className="scope-strip">
          <span>Research scope</span>
          <span className="scope-pill">Indexed NASA research collection</span>
          <span className="scope-note">Ask naturally — spelling does not need to be perfect</span>
        </div>

        {showPdfLab && <PdfExtractionPanel />}

        <section className="chat-body" aria-live="polite">
          {messages.map((message, index) => (
            <article key={`${message.time}-${index}`} className={`message-row ${message.role === "user" ? "user-row" : "bot-row"}`}>
              {message.role === "bot" && <div className="mini-avatar">4S</div>}
              <div className={`bubble ${message.role === "user" ? "user-bubble" : "bot-bubble"}`}>
                <div className="message-content">
                  {message.role === "bot"
                    ? <ReactMarkdown remarkPlugins={[remarkGfm, remarkMath]} rehypePlugins={[rehypeKatex]}>{prepareMathMarkdown(message.text)}</ReactMarkdown>
                    : message.text}
                </div>
                {message.role === "bot" && Array.isArray(message.assets) && message.assets.length > 0 && <AssetGallery assets={message.assets} apiBase={API_URL} />}
                <SourceList sources={message.sources} />
                {message.role === "bot" && <FollowUpChips items={message.followUps} onChoose={sendMessage} />}
                <span className="timestamp">{message.time}</span>
              </div>
            </article>
          ))}
          {messages.length === 1 && !loading && (
            <div className="starter-area">
              <span>Try asking</span>
              <div className="starter-chips">
                {STARTER_PROMPTS.map((prompt) => (
                  <button type="button" key={prompt} onClick={() => sendMessage(prompt)}>{prompt}</button>
                ))}
              </div>
            </div>
          )}
          {loading && (
            <div className="message-row bot-row">
              <div className="mini-avatar">4S</div>
              <div className="bubble bot-bubble typing-bubble" aria-label="4SightAI is responding">
                <span /><span /><span />
                <small>Following the research trail…</small>
              </div>
            </div>
          )}
          <div ref={endRef} />
        </section>

        <form className="chat-footer" onSubmit={sendMessage}>
          <input
            ref={inputRef}
            type="text"
            value={input}
            onChange={(event) => setInput(event.target.value)}
            placeholder="Ask naturally about NASA papers, findings or calculations…"
            aria-label="Your message"
            maxLength={4000}
            disabled={loading}
          />
          <button type="submit" disabled={loading || !input.trim()} aria-label="Send message">
            <svg viewBox="0 0 24 24" width="20" height="20" fill="currentColor" aria-hidden="true">
              <path d="M2.01 21L23 12 2.01 3 2 10l15 2-15 2z" />
            </svg>
          </button>
        </form>
        <footer className="chat-disclaimer">
          Answers are grounded in the indexed NASA research collection. Calculations must follow supported paper methods.
        </footer>
      </section>
    </main>
  );
}

export default App;
