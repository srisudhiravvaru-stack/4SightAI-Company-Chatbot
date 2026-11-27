// The backend sometimes returns LaTeX in table cells without $...$ delimiters.
// Wrap only the column headed "Formula" so KaTeX can render it. Other cells
// remain normal prose; explicit $...$ and $$...$$ elsewhere are handled by remark-math.
export function prepareMathMarkdown(markdown) {
  if (typeof markdown !== "string") return markdown;

  // remark-math recognizes $...$ and $$...$$. NASA/LLM responses often use
  // the equivalent LaTeX delimiters \\( ... \\) and \\[ ... \\].
  // Normalize those delimiters before Markdown parsing so KaTeX renders them.
  const normalized = markdown
    .replace(/\\\[([\s\S]+?)\\\]/g, (_, equation) => `\n$$\n${equation.trim()}\n$$\n`)
    .replace(/\\\(([\s\S]+?)\\\)/g, (_, equation) => `$${equation.trim()}$`);

  if (!normalized.includes("|")) return normalized;

  const lines = normalized.split("\\n");
  let formulaColumn = -1;
  let inTable = false;

  return lines.map((line) => {
    if (!line.trim().startsWith("|")) {
      formulaColumn = -1;
      inTable = false;
      return line;
    }

    const cells = line.trim().replace(/^\|/, "").replace(/\|$/, "").split("|");
    if (!inTable) {
      const headerIndex = cells.findIndex((cell) => /\bformula\b/i.test(cell));
      if (headerIndex !== -1) {
        formulaColumn = headerIndex;
        inTable = true;
      }
      return line;
    }

    // Markdown separator row.
    if (cells.every((cell) => /^\s*:?-{3,}:?\s*$/.test(cell))) return line;

    if (formulaColumn >= 0 && formulaColumn < cells.length) {
      const value = cells[formulaColumn].trim();
      const isPlaceholder = /^(not\s+(explicitly\s+)?(given|provided|available|found)|n\/a|—|–|-)\.?$/i.test(value);
      const alreadyDelimited = /^\$[\s\S]*\$$/.test(value) || /^\\\([\s\S]*\\\)$/.test(value);
      const containsLatex = /\\(?:frac|sqrt|text|mathrm|mathbf|mu|rho|nu|Delta|cdot|times|pi|omega|theta|alpha|beta|lambda|sigma|phi|partial|sum|int|overline|bar)\b/.test(value);
      const containsMathNotation = /(?:[A-Za-z]\s*[_^]\s*\{?[\w\\]|[Δμρνωπ]\s*[=<>])/.test(value);

      if (!isPlaceholder && !alreadyDelimited && (containsLatex || containsMathNotation)) {
        cells[formulaColumn] = ` $${value.replace(/\$/g, "")}$ `;
        return `| ${cells.join(" | ")} |`;
      }
    }
    return line;
  }).join("\n");
}

