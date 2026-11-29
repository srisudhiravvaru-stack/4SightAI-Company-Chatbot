#!/usr/bin/env node
/**
 * Read-only audit of the stored extraction assets, as the chatbot will see them.
 *
 *   node tools/Audit-AssetCatalog.mjs [--pdf-service http://127.0.0.1:8100] [--show-merges 3] [--check-images 2]
 *
 * - Sends only GET requests to the PDF service. It cannot start, re-run or modify extraction.
 * - Paper inventory comes from nasa/nasa_manifest.json (no Chroma needed).
 * - Prints, per kind and paper: stored records, distinct assets, merged duplicates,
 *   evidence state, how many have an isolated image region vs page-only, and anything unreadable.
 */
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { createAssetCatalog } from "../assets/asset-catalog.js";
import { ASSET_KINDS } from "../assets/asset-model.js";

const here = path.dirname(fileURLToPath(import.meta.url));
const arg = (name, fallback) => {
  const index = process.argv.indexOf(name);
  return index >= 0 && process.argv[index + 1] ? process.argv[index + 1] : fallback;
};
const pdfServiceUrl = arg("--pdf-service", process.env.PDF_SERVICE_URL || "http://127.0.0.1:8100");
const showMerges = Number(arg("--show-merges", 0));
const checkImages = Number(arg("--check-images", 0));

const manifestPath = path.join(here, "..", "nasa", "nasa_manifest.json");
if (!fs.existsSync(manifestPath)) {
  console.error(`Cannot find ${manifestPath}; run this from the server folder of the project.`);
  process.exit(2);
}
const inventory = JSON.parse(fs.readFileSync(manifestPath, "utf8")).documents
  .map(({ sourceFile, title, year }) => ({ sourceFile, title, year }));

const catalog = createAssetCatalog({ pdfServiceUrl, listPapers: async () => inventory, ttlMs: 0 });
const n = (value) => String(value ?? 0).padStart(6);

console.log(`PDF service: ${pdfServiceUrl}   papers in manifest: ${inventory.length}\n`);
let incomplete = false;
for (const kind of ASSET_KINDS) {
  const result = await catalog.query({ kind });
  const c = result.counts;
  console.log(`=== ${kind.toUpperCase()} ===`);
  console.log(`${"paper".padEnd(18)} ${"stored".padStart(6)} ${"distinct".padStart(8)} ${"merged".padStart(6)}`);
  for (const paper of result.papers) {
    console.log(`${String(paper.sourceFile).padEnd(18)} ${n(paper.storedRecords)} ${String(paper.distinctAssets ?? 0).padStart(8)} ${n(paper.duplicatesMerged)}${paper.available ? "" : `   UNAVAILABLE: ${paper.reason}`}`);
  }
  console.log(`${"TOTAL".padEnd(18)} ${n(c.storedRecords)} ${String(c.distinctAssets).padStart(8)} ${n(c.duplicatesMerged)}`);
  console.log(`  evidence : ${c.humanVerified} human-verified, ${c.partiallyVerified} partially verified, ${c.machineCandidates} unverified machine candidates, ${c.rejected} rejected`);
  console.log(`  images   : ${c.withRegionImage} isolated region crops, ${c.pageImageOnly} page-only (region not located)`);
  console.log(`  stale    : ${c.staleOnly} items exist only in an earlier scan (kept, flagged)`);
  if (result.unavailable.length) {
    incomplete = true;
    console.log(`  INCOMPLETE: ${result.unavailable.map((u) => `${u.sourceFile || u.title} (${u.reason})`).join("; ")}`);
  }
  if (showMerges > 0) {
    const merged = result.items.filter((i) => i.provenance.duplicatesMerged > 0).slice(0, showMerges);
    for (const item of merged) {
      console.log(`  merge sample: ${item.sourceFile} p.${item.physicalPdfPage} "${(item.caption || item.equationText || "").slice(0, 60)}" <- ${item.provenance.storedIds.length} stored records`);
    }
  }
  if (checkImages > 0) {
    for (const item of result.items.filter((i) => i.image.type === "region").slice(0, checkImages)) {
      const image = await catalog.fetchImage(kind, item.documentId, item.id, "thumb");
      console.log(`  image check: ${item.sourceFile} p.${item.physicalPdfPage} -> ${image.ok ? `${image.buffer.length} bytes (${image.fellBackToPage ? "fell back to page" : "region crop"})` : `FAILED ${image.message}`}`);
    }
  }
  console.log("");
}
process.exit(incomplete ? 1 : 0);
