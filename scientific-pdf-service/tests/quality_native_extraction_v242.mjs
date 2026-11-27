import assert from 'node:assert/strict';
import { pathToFileURL, fileURLToPath } from 'node:url';
import path from 'node:path';
import { readFile } from 'node:fs/promises';

const serviceRoot = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..');
const nativePath = process.env.FOURSIGHTAI_NATIVE_TOOLS_PATH || path.join(serviceRoot, '..', 'server', 'nasa-native', 'index.js');
const orchestratorPath = process.env.FOURSIGHTAI_ORCHESTRATOR_PATH || path.join(serviceRoot, '..', 'server', 'orchestrator.js');
const nativeModule = await import(pathToFileURL(nativePath).href);

const sourceFile = '19940018573.pdf';
const documentId = 'a'.repeat(64);
const cursor = {
  sort() { return this; },
  limit() { return this; },
  async toArray() {
    return [{
      title: 'NASA combustion paper', sourceFile, year: 1994,
      pageStart: 5, pageEnd: 5,
      content: 'Equation (1): q_v = mdot Cp (Tg - Td)',
    }];
  },
};
const collection = {
  find() { return cursor; },
  aggregate() { return { async toArray() { return []; } }; },
  async findOne() { return null; },
};
const db = { collection() { return collection; } };
const tools = nativeModule.createNativeResearchTools({
  db,
  embed: async () => [],
  retrieveDocs: async () => [],
  pdfServiceUrl: 'http://pdf-service.test',
});

const originalFetch = globalThis.fetch;
try {
  // PDF-service table candidates are returned with page provenance and explicit
  // human/evidence eligibility, without discarding native extraction fields.
  globalThis.fetch = async (url) => {
    const value = String(url);
    if (value.includes('/documents/by-filename/')) {
      return new Response(JSON.stringify({ document_id: documentId }), { status: 200 });
    }
    if (value.includes('/tables?')) {
      return new Response(JSON.stringify({
        tables: [
          {
            table_id: 'pending-table', page_index: 4, pdf_page_number: 5,
            caption: 'Table 1: Pending candidate', rows: [['Model', 'Formula']],
            status: 'candidate_requires_visual_verification',
            visual_verification: { status: 'pending', page_image_reviewed: false },
          },
          {
            table_id: 'verified-table', page_index: 4, pdf_page_number: 5,
            caption: 'Table 1: Reviewed candidate', rows: [['Model', 'Formula']],
            status: 'visually_verified',
            visual_verification: { status: 'verified_by_user', page_image_reviewed: true },
          },
        ],
      }), { status: 200 });
    }
    throw new Error(`Unexpected URL: ${value}`);
  };

  const tableResult = JSON.parse(await tools.call('extractResearchTables', { sourceFile, pageStart: 5 }));
  assert.equal(tableResult.tables.length, 2);
  assert.equal(tableResult.tables[0].sourceFile, sourceFile);
  assert.equal(tableResult.tables[0].pdf_page_number, 5);
  assert.equal(tableResult.tables[0].humanVerified, false);
  assert.equal(tableResult.tables[0].evidenceEligible, false);
  assert.equal(tableResult.tables[0].verificationStatus, 'machine_candidate_unverified');
  assert.equal(tableResult.tables[1].humanVerified, true);
  assert.equal(tableResult.tables[1].evidenceEligible, true);
  assert.equal(tableResult.human_verified_count, 1);
  assert.equal(tableResult.unverified_candidate_count, 1);

  // Native text fallback remains available but is explicitly unverified.
  globalThis.fetch = async (url) => {
    if (String(url).includes('/documents/by-filename/')) {
      return new Response('not registered', { status: 404 });
    }
    throw new Error(`Unexpected URL: ${url}`);
  };
  const equationResult = JSON.parse(await tools.call('extractResearchEquations', { sourceFile }));
  assert.equal(equationResult.status, 'pdf_service_unavailable_or_source_not_registered');
  assert.ok(equationResult.candidates.length > 0);
  assert.ok(equationResult.candidates.every((row) => row.humanVerified === false && row.evidenceEligible === false));
  assert.ok(equationResult.candidates.every((row) => row.sourceFile === sourceFile && row.physicalPdfPage === 5));

  const orchestratorText = await readFile(orchestratorPath, 'utf8');
  assert.match(orchestratorText, /humanVerified and evidenceEligible are true/);
  assert.match(orchestratorText, /UNVERIFIED MACHINE CANDIDATE/);
  assert.match(orchestratorText, /NOT ELIGIBLE AS ESTABLISHED EVIDENCE/);
  assert.match(orchestratorText, /Source-verification notice:/);
  assert.match(orchestratorText, /EVIDENCE STATUS:/);
  // Retain the user's intent resolver integration and current PDF-service bridge.
  assert.match(orchestratorText, /from "\.\/research-intent\.js"/);
  const nativeText = await readFile(nativePath, 'utf8');
  assert.match(nativeText, /pdfAssets\(sourceFile, kind, from, to\)/);
  assert.match(nativeText, /HUMAN_VERIFIED_REVIEW_STATES/);

  console.log('4SightAI v2.4.2.1 native/orchestrator compatibility smoke test: PASS');
} finally {
  globalThis.fetch = originalFetch;
}
