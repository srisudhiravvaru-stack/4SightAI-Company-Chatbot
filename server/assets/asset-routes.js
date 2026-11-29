/**
 * HTTP surface for the asset catalog.
 *
 *   GET /api/assets/summary                       counts per kind and paper
 *   GET /api/assets/:kind?sourceFile=&pageStart=  paged, de-duplicated JSON (gallery source)
 *   GET /api/assets/:kind/:documentId/:assetId/image?variant=crop|thumb|full|page
 *                                                 original-PDF image, rendered by the PDF service
 *
 * The browser never talks to the PDF service and never supplies crop geometry:
 * the server looks the asset up and derives the crop itself, so this cannot be
 * used to render arbitrary regions of arbitrary documents.
 */
import { ASSET_KINDS } from "./asset-model.js";
import { structuredPayload } from "./extraction-formatter.js";

const intParam = (value) => {
  if (value === undefined || value === "") return undefined;
  const number = Number(value);
  return Number.isInteger(number) ? number : undefined;
};
const listParam = (value) => (value === undefined ? [] : String(Array.isArray(value) ? value.join(",") : value).split(",").map((s) => s.trim()).filter(Boolean));

export function publicBaseUrl(req) {
  const configured = String(process.env.PUBLIC_API_BASE_URL || "").trim().replace(/\/+$/, "");
  if (configured) return configured;
  return `${req.protocol}://${req.get("host")}`;
}

export function registerAssetRoutes(app, { catalog, log = () => {} }) {
  if (!catalog) throw new Error("registerAssetRoutes requires an asset catalog.");

  app.get("/api/assets/summary", async (req, res) => {
    try {
      res.json(await catalog.summary({ sourceFiles: listParam(req.query.sourceFile) }));
    } catch (error) {
      log(`asset summary failed: ${error.message}`);
      res.status(502).json({ error: "Asset summary is unavailable." });
    }
  });

  app.get("/api/assets/:kind/:documentId/:assetId/image", async (req, res) => {
    const { kind, documentId, assetId } = req.params;
    if (!ASSET_KINDS.includes(kind)) return res.status(400).json({ error: "Unknown asset kind." });
    const variant = ["crop", "thumb", "full", "page"].includes(req.query.variant) ? req.query.variant : "crop";
    try {
      const image = await catalog.fetchImage(kind, documentId, assetId, variant);
      if (image.error) return res.status(image.error).json({ error: image.message });
      const type = /^image\/(png|jpeg)$/.test(image.contentType) ? image.contentType : "image/png";
      res.set({
        "Content-Type": type,
        "Content-Length": String(image.buffer.length),
        "Cache-Control": "private, max-age=3600",
        "X-Content-Type-Options": "nosniff",
        "Content-Disposition": "inline",
        "X-Image-Source": image.imageType === "region" ? "original-pdf-region-crop" : "original-pdf-page",
        ...(image.fellBackToPage ? { "X-Image-Fallback": "page" } : {}),
      });
      return res.end(image.buffer);
    } catch (error) {
      log(`asset image failed: ${error.message}`);
      return res.status(502).json({ error: "The image could not be rendered." });
    }
  });

  app.get("/api/assets/:kind", async (req, res) => {
    const { kind } = req.params;
    if (!ASSET_KINDS.includes(kind)) return res.status(400).json({ error: "Unknown asset kind." });
    try {
      const limit = Math.min(500, Math.max(1, intParam(req.query.limit) ?? 50));
      const evidence = ["all", "verified", "unverified"].includes(req.query.evidence) ? req.query.evidence : "all";
      const result = await catalog.query({
        kind,
        sourceFiles: listParam(req.query.sourceFile),
        years: listParam(req.query.year).map(Number).filter(Number.isInteger),
        pageStart: intParam(req.query.pageStart),
        pageEnd: intParam(req.query.pageEnd),
        label: typeof req.query.label === "string" ? req.query.label : undefined,
        evidence,
        offset: intParam(req.query.offset),
        limit,
      });
      return res.json(structuredPayload(result, publicBaseUrl(req)));
    } catch (error) {
      log(`asset query failed: ${error.message}`);
      return res.status(502).json({ error: "Stored assets are unavailable." });
    }
  });
}
