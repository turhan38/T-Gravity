// Single-file MCP App HTML bundler script for T-Gravity
import { build } from "esbuild";
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";

const currentFilePath = fileURLToPath(import.meta.url);
const uiRootDir = path.dirname(currentFilePath);
const entryTsPath = path.join(uiRootDir, "src", "app.ts");
const styleCssPath = path.join(uiRootDir, "src", "styles.css");
const distDirPath = path.join(uiRootDir, "dist");
const outputHtmlPath = path.join(distDirPath, "tGravityApp.html");

async function buildSingleFileHtml() {
  try {
    console.log("📦 Building T-Gravity MCP App UI...");

    const bundleResult = await build({
      entryPoints: [entryTsPath],
      bundle: true,
      write: false,
      format: "iife",
      target: ["es2022"],
      minify: true,
      platform: "browser",
    });

    const jsCode = bundleResult.outputFiles[0].text.replace(/<\/script/gi, "<\\/script");
    const cssCode = fs.readFileSync(styleCssPath, "utf8");

    const htmlDocument = [
      "<!doctype html>",
      '<html lang="en">',
      "<head>",
      '  <meta charset="utf-8" />',
      '  <meta name="viewport" content="width=device-width, initial-scale=1.0" />',
      "  <title>T-Gravity — Local AI (Ollama)</title>",
      `  <style>${cssCode}</style>`,
      "</head>",
      "<body>",
      '  <div id="root"></div>',
      `  <script>${jsCode}</script>`,
      "</body>",
      "</html>",
      "",
    ].join("\n");

    fs.mkdirSync(distDirPath, { recursive: true });
    fs.writeFileSync(outputHtmlPath, htmlDocument, "utf8");

    const fileSizeKb = (Buffer.byteLength(htmlDocument, "utf8") / 1024).toFixed(1);
    console.log(`✨ Single-file MCP App HTML created: ${outputHtmlPath} (${fileSizeKb} KB)`);
  } catch (err) {
    console.error("❌ UI build failed:", err);
    process.exit(1);
  }
}

void buildSingleFileHtml();
